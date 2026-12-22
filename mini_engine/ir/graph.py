"""Graph IR: an SSA dataflow graph whose nodes are linked by explicit in/out edges.

Values (tensors) have string names and are defined exactly once (SSA): as a graph
input, as a constant (weight), or as the single output of a node.

An ``Edge`` says "value ``value`` flows from node ``src`` into input slot ``slot`` of
node ``dst``"::

    x ──► [MatMul a] ──a──► [Relu y]       Edge(src=MatMul, dst=Relu, value="a", slot=0)

* ``graph.in_edges(node)``  — one edge per input slot, in slot order. ``src`` is
  ``None`` when the value is a graph input or a constant (it has no producer node).
* ``graph.out_edges(node)`` — every (consumer, slot) pair that reads ``node.output``.

The graph keeps both directions in sync. Optimization passes must change the
graph only through the mutation API below (``add_node``, ``remove_node``,
``replace_node``, ``set_input``, ``replace_all_uses``) and never assign
``node.inputs`` directly, otherwise the edge lists would go stale.
"""
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .tensor import TensorType


@dataclass(eq=False)  # identity semantics: a Node is a vertex, usable as a dict key
class Node:
    op: str
    inputs: tuple[str, ...]
    output: str
    attrs: dict = field(default_factory=dict)

    def __post_init__(self):
        self.inputs = tuple(self.inputs)


@dataclass(frozen=True)
class Edge:
    src: Node | None  # producer node; None for graph inputs and constants
    dst: Node         # consumer node
    value: str        # name of the tensor carried by this edge
    slot: int         # position of ``value`` in ``dst.inputs``

    def __repr__(self):
        src = self.src.output if self.src is not None else "<source>"
        return f"Edge({src} -> {self.dst.op}:{self.dst.output}, value={self.value!r}, slot={self.slot})"


class Graph:
    def __init__(self, inputs: dict[str, TensorType], constants: dict[str, np.ndarray],
                 nodes: list[Node], outputs: tuple[str, ...]):
        self.inputs = dict(inputs)
        self.constants = dict(constants)
        self.outputs = tuple(outputs)
        self._nodes: list[Node] = []
        self._producer: dict[str, Node] = {}
        self._in_edges: dict[Node, list[Edge]] = {}
        self._out_edges: dict[Node, list[Edge]] = {}
        # Two phases so that nodes may be listed in any order: first learn every
        # producer, then wire every input slot to its producer.
        for node in nodes:
            self._register(node)
        for node in self._nodes:
            self._connect_inputs(node)
        self.validate()

    # ------------------------------------------------------------------ queries
    @property
    def nodes(self) -> list[Node]:
        """Nodes in insertion order (not necessarily topological; see ``ordered``)."""
        return list(self._nodes)

    def in_edges(self, node: Node) -> list[Edge]:
        return list(self._in_edges[node])

    def out_edges(self, node: Node) -> list[Edge]:
        return list(self._out_edges[node])

    def producer(self, value: str) -> Node | None:
        """The node defining ``value``, or None for graph inputs and constants."""
        return self._producer.get(value)

    def predecessors(self, node: Node) -> list[Node]:
        return list(dict.fromkeys(e.src for e in self._in_edges[node] if e.src is not None))

    def successors(self, node: Node) -> list[Node]:
        return list(dict.fromkeys(e.dst for e in self._out_edges[node]))

    def uses(self, value: str) -> list[Edge]:
        """Every edge that reads ``value`` (graph outputs are not edges)."""
        node = self._producer.get(value)
        if node is not None:
            return self.out_edges(node)
        return [e for edges in self._in_edges.values() for e in edges if e.value == value]

    def is_defined(self, value: str) -> bool:
        return value in self.inputs or value in self.constants or value in self._producer

    def validate(self):
        """Check SSA and edge invariants. Cycles are detected by ``ordered``."""
        if set(self.inputs) & set(self.constants):
            raise ValueError("Input/constant name collision")
        for node in self._nodes:
            if node.output in self.inputs or node.output in self.constants:
                raise ValueError(f"Duplicate SSA definition: {node.output}")
            for slot, edge in enumerate(self._in_edges[node]):
                assert edge.dst is node and edge.slot == slot and edge.value == node.inputs[slot]
                if edge.src is None:
                    if edge.value not in self.inputs and edge.value not in self.constants:
                        raise ValueError(f"Undefined values: {{{edge.value!r}}}")
                else:
                    assert edge in self._out_edges[edge.src], "out edge list is stale"
            for edge in self._out_edges[node]:
                assert edge.src is node and self._in_edges[edge.dst][edge.slot] == edge
        if not self.outputs or len(set(self.outputs)) != len(self.outputs):
            raise ValueError("Graph must have unique, nonempty outputs")
        if any(not self.is_defined(x) for x in self.outputs):
            raise ValueError("Undefined graph output")

    def ordered(self) -> list[Node]:
        """Kahn's topological sort, driven purely by in/out edges."""
        pending = {n: sum(e.src is not None for e in self._in_edges[n]) for n in self._nodes}
        ready = deque(n for n in self._nodes if pending[n] == 0)
        order = []
        while ready:
            node = ready.popleft()
            order.append(node)
            for edge in self._out_edges[node]:
                pending[edge.dst] -= 1
                if pending[edge.dst] == 0:
                    ready.append(edge.dst)
        if len(order) != len(self._nodes):
            raise ValueError("Graph contains a cycle")
        return order

    def mermaid(self) -> str:
        from .visualize import to_mermaid
        return to_mermaid(self)

    def __repr__(self):
        return (f"Graph(inputs={list(self.inputs)}, constants={list(self.constants)}, "
                f"nodes={len(self._nodes)}, outputs={list(self.outputs)})")

    # ----------------------------------------------------------------- mutation
    def add_node(self, node: Node) -> Node:
        undefined = {x for x in node.inputs if not self.is_defined(x)}
        if undefined:
            raise ValueError(f"Undefined values: {undefined}")
        self._register(node)
        self._connect_inputs(node)
        return node

    def remove_node(self, node: Node):
        """Delete ``node``. Its output must be unused, or have become a constant/input."""
        is_source = node.output in self.inputs or node.output in self.constants
        if not is_source and (self._out_edges[node] or node.output in self.outputs):
            raise ValueError(f"Cannot remove {node.output!r}: it is still used")
        self._disconnect_inputs(node)
        for edge in self._out_edges.pop(node):  # consumers now read a source value
            self._in_edges[edge.dst][edge.slot] = replace(edge, src=None)
        del self._producer[node.output]
        self._nodes.remove(node)

    def replace_node(self, old: Node, new: Node):
        """Put ``new`` in place of ``old``. Same output name, so consumers keep reading it."""
        if new.output != old.output:
            raise ValueError("Replacement must define the same output value")
        users = self._out_edges.pop(old)
        self._disconnect_inputs(old)
        self._nodes[self._nodes.index(old)] = new
        self._producer[new.output] = new
        self._out_edges[new] = []
        self._connect_inputs(new)
        for edge in users:  # same consumers, new producer
            moved = replace(edge, src=new)
            self._in_edges[edge.dst][edge.slot] = moved
            self._out_edges[new].append(moved)

    def set_input(self, node: Node, slot: int, value: str):
        """Rewire input ``slot`` of ``node`` to read ``value``."""
        if not self.is_defined(value):
            raise ValueError(f"Undefined values: {{{value!r}}}")
        old = self._in_edges[node][slot]
        self._swap(old, Edge(self._producer.get(value), node, value, slot))
        node.inputs = node.inputs[:slot] + (value,) + node.inputs[slot + 1:]

    def replace_all_uses(self, old_value: str, new_value: str):
        """Redirect every consumer edge of ``old_value`` to ``new_value``."""
        for edge in self.uses(old_value):
            self.set_input(edge.dst, edge.slot, new_value)

    # ---------------------------------------------------------------- internals
    def _register(self, node: Node):
        if node in self._in_edges:
            raise ValueError("Node already belongs to this graph")
        if (node.output in self._producer or node.output in self.inputs
                or node.output in self.constants):
            raise ValueError(f"Duplicate SSA definition: {node.output}")
        self._nodes.append(node)
        self._producer[node.output] = node
        self._in_edges[node] = []
        self._out_edges[node] = []

    def _connect_inputs(self, node: Node):
        self._in_edges[node] = []
        for slot, value in enumerate(node.inputs):
            edge = Edge(self._producer.get(value), node, value, slot)
            self._in_edges[node].append(edge)
            if edge.src is not None:
                self._out_edges[edge.src].append(edge)

    def _disconnect_inputs(self, node: Node):
        for edge in self._in_edges.pop(node):
            if edge.src is not None:
                self._out_edges[edge.src].remove(edge)

    def _swap(self, old: Edge, new: Edge):
        """Replace one edge in both the consumer's in-list and the producers' out-lists."""
        self._in_edges[new.dst][new.slot] = new
        if old.src is not None:
            self._out_edges[old.src].remove(old)
        if new.src is not None:
            self._out_edges[new.src].append(new)
