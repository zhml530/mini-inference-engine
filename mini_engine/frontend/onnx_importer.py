"""ONNX importer: convert an ONNX model into an engine ``Graph``.

ONNX lists nodes in topological order. For each node the importer does one of:

1. **Fold** — every input is a compile-time constant (an initializer, a
   ``Constant`` node, or the static shape of a tensor). The node is evaluated
   right now and its outputs become constants. This removes the
   ``Shape -> Gather -> Unsqueeze -> Concat -> Reshape`` chains that PyTorch
   exports emit for every flatten/reshape. Folding uses ONNX's reference
   implementation for that single node, so int64/bool shape math works without
   engine kernels. Runtime tensors are never executed this way.
2. **Convert** — a converter below emits engine nodes with *canonical* attrs:
   opset differences (attribute vs. input), defaults, negative axes, and
   optional inputs are all resolved here. Some ops are lowered: Flatten,
   Squeeze, Unsqueeze -> Reshape; Split -> Slices; Upsample -> Resize;
   Dropout, float Cast -> Identity.

Engine restrictions still apply: float32 runtime tensors, static shapes (dynamic
input dims must be fixed via ``input_shapes``), single-output nodes, 2-D spatial ops.
"""
from math import floor

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from ..ir import Graph, Node, TensorType, infer_shape, infer_types

MIN_OPSET, MAX_OPSET = 7, 21
MULTI_OUTPUT_OPS = {"Split"}  # lowered to one engine node per output
CONVERTERS = {}


def converter(*ops):
    def register(fn):
        for op in ops:
            CONVERTERS[op] = fn
        return fn
    return register


def load_onnx(path, input_shapes=None, default_batch=1):
    """Load an ONNX file (or ModelProto) as an engine Graph.

    ``input_shapes`` maps input names to concrete shapes and overrides the model.
    A dynamic *leading* (batch) dimension defaults to ``default_batch``; any other
    dynamic dimension must be given in ``input_shapes``.
    """
    model = path if isinstance(path, onnx.ModelProto) else onnx.load(str(path))
    return OnnxImporter(model, input_shapes or {}, default_batch).run()


def _py(value):
    """Attributes must be JSON-friendly python values (CSE hashes them as JSON)."""
    if isinstance(value, bytes):
        return value.decode("utf8")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    return value


class OnnxImporter:
    def __init__(self, model, input_shapes, default_batch):
        if model.functions:
            from onnx import inliner
            model = inliner.inline_local_functions(model)
        onnx.checker.check_model(model)
        domains = {o.domain: o.version for o in model.opset_import}
        self.opset = domains.get("", domains.get("ai.onnx"))
        if self.opset is None or not MIN_OPSET <= self.opset <= MAX_OPSET:
            raise NotImplementedError(f"Supported default-domain opsets: {MIN_OPSET}-{MAX_OPSET}")
        self.model = model
        self.graph = model.graph
        self.known = {}    # compile-time constants of any dtype
        self.shapes = {}   # static shapes of runtime float32 tensors
        self.weights = {}  # float32 constants read by engine nodes
        self.nodes = []
        self.inputs = {}
        self.consumed = {i for n in self.graph.node for i in n.input} | {v.name for v in self.graph.output}
        for init in self.graph.initializer:
            self.known[init.name] = numpy_helper.to_array(init).copy()
        self._bind_inputs(input_shapes, default_batch)

    # ----------------------------------------------------------------- driver
    def run(self):
        for node in self.graph.node:
            if node.domain not in ("", "ai.onnx"):
                raise NotImplementedError(f"Custom-domain op {node.domain}::{node.op_type}")
            self.node = node
            self.attrs = {a.name: _py(helper.get_attribute_value(a)) for a in node.attribute}
            try:
                self._import_node(node)
            except (NotImplementedError, ValueError) as error:
                raise type(error)(f"{node.op_type} node '{node.name or node.output[0]}': {error}") from error
        outputs = []
        for value in self.graph.output:
            if value.name not in self.shapes:
                self.tensor(value.name)  # fully folded output: serve it as a constant
            outputs.append(value.name)
        used = {x for n in self.nodes for x in n.inputs} | set(outputs)
        graph = Graph(self.inputs, {k: v for k, v in self.weights.items() if k in used},
                      self.nodes, tuple(outputs))
        infer_types(graph)
        return graph

    def _bind_inputs(self, overrides, default_batch):
        unknown = set(overrides) - {v.name for v in self.graph.input}
        if unknown:
            raise ValueError(f"input_shapes names unknown inputs: {sorted(unknown)}")
        for value in self.graph.input:
            if value.name in self.known:
                continue  # old exporters list initializers as inputs too
            tensor_type = value.type.tensor_type
            if tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise NotImplementedError(f"Input {value.name}: only float32 inputs are supported")
            if value.name in overrides:
                shape = tuple(int(d) for d in overrides[value.name])
            else:
                shape = []
                for i, dim in enumerate(tensor_type.shape.dim):
                    if dim.HasField("dim_value"):
                        shape.append(dim.dim_value)
                    elif i == 0:
                        shape.append(default_batch)
                    else:
                        raise ValueError(
                            f"Input {value.name!r} has dynamic dimension {i} ({dim.dim_param or '?'}); "
                            f"pass input_shapes={{{value.name!r}: (...)}}")
                shape = tuple(shape)
            self.inputs[value.name] = TensorType(shape)
            self.shapes[value.name] = shape

    def _import_node(self, node):
        op = node.op_type
        if op == "Constant":
            self._set_known(node.output[0], self._constant_value())
        elif op in ("Shape", "Size") and node.input[0] in self.shapes:
            shape = self.shapes[node.input[0]]
            if op == "Size":
                self._set_known(node.output[0], np.array(int(np.prod(shape)), np.int64))
            else:
                start, end = self.attrs.get("start", 0), self.attrs.get("end")
                self._set_known(node.output[0], np.array(shape[start:end], np.int64))
        elif all(not x or x in self.known for x in node.input) and not self._has_subgraph(node):
            self._fold(node)
        elif op in CONVERTERS:
            for extra in node.output[1:] if op not in MULTI_OUTPUT_OPS else ():
                if extra and extra in self.consumed:
                    raise NotImplementedError("optional extra outputs are not supported")
            CONVERTERS[op](self, node)
        else:
            raise NotImplementedError("operator is not supported on runtime tensors")

    @staticmethod
    def _has_subgraph(node):
        return any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in node.attribute)

    def _constant_value(self):
        a = self.attrs
        for attribute in self.node.attribute:
            if attribute.name == "value":
                return numpy_helper.to_array(attribute.t).copy()
        for key, dtype in (("value_float", np.float32), ("value_floats", np.float32),
                           ("value_int", np.int64), ("value_ints", np.int64)):
            if key in a:
                return np.array(a[key], dtype)
        raise NotImplementedError("unsupported Constant attribute")

    def _fold(self, node):
        graph = helper.make_graph(
            [node], "fold", [helper.make_empty_tensor_value_info(x) for x in node.input if x],
            [helper.make_empty_tensor_value_info(x) for x in node.output if x])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", self.opset)])
        results = ReferenceEvaluator(model).run(None, {x: self.known[x] for x in node.input if x})
        for name, value in zip([x for x in node.output if x], results):
            self._set_known(name, np.asarray(value))

    def _set_known(self, name, value):
        self.known[name] = value

    # ---------------------------------------------------------------- helpers
    def tensor(self, name):
        """Engine value name for a tensor operand; constants become float32 weights."""
        if name in self.shapes:
            return name
        if name in self.known:
            value = self.known[name]
            if value.dtype.kind not in "fiub":
                raise NotImplementedError(f"{name}: unsupported dtype {value.dtype}")
            self.weights[name] = np.ascontiguousarray(value, dtype=np.float32)
            self.shapes[name] = self.weights[name].shape
            return name
        raise ValueError(f"Undefined value {name!r}")

    def const(self, index, what):
        """A compile-time constant operand (shape, axes, pads, ...) or None if omitted."""
        names = self.node.input
        if index >= len(names) or not names[index]:
            return None
        if names[index] not in self.known:
            raise NotImplementedError(f"{what} must be a compile-time constant")
        return self.known[names[index]]

    def attr_or_input(self, attr, index, since_opset, what):
        """Read a parameter that moved from attribute to input in ``since_opset``."""
        if self.opset < since_opset:
            value = self.attrs.get(attr)
        else:
            value = self.const(index, what)
        return None if value is None else [int(v) for v in np.asarray(value).reshape(-1)]

    def emit(self, op, inputs, output, attrs=None):
        attrs = {k: _py(v) for k, v in (attrs or {}).items()}
        inputs = [self.tensor(x) for x in inputs]
        shape = infer_shape(op, [self.shapes[x] for x in inputs], attrs)
        self.nodes.append(Node(op, tuple(inputs), output, attrs))
        self.shapes[output] = shape
        return output

    def x(self, i=0):
        return self.node.input[i]

    def y(self, i=0):
        return self.node.output[i]

    def rank(self, i=0):
        return len(self.shapes[self.tensor(self.x(i))])

    def pick(self, *names):
        return {k: self.attrs[k] for k in names if k in self.attrs}


# ------------------------------------------------------------- elementwise
@converter("Relu", "Sigmoid", "Identity")
def _unary(imp, node):
    imp.emit(node.op_type, [imp.x()], imp.y())


@converter("Add", "Sub", "Mul", "Div")
def _binary(imp, node):
    imp.emit(node.op_type, [imp.x(0), imp.x(1)], imp.y())


@converter("Clip")
def _clip(imp, node):
    if imp.opset < 11:
        lo, hi = imp.attrs.get("min"), imp.attrs.get("max")
    else:
        lo, hi = imp.const(1, "Clip min"), imp.const(2, "Clip max")
    attrs = {"min": None if lo is None else float(lo), "max": None if hi is None else float(hi)}
    imp.emit("Clip", [imp.x()], imp.y(), attrs)


@converter("Dropout")
def _dropout(imp, node):
    if imp.attrs.get("training_mode") or (imp.opset >= 12 and imp.const(2, "training_mode")):
        raise NotImplementedError("training-mode Dropout")
    imp.emit("Identity", [imp.x()], imp.y())


@converter("Cast")
def _cast(imp, node):
    if imp.attrs["to"] != onnx.TensorProto.FLOAT:
        raise NotImplementedError("runtime Cast to a non-float32 type")
    imp.emit("Identity", [imp.x()], imp.y())


# ------------------------------------------------ linear algebra / reductions
@converter("MatMul")
def _matmul(imp, node):
    imp.emit("MatMul", [imp.x(0), imp.x(1)], imp.y())


@converter("Gemm")
def _gemm(imp, node):
    inputs = [x for x in node.input if x]
    imp.emit("Gemm", inputs, imp.y(), imp.pick("alpha", "beta", "transA", "transB"))


@converter("Softmax")
def _softmax(imp, node):
    rank = imp.rank()
    legacy = imp.opset < 13
    axis = imp.attrs.get("axis", 1 if legacy else -1) % rank
    # Before opset 13 the input is flattened to 2-D at `axis`; same result only if axis is last.
    imp.emit("Softmax", [imp.x()], imp.y(), {"axis": axis, "coerce_2d": legacy and axis != rank - 1})


@converter("ReduceMean")
def _reduce_mean(imp, node):
    axes = imp.attr_or_input("axes", 1, 18, "ReduceMean axes")
    if not axes and imp.attrs.get("noop_with_empty_axes"):
        imp.emit("Identity", [imp.x()], imp.y())
        return
    rank = imp.rank()
    axes = sorted(a % rank for a in axes) if axes else None
    imp.emit("ReduceMean", [imp.x()], imp.y(), {"axes": axes, "keepdims": bool(imp.attrs.get("keepdims", 1))})


# ------------------------------------------------------------------ NCHW ops
def _spatial_attrs(imp, *extra):
    if imp.rank() != 4:
        raise NotImplementedError("only 2-D (NCHW) convolution and pooling are supported")
    attrs = imp.pick("kernel_shape", "strides", "pads", "dilations", "auto_pad", *extra)
    if attrs.get("auto_pad") == "NOTSET":
        attrs.pop("auto_pad")
    return attrs


@converter("Conv")
def _conv(imp, node):
    imp.emit("Conv", [x for x in node.input if x], imp.y(), _spatial_attrs(imp, "group"))


@converter("MaxPool")
def _max_pool(imp, node):
    if imp.attrs.get("storage_order"):
        raise NotImplementedError("MaxPool storage_order=1")
    imp.emit("MaxPool", [imp.x()], imp.y(), _spatial_attrs(imp, "ceil_mode"))


@converter("AveragePool")
def _average_pool(imp, node):
    imp.emit("AveragePool", [imp.x()], imp.y(), _spatial_attrs(imp, "ceil_mode", "count_include_pad"))


@converter("GlobalAveragePool")
def _global_average_pool(imp, node):
    imp.emit("GlobalAveragePool", [imp.x()], imp.y())


@converter("BatchNormalization")
def _batch_norm(imp, node):
    if imp.attrs.get("training_mode"):
        raise NotImplementedError("training-mode BatchNormalization")
    imp.emit("BatchNormalization", list(node.input[:5]), imp.y(), imp.pick("epsilon"))


@converter("Resize", "Upsample")
def _resize(imp, node):
    a = imp.attrs
    shape = imp.shapes[imp.tensor(imp.x())]
    if len(shape) != 4:
        raise NotImplementedError("Resize supports NCHW input only")
    mode = {"bilinear": "linear"}.get(a.get("mode", "nearest"), a.get("mode", "nearest"))
    if mode not in ("nearest", "linear") or a.get("antialias"):
        raise NotImplementedError(f"Resize mode={mode} (antialias={a.get('antialias', 0)})")
    if node.op_type == "Upsample" or imp.opset < 11:  # Upsample-7/9 and Resize-10
        coord_mode, nearest_mode = "asymmetric", "floor"
        scales = a.get("scales") if imp.opset < 9 else imp.const(1, "scales")
        sizes = None
    else:
        coord_mode = a.get("coordinate_transformation_mode", "half_pixel")
        nearest_mode = a.get("nearest_mode", "round_prefer_floor")
        scales, sizes = imp.const(2, "scales"), imp.const(3, "sizes")
    if sizes is not None and np.size(sizes):
        sizes = [int(s) for s in sizes]
        scales = [o / i for o, i in zip(sizes, shape)]
    elif scales is not None and np.size(scales):
        scales = [float(s) for s in scales]
        sizes = [floor(i * s) for i, s in zip(shape, scales)]
    else:
        raise ValueError("Resize needs scales or sizes")
    if sizes[:2] != list(shape[:2]):
        raise NotImplementedError("Resize may only scale H and W")
    imp.emit("Resize", [imp.x()], imp.y(), {
        "mode": mode, "sizes": sizes[2:], "scales": scales[2:],
        "coordinate_transformation_mode": coord_mode, "nearest_mode": nearest_mode})


# ------------------------------------------------------------------- layout
def _reshape_to(imp, shape):
    source = imp.shapes[imp.tensor(imp.x())]
    resolved = infer_shape("Reshape", [source], {"shape": [int(d) for d in shape]})  # resolves -1
    imp.emit("Reshape", [imp.x()], imp.y(), {"shape": list(resolved)})


@converter("Reshape")
def _reshape(imp, node):
    target = [int(d) for d in imp.const(1, "Reshape shape")]
    source = imp.shapes[imp.tensor(imp.x())]
    if not imp.attrs.get("allowzero"):  # 0 means "copy this dimension from the input"
        target = [source[i] if d == 0 else d for i, d in enumerate(target)]
    _reshape_to(imp, target)


@converter("Flatten")
def _flatten(imp, node):
    shape = imp.shapes[imp.tensor(imp.x())]
    axis = imp.attrs.get("axis", 1) % (len(shape) + 1)
    _reshape_to(imp, [int(np.prod(shape[:axis])), int(np.prod(shape[axis:]))])


@converter("Squeeze")
def _squeeze(imp, node):
    shape = imp.shapes[imp.tensor(imp.x())]
    axes = imp.attr_or_input("axes", 1, 13, "Squeeze axes")
    axes = {a % len(shape) for a in axes} if axes else {i for i, d in enumerate(shape) if d == 1}
    if any(shape[a] != 1 for a in axes):
        raise ValueError("Squeeze of a non-1 dimension")
    _reshape_to(imp, [d for i, d in enumerate(shape) if i not in axes])


@converter("Unsqueeze")
def _unsqueeze(imp, node):
    shape = list(imp.shapes[imp.tensor(imp.x())])
    axes = imp.attr_or_input("axes", 1, 13, "Unsqueeze axes")
    rank = len(shape) + len(axes)
    for axis in sorted(a % rank for a in axes):
        shape.insert(axis, 1)
    _reshape_to(imp, shape)


@converter("Transpose")
def _transpose(imp, node):
    perm = imp.attrs.get("perm", list(reversed(range(imp.rank()))))
    imp.emit("Transpose", [imp.x()], imp.y(), {"perm": perm})


@converter("Concat")
def _concat(imp, node):
    inputs = [x for x in node.input if x]
    rank = len(imp.shapes[imp.tensor(inputs[0])])
    imp.emit("Concat", inputs, imp.y(), {"axis": imp.attrs["axis"] % rank})


@converter("Slice")
def _slice(imp, node):
    rank = imp.rank()
    if imp.opset < 10:
        starts, ends = imp.attrs["starts"], imp.attrs["ends"]
        axes, steps = imp.attrs.get("axes"), None
    else:
        starts = imp.attr_or_input("starts", 1, 10, "Slice starts")
        ends = imp.attr_or_input("ends", 2, 10, "Slice ends")
        axes = imp.attr_or_input("axes", 3, 10, "Slice axes")
        steps = imp.attr_or_input("steps", 4, 10, "Slice steps")
    axes = list(range(len(starts))) if axes is None else [a % rank for a in axes]
    steps = [1] * len(starts) if steps is None else steps
    imp.emit("Slice", [imp.x()], imp.y(), {"starts": starts, "ends": ends, "axes": axes, "steps": steps})


@converter("Split")
def _split(imp, node):
    shape = imp.shapes[imp.tensor(imp.x())]
    axis = imp.attrs.get("axis", 0) % len(shape)
    sizes = imp.attr_or_input("split", 1, 13, "Split sizes")
    count = len(node.output)
    if not sizes:
        chunk = -(-shape[axis] // count)  # ceil: the last chunk may be smaller (opset 18)
        sizes = [min(chunk, shape[axis] - i * chunk) for i in range(count)]
    start = 0
    for name, size in zip(node.output, sizes):
        if name:
            imp.emit("Slice", [imp.x()], name,
                     {"starts": [start], "ends": [start + size], "axes": [axis], "steps": [1]})
        start += size
