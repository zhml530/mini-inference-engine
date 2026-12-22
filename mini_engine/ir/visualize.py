"""Render a Graph as a Mermaid flowchart: operators are boxes, edges carry value names."""


def _label(text):
    return text.replace('"', "'").replace("\n", " ")


def to_mermaid(graph):
    lines = ["flowchart LR"]
    source_ids = {}
    for name in list(graph.inputs) + list(graph.constants):
        source_ids[name] = f"s{len(source_ids)}"
        lines.append(f'    {source_ids[name]}(["{_label(name)}"])')
    order = graph.ordered()
    op_ids = {node: f"op{i}" for i, node in enumerate(order)}
    for node in order:
        lines.append(f'    {op_ids[node]}["{node.op}<br/>{_label(node.output)}"]')
    for node in order:
        seen = set()
        for edge in graph.in_edges(node):
            src = op_ids[edge.src] if edge.src is not None else source_ids[edge.value]
            if (src, edge.value) not in seen:
                seen.add((src, edge.value))
                lines.append(f'    {src} -->|"{_label(edge.value)}"| {op_ids[node]}')
    for i, name in enumerate(graph.outputs):
        node = graph.producer(name)
        src = op_ids[node] if node is not None else source_ids[name]
        lines.append(f'    {src} --> out{i}(["{_label(name)}"])')
    return "\n".join(lines)
