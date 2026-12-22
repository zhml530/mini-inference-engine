"""Optional ONNX subset importer. The engine never delegates execution to ORT."""
import numpy as np
import onnx
from onnx import helper, numpy_helper

from ..ir import Graph, Node, TensorType, infer_types


def load_onnx(path):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    if any(o.domain not in ("", "ai.onnx") for o in model.opset_import):
        raise NotImplementedError("Only default ONNX domain")
    opset = max(o.version for o in model.opset_import)
    if not 12 <= opset <= 17:
        raise NotImplementedError("Teaching importer supports opsets 12–17 only")
    g = model.graph
    constants = {v.name: numpy_helper.to_array(v).copy() for v in g.initializer}
    inputs = {}
    for v in g.input:
        if v.name in constants:
            raise NotImplementedError("Overridable initializers not supported")
        tt = v.type.tensor_type
        if tt.elem_type != onnx.TensorProto.FLOAT or not tt.HasField("shape"):
            raise NotImplementedError("Only float32 static input shapes")
        if any(not d.HasField("dim_value") for d in tt.shape.dim):
            raise NotImplementedError("Dynamic input shape")
        inputs[v.name] = TensorType(tuple(d.dim_value for d in tt.shape.dim))
    nodes = []
    allowed = {"Add", "Sub", "Mul", "Div", "MatMul", "Relu", "Sigmoid", "Softmax",
               "Transpose", "Identity", "Concat", "Reshape", "ReduceMean", "Conv", "MaxPool"}
    for n in g.node:
        if n.domain not in ("", "ai.onnx") or n.op_type not in allowed or len(n.output) != 1:
            raise NotImplementedError(n.op_type)
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        ins = tuple(n.input)
        if n.op_type == "Softmax" and opset < 13:
            raise NotImplementedError("Softmax requires opset 13 or newer")
        if n.op_type in {"Conv", "MaxPool"}:
            supported: set[str] = {"kernel_shape", "strides", "pads", "auto_pad", "dilations"}
            supported |= {"group"} if n.op_type == "Conv" else {"ceil_mode", "storage_order"}
            if set(attrs) - supported:
                raise NotImplementedError(f"Unsupported {n.op_type} attributes")
            if isinstance(attrs.get("auto_pad"), bytes):
                attrs["auto_pad"] = attrs["auto_pad"].decode("ascii")
            if any(not name for name in ins):
                raise NotImplementedError("Empty optional spatial inputs are not supported")
        if n.op_type == "Reshape":
            if len(ins) != 2 or ins[1] not in constants or attrs.get("allowzero", 0):
                raise NotImplementedError("Reshape requires constant shape and allowzero=0")
            shape = constants[ins[1]]
            if shape.dtype != np.int64 or shape.ndim != 1 or 0 in shape:
                raise NotImplementedError("Reshape requires int64 shape without zero-copy dimensions")
            attrs = {"shape": shape.tolist()}
            ins = ins[:1]
        if n.op_type == "ReduceMean":
            axes = attrs.pop("axes", None)
            if axes is None or len(axes) != 1:
                raise NotImplementedError("Single-axis ReduceMean only")
            attrs["axis"] = axes[0]
        nodes.append(Node(n.op_type, ins, n.output[0], attrs))
    used = {x for n in nodes for x in n.inputs} | {v.name for v in g.output}
    constants = {k: v for k, v in constants.items() if k in used}
    graph = Graph(inputs, constants, nodes, tuple(v.name for v in g.output))
    infer_types(graph)
    return graph
