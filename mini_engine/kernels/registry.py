"""Kernel registry: maps an op name to the NumPy function that executes it.

To add an operator: write ``kernel(inputs, out, attrs)``, register it in
``DEFAULT_KERNELS``, and add its shape rule to ``mini_engine.ir.shape_inference``.
"""
from . import elementwise, nn, tensor_ops

DEFAULT_KERNELS = {
    # elementwise
    "Add": elementwise.add,
    "Sub": elementwise.sub,
    "Mul": elementwise.mul,
    "Div": elementwise.div,
    "Relu": elementwise.relu,
    "Clip": elementwise.clip,
    "Sigmoid": elementwise.sigmoid,
    "AddRelu": elementwise.add_relu,  # created by the fusion pass
    # linear algebra, layout, reductions
    "MatMul": tensor_ops.matmul,
    "Gemm": tensor_ops.gemm,
    "Identity": tensor_ops.identity,
    "Reshape": tensor_ops.reshape,
    "Transpose": tensor_ops.transpose,
    "Concat": tensor_ops.concat,
    "Slice": tensor_ops.slice_,
    "ReduceMean": tensor_ops.reduce_mean,
    "Softmax": tensor_ops.softmax,
    # NCHW neural-network ops
    "Conv": nn.conv,
    "MaxPool": nn.max_pool,
    "AveragePool": nn.average_pool,
    "GlobalAveragePool": nn.global_average_pool,
    "BatchNormalization": nn.batch_norm,
    "Resize": nn.resize,
}


class KernelRegistry:
    def __init__(self, kernels=None):
        self.kernels = dict(DEFAULT_KERNELS if kernels is None else kernels)

    def register(self, op, kernel):
        self.kernels[op] = kernel

    def execute(self, node, inputs, out):
        try:
            kernel = self.kernels[node.op]
        except KeyError:
            raise NotImplementedError(f"No kernel registered for {node.op}") from None
        kernel(inputs, out, node.attrs)
