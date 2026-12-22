# ONNX operator support

The importer (`mini_engine/frontend/onnx_importer.py`) accepts default-domain
models with opsets 7–21. The operator set is deliberately small: enough for
common CNN classifiers and simple image-to-image models, while staying easy to
read. Every ONNX node is handled in one of three ways.

## 1. Executed by engine kernels

| Group | Operators | Notes |
|---|---|---|
| Elementwise | Add, Sub, Mul, Div | NumPy broadcasting |
| Activations | Relu, Clip, Sigmoid | Clip covers ReLU6; SiLU/Swish arrives as Sigmoid + Mul |
| Linear algebra | MatMul, Gemm | MatMul supports batched broadcasting and 1-D operands |
| Convolution | Conv | 2-D NCHW; groups (incl. depthwise), strides, dilations, pads, auto_pad |
| Pooling | MaxPool, AveragePool, GlobalAveragePool | 2-D; ceil_mode, dilations, count_include_pad |
| Normalization | BatchNormalization | Inference mode; folded into the preceding Conv when possible |
| Softmax / reduction | Softmax, ReduceMean | Softmax supports the opset < 13 "flatten to 2-D" semantics |
| Resize | Resize, Upsample | NCHW, scales H/W only; nearest and linear; half_pixel, pytorch_half_pixel, asymmetric, align_corners |
| Layout | Reshape, Transpose, Concat, Slice | Shapes and slice bounds must be compile-time constants |

## 2. Lowered by the importer to the ops above

| ONNX op | Becomes |
|---|---|
| Flatten, Squeeze, Unsqueeze | Reshape (shapes are static, so all three are just reshapes) |
| Split | One Slice per output |
| Upsample | Resize with `asymmetric` coordinates |
| Dropout, Cast to float32 | Identity |

## 3. Folded at import time

Any node whose inputs are all compile-time constants is evaluated during import
(using the ONNX reference implementation for that single node) and replaced by
its result. `Shape` and `Size` of a runtime tensor are constants too, because
every shape is static. This removes the shape-computation subgraphs that PyTorch
exports emit, for example `Shape → Gather → Unsqueeze → Concat → Reshape` for
`x.view(x.size(0), -1)`, whatever ops those subgraphs use.

## Not supported

- Any other op on runtime tensors, for example LeakyRelu, HardSwish, GELU,
  ConvTranspose, Pad, InstanceNorm, LayerNorm, LRN, Gather, TopK, Loop, If, and
  anything quantized. The error names the op and the node, e.g.
  `LRN node 'pool1/norm1_1': operator is not supported on runtime tensors`.
  To add one, follow "add an operator" below.
- Non-float32 runtime tensors, multi-output nodes other than Split, and 1-D/3-D convolution and pooling.
- Dynamic shapes. A dynamic leading (batch) dimension defaults to 1; fix any
  other dynamic dimension with `load_onnx(path, input_shapes={"input": (1, 3, 640, 640)})`
  or `--shape input=1,3,640,640` on the command line.

## Add an operator

1. A shape rule in `mini_engine/ir/shape_inference.py` (`@shape_rule("MyOp")`).
2. A kernel `kernel(inputs, out, attrs)` registered in `mini_engine/kernels/registry.py`.
3. A converter in `mini_engine/frontend/onnx_importer.py` (`@converter("MyOp")`) that
   turns ONNX attributes and constant inputs into canonical engine attributes.
4. A case in `tests/test_frontend_onnx.py`, checked against the ONNX reference evaluator.

## Verified models

`python -m examples.run_onnx --model <file> --compare` checks a model against
onnxruntime (or the ONNX reference evaluator). These ONNX Model Zoo models match
onnxruntime with a relative error below 1e-5:

| Model | Opset | Exercises | Max relative error |
|---|---|---|---|
| squeezenet1.0-12 | 12 | Conv, MaxPool (ceil_mode), Concat, legacy Softmax | 1.5e-6 |
| densenet-7 | 7 | Initializers listed as inputs, BatchNorm, AveragePool, Concat | 9.7e-7 |
| mobilenetv2_050_Opset18 | 18 | Depthwise Conv, Clip (ReLU6), residual Add | 1.5e-6 |
| shufflenet_v2_x0_5_Opset17 | 17 | Channel shuffle (Reshape/Transpose), Split, ReduceMean | 7.6e-7 |
| efficientnet_b0_Opset17 | 17 | SiLU (Sigmoid*Mul), squeeze-excitation, depthwise Conv | 1.4e-6 |
| super-resolution-10 | 10 | Pixel shuffle (Reshape/Transpose) | 7.4e-7 |

All classifiers also agree with onnxruntime on the top-1 class. Measured with
random inputs, onnxruntime 1.20.1, on Windows / Python 3.11 / NumPy 2.4.6.
GoogLeNet (LRN) and the "mosaic" style-transfer model (Pad, InstanceNorm) are
rejected with a clear error because those operators are not in the set above.
