"""Run the downloaded MNIST model with an input image."""
import argparse
from pathlib import Path
import numpy as np

from mini_engine import InferenceSession
from mini_engine.importer import load_onnx
from PIL import Image

def load_image(path):
    with Image.open(path) as image:
        image = image.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
        tensor = np.asarray(image, dtype=np.float32).reshape(1, 1, 28, 28)
    return tensor / np.float32(255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True,
                        help="Image with a white digit on a black background")
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "models" / "mnist-12.onnx")
    parser.add_argument("--trace", type=Path, default=Path("trace.json"))
    args = parser.parse_args()
    try:
        tensor = load_image(args.image)
        graph = load_onnx(args.model)
        if len(graph.inputs) != 1:
            raise ValueError("This example requires a single-input MNIST model")
        name, tensor_type = next(iter(graph.inputs.items()))
        if tensor_type.shape != tensor.shape:
            raise ValueError(f"Model input {name} expects {tensor_type.shape}, got {tensor.shape}")
        session = InferenceSession(graph, backend="numpy", memory_strategy="static_plan")
        output = session.run({name: tensor})
    except (OSError, ValueError, NotImplementedError) as error:
        parser.error(str(error))

    scores = next(iter(output.values()))
    print(f"Predicted digit: {int(np.argmax(scores))}")
    print(f"Scores: {scores}")
    print(session.execution_plan())
    session.print_memory_plan()
    print(session.summary())
    session.profiler.export_trace(args.trace)


if __name__ == "__main__":
    main()