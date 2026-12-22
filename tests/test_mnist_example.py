import tempfile
import unittest
from pathlib import Path

import numpy as np

from mini_engine import InferenceSession

try:
    from PIL import Image

    from examples.mnist_classify import load_image
except ImportError:
    Image = None

try:
    import onnx  # noqa: F401

    from mini_engine.frontend import load_onnx
except ImportError:
    onnx = None

MODELS = Path(__file__).resolve().parent.parent / "models"


@unittest.skipIf(Image is None, "Optional Pillow dependency is not installed")
class TestImageInput(unittest.TestCase):
    def test_non_image_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            with path.open("wb") as stream:
                np.save(stream, np.zeros((1, 1, 28, 28), dtype=np.float32))
            with self.assertRaises(OSError):
                load_image(path)

    def test_png_is_normalized(self):
        image = np.arange(28 * 28, dtype=np.uint8).reshape(28, 28)
        with tempfile.TemporaryDirectory() as directory:
            png = Path(directory) / "digit.png"
            Image.fromarray(image).save(png)
            expected = image.astype(np.float32).reshape(1, 1, 28, 28) / np.float32(255)
            np.testing.assert_array_equal(load_image(png), expected)

    def test_rgb_image_is_resized_and_normalized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.png"
            Image.new("RGB", (56, 56), color="white").save(path)
            np.testing.assert_array_equal(load_image(path), np.ones((1, 1, 28, 28), np.float32))


@unittest.skipIf(Image is None or onnx is None, "Optional ONNX/Pillow dependencies are not installed")
class TestMnistModel(unittest.TestCase):
    def test_bundled_digits_are_classified(self):
        graph = load_onnx(MODELS / "mnist-12.onnx")
        (name,) = graph.inputs
        session = InferenceSession(graph)
        for digit in range(10):
            with self.subTest(digit=digit):
                image = load_image(MODELS / "mnist-test" / f"digit-{digit}.png")
                scores = next(iter(session.run({name: image}).values()))
                self.assertEqual(int(np.argmax(scores)), digit)


if __name__ == "__main__":
    unittest.main()
