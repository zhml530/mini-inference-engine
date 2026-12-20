"""Download real MNIST test images and prepare inputs for mnist-12.onnx."""
import argparse
import gzip
from pathlib import Path
import struct
from urllib.request import urlopen
import zlib

import numpy as np


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def download(directory, name):
    path = directory / name
    if not path.exists():
        with urlopen(BASE_URL + name, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    return gzip.decompress(path.read_bytes())


def save_png(path, image):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    height, width = image.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in image)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models") / "mnist-test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    image_data = download(args.output, "t10k-images-idx3-ubyte.gz")
    label_data = download(args.output, "t10k-labels-idx1-ubyte.gz")
    magic, count, height, width = struct.unpack(">IIII", image_data[:16])
    label_magic, label_count = struct.unpack(">II", label_data[:8])
    if (magic, label_magic, height, width) != (2051, 2049, 28, 28):
        raise ValueError("Unexpected MNIST IDX format")
    if count != label_count:
        raise ValueError("Image and label counts differ")
    images = np.frombuffer(image_data, dtype=np.uint8, offset=16).reshape(count, 28, 28)
    labels = np.frombuffer(label_data, dtype=np.uint8, offset=8)
    if labels.size != count:
        raise ValueError("Invalid label data length")

    for digit in range(10):
        matches = np.flatnonzero(labels == digit)
        if not matches.size:
            raise ValueError(f"No test image for digit {digit}")
        image = images[matches[0]]
        stem = args.output / f"digit-{digit}"
        save_png(stem.with_suffix(".png"), image)
        print(f"digit {digit}: {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
