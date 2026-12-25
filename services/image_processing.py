from io import BytesIO
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (28, 28)


def prepare_image(image_file: BinaryIO) -> np.ndarray:
    with Image.open(image_file) as source:
        grayscale = ImageOps.exif_transpose(source).convert("L")
        resized = grayscale.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return pixels.reshape((1, 28, 28, 1))


def image_to_png(pixels: np.ndarray) -> bytes:
    normalized = np.clip(np.asarray(pixels, dtype=np.float32), 0.0, 1.0)
    grayscale = Image.fromarray(np.rint(normalized * 255).astype(np.uint8))
    buffer = BytesIO()
    grayscale.save(buffer, format="PNG")
    return buffer.getvalue()
