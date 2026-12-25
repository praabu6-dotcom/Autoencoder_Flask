"""Generate 10 clean, visually distinct MNIST-style 28x28 grayscale PNG digits (0-9).

Usage:
    py -3.13 scripts/generate_samples.py public/samples

Each image is 28x28 grayscale ('L' mode), white digit strokes (high values) on a
black background (0), anti-aliased and centered within the 20x20 MNIST bounding box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _render_digit(digit: int) -> Image.Image:
    # Draw cleanly on a 112x112 canvas (4x supersampling) then downsample with LANCZOS
    size = 112
    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    w = 13  # stroke thickness (~3.2 px at 28x28)
    white = 255

    def line(pts: list[tuple[float, float]]) -> None:
        draw.line(pts, fill=white, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            r = w / 2 - 0.5
            draw.ellipse((x - r, y - r, x + r, y + r), fill=white)

    if digit == 0:
        draw.ellipse((28, 16, 84, 96), outline=white, width=w)
    elif digit == 1:
        line([(44, 30), (58, 18), (58, 94)])
        line([(42, 94), (74, 94)])
    elif digit == 2:
        draw.arc((28, 16, 82, 64), start=190, end=25, fill=white, width=w)
        line([(77, 46), (29, 94), (84, 94)])
    elif digit == 3:
        draw.arc((30, 16, 82, 56), start=205, end=95, fill=white, width=w)
        draw.arc((28, 52, 84, 96), start=265, end=155, fill=white, width=w)
    elif digit == 4:
        line([(66, 94), (66, 18), (24, 68), (86, 68)])
    elif digit == 5:
        line([(78, 20), (34, 20), (32, 54)])
        draw.arc((28, 48, 84, 96), start=220, end=155, fill=white, width=w)
        line([(32, 54), (44, 52)])
    elif digit == 6:
        line([(70, 20), (42, 34), (29, 64)])
        draw.ellipse((27, 50, 83, 96), outline=white, width=w)
    elif digit == 7:
        line([(26, 20), (84, 20), (46, 94)])
    elif digit == 8:
        draw.ellipse((32, 16, 80, 56), outline=white, width=w)
        draw.ellipse((26, 52, 86, 96), outline=white, width=w)
    elif digit == 9:
        draw.ellipse((28, 16, 82, 62), outline=white, width=w)
        line([(80, 42), (66, 94)])
    else:
        raise ValueError(f"Expected digit 0-9, got {digit}")

    # Subtle Gaussian blur for realistic pen anti-aliasing before downsampling
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=1.0))
    small = canvas.resize((28, 28), resample=Image.Resampling.LANCZOS)

    arr = np.asarray(small, dtype=np.float32)
    if arr.max() > 0:
        arr = np.clip(arr * (255.0 / arr.max()), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="L")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MNIST-style 28x28 grayscale digit PNGs.")
    parser.add_argument("output_dir", nargs="?", default="public/samples")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for digit in range(10):
        img = _render_digit(digit)
        path = out_dir / f"digit-{digit}.png"
        img.save(path, format="PNG")
        print(f"Wrote {path} ({img.size[0]}x{img.size[1]}, mode={img.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
