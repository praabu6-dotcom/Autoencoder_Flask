"""Validate converted TensorFlow.js Layers model against the original Keras .h5 model.

Usage:
    py -3.13 scripts/validate_model.py denoising_autoencoder_prabhu.h5 public/models/denoising-autoencoder

Generates a deterministic (1, 28, 28, 1) float32 test input, runs inference with the
original Keras model, runs an independent forward pass using ONLY the converted
model.json + .bin shard files, and reports max/mean absolute difference. Also saves
validation JSON artifacts under models/validation/ for browser comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _conv2d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray, activation: str) -> np.ndarray:
    """Reference float32 Conv2D (stride=1, padding='same', NHWC) matching TensorFlow."""
    n, h, w, c_in = x.shape
    kh, kw, kc_in, c_out = kernel.shape
    assert c_in == kc_in
    pad_h = kh // 2
    pad_w = kw // 2
    xp = np.pad(x, ((0, 0), (pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="constant")
    out = np.zeros((n, h, w, c_out), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = xp[:, dy : dy + h, dx : dx + w, :]
            out += np.tensordot(patch, kernel[dy, dx, :, :], axes=([3], [0]))
    out += bias
    if activation == "relu":
        out = np.maximum(out, 0.0)
    elif activation == "sigmoid":
        out = 1.0 / (1.0 + np.exp(-np.clip(out, -88.0, 88.0)))
    elif activation != "linear":
        raise ValueError(f"Unsupported activation: {activation}")
    return out.astype(np.float32)


def _maxpool2d_same(x: np.ndarray, pool_size: tuple[int, int], strides: tuple[int, int]) -> np.ndarray:
    n, h, w, c = x.shape
    ph, pw = pool_size
    sh, sw = strides
    out_h = (h + sh - 1) // sh
    out_w = (w + sw - 1) // sw
    pad_h = max((out_h - 1) * sh + ph - h, 0)
    pad_w = max((out_w - 1) * sw + pw - w, 0)
    pad_top = pad_h // 2
    pad_left = pad_w // 2
    xp = np.pad(
        x,
        ((0, 0), (pad_top, pad_h - pad_top), (pad_left, pad_w - pad_left), (0, 0)),
        mode="constant",
        constant_values=-np.inf,
    )
    out = np.full((n, out_h, out_w, c), -np.inf, dtype=np.float32)
    for dy in range(ph):
        for dx in range(pw):
            window = xp[:, dy : dy + out_h * sh : sh, dx : dx + out_w * sw : sw, :]
            out = np.maximum(out, window)
    return out.astype(np.float32)


def _upsample2d_nearest(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    sh, sw = size
    return np.repeat(np.repeat(x, sh, axis=1), sw, axis=2).astype(np.float32)


def _load_tfjs_weights(tfjs_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model_json = json.loads((tfjs_dir / "model.json").read_text(encoding="utf-8"))
    manifest = model_json["weightsManifest"]
    weights: dict[str, np.ndarray] = {}
    for group in manifest:
        raw = b"".join((tfjs_dir / p).read_bytes() for p in group["paths"])
        offset = 0
        for spec in group["weights"]:
            shape = tuple(spec["shape"])
            count = int(np.prod(shape))
            byte_len = count * 4
            arr = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).reshape(shape).copy()
            weights[spec["name"]] = arr
            offset += byte_len
        if offset != len(raw):
            raise ValueError(f"Weight shard size mismatch: consumed {offset} bytes, shard has {len(raw)} bytes.")
    return model_json, weights


def _run_tfjs_reference(model_json: dict[str, Any], weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    layers = model_json["modelTopology"]["model_config"]["config"]["layers"]
    cur = x.astype(np.float32)
    for layer in layers:
        cls = layer["class_name"]
        cfg = layer["config"]
        name = cfg["name"]
        if cls == "InputLayer":
            continue
        elif cls == "Conv2D":
            cur = _conv2d_same(cur, weights[f"{name}/kernel"], weights[f"{name}/bias"], cfg["activation"])
        elif cls == "MaxPooling2D":
            cur = _maxpool2d_same(cur, tuple(cfg["pool_size"]), tuple(cfg["strides"]))
        elif cls == "UpSampling2D":
            cur = _upsample2d_nearest(cur, tuple(cfg["size"]))
        else:
            raise ValueError(f"Unsupported layer in reference runner: {cls}")
    return cur


def _make_deterministic_digit_input() -> np.ndarray:
    """Create a deterministic MNIST-like noisy '3' pattern in [0, 1] of shape (1, 28, 28, 1)."""
    rng = np.random.default_rng(42)
    img = np.zeros((28, 28), dtype=np.float32)
    yy, xx = np.mgrid[0:28, 0:28]
    # Clean stylized ring + diagonal stroke
    top = np.abs(np.hypot(xx - 14.0, yy - 9.5) - 5.0) < 1.3
    bot = np.abs(np.hypot(xx - 14.0, yy - 18.5) - 5.5) < 1.3
    mask = ((top | bot) & (xx >= 10)).astype(np.float32)
    img = np.clip(img + mask, 0.0, 1.0)
    # Add Gaussian noise sigma=0.25
    noisy = np.clip(img + rng.normal(0.0, 0.25, size=img.shape).astype(np.float32), 0.0, 1.0)
    return noisy.reshape(1, 28, 28, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate converted TFJS model against Keras .h5 model.")
    parser.add_argument("input_h5", nargs="?", default="denoising_autoencoder_prabhu.h5")
    parser.add_argument("tfjs_dir", nargs="?", default="public/models/denoising-autoencoder")
    parser.add_argument("--out-dir", default="models/validation")
    args = parser.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras

    h5_path = Path(args.input_h5)
    tfjs_dir = Path(args.tfjs_dir)
    out_dir = Path(args.out_dir)

    if not h5_path.is_file():
        print(f"ERROR: Missing H5 model at {h5_path}", file=sys.stderr)
        return 1
    if not (tfjs_dir / "model.json").is_file():
        print(f"ERROR: Missing converted model.json at {tfjs_dir / 'model.json'}", file=sys.stderr)
        return 1

    model = keras.models.load_model(str(h5_path), compile=False)
    x = _make_deterministic_digit_input()
    keras_out = np.asarray(model.predict(x, verbose=0), dtype=np.float32)

    model_json, weights = _load_tfjs_weights(tfjs_dir)
    tfjs_ref_out = _run_tfjs_reference(model_json, weights, x)

    if keras_out.shape != (1, 28, 28, 1):
        print(f"ERROR: Unexpected Keras output shape {keras_out.shape}", file=sys.stderr)
        return 1
    if tfjs_ref_out.shape != (1, 28, 28, 1):
        print(f"ERROR: Unexpected TFJS reference output shape {tfjs_ref_out.shape}", file=sys.stderr)
        return 1

    abs_diff = np.abs(keras_out - tfjs_ref_out)
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_input.json").write_text(json.dumps(x.flatten().tolist()), encoding="utf-8")
    (out_dir / "expected_output.json").write_text(json.dumps(keras_out.flatten().tolist()), encoding="utf-8")

    summary = {
        "h5_model": str(h5_path),
        "tfjs_dir": str(tfjs_dir),
        "input_shape": list(x.shape),
        "output_shape": list(keras_out.shape),
        "output_min": float(keras_out.min()),
        "output_max": float(keras_out.max()),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
    }
    (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Validation summary:")
    print(json.dumps(summary, indent=2))
    print(
        "\nBrowser comparison guide:\n"
        "  1. Load public/models/denoising-autoencoder/model.json via tf.loadLayersModel.\n"
        "  2. Feed models/validation/test_input.json reshaped to [1, 28, 28, 1].\n"
        "  3. Compare output tensor values against models/validation/expected_output.json.\n"
        "  4. Expected max_abs_diff is < 1e-5 (tiny float32 rounding)."
    )

    if max_diff > 1e-4:
        print(f"WARNING: max_abs_diff ({max_diff}) exceeds 1e-4!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
