"""Convert a Keras 3 / TensorFlow .h5 denoising autoencoder to TensorFlow.js Layers format.

Usage:
    py -3.13 scripts/convert_model.py denoising_autoencoder_prabhu.h5 public/models/denoising-autoencoder

This script preserves the exact model architecture and trained float32 weights without
retraining or modifying layers. It translates Keras 3 config fields (such as DTypePolicy
and batch_shape) into the Keras 2-compatible topology schema expected by TensorFlow.js
LayersModel (@tensorflow/tfjs v4.x), and writes:
  - <output_dir>/model.json
  - <output_dir>/group1-shard1of1.bin
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np


SUPPORTED_LAYERS = {"InputLayer", "Conv2D", "MaxPooling2D", "UpSampling2D"}


def _to_tfjs_initializer(init_cfg: dict[str, Any] | None, fallback: str) -> dict[str, Any]:
    if not init_cfg:
        return {"class_name": fallback, "config": {}}
    class_name = init_cfg.get("class_name", fallback)
    cfg = init_cfg.get("config", {}) or {}
    if class_name == "GlorotUniform":
        return {"class_name": "VarianceScaling", "config": {"scale": 1.0, "mode": "fan_avg", "distribution": "uniform", "seed": cfg.get("seed")}}
    if class_name == "Zeros":
        return {"class_name": "Zeros", "config": {}}
    if class_name == "Ones":
        return {"class_name": "Ones", "config": {}}
    return {"class_name": class_name, "config": {k: v for k, v in cfg.items() if k in {"seed", "minval", "maxval", "mean", "stddev", "value", "scale", "mode", "distribution"}}}


def _convert_layer_config(layer_entry: dict[str, Any]) -> dict[str, Any]:
    class_name = layer_entry["class_name"]
    if class_name not in SUPPORTED_LAYERS:
        raise ValueError(
            f"Unsupported layer class '{class_name}'. Supported layers: {sorted(SUPPORTED_LAYERS)}. "
            "Use the official tensorflowjs converter or extend _convert_layer_config explicitly."
        )

    cfg = layer_entry["config"]
    if class_name == "InputLayer":
        batch_shape = cfg.get("batch_input_shape") or cfg.get("batch_shape")
        if not batch_shape or len(batch_shape) != 4:
            raise ValueError(f"Expected 4D InputLayer batch shape, got: {batch_shape}")
        return {
            "class_name": "InputLayer",
            "config": {
                "batch_input_shape": batch_shape,
                "dtype": "float32",
                "sparse": bool(cfg.get("sparse", False)),
                "ragged": bool(cfg.get("ragged", False)),
                "name": cfg["name"],
            },
        }

    if class_name == "Conv2D":
        return {
            "class_name": "Conv2D",
            "config": {
                "name": cfg["name"],
                "trainable": bool(cfg.get("trainable", True)),
                "dtype": "float32",
                "filters": int(cfg["filters"]),
                "kernel_size": list(cfg["kernel_size"]),
                "strides": list(cfg.get("strides", [1, 1])),
                "padding": cfg["padding"],
                "data_format": cfg.get("data_format", "channels_last"),
                "dilation_rate": list(cfg.get("dilation_rate", [1, 1])),
                "groups": int(cfg.get("groups", 1)),
                "activation": cfg["activation"],
                "use_bias": bool(cfg.get("use_bias", True)),
                "kernel_initializer": _to_tfjs_initializer(cfg.get("kernel_initializer"), "GlorotUniform"),
                "bias_initializer": _to_tfjs_initializer(cfg.get("bias_initializer"), "Zeros"),
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            },
        }

    if class_name == "MaxPooling2D":
        return {
            "class_name": "MaxPooling2D",
            "config": {
                "name": cfg["name"],
                "trainable": bool(cfg.get("trainable", True)),
                "dtype": "float32",
                "pool_size": list(cfg["pool_size"]),
                "padding": cfg["padding"],
                "strides": list(cfg["strides"]),
                "data_format": cfg.get("data_format", "channels_last"),
            },
        }

    if class_name == "UpSampling2D":
        return {
            "class_name": "UpSampling2D",
            "config": {
                "name": cfg["name"],
                "trainable": bool(cfg.get("trainable", True)),
                "dtype": "float32",
                "size": list(cfg["size"]),
                "data_format": cfg.get("data_format", "channels_last"),
                "interpolation": cfg.get("interpolation", "nearest"),
            },
        }

    raise AssertionError("Unreachable")


def _extract_h5_model_info(h5_path: Path) -> tuple[dict[str, Any], str, str, dict[str, dict[str, np.ndarray]]]:
    with h5py.File(h5_path, "r") as f:
        keras_version = str(f.attrs.get("keras_version", "unknown"))
        backend = str(f.attrs.get("backend", "tensorflow"))
        raw_cfg = f.attrs.get("model_config")
        if raw_cfg is None:
            raise ValueError("H5 file is missing 'model_config' attribute.")
        if isinstance(raw_cfg, bytes):
            raw_cfg = raw_cfg.decode("utf-8")
        model_cfg = json.loads(raw_cfg)

        if "model_weights" not in f:
            raise ValueError("H5 file is missing 'model_weights' group.")

        weights_by_layer: dict[str, dict[str, np.ndarray]] = {}

        def visitor(name: str, obj: Any) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            parts = name.split("/")
            # Keras 3 H5 stores datasets like: <layer_name>/<model_name>/<layer_name>/<var_name>
            # Keras 2 H5 stores datasets like: <layer_name>/<layer_name>/<var_name>:0
            layer_name = parts[0]
            var_name = parts[-1].split(":")[0]
            arr = np.asarray(obj[()], dtype=np.float32)
            weights_by_layer.setdefault(layer_name, {})[var_name] = arr

        f["model_weights"].visititems(visitor)

    return model_cfg, keras_version, backend, weights_by_layer


def convert_h5_to_tfjs(h5_path: Path, output_dir: Path) -> None:
    if not h5_path.is_file():
        raise FileNotFoundError(f"Model file not found: {h5_path}")

    print(f"Reading H5 model: {h5_path}")
    model_cfg, keras_version, backend, weights_by_layer = _extract_h5_model_info(h5_path)

    print(f"Recorded Keras version : {keras_version}")
    print(f"Recorded backend       : {backend}")
    print(f"Model class            : {model_cfg.get('class_name')}")

    if model_cfg.get("class_name") != "Sequential":
        raise ValueError(
            f"Expected Sequential model, got '{model_cfg.get('class_name')}'. "
            "Use the official tensorflowjs converter for Functional/Subclassed models."
        )

    # Also verify with Keras itself if available
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras

        loaded = keras.models.load_model(str(h5_path), compile=False)
        print("\nLoaded Keras model summary:")
        loaded.summary()
        print(f"Input shape : {loaded.input_shape}")
        print(f"Output shape: {loaded.output_shape}")
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: Could not run Keras load_model summary check ({exc}). Continuing from HDF5 weights.")

    src_layers = model_cfg["config"]["layers"]
    tfjs_layers = [_convert_layer_config(layer) for layer in src_layers]

    weight_specs: list[dict[str, Any]] = []
    weight_chunks: list[bytes] = []
    total_params = 0

    for layer in tfjs_layers:
        class_name = layer["class_name"]
        name = layer["config"]["name"]
        if class_name == "Conv2D":
            layer_weights = weights_by_layer.get(name)
            if not layer_weights or "kernel" not in layer_weights:
                raise ValueError(f"Missing kernel weights for layer '{name}' in H5 file.")
            kernel = np.ascontiguousarray(layer_weights["kernel"], dtype="<f4")
            weight_specs.append({
                "name": f"{name}/kernel",
                "shape": list(kernel.shape),
                "dtype": "float32",
            })
            weight_chunks.append(kernel.tobytes())
            total_params += kernel.size

            if layer["config"].get("use_bias", True):
                if "bias" not in layer_weights:
                    raise ValueError(f"Missing bias weights for layer '{name}' in H5 file.")
                bias = np.ascontiguousarray(layer_weights["bias"], dtype="<f4")
                weight_specs.append({
                    "name": f"{name}/bias",
                    "shape": list(bias.shape),
                    "dtype": "float32",
                })
                weight_chunks.append(bias.tobytes())
                total_params += bias.size

    if not weight_specs:
        raise ValueError("No trainable weights were extracted from the H5 file.")

    # Guard against accidentally omitting any layer weights present in H5
    extracted_layers = {spec["name"].split("/")[0] for spec in weight_specs}
    h5_weight_layers = set(weights_by_layer.keys())
    if extracted_layers != h5_weight_layers:
        raise ValueError(
            f"Weight layer mismatch! H5 has {sorted(h5_weight_layers)}, extracted {sorted(extracted_layers)}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "group1-shard1of1.bin"
    shard_path = output_dir / shard_name
    shard_bytes = b"".join(weight_chunks)
    shard_path.write_bytes(shard_bytes)

    model_json = {
        "format": "layers-model",
        "generatedBy": f"keras v{keras_version} (converted to TFJS Layers format)",
        "convertedBy": "scripts/convert_model.py",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": model_cfg["config"]["name"],
                    "layers": tfjs_layers,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": [shard_name],
                "weights": weight_specs,
            }
        ],
    }

    model_json_path = output_dir / "model.json"
    model_json_path.write_text(json.dumps(model_json, indent=2), encoding="utf-8")

    print("\nConversion succeeded!")
    print(f"  Output model.json : {model_json_path}")
    print(f"  Output shard      : {shard_path} ({len(shard_bytes)} bytes)")
    print(f"  Total parameters  : {total_params:,} (float32)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Keras H5 autoencoder to TensorFlow.js Layers format.")
    parser.add_argument(
        "input_h5",
        nargs="?",
        default="denoising_autoencoder_prabhu.h5",
        help="Path to source .h5 Keras model file",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="public/models/denoising-autoencoder",
        help="Output directory for model.json and weight shard .bin file(s)",
    )
    args = parser.parse_args()

    try:
        convert_h5_to_tfjs(Path(args.input_h5), Path(args.output_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: Model conversion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
