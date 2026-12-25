# Denoising Autoencoder Studio

A responsive, static web application that adds Gaussian noise to a handwritten digit (sample, drawn, or uploaded) and reconstructs it **entirely in your browser** using TensorFlow.js and the supplied trained Keras convolutional denoising autoencoder. Ready for zero-backend deployment to **Netlify**.

## Features

- **Sample digits (0–9):** Ten built-in 28 × 28 MNIST-style grayscale PNGs (white strokes on black background).
- **Draw a digit:** Smooth high-resolution pointer/touch canvas with Brush size, Undo, Clear, Auto-center toggle, and live 28 × 28 model input preview.
- **Upload image:** Drag-and-drop or browse PNG/JPG/JPEG files (≤ 10 MB). Processed locally with grayscale conversion, aspect-ratio-preserving fit, optional bounding-box auto-centering, and an explicit **Invert colors** toggle for dark-on-white digits.
- **Gaussian noise controls:** Box–Muller noise generator with slider (`0.00–0.80`, default `0.25`), Regenerate noise, and Run denoising.
- **Side-by-side results:** Crisp pixelated rendering of **Original**, **Noisy input**, and **Reconstructed** images, plus MSE/PSNR comparison metrics and PNG download.
- **Client-side inference:** Runs the converted TensorFlow.js Layers model via WebGL (with automatic CPU fallback). Tensors are safely disposed after every run.

## Supplied Model Specification

The supplied Keras file (`denoising_autoencoder_prabhu.h5`, Keras `3.15.1` / TensorFlow) is a `Sequential` CNN with **12,193** trainable `float32` parameters (47.63 KB):

| Layer | Configuration | Output Shape | Params |
| --- | --- | --- | ---: |
| Input | `float32` grayscale image in `[0, 1]` | `(None, 28, 28, 1)` | 0 |
| `conv2d_5` | Conv2D, 32 filters, 3×3, same, ReLU | `(None, 28, 28, 32)` | 320 |
| `max_pooling2d_2` | MaxPooling2D, 2×2, same | `(None, 14, 14, 32)` | 0 |
| `conv2d_6` | Conv2D, 16 filters, 3×3, same, ReLU | `(None, 14, 14, 16)` | 4,624 |
| `max_pooling2d_3` | MaxPooling2D, 2×2, same | `(None, 7, 7, 16)` | 0 |
| `conv2d_7` | Conv2D, 16 filters, 3×3, same, ReLU | `(None, 7, 7, 16)` | 2,320 |
| `up_sampling2d_2` | UpSampling2D, 2×2, nearest | `(None, 14, 14, 16)` | 0 |
| `conv2d_8` | Conv2D, 32 filters, 3×3, same, ReLU | `(None, 14, 14, 32)` | 4,640 |
| `up_sampling2d_3` | UpSampling2D, 2×2, nearest | `(None, 28, 28, 32)` | 0 |
| `conv2d_9` | Conv2D, 1 filter, 3×3, same, sigmoid | `(None, 28, 28, 1)` | 289 |

- **Training loss:** `binary_crossentropy`
- **Optimizer:** Adam
- **Input tensor:** `[1, 28, 28, 1]`, `float32`, values in `[0, 1]` (white digit on black background)
- **Output tensor:** `[1, 28, 28, 1]`, `float32`, values in `[0, 1]`

> Keep the original `.h5` file **outside** `public/` (it is ignored in `.gitignore`). Only the converted `model.json` and `.bin` weight shard live in `public/models/denoising-autoencoder/`.

## Prerequisites

- **Node.js 18+** and **npm** (for building, testing, and running the web app)
- **Python 3.10+** with `h5py`, `numpy`, `keras`/`tensorflow`, and `pillow` (only needed to re-convert/validate the `.h5` model or regenerate sample PNGs)

## Model Conversion & Validation

The model has **already been converted and validated** into `public/models/denoising-autoencoder/`:

- `public/models/denoising-autoencoder/model.json`
- `public/models/denoising-autoencoder/group1-shard1of1.bin` (`48,772 bytes`)

To re-run conversion from the `.h5` file:

```bash
py -3.13 scripts/convert_model.py denoising_autoencoder_prabhu.h5 public/models/denoising-autoencoder
```

`scripts/convert_model.py` reads the Keras 3 H5 file directly, translates Keras 3 topology fields (`DTypePolicy`, `batch_shape`) into the Keras 2-compatible schema expected by `@tensorflow/tfjs` v4.x, and preserves the exact `float32` weights without modifying architecture or retraining.

To validate conversion against the original Keras model:

```bash
py -3.13 scripts/validate_model.py denoising_autoencoder_prabhu.h5 public/models/denoising-autoencoder
```

Measured validation result against `denoising_autoencoder_prabhu.h5` on a deterministic noisy `(1, 28, 28, 1)` digit tensor:
- **Max absolute difference:** `8.64e-07`
- **Mean absolute difference:** `3.63e-08`
- **Output range:** `[3.08e-09, 0.9911]`

To regenerate the 10 MNIST-style sample digit PNGs:

```bash
py -3.13 scripts/generate_samples.py public/samples
```

## Local Development

```bash
npm install
npm run dev
```

Open the local Vite URL printed in the terminal (default `http://localhost:5173`).

### Tests & Type Check

```bash
npm test
npm run typecheck
```

### Production Build & Preview

```bash
npm run build
npm run preview
```

## Deploying to Netlify

`netlify.toml` is preconfigured to run `npm run build`, publish `dist/`, serve SPA routes via `index.html`, and apply cache headers for `/models/*` and `/samples/*`.

### Option A: Git integration (recommended)
1. Push this folder to a GitHub/GitLab/Bitbucket repository (note that `.h5` files are excluded by `.gitignore`).
2. In Netlify, choose **Add new site → Import an existing project**.
3. Confirm build command `npm run build` and publish directory `dist`.
4. Click **Deploy site**.

### Option B: Netlify CLI
```bash
npm install -g netlify-cli
npm run build
netlify deploy --prod --dir=dist
```

No environment variables, API keys, or backend services are required.

## Troubleshooting

- **Model unavailable / 404 on `model.json`:** Ensure `public/models/denoising-autoencoder/model.json` and `group1-shard1of1.bin` exist before building and appear inside `dist/models/denoising-autoencoder/`.
- **Conversion compatibility:** Because the H5 file records Keras `3.15.1`, older `tensorflowjs` CLI versions may fail to parse `DTypePolicy` or `batch_shape`. Use `scripts/convert_model.py`, which handles Keras 3 H5 directly.
- **WebGL failure:** The app automatically falls back to TensorFlow.js's `cpu` backend; check the backend pill in the header.
- **Blank or poor reconstruction:** Make sure the **28 × 28 input preview** shows a bright white digit centered on a black background. For scanned or photographed ink digits, toggle **Invert colors** on the Upload tab.
- **Optional custom model URL:** Set `VITE_MODEL_URL` (see `.env.example`) if hosting the TF.js model under a custom subpath.
