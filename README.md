# QuietPixel — Flask denoising autoencoder

A small Flask application for preparing grayscale images, running a pretrained Keras denoising autoencoder, and downloading its reconstructed PNG output.

## Requirements

- Python 3.10 or later
- A compatible pretrained Keras model saved as `denoising_autoencoder.h5` in the project root

The included `denoising_autoencoder.h5` accepts and returns `(batch, 28, 28, 1)`. Images are converted to grayscale, resized to 28 × 28, and normalized to `[0, 1]`.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> in a browser. The app loads `denoising_autoencoder.h5` once at startup. If you replace the model, keep that filename and location.

The upload page includes sample handwritten digits and a drawing pad. Choose an image, drop it in the upload area, select a sample, or draw a number and choose **Use drawing**; processing starts automatically. Samples and drawings are sent through the same image preprocessing and reconstruction flow as uploads. The results page compares the input with the reconstruction.

For deployments, configure a stable, private `SECRET_KEY` environment variable. For example, in PowerShell:

```powershell
$env:SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
```

## Run tests

```powershell
python -m pip install pytest
python -m pytest
```

The tests use a small in-memory model double, so they do not need TensorFlow or the pretrained model file.

## Notes

- Accepted image formats: PNG, JPG/JPEG, BMP, and WEBP (up to 10 MB).
- Reconstructed PNGs are written to `outputs/`; clear this folder periodically if it contains user data.
- Without `SECRET_KEY`, the app generates a temporary random key at startup; configure a stable key when deploying.
- This is a development server. Use a production WSGI server and appropriate request/retention controls for deployment.
