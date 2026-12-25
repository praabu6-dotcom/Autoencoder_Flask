# Flask Denoising Autoencoder — Project Folder Structure

Use this structure for the web application that loads the pretrained `denoising_autoencoder.h5` model.

```text
denoising-autoencoder-flask/
│
├── app.py
├── model/
│   └── denoising_autoencoder.h5
│
├── services/
│   ├── __init__.py
│   ├── image_processing.py
│   └── model_service.py
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│
├── uploads/
├── outputs/
│
├── tests/
│   └── test_app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Folder and file responsibilities

| Path | Responsibility |
|---|---|
| `app.py` | Main Flask entry point; defines routes and connects the web pages, preprocessing, and model prediction. |
| `model/denoising_autoencoder.h5` | Your pretrained Keras autoencoder model. |
| `services/image_processing.py` | Reads uploaded images, converts to grayscale, resizes to 28 × 28, normalizes pixels, and prepares the model input tensor. |
| `services/model_service.py` | Loads the H5 model once and provides a reusable prediction function. |
| `templates/index.html` | Upload page where the user selects an image. |
| `templates/result.html` | Results page showing the uploaded/preprocessed image and reconstructed output. |
| `static/css/style.css` | Styling and responsive layout. |
| `static/js/script.js` | Optional browser-side interactions, such as image preview. |
| `static/images/` | Images used by the website itself, such as a logo. |
| `uploads/` | Temporary uploaded files, if the application needs to save them. Clean up files when no longer needed. |
| `outputs/` | Generated reconstructed PNG files available for download. |
| `tests/test_app.py` | Basic tests for routes, upload validation, preprocessing, and prediction integration. |
| `requirements.txt` | Python package dependencies, such as Flask, TensorFlow, NumPy, and Pillow. |
| `README.md` | Setup, installation, and run instructions. |
| `.gitignore` | Excludes virtual environments, caches, temporary uploads/outputs, and secrets from Git. |

## Request flow

```text
Browser
  |
  v
GET /  ----------------------> templates/index.html
  |
  | User uploads an image
  v
POST /predict
  |
  v
app.py
  |
  +----> services/image_processing.py
  |          - grayscale
  |          - resize to 28 × 28
  |          - normalize
  |          - prepare tensor
  |
  +----> services/model_service.py
  |          - load denoising_autoencoder.h5
  |          - run model.predict()
  |
  v
templates/result.html
  |
  +----> show input and reconstructed images
  |
  v
GET /download/<filename>
  |
  v
Download reconstructed PNG
```

## Suggested implementation order

1. Create the project folders and empty files.
2. Put `denoising_autoencoder.h5` inside `model/`.
3. Implement model loading in `services/model_service.py`.
4. Implement image preprocessing in `services/image_processing.py`.
5. Implement Flask routes in `app.py`.
6. Build `templates/index.html` and `templates/result.html`.
7. Add styling in `static/css/style.css`.
8. Add dependencies to `requirements.txt`.
9. Test image upload, prediction, result display, and download.

## Important notes

- Use **Flask**, not Streamlit.
- Load the model once when the application starts, rather than once per request.
- Confirm the actual H5 model input/output shapes before preprocessing. The expected shape discussed for this model is 28 × 28 × 1.
- An MNIST-trained autoencoder is designed for MNIST-like grayscale images. Arbitrary photos may not reconstruct well.
- If `uploads/` and `outputs/` contain user data, do not commit those files to Git. Add suitable ignore rules and clean up temporary files.
