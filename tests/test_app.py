from io import BytesIO

import numpy as np
from PIL import Image

from app import create_app
from services.image_processing import prepare_image


class FakeModelService:
    def __init__(self):
        self.received = None

    def predict(self, image_batch):
        self.received = image_batch
        return np.zeros((28, 28), dtype=np.float32)


def make_image():
    buffer = BytesIO()
    Image.new("RGB", (56, 56), color=(128, 128, 128)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def create_test_app(tmp_path, model_service=None):
    config = {
        "TESTING": True,
        "SECRET_KEY": "test-key",
        "OUTPUT_FOLDER": tmp_path / "outputs",
        "MODEL_PATH": tmp_path / "missing-model.h5",
    }
    if model_service is not None:
        config["MODEL_SERVICE"] = model_service
    return create_app(config)


def test_preprocessing_returns_normalized_grayscale_tensor():
    batch = prepare_image(make_image())

    assert batch.shape == (1, 28, 28, 1)
    assert batch.dtype == np.float32
    assert np.all((batch >= 0) & (batch <= 1))
    assert np.allclose(batch, 128 / 255)


def test_upload_predicts_and_serves_download(tmp_path):
    model_service = FakeModelService()
    client = create_test_app(tmp_path, model_service).test_client()

    response = client.post(
        "/predict",
        data={"image": (make_image(), "sample.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert b"NOISY INPUT" in response.data
    assert b"RECONSTRUCTED" in response.data
    assert response.data.count(b"<img") == 2
    assert model_service.received.shape == (1, 28, 28, 1)

    output_path = next((tmp_path / "outputs").glob("*.png"))
    image_response = client.get(f"/outputs/{output_path.name}")
    download_response = client.get(f"/download/{output_path.name}")

    assert image_response.status_code == 200
    assert image_response.mimetype == "image/png"
    assert download_response.status_code == 200
    assert "attachment" in download_response.headers["Content-Disposition"]


def test_home_page_renders_upload_form(tmp_path):
    client = create_test_app(tmp_path).test_client()

    response = client.get("/")

    assert response.status_code == 200
    assert b"Drop an image here" in response.data
    assert response.data.count(b'class="sample-option"') == 3
    assert b"digit-canvas" in response.data
    assert b"Use drawing" in response.data


def test_sample_image_is_available(tmp_path):
    client = create_test_app(tmp_path).test_client()

    response = client.get("/static/images/sample-digit.svg")

    assert response.status_code == 200
    assert response.mimetype == "image/svg+xml"


def test_additional_sample_images_are_available(tmp_path):
    client = create_test_app(tmp_path).test_client()

    for filename in ("sample-digit-three.svg", "sample-digit-eight.svg"):
        response = client.get(f"/static/images/{filename}")
        assert response.status_code == 200
        assert response.mimetype == "image/svg+xml"


def test_drawn_digit_png_uses_normal_image_pipeline(tmp_path):
    model_service = FakeModelService()
    client = create_test_app(tmp_path, model_service).test_client()
    drawn_digit = Image.new("L", (280, 280), color=23)
    for y in range(40, 240):
        drawn_digit.putpixel((140, y), 243)
    image_buffer = BytesIO()
    drawn_digit.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    response = client.post(
        "/predict",
        data={"image": (image_buffer, "drawn-digit.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert model_service.received.shape == (1, 28, 28, 1)
    assert model_service.received[0, 14, 14, 0] > model_service.received[0, 0, 0, 0]


def test_upload_without_model_shows_actionable_message(tmp_path):
    client = create_test_app(tmp_path).test_client()

    response = client.post(
        "/predict",
        data={"image": (make_image(), "sample.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Add denoising_autoencoder.h5" in response.data


def test_rejects_non_image_extension(tmp_path):
    client = create_test_app(tmp_path, FakeModelService()).test_client()

    response = client.post(
        "/predict",
        data={"image": (BytesIO(b"not an image"), "notes.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Use a PNG, JPG, JPEG, BMP, or WEBP image." in response.data


def test_rejects_unreadable_image_content(tmp_path):
    client = create_test_app(tmp_path, FakeModelService()).test_client()

    response = client.post(
        "/predict",
        data={"image": (BytesIO(b"not an image"), "corrupt.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"could not be read as an image" in response.data
