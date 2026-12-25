import base64
import logging
import os
import secrets
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from services.image_processing import image_to_png, prepare_image
from services.model_service import ModelNotLoadedError, ModelService


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        MODEL_PATH=BASE_DIR / "denoising_autoencoder.h5",
        OUTPUT_FOLDER=BASE_DIR / "outputs",
    )
    if test_config:
        app.config.update(test_config)

    output_folder = Path(app.config["OUTPUT_FOLDER"])
    output_folder.mkdir(parents=True, exist_ok=True)

    model_service = app.config.get("MODEL_SERVICE")
    if model_service is None:
        model_service = ModelService(Path(app.config["MODEL_PATH"]))
        if Path(app.config["MODEL_PATH"]).is_file():
            model_service.load_model()
        else:
            app.logger.warning(
                "Model file not found at %s; uploads will be unavailable until it is added.",
                app.config["MODEL_PATH"],
            )
    app.extensions["model_service"] = model_service

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/predict")
    def predict():
        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            flash("Choose an image before continuing.", "error")
            return redirect(url_for("index"))

        extension = Path(uploaded_file.filename).suffix.lower().lstrip(".")
        if extension not in ALLOWED_EXTENSIONS:
            flash("Use a PNG, JPG, JPEG, BMP, or WEBP image.", "error")
            return redirect(url_for("index"))

        try:
            image_batch = prepare_image(uploaded_file.stream)
        except (OSError, ValueError) as error:
            app.logger.info("Rejected an unreadable image upload: %s", error)
            flash("That file could not be read as an image. Try another file.", "error")
            return redirect(url_for("index"))

        try:
            reconstruction = model_service.predict(image_batch)
        except ModelNotLoadedError:
            flash(
                "The denoising model is not available yet. Add "
                "denoising_autoencoder.h5 to the model folder and restart the app.",
                "error",
            )
            return redirect(url_for("index"))

        filename = f"{uuid.uuid4().hex}.png"
        (output_folder / filename).write_bytes(image_to_png(reconstruction))
        input_preview = base64.b64encode(image_to_png(image_batch[0, :, :, 0])).decode("ascii")
        return render_template(
            "result.html",
            input_preview=f"data:image/png;base64,{input_preview}",
            output_url=url_for("output_image", filename=filename),
            download_url=url_for("download", filename=filename),
        )

    @app.get("/outputs/<filename>")
    def output_image(filename):
        return send_from_directory(output_folder, filename, mimetype="image/png")

    @app.get("/download/<filename>")
    def download(filename):
        return send_from_directory(
            output_folder,
            filename,
            as_attachment=True,
            download_name="denoised-image.png",
        )

    @app.errorhandler(RequestEntityTooLarge)
    def file_too_large(_error):
        flash("The image must be smaller than 10 MB.", "error")
        return render_template("index.html"), 413

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(debug=False)
