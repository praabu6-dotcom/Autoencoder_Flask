from pathlib import Path

import numpy as np


class ModelNotLoadedError(RuntimeError):
    pass


class ModelService:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self._model = None

    def load_model(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        from tensorflow.keras.models import load_model

        self._model = load_model(self.model_path)

    def predict(self, image_batch: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise ModelNotLoadedError("The denoising model has not been loaded.")

        prediction = np.asarray(self._model.predict(image_batch, verbose=0), dtype=np.float32)
        if prediction.size != 28 * 28:
            raise ValueError(
                f"Expected the model to return 784 pixels, received {prediction.size}."
            )
        if not np.isfinite(prediction).all():
            raise ValueError("The model returned non-finite pixel values.")
        return np.clip(prediction.reshape((28, 28)), 0.0, 1.0)
