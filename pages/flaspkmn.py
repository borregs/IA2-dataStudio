import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

IMG_SIZE = 224


class PokemonInferenceEngine:
    def __init__(
        self,
        model_path: str | Path = "artifacts/best_model.keras",
        labels_path: str | Path = "data/prepared/labels.json",
        metrics_path: str | Path = "artifacts/test_metrics.json",
        history_path: str | Path = "artifacts/history.json",
        pokedex_path: str | Path = "data/prepared/pokedex_meta.json",
    ) -> None:
        self.model = tf.keras.models.load_model(Path(model_path))
        with Path(labels_path).open("r", encoding="utf-8") as f:
            meta = json.load(f)
        self.idx_to_label = {int(k): v for k, v in meta["idx_to_label"].items()}

        self.test_metrics = self._load_optional_json(metrics_path)
        self.history = self._load_optional_json(history_path)
        self.pokedex_meta = self._load_optional_json(pokedex_path)

    @staticmethod
    def _load_optional_json(path: str | Path) -> dict:
        p = Path(path)
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resized = rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)  # Keep [0, 255] for EfficientNetB0
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image, top_k: int = 5, low_conf_threshold: float = 0.50) -> dict:
        x = self.preprocess(image)
        t0 = time.perf_counter()
        probs = self.model(x, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1][:top_k]
        candidates = [
            {
                "rank": i + 1,
                "label": self.idx_to_label[int(idx)],
                "confidence": float(probs[idx]),
                "meta": self.pokedex_meta.get(self.idx_to_label[int(idx)], {}),
            }
            for i, idx in enumerate(top_indices)
        ]

        top1 = candidates[0]
        return {
            "top1_label": top1["label"],
            "top1_confidence": top1["confidence"],
            "is_low_confidence": top1["confidence"] < low_conf_threshold,
            "latency_ms": round(latency_ms, 2),
            "top_k": candidates,
        }