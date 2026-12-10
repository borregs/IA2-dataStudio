import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf


def _extract_label_index(value: object, fallback: int) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    if isinstance(value, dict):
        for key in ("index", "idx", "id", "class_id", "label_index"):
            if key in value:
                try:
                    return int(value[key])
                except (TypeError, ValueError):
                    pass
    return fallback


def _parse_labels(raw_labels: object) -> list[str]:
    if isinstance(raw_labels, dict) and isinstance(raw_labels.get("idx_to_label"), dict):
        raw_labels = raw_labels["idx_to_label"]

    if isinstance(raw_labels, list):
        return [str(x) for x in raw_labels]

    if isinstance(raw_labels, dict):
        if raw_labels and all(str(k).isdigit() for k in raw_labels.keys()):
            max_idx = max(int(k) for k in raw_labels.keys())
            return [str(raw_labels[str(i)]) for i in range(max_idx + 1) if str(i) in raw_labels]

        indexed_pairs = [
            (_extract_label_index(val, pos), str(label))
            for pos, (label, val) in enumerate(raw_labels.items())
        ]
        return [label for _, label in sorted(indexed_pairs, key=lambda pair: pair[0])]

    raise ValueError("Unsupported labels.json format")


class PokemonInferenceEngine:
    def __init__(
        self,
        model_path: str,
        labels_path: str,
        metrics_path: str | None = None,
        history_path: str | None = None,
        pokedex_path: str | None = None,
        pokedex_es_path: str | None = None,
        image_size: tuple[int, int] = (224, 224),
    ) -> None:
        self.model_path = Path(model_path)
        self.image_size = image_size
        self.model = tf.keras.models.load_model(self.model_path)

        with Path(labels_path).open("r", encoding="utf-8") as f:
            raw_labels = json.load(f)

        self.labels = _parse_labels(raw_labels)
        self.test_metrics = self._load_json(metrics_path)
        self.history = self._load_json(history_path)
        self.pokedex_meta_en = self._load_json(pokedex_path)
        self.pokedex_meta_es = self._load_json(pokedex_es_path)
        self.pokedex_meta = self.pokedex_meta_en

    def get_pokedex_meta(self, lang: str = "en") -> dict:
        if lang.lower().startswith("es"):
            return self.pokedex_meta_es
        return self.pokedex_meta_en

    @staticmethod
    def _load_json(file_path: str | None) -> dict:
        if not file_path:
            return {}
        p = Path(file_path)
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        rgb_img = image.convert("RGB").resize(self.image_size, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb_img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        low_conf_threshold: float = 0.50,
        lang: str = "en",
    ) -> dict:
        t0 = time.perf_counter()
        batch = self._preprocess(image)
        logits_or_probs = self.model.predict(batch, verbose=0)[0]
        probs = (
            tf.nn.softmax(logits_or_probs).numpy()
            if (
                np.min(logits_or_probs) < 0.0
                or not np.isclose(np.sum(logits_or_probs), 1.0, atol=1e-2)
            )
            else np.asarray(logits_or_probs, dtype=np.float32)
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        active_meta = self.get_pokedex_meta(lang)
        num_labels = len(self.labels)
        num_probs = len(probs)
        k = max(1, min(int(top_k), num_probs))
        ranked_idx = np.argsort(probs)[::-1]

        top_items = []
        for rank_num, raw_idx in enumerate(ranked_idx[:k], start=1):
            idx = int(raw_idx)
            label = self.labels[idx] if 0 <= idx < num_labels else f"Class_{idx}"
            conf = float(probs[idx])
            top_items.append(
                {
                    "rank": rank_num,
                    "label": label,
                    "confidence": conf,
                    "meta": active_meta.get(label, {}),
                }
            )

        if not top_items:
            return {
                "top1_label": "Unknown",
                "top1_confidence": 0.0,
                "latency_ms": latency_ms,
                "is_low_confidence": True,
                "top_k": [],
            }

        top1 = top_items[0]
        return {
            "top1_label": top1["label"],
            "top1_confidence": top1["confidence"],
            "latency_ms": latency_ms,
            "is_low_confidence": bool(top1["confidence"] < low_conf_threshold),
            "top_k": top_items,
        }