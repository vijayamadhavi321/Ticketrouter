"""Load the saved LLM-Prop model once and run batched or single-crystal inference."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, T5Config

from src.features import LabelScaler, preprocess_text
from src.model import LLMPropModel

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Predictor:
    def __init__(self, model_dir: str | Path = "models", device: str | None = None):
        d = Path(model_dir)
        self.config = json.load(open(d / "config.json"))
        self.property_name = self.config["property"]
        self.task_type = self.config["task_type"]
        self.unit = self.config.get("unit", "")
        self.strategy = self.config["preprocessing_strategy"]
        self.prepend_cls = bool(self.config.get("prepend_cls", True))
        self.max_length = int(self.config["max_length"])

        self.scaler = LabelScaler.load(d / "label_scaler.json")
        self.tokenizer = AutoTokenizer.from_pretrained(d / "tokenizer")
        enc_cfg = T5Config.from_pretrained(d / "encoder_config")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)

        with torch.device("meta"):
            self.model = LLMPropModel(
                vocab_size=len(self.tokenizer),
                backbone=self.config["backbone"],
                pretrained=False,
                pooling=self.config["pooling"],
                drop_rate=float(self.config.get("drop_rate", 0.2)),
                encoder_config=enc_cfg,
            )
        state = torch.load(d / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(state, assign=True)
        if self.device.type != "cpu":
            self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_raw(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        cleaned = [preprocess_text(t, self.strategy, prepend_cls=self.prepend_cls) for t in texts]
        outputs = []
        for i in range(0, len(cleaned), batch_size):
            chunk = cleaned[i : i + batch_size]
            enc = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            out = self.model(input_ids, attention_mask).detach().float().cpu().numpy()
            outputs.append(out)
        return np.concatenate(outputs) if outputs else np.array([], dtype=np.float64)

    def predict_values(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        raw = self.predict_raw(texts, batch_size=batch_size)
        if self.task_type == "classification":
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
        return self.scaler.inverse_transform(raw)

    def predict(self, description: str) -> dict:
        pre = preprocess_text(description, self.strategy, prepend_cls=self.prepend_cls)
        val = float(self.predict_values([description])[0])
        if self.task_type == "classification":
            label = "direct" if val >= 0.5 else "indirect"
            return {
                "property_name": self.property_name,
                "task_type": self.task_type,
                "unit": self.unit,
                "prediction": label,
                "probability": round(val, 4),
                "raw_score": round(val, 6),
                "preprocessed_preview": pre[:200],
            }
        return {
            "property_name": self.property_name,
            "task_type": self.task_type,
            "unit": self.unit,
            "prediction": round(val, 4),
            "probability": None,
            "raw_score": round(val, 6),
            "preprocessed_preview": pre[:200],
        }
