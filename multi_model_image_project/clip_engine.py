from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast


class CLIPEmbedder:
    """Thin wrapper around CLIP model for normalized image/text embeddings."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
            self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
            self.image_processor = CLIPImageProcessor.from_pretrained(model_name)
        except OSError:
            self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device)
            self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name, local_files_only=True)
            self.image_processor = CLIPImageProcessor.from_pretrained(model_name, local_files_only=True)
        self.model.eval()

    def _as_tensor_features(self, outputs: object, kind: str) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return outputs
        if hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
            return outputs.image_embeds
        if hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
            return outputs.text_embeds
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        if isinstance(outputs, (tuple, list)) and outputs:
            first = outputs[0]
            if isinstance(first, torch.Tensor):
                return first
        raise TypeError(f"Could not extract tensor features from {kind} outputs: {type(outputs)!r}")

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            features = self._as_tensor_features(self.model.get_text_features(**inputs), "text")
            normalized = torch.nn.functional.normalize(features, p=2, dim=-1)
            embeddings.append(normalized.cpu().numpy())
        return np.vstack(embeddings)

    @torch.no_grad()
    def encode_images(self, image_paths: Sequence[str | Path], batch_size: int = 32) -> np.ndarray:
        embeddings: list[np.ndarray] = []
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self.image_processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            features = self._as_tensor_features(self.model.get_image_features(**inputs), "image")
            normalized = torch.nn.functional.normalize(features, p=2, dim=-1)
            embeddings.append(normalized.cpu().numpy())
            for img in images:
                img.close()
        return np.vstack(embeddings)
