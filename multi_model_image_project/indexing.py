from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clip_engine import CLIPEmbedder
from .data_io import Sample, load_manifest, read_json, write_json


@dataclass
class RetrievalIndex:
    image_embeddings: np.ndarray
    text_embeddings: np.ndarray
    image_meta: list[dict]
    text_meta: list[dict]

    def save(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "image_embeddings.npy", self.image_embeddings)
        np.save(out / "text_embeddings.npy", self.text_embeddings)
        write_json({"items": self.image_meta}, out / "image_meta.json")
        write_json({"items": self.text_meta}, out / "text_meta.json")

    @classmethod
    def load(cls, output_dir: str | Path) -> "RetrievalIndex":
        out = Path(output_dir)
        image_embeddings = np.load(out / "image_embeddings.npy")
        text_embeddings = np.load(out / "text_embeddings.npy")
        image_meta = read_json(out / "image_meta.json")["items"]
        text_meta = read_json(out / "text_meta.json")["items"]
        return cls(
            image_embeddings=image_embeddings,
            text_embeddings=text_embeddings,
            image_meta=image_meta,
            text_meta=text_meta,
        )


def build_index(
    manifest_path: str | Path,
    output_dir: str | Path,
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 32,
) -> RetrievalIndex:
    samples = load_manifest(manifest_path)
    embedder = CLIPEmbedder(model_name=model_name)

    image_paths = [s.image_path for s in samples]
    image_embeddings = embedder.encode_images(image_paths, batch_size=batch_size)

    text_entries: list[tuple[str, str, str]] = []
    for sample in samples:
        for text in sample.texts:
            text_entries.append((sample.sample_id, str(sample.image_path), text))

    text_embeddings = embedder.encode_texts([t[2] for t in text_entries], batch_size=batch_size)

    image_meta = [
        {"sample_id": s.sample_id, "image_path": str(s.image_path), "texts": s.texts}
        for s in samples
    ]
    text_meta = [
        {"sample_id": sample_id, "image_path": image_path, "text": text}
        for sample_id, image_path, text in text_entries
    ]

    index = RetrievalIndex(
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
        image_meta=image_meta,
        text_meta=text_meta,
    )
    index.save(output_dir)
    return index
