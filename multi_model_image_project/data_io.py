from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass
class Sample:
    sample_id: str
    image_path: Path
    texts: List[str]


def load_manifest(manifest_path: str | Path) -> list[Sample]:
    """Load JSONL manifest with rows like:
    {"id": "optional", "image": "data/images/x.jpg", "texts": ["caption"]}
    """
    manifest = Path(manifest_path)
    root = manifest.parent
    samples: list[Sample] = []

    with manifest.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            image = row.get("image")
            texts = row.get("texts")

            if not image:
                raise ValueError(f"Missing 'image' at line {line_no}")
            if not texts or not isinstance(texts, list):
                raise ValueError(f"Missing/invalid 'texts' at line {line_no}")

            sample_id = str(row.get("id", line_no - 1))
            image_path = (root / image).resolve() if not Path(image).is_absolute() else Path(image)
            samples.append(Sample(sample_id=sample_id, image_path=image_path, texts=[str(t) for t in texts]))

    if not samples:
        raise ValueError(f"No samples found in manifest: {manifest}")
    return samples


def write_json(data: dict, out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def chunked(items: Iterable, batch_size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
