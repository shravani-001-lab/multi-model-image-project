# Multi Model Image Project

CLIP-based multimodal image-text retrieval system (Python + Transformers) supporting:
- Text-to-image search
- Image-to-text search
- Embedding index with cosine-similarity ranking
- Top-k accuracy evaluation
- Lightweight interactive demo (Streamlit)

## Project Structure

- `multi_model_image_project/clip_engine.py`: CLIP embedding wrapper
- `multi_model_image_project/indexing.py`: index build/load logic
- `multi_model_image_project/retrieval.py`: cosine similarity + top-k ranking
- `scripts/build_index.py`: build embedding index from dataset manifest
- `scripts/search_cli.py`: query index from CLI
- `scripts/evaluate_retrieval.py`: top-k retrieval evaluation
- `scripts/quick_demo.py`: save ranked retrieval visualization
- `app.py`: Streamlit demo UI

## Data Format

Create a JSONL manifest file where each line is:

```json
{"id": "0", "image": "data/images/sample1.jpg", "texts": ["caption 1", "caption 2"]}
```

Notes:
- `image` can be relative to the manifest location or absolute path.
- `texts` can include one or many captions per image.

A starter file is included: `sample_manifest.jsonl`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build Index

```bash
python scripts/build_index.py --manifest sample_manifest.jsonl --output index
```

Outputs:
- `index/image_embeddings.npy`
- `index/text_embeddings.npy`
- `index/image_meta.json`
- `index/text_meta.json`

## Search

Text to image:

```bash
python scripts/search_cli.py --index index --text-query "snowy mountain" --top-k 5
```

Image to text:

```bash
python scripts/search_cli.py --index index --image-query data/images/sample2.jpg --top-k 5
```

## Evaluate Retrieval Quality

```bash
python scripts/evaluate_retrieval.py --index index --k 1 5 10
```

Metrics:
- Top-k accuracy for text-to-image
- Top-k accuracy for image-to-text

## Manual Relevance Check (Quick Visualization)

```bash
python scripts/quick_demo.py --index index --query "red sports car" --top-k 6 --save demo_result.png
```

This saves a ranked grid image to `demo_result.png`.

## Streamlit Demo

```bash
streamlit run app.py
```

Use the UI to:
- Enter a text query and see ranked images
- Upload an image and see ranked text matches

## Model

Default CLIP model: `openai/clip-vit-base-patch32`

You can override model in scripts via `--model`.
