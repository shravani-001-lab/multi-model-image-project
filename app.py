from __future__ import annotations

from pathlib import Path

import streamlit as st

from multi_model_image_project.clip_engine import CLIPEmbedder
from multi_model_image_project.indexing import RetrievalIndex
from multi_model_image_project.retrieval import cosine_similarity, top_k_indices

st.set_page_config(page_title="CLIP Multimodal Search", layout="wide")
st.title("Multimodal Image-Text Search (CLIP)")


@st.cache_resource
def load_embedder(model_name: str) -> CLIPEmbedder:
    return CLIPEmbedder(model_name=model_name)


@st.cache_resource
def load_index(index_dir: str) -> RetrievalIndex:
    return RetrievalIndex.load(index_dir)


with st.sidebar:
    index_dir = st.text_input("Index directory", value="index")
    model_name = st.text_input("Model", value="openai/clip-vit-base-patch32")
    top_k = st.slider("Top-k", min_value=1, max_value=20, value=5)

if not Path(index_dir).exists():
    st.warning(f"Index directory not found: {index_dir}")
    st.stop()

index = load_index(index_dir)
embedder = load_embedder(model_name)

mode = st.radio("Mode", ["Text to Image", "Image to Text"], horizontal=True)

if mode == "Text to Image":
    query = st.text_input("Text query", placeholder="a red sports car on a road")
    if st.button("Search") and query.strip():
        q = embedder.encode_texts([query])[0]
        scores = cosine_similarity(q, index.image_embeddings)
        best = top_k_indices(scores, k=top_k)

        cols = st.columns(3)
        for pos, idx in enumerate(best):
            item = index.image_meta[int(idx)]
            image_path = item["image_path"]
            with cols[pos % 3]:
                st.image(image_path, use_container_width=True)
                st.caption(f"rank={pos+1} score={scores[idx]:.4f}")
                st.code(image_path)

else:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None and st.button("Search"):
        tmp_path = Path("/tmp") / uploaded.name
        tmp_path.write_bytes(uploaded.read())

        q = embedder.encode_images([tmp_path])[0]
        scores = cosine_similarity(q, index.text_embeddings)
        best = top_k_indices(scores, k=top_k)

        st.image(str(tmp_path), caption="Query image", width=300)
        for rank, idx in enumerate(best, start=1):
            item = index.text_meta[int(idx)]
            st.write(f"{rank}. score={scores[idx]:.4f} - {item['text']}")
