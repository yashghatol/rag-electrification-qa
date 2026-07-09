"""
embed_index.py — embeds all chunks with a free sentence-transformers
model and builds a FAISS index for similarity search.
"""
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"   # strong open retrieval model, 8192-token context, MIT license

def build_index():
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks with {MODEL_NAME}...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings).astype("float32")

    # normalized vectors + inner product = cosine similarity
    # (BGE-M3 produces 1024-dim vectors; FAISS picks this up automatically from embeddings.shape[1])
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "data/processed/faiss.index")
    with open("data/processed/chunk_meta.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Index built: {index.ntotal} vectors, dim={embeddings.shape[1]}")

if __name__ == "__main__":
    build_index()