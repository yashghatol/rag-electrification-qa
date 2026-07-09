"""
retrieve.py — loads the FAISS index and returns top-k chunks for a query.
"""
import json
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
SIM_THRESHOLD = 0.40   # BGE-M3's cosine scores run higher than MiniLM's on average —
                        # treat this as a starting point and recalibrate on Day 3 by
                        # checking the actual scores your eval questions get back

_model = None
_index = None
_chunks = None

def _load():
    global _model, _index, _chunks
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
        _index = faiss.read_index("data/processed/faiss.index")
        with open("data/processed/chunk_meta.json", "r", encoding="utf-8") as f:
            _chunks = json.load(f)

def retrieve(query, k=5):
    _load()
    q_emb = _model.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = _index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        chunk = _chunks[idx]
        results.append({"score": float(score), "text": chunk["text"], "metadata": chunk["metadata"]})
    return results

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is the NFHS-5 match rate?"
    for r in retrieve(q):
        print(f"[{r['score']:.3f}] {r['metadata']}\n  {r['text'][:150]}...\n")