"""
generate.py — RAG answer generation using a local Ollama model (free, no API key).
Requires Ollama running locally (default: `ollama serve`, usually auto-started)
and a model pulled, e.g. `ollama pull qwen3:8b`.
"""
import requests
from retrieve import retrieve, SIM_THRESHOLD

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"   # fallback: "qwen2.5:7b" · quality upgrade (slower): "qwen3:14b"

PROMPT_TEMPLATE = """You are a research assistant answering questions about a rural \
electrification research project using ONLY the context below. Cite the source_file \
for each claim. If the answer is not in the context, say "I don't have information \
about that in the corpus" — do not guess.

Context:
{context}

Question: {question}

Answer (with source citations):"""

def format_context(chunks):
    parts = []
    for c in chunks:
        src = c["metadata"].get("source_file", "unknown")
        extra = c["metadata"].get("page") or c["metadata"].get("section") or c["metadata"].get("cell_index", "")
        parts.append(f"[Source: {src} {extra}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)

def ask(question, k=5):
    chunks = retrieve(question, k=k)
    if not chunks or chunks[0]["score"] < SIM_THRESHOLD:
        return {"answer": "I don't have information about that in the corpus.",
                "sources": [], "chunks": chunks}
    context = format_context(chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    resp = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt, "stream": False})
    resp.raise_for_status()
    answer = resp.json()["response"]
    sources = list({c["metadata"].get("source_file") for c in chunks})
    return {"answer": answer, "sources": sources, "chunks": chunks}

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is the NFHS-5 match rate and which districts are null?"
    result = ask(q)
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:", result["sources"])