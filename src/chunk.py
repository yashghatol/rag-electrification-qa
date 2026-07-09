"""
chunk.py — splits loaded records into overlapping text chunks
suitable for embedding, preserving metadata.
"""
import json
import os
from collections import Counter

CHUNK_SIZE = 800      # characters (not tokens — simple, dependency-free, good enough here)
CHUNK_OVERLAP = 150

def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def chunk_records(records):
    chunks = []
    for rec in records:
        pieces = split_text(rec["text"])
        for i, piece in enumerate(pieces):
            if not piece.strip():
                continue
            meta = dict(rec["metadata"])
            meta["chunk_index"] = i
            chunks.append({"text": piece, "metadata": meta})
    return chunks

if __name__ == "__main__":
    with open("data/processed/raw_records.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    chunks = chunk_records(records)
    print(f"Total chunks: {len(chunks)}")
    dist = Counter(c["metadata"]["source_file"] for c in chunks)
    for k, v in dist.items():
        print(f"  {k}: {v} chunks")
    with open("data/processed/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)