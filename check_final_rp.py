"""
check_final_rp.py — confirms whether Final_RP.pdf actually made it into the
index, and if so, where its chunks rank on the questions that "missed."
Run from inside R\\rag-electrification-qa\\
"""
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from retrieve import retrieve  # noqa: E402

with open("data/processed/chunk_meta.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

pdf_chunks = [c for c in chunks if c["metadata"]["source_file"] == "Final_RP.pdf"]
print(f"Final_RP.pdf chunks in index: {len(pdf_chunks)}")
if pdf_chunks:
    print(f"  page range: {pdf_chunks[0]['metadata'].get('page')} to {pdf_chunks[-1]['metadata'].get('page')}")
    print(f"  sample chunk text: {pdf_chunks[0]['text'][:150]!r}")
else:
    print("  -> NOT IN THE INDEX. Check data/raw/ actually has Final_RP.pdf, "
          "then re-run ingest.py -> chunk.py -> embed_index.py.")

print()
questions = {
    10: "How many districts have a resolved DISCOM crosswalk, and how many of those actually have extractable financial data?",
    22: "What is the paper's core research question?",
    25: "What is the correct citation for the NFHS-5 data, and which access point should NOT be cited as the source?",
    27: "What is the paper's title?",
    29: "What robustness pattern does the paper note between the pre- and post-correction SHAP rankings?",
    30: "What are the paper's four policy recommendations?",
    31: "What does the paper list as its main limitations?",
}

if pdf_chunks:
    for qid, q in questions.items():
        results = retrieve(q, k=15)
        pdf_ranks = [(i + 1, r["score"]) for i, r in enumerate(results) if r["metadata"]["source_file"] == "Final_RP.pdf"]
        print(f"[{qid}] {q[:60]}...")
        if pdf_ranks:
            print(f"    Final_RP.pdf found at rank(s): {pdf_ranks} (out of top 15)")
        else:
            print(f"    Final_RP.pdf NOT in top 15 either")
