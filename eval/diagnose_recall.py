# eval/diagnose_recall.py
"""
diagnose_recall.py — for every recall=False question, shows what was actually
retrieved vs. what was expected, so you can tell "wrong source, but info was
in the corpus elsewhere" apart from "genuinely retrieved the wrong stuff."
"""
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieve import retrieve  # noqa: E402

with open(os.path.join(os.path.dirname(__file__), "eval_questions.json"), "r", encoding="utf-8") as f:
    eval_qs = {item["id"]: item for item in json.load(f)}

with open(os.path.join(os.path.dirname(__file__), "results.json"), "r", encoding="utf-8") as f:
    results = json.load(f)["details"]

for r in results:
    if r["recall_hit"]:
        continue
    item = eval_qs[r["id"]]
    print(f"\n=== [{r['id']}] {item['question']} ===")
    print(f"Expected source: {item['source_file']}")
    chunks = retrieve(item["question"], k=5)
    for c in chunks:
        print(f"  [{c['score']:.3f}] {c['metadata']['source_file']} — {c['text'][:80]}...")