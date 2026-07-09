"""
run_eval.py — computes Recall@k, faithfulness (LLM-judge), and a
no-retrieval baseline comparison over eval/eval_questions.json.
"""
import json
import sys
import os
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from generate import ask, OLLAMA_URL, MODEL  # noqa: E402

def llm_judge(question, ground_truth, generated_answer):
    prompt = f"""You are grading an AI's answer against a known-correct ground truth answer.

Question: {question}
Ground truth answer: {ground_truth}
AI's answer: {generated_answer}

Score the AI's answer:
2 = fully correct, matches the key facts in the ground truth
1 = partially correct, some facts right but missing or slightly off
0 = wrong, hallucinated, or says "I don't have information" when the ground truth was findable

Respond with ONLY the number (0, 1, or 2)."""
    resp = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt, "stream": False})
    resp.raise_for_status()
    text = resp.json()["response"].strip()
    for ch in text:
        if ch in "012":
            return int(ch)
    return 0

def baseline_answer(question):
    """No-retrieval baseline: ask the raw LLM with no context, to measure how much RAG helps."""
    resp = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": question, "stream": False})
    resp.raise_for_status()
    return resp.json()["response"]

def run():
    with open(os.path.join(os.path.dirname(__file__), "eval_questions.json"), "r", encoding="utf-8") as f:
        eval_qs = json.load(f)

    results = []
    for item in eval_qs:
        q, gt, src = item["question"], item["ground_truth"], item["source_file"]

        rag_result = ask(q)
        retrieved_sources = rag_result["sources"]
        recall_hit = src in retrieved_sources
        rag_score = llm_judge(q, gt, rag_result["answer"])

        base_answer = baseline_answer(q)
        base_score = llm_judge(q, gt, base_answer)

        results.append({
            "id": item["id"], "question": q,
            "recall_hit": recall_hit,
            "rag_score": rag_score, "base_score": base_score,
            "rag_answer": rag_result["answer"], "base_answer": base_answer,
        })
        print(f"[{item['id']}] recall={recall_hit} rag={rag_score} base={base_score}")

    n = len(results)
    recall_at_k = sum(r["recall_hit"] for r in results) / n
    avg_rag = sum(r["rag_score"] for r in results) / n
    avg_base = sum(r["base_score"] for r in results) / n

    print("\n--- SUMMARY ---")
    print(f"Recall@k: {recall_at_k:.2%}")
    print(f"Avg RAG faithfulness score (0-2): {avg_rag:.2f}")
    print(f"Avg no-retrieval baseline score (0-2): {avg_base:.2f}")

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"recall_at_k": recall_at_k, "avg_rag_score": avg_rag,
                    "avg_baseline_score": avg_base, "details": results}, f, indent=2)

if __name__ == "__main__":
    run()