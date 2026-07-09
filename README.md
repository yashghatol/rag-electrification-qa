# RAG Research Assistant — Rural Electrification & ML

A retrieval-augmented Q&A system over a heterogeneous research corpus (PDFs, a
Jupyter notebook, markdown documentation, and tabular data) supporting a
policy-ML research project on India's rural electrification-consumption gap.

## Architecture

```mermaid
flowchart LR
    A[Raw files: PDFs, CSVs, xlsx, parquet, .ipynb, .md] --> B[ingest.py]
    B --> C[chunk.py]
    C --> D[embed_index.py]
    D --> E[retrieve.py]
    E --> F[generate.py]
    F --> G[Answer + cited sources]
```

- **Embeddings:** sentence-transformers (`BAAI/bge-m3`), fully local/free
- **Vector store:** FAISS
- **Generation:** Ollama (`qwen3:8b`), fully local/free — no API keys
- **Guardrail:** low-similarity queries return "not found in corpus" instead of hallucinating

## Setup

```bash
pip install -r requirements.txt
ollama pull qwen3:8b
# place source files in data/raw/ — see data/raw/SOURCES.md for download links
python src/ingest.py
python src/chunk.py
python src/embed_index.py
python src/app.py
```

## Evaluation

33 question/answer pairs with independently verified ground truth (see
`eval/eval_questions.json`), scored for retrieval Recall@k and answer
faithfulness (LLM-judge), against a no-retrieval baseline.

| Metric | Score |
|---------|--------|
| Recall@5 | **75.76%** |
| RAG Faithfulness | **1.52 / 2** |
| Baseline Faithfulness | **0.76 / 2** |


## Example

```text
Q:
How was the DISCOM-to-district crosswalk built?

A:
The crosswalk was manually constructed using Google Gemini because no official mapping exists. The mapping was based on the PFC report's descriptions of DISCOM service territories.

Source:
source_file_index.md
```

## Known limitations

- No reranker — BGE-M3 retrieval is strong, but a cross-encoder rerank pass on the top-20 would still catch some ordering mistakes on tricky paraphrased questions
- Chunking is fixed-size (800 chars), not semantic — table-heavy PDF pages can split awkwardly
- XGBoost-derived numbers in the underlying research have known run-to-run variance (documented in the corpus itself); the RAG system reports whatever the source docs say, without adjudicating between versions

## Data sources

See `data/raw/SOURCES.md` for citations and access points for all corpus documents.