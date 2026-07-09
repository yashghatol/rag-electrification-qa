"""
ingest.py — loads every file in data/raw/ and returns a list of
{"text": ..., "metadata": {...}} records ready for chunking.
Handles: .pdf, .ipynb, .md, .csv, .xlsx, .xls, .parquet
"""
import os
import json
import pandas as pd
import pdfplumber

RAW_DIR = "data/raw"

def load_pdf(path):
    records = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                records.append({
                    "text": text,
                    "metadata": {"source_file": os.path.basename(path), "page": i + 1, "type": "pdf"}
                })
    return records

def load_markdown(path):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # split on markdown headers, keep each header with its section
    sections = []
    current_header = ""
    current_text = []
    for line in content.split("\n"):
        if line.startswith("#"):
            if current_text:
                sections.append((current_header, "\n".join(current_text)))
            current_header = line.strip("# ").strip()
            current_text = [line]
        else:
            current_text.append(line)
    if current_text:
        sections.append((current_header, "\n".join(current_text)))

    records = []
    for header, text in sections:
        if text.strip():
            records.append({
                "text": text,
                "metadata": {"source_file": os.path.basename(path), "section": header, "type": "markdown"}
            })
    return records

def load_notebook(path):
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    records = []
    for i, cell in enumerate(nb.get("cells", [])):
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        text = src
        # include text outputs (e.g. printed R^2 values) for code cells — this is
        # what lets the RAG system answer "what R^2 did the notebook print" questions
        if cell.get("cell_type") == "code":
            for out in cell.get("outputs", []):
                if "text" in out:
                    text += "\n[OUTPUT]\n" + "".join(out["text"])
                elif "data" in out and "text/plain" in out.get("data", {}):
                    text += "\n[OUTPUT]\n" + "".join(out["data"]["text/plain"])
        records.append({
            "text": text,
            "metadata": {"source_file": os.path.basename(path), "cell_index": i,
                         "cell_type": cell.get("cell_type"), "type": "notebook"}
        })
    return records

def load_tabular(path):
    """Tabular files (CSV/Excel/Parquet) are NOT embedded row-by-row — that's the
    wrong tool for RAG. Instead we generate one schema/summary chunk per file:
    filename, shape, columns, dtypes, and a few sample rows. This lets the RAG
    system answer "what columns does X have / where did column Y come from"
    without trying to do semantic search over raw numbers."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(path, nrows=5)
            full_df = pd.read_csv(path)
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(path, nrows=5)
            full_df = pd.read_excel(path)
        elif ext == ".parquet":
            full_df = pd.read_parquet(path)
            df = full_df.head(5)
        else:
            return []
    except Exception as e:
        print(f"  [WARN] could not read {path}: {e}")
        return []

    schema_text = (
        f"File: {os.path.basename(path)}\n"
        f"Shape: {full_df.shape[0]} rows x {full_df.shape[1]} columns\n"
        f"Columns: {', '.join(full_df.columns.astype(str))}\n"
        f"Dtypes:\n{full_df.dtypes.to_string()}\n"
        f"Sample rows:\n{df.to_string()}"
    )
    return [{
        "text": schema_text,
        "metadata": {"source_file": os.path.basename(path), "type": "tabular_schema"}
    }]

LOADERS = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".ipynb": load_notebook,
    ".csv": load_tabular,
    ".xlsx": load_tabular,
    ".xls": load_tabular,
    ".parquet": load_tabular,
}

def ingest_all(raw_dir=RAW_DIR):
    all_records = []
    for fname in os.listdir(raw_dir):
        path = os.path.join(raw_dir, fname)
        ext = os.path.splitext(fname)[1].lower()
        loader = LOADERS.get(ext)
        if loader is None:
            print(f"  [SKIP] no loader for {fname}")
            continue
        print(f"  [LOAD] {fname}")
        try:
            records = loader(path)
            print(f"         -> {len(records)} records")
            all_records.extend(records)
        except Exception as e:
            print(f"  [ERROR] failed on {fname}: {e}")
    return all_records

if __name__ == "__main__":
    records = ingest_all()
    print(f"\nTotal records loaded: {len(records)}")
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/raw_records.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)