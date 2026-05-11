# How to Run ParaHopRAG

This document covers everything you need to go from a fresh clone to a running evaluation.

---

## Option A — Google Colab (Recommended)

This is how the project was originally developed and tested.

1. Go to [Google Colab](https://colab.research.google.com/)
2. Upload `notebooks/ParaHopRAG_v4.ipynb`
3. Run **Cell 1** (environment setup) — installs all packages
4. When prompted, mount your Google Drive
5. In **Cell 2** (data loading), the paths are set to:
   ```
   /content/drive/MyDrive/pdc_nlp/
   ```
   Create this folder structure in your Drive:
   ```
   MyDrive/
   └── pdc_nlp/
       ├── checkpoints/    (auto-created)
       ├── logs/           (auto-created)
       └── outputs/        (auto-created)
   ```
6. Run all cells in order. First run takes ~10–15 minutes due to model downloads and FAISS index building.

**Runtime note:** HotpotQA and MultiHop-RAG datasets are fetched automatically via `datasets.load_dataset()`. No manual download needed.

---

## Option B — Local Jupyter

### Prerequisites

- Python 3.10+
- At least 8GB RAM (flan-t5-large needs ~3GB)
- No GPU required

### Setup

```bash
git clone https://github.com/your-username/ParaHopRAG.git
cd ParaHopRAG

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Path Configuration

Before running locally, update the path constants at the top of the data-loading cell (Cell 5 in the notebook):

```python
# Change these to local paths:
DRIVE_ROOT     = Path('./data')
HOTPOTQA_DIR   = DRIVE_ROOT / 'hotpotqa'
MULTIHOP_DIR   = DRIVE_ROOT / 'multihop_rag'
CHECKPOINT_DIR = DRIVE_ROOT / 'checkpoints'
LOG_DIR        = DRIVE_ROOT / 'logs'
OUTPUT_DIR     = DRIVE_ROOT / 'outputs'
```

Also remove or comment out the Google Drive mount cell:
```python
# from google.colab import drive
# drive.mount('/content/drive', force_remount=False)
```

### Run

```bash
jupyter notebook notebooks/ParaHopRAG_v4.ipynb
```

Run cells in order from top to bottom.

---

## Cell-by-Cell Summary

| Cell | What it does |
|---|---|
| 1 — Environment Setup | Installs pip packages + spaCy model |
| 2 — Imports | Loads all libraries, sets device (CPU/GPU) |
| 3 — Drive Mount + Paths | Mounts Google Drive, creates output dirs |
| 4 — Data Loading | Loads HotpotQA and MultiHop-RAG samples (N=200 each) |
| 5 — Decomposition | spaCy NER + dep-parse decomposer |
| 6–8 — Retrieval | BM25 + FAISS index building, hybrid retrieval, RRF |
| 9 — Reranker | Loads cross-encoder ms-marco-MiniLM-L-6-v2 |
| 10 — Generator | Loads flan-t5-large |
| 11 — Pipeline | Baseline RAG + ParaHopRAG sequential + PDC parallel |
| 12 — Evaluation | Runs all 6 configurations, collects EM/F1/latency |
| 13 — Microbenchmark | Retrieval-only PDC speedup test |
| 14–16 — Results | Prints metrics tables, confidence intervals |
| 17–20 — Visualisation | Generates comparison and speedup figures |

---

## Expected Runtime (CPU only, N=200)

| Stage | Time |
|---|---|
| Model loading (first run) | ~5 min |
| FAISS index building (both datasets) | ~8 min |
| Baseline evaluation (both datasets) | ~5 min |
| ParaHopRAG sequential (both datasets) | ~6 min |
| ParaHopRAG PDC (both datasets) | ~6 min |
| **Total (first run)** | **~30 min** |

Subsequent runs skip model downloads; checkpoint indices are rebuilt on each run by default (see `build_faiss_index`).

---

## Output Files

After evaluation, the following are saved to `OUTPUT_DIR`:

- `hotpotqa_baseline_results.csv`
- `hotpotqa_parahop_seq_results.csv`
- `hotpotqa_parahop_pdc_results.csv`
- `multihop_baseline_results.csv`
- `multihop_parahop_seq_results.csv`
- `multihop_parahop_pdc_results.csv`

Figures are displayed inline in the notebook and can be saved manually.

---

## Common Issues

**Out of memory:** flan-t5-large needs ~3GB RAM. Close other applications if you hit OOM.

**FAISS dimension mismatch:** If you see `FAISS DIMENSION MISMATCH`, delete the checkpoint `.faiss` files and re-run the index building cells. The code also does this automatically on each run.

**spaCy model not found:** Run `python -m spacy download en_core_web_sm` in your environment.

**Google Drive not mounting:** Make sure you're running on Colab and authorise the Drive popup when it appears.
