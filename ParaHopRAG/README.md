# ParaHopRAG

**Parallel Sub-Query Decomposition and Hybrid Retrieval for Multi-Hop Question Answering in CPU-Constrained Environments**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-green.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> BS Data Science — Section 6C, NUCES  
> Parallel & Distributed Computing + Natural Language Processing — Cluster 1  
> Eeshaal Adeel (23i-2500) | Ash Al Meeqaat (23i-2586)

---

## Overview

Multi-hop question answering requires reasoning across multiple documents — something standard single-step RAG systems consistently fail at. ParaHopRAG is a CPU-compatible re-implementation and extension of the [MultiHop-RAG benchmark (Tang & Yang, COLM 2024)](https://arxiv.org/abs/2401.15391) that introduces:

- **spaCy-based query decomposition** — splits complex questions into sub-queries using NER and dependency parsing
- **Hybrid BM25 + FAISS retrieval with RRF fusion** — combines lexical and semantic search
- **Cross-encoder reranking** — re-scores retrieved chunks for better context selection
- **Question-level parallel evaluation** — ThreadPoolExecutor-based PDC speedup across the eval set

The system runs entirely on CPU with no GPU dependency, using `flan-t5-large` for generation and `all-MiniLM-L6-v2` for embeddings.

---

## Problem Statement

Standard RAG pipelines encode one composite query and retrieve once. This fails for multi-hop questions that need evidence from two or more documents. ParaHopRAG addresses this by decomposing queries linguistically, retrieving for each sub-query with a hybrid pipeline, and fusing the results before generation.

---

## Features

- Linguistically-grounded query decomposition (spaCy NER + dependency parse)
- Hybrid retrieval: BM25 sparse + FAISS flat inner-product dense
- Reciprocal Rank Fusion (RRF) — no learned parameters, stable on CPU
- Cross-encoder reranking using `ms-marco-MiniLM-L-6-v2`
- `flan-t5-large` generation with token-aware context truncation
- Thread pool (4 workers) for question-level parallel evaluation
- Caching layer for decomposition results
- Evaluation with Exact Match (EM), F1, per-stage latency

---

## Repository Structure

```
ParaHopRAG/
│
├── notebooks/
│   └── ParaHopRAG_v4.ipynb       # Main experiment notebook (Google Colab)
│
├── src/
│   ├── decomposition.py          # spaCy query decomposition module
│   ├── retrieval.py              # BM25 + FAISS + RRF + cross-encoder
│   ├── generation.py             # flan-t5-large generation pipeline
│   ├── pipeline.py               # Baseline + ParaHopRAG pipeline logic
│   └── evaluate.py               # Full evaluation harness + microbenchmark
│
├── reports/
│   └── ParaHopRAG_v4_report.pdf  # Final research paper
│
├── results/                      # Output CSVs, metric logs (generated at runtime)
├── screenshots/                  # Figures from the paper (add manually)
├── data/                         # Dataset download notes (see below)
│
├── README.md
├── requirements.txt
├── run_project.md
├── AUTHORS.md
├── .gitignore
└── LICENSE
```

---

## Technologies Used

| Component | Library / Model |
|---|---|
| Query Decomposition | spaCy 3.x (`en_core_web_sm`) |
| Dense Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Sparse Retrieval | `rank-bm25` (BM25Okapi) |
| Dense Retrieval | `faiss-cpu` (IndexFlatIP) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | `google/flan-t5-large` |
| Parallelism | `concurrent.futures.ThreadPoolExecutor` |
| Datasets | HotpotQA (distractor val), MultiHop-RAG |

---

## Installation

```bash
# Clone the repo
git clone https://github.com/your-username/ParaHopRAG.git
cd ParaHopRAG

# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

---

## How to Run

The main experiment is in a Jupyter/Colab notebook. See [`run_project.md`](run_project.md) for full instructions.

**Quick start on Google Colab:**

1. Upload `notebooks/ParaHopRAG_v4.ipynb` to Google Colab
2. Mount Google Drive (the notebook will prompt this)
3. Run all cells in order — setup, data loading, indexing, evaluation, results

**Local Jupyter:**

```bash
jupyter notebook notebooks/ParaHopRAG_v4.ipynb
```

> Note: You'll need to adjust the Google Drive paths in the data-loading cell to point to your local directories. See [`run_project.md`](run_project.md) for details.

---

## Datasets

| Dataset | Source | Questions Used |
|---|---|---|
| HotpotQA (distractor val) | [HuggingFace datasets](https://huggingface.co/datasets/hotpot_qa) | 200 random sample |
| MultiHop-RAG | [Tang & Yang 2024](https://arxiv.org/abs/2401.15391) | 200 random sample |

Datasets are loaded programmatically via the `datasets` library. No manual download needed. See [`run_project.md`](run_project.md) for dataset setup.

---

## Results

Full evaluation results across 200 questions per dataset:

| Run | N | EM | F1 | Avg Lat/Q (s) | Wall (s) |
|---|---|---|---|---|---|
| HotpotQA Baseline | 200 | 0.36 | 0.4695 | 0.412 | 83.1 |
| HotpotQA ParaHop-seq | 200 | 0.36 | 0.4695 | 0.429 | 86.4 |
| HotpotQA ParaHop-PDC | 200 | 0.36 | 0.4695 | 1.720 | 86.7 |
| MultiHop Baseline | 200 | 0.46 | 0.4916 | 0.479 | 96.6 |
| MultiHop ParaHop-seq | 200 | 0.46 | 0.4916 | 0.489 | 98.6 |
| MultiHop ParaHop-PDC | 200 | 0.46 | 0.4916 | 2.062 | 103.6 |

**Key findings:**
- ParaHopRAG matched baseline F1 on both datasets (0.4695 / 0.4916)
- The spaCy decomposer fell back to single-hop on 98–100% of questions (syntactic mismatch with real QA datasets)
- PDC speedup was ~1.0× due to CPU contention from concurrent `flan-t5-large` inference
- Hybrid retrieval + cross-encoder reranking is architecturally superior; benefit limited by decomposer fallback rate
- Statistical significance confirmed: latency increase from decomposition overhead is real (t = −3.299, p = 0.0012)

---

## Algorithms / Models

**Reciprocal Rank Fusion (RRF):**
```
score(d) = Σ 1 / (k + rank(d))    where k = 60
```
Merges BM25 and FAISS ranked lists without needing calibration between scoring scales.

**Hybrid Retrieval Pipeline:**
```
Query → [BM25 top-20] + [FAISS top-20]
      → RRF fusion → top-20
      → Cross-encoder reranking → top-5
      → flan-t5-large generation
```

**PDC Design:**
Question-level parallelism overlaps generation of question N with retrieval of question N+1. This is the correct unit of concurrency for generation-dominated pipelines.

---

## Limitations

- Decomposer failed on 98–100% of real questions (rule-based heuristics don't generalise to HotpotQA/MultiHop patterns)
- No GPU → flan-t5-large accuracy ceiling well below GPT-3.5 or Llama2-70B
- CPU contention prevented positive PDC speedup at N=200 with 4 workers
- 200-question sample gives wide confidence intervals (F1 95% CI: ±0.064 on HotpotQA)

---

## Future Improvements

- Replace rule-based decomposer with an LLM-based decomposer (e.g. prompt flan-t5-base to generate sub-questions)
- Use a larger embedding model (e.g. `bge-large-en-v1.5`) if memory allows
- Evaluate at N=1000+ for tighter confidence intervals
- Test PDC speedup with a lighter generation model (flan-t5-base)
- Add asynchronous I/O for dataset loading to further overlap pipeline stages

---

## Contributors

| Name | ID |
|---|---|
| Eeshaal Adeel | 23i-2500 |
| Ash Al Meeqaat | 23i-2586 |

NUCES — National University of Computer and Emerging Sciences, Islamabad  
BS Data Science, Section 6C

---

## Citation

If referencing this work:

```
Adeel, E., & Al Meeqaat, A. (2026). ParaHopRAG: Parallel Sub-Query Decomposition 
and Hybrid Retrieval for Multi-Hop Question Answering in CPU-Constrained Environments. 
NUCES BS Data Science Project, Section 6C.
```

Base paper:
```
Tang, Y., & Yang, Y. (2024). MultiHop-RAG: Benchmarking Retrieval-Augmented Generation 
for Multi-Hop Queries. COLM 2024. arXiv:2401.15391.
```
