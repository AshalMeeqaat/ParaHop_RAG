# Data

Datasets are **not stored in this repository** — they are downloaded automatically at runtime via the HuggingFace `datasets` library.

## Datasets Used

### HotpotQA
- **Source:** Yang et al., 2018 — [HuggingFace: hotpot_qa](https://huggingface.co/datasets/hotpot_qa)
- **Split used:** distractor validation set
- **Sample size:** 200 randomly sampled questions
- **Loaded via:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("hotpot_qa", "distractor", split="validation")
  ```

### MultiHop-RAG
- **Source:** Tang & Yang, COLM 2024 — [arXiv:2401.15391](https://arxiv.org/abs/2401.15391)
- **Sample size:** 200 randomly sampled questions
- **Loaded via:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("yixuantt/MultiHopRAG", split="test")
  ```

## Notes

- Both datasets are used read-only for evaluation only — no training or fine-tuning
- Indices are built from the supporting context fields provided in each dataset
- FAISS and BM25 indices are rebuilt on each run and saved to the `checkpoints/` directory (gitignored)
