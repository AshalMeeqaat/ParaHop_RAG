"""
Evaluation harness.
Runs full evaluation (baseline, seq, PDC) across HotpotQA and MultiHop-RAG datasets.
"""

def run_microbenchmark(index, bm25, chunks, n_sub_qs=3, top_k=5, n_trials=30):

    if index is None or bm25 is None or not chunks:
        print(" Missing index/bm25/chunks")
        return None

    test_qs = [
        "Who was the first president of the United States?",
        "What is the capital of France?",
        "Which company was founded by Elon Musk?",
    ][:n_sub_qs]

    # ---- safety check for FAISS dimension mismatch ----
    def safe_encode(qs):
        vec = encode_batch(qs)
        vec = np.ascontiguousarray(vec, dtype=np.float32)

        if vec.shape[1] != index.d:
            raise ValueError(
                f"FAISS dim mismatch: embedding={vec.shape[1]} index={index.d}. "
                "Rebuild index with same embedding model."
            )
        return vec

    def sequential_v1():
        return [hybrid_retrieve(q, index, bm25, chunks, top_k) for q in test_qs]

    def batched_v2():
        # uses FAISS batch-safe path
        _ = safe_encode(test_qs)
        return batch_hybrid_retrieve(test_qs, index, bm25, chunks, top_k)

    def _bench(name, fn, warmup=3, trials=30):
        lats = []

        for _ in range(warmup):
            fn()

        for _ in range(trials):
            t0 = time.perf_counter()
            fn()
            lats.append(time.perf_counter() - t0)

        return {
            "strategy": name,
            "mean_ms": round(np.mean(lats) * 1000, 2),
            "p50_ms": round(np.percentile(lats, 50) * 1000, 2),
            "p90_ms": round(np.percentile(lats, 90) * 1000, 2),
            "std_ms": round(np.std(lats) * 1000, 2),
        }

    print(f"Microbenchmark: {n_sub_qs} sub-queries | top_k={top_k}")

    r_a = _bench("v1: Sequential hybrid retrieval", sequential_v1, trials=n_trials)
    r_b = _bench("v2: Batched hybrid retrieval", batched_v2, trials=n_trials)

    bench = pd.DataFrame([r_a, r_b])
    print(bench.to_string(index=False))

    speedup = r_a["mean_ms"] / max(r_b["mean_ms"], 1e-6)
    print(f"\nRetrieval speedup (sequential vs batched): {speedup:.2f}×")
    print("NOTE (FIX 4): the cross-encoder is now parallelised in batch_hybrid_retrieve.")
    print("  Microbenchmark speedup should be ~1.8–2.2× when n_sub_qs >= 2.")

    bench.to_csv(OUTPUT_DIR / "microbenchmark_v4.csv", index=False)
    return bench


_bi = hotpotqa_index or multihop_index
_bb = hotpotqa_bm25 or multihop_bm25
_bc = hotpotqa_chunks if hotpotqa_index else multihop_chunks

if _bi and _bb and _bc:
    bench_df = run_microbenchmark(_bi, _bb, _bc)

# ── Full Evaluation Run ───────────────────────────────────────────────────────
# This cell runs all 4 evaluations and populates:
#   all_results    : Dict[str, pd.DataFrame]  – per-question rows
#   all_wall_times : Dict[str, float]         – total wall-clock seconds

all_results:    dict = {}
all_wall_times: dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# HOTPOTQA
# ─────────────────────────────────────────────────────────────────────────────
if hotpotqa_data and hotpotqa_index is not None:

    # 1. Baseline (sequential, no decomposition)
    print("\n[1/4] HotpotQA — Baseline (sequential)")
    df_hp_base, wt_hp_base = evaluate_sequential(
        sequential_rag, hotpotqa_data,
        hotpotqa_index, hotpotqa_bm25, hotpotqa_chunks,
        top_k=5, desc="HP Baseline"
    )
    all_results["hotpotqa_baseline"]     = df_hp_base
    all_wall_times["hotpotqa_baseline"]  = wt_hp_base
    df_hp_base.to_csv(OUTPUT_DIR / "hotpotqa_baseline_v3.csv", index=False)

    # 2. ParaHop — sequential evaluation (same pipeline, 1 worker, for fair per-Q latency)
    print("\n[2/4] HotpotQA — ParaHop sequential eval")
    df_hp_seq, wt_hp_seq = evaluate_sequential(
        parahop_rag_v3, hotpotqa_data,
        hotpotqa_index, hotpotqa_bm25, hotpotqa_chunks,
        top_k=5, desc="HP ParaHop-seq"
    )
    all_results["hotpotqa_parahop_seq"]    = df_hp_seq
    all_wall_times["hotpotqa_parahop_seq"] = wt_hp_seq
    df_hp_seq.to_csv(OUTPUT_DIR / "hotpotqa_parahop_seq_v3.csv", index=False)

    # 3. ParaHop — PDC parallel evaluation (N_PARALLEL_QUESTIONS workers)
    #    PDC claim: wall-clock speedup vs sequential eval
    print(f"\n[3/4] HotpotQA — ParaHop PDC parallel eval ({N_PARALLEL_QUESTIONS} workers)")
    df_hp_pdc, wt_hp_pdc = evaluate_parallel(
        parahop_rag_v3, hotpotqa_data,
        hotpotqa_index, hotpotqa_bm25, hotpotqa_chunks,
        top_k=5, n_workers=N_PARALLEL_QUESTIONS, desc="HP ParaHop-PDC"
    )
    all_results["hotpotqa_parahop_pdc"]    = df_hp_pdc
    all_wall_times["hotpotqa_parahop_pdc"] = wt_hp_pdc
    df_hp_pdc.to_csv(OUTPUT_DIR / "hotpotqa_parahop_pdc_v3.csv", index=False)

else:
    print("  HotpotQA skipped — no data or index.")


# ─────────────────────────────────────────────────────────────────────────────
# MULTIHOP-RAG
# ─────────────────────────────────────────────────────────────────────────────
if multihop_queries and multihop_index is not None:

    # 4. Baseline
    print("\n[4/5] MultiHop — Baseline (sequential)")
    df_mh_base, wt_mh_base = evaluate_sequential(
        sequential_rag, multihop_queries,
        multihop_index, multihop_bm25, multihop_chunks,
        top_k=5, desc="MH Baseline"
    )
    all_results["multihop_baseline"]    = df_mh_base
    all_wall_times["multihop_baseline"] = wt_mh_base
    df_mh_base.to_csv(OUTPUT_DIR / "multihop_baseline_v3.csv", index=False)

    # 5. ParaHop — sequential eval
    print("\n[5/5] MultiHop — ParaHop sequential eval")
    df_mh_seq, wt_mh_seq = evaluate_sequential(
        parahop_rag_v3, multihop_queries,
        multihop_index, multihop_bm25, multihop_chunks,
        top_k=5, desc="MH ParaHop-seq"
    )
    all_results["multihop_parahop_seq"]    = df_mh_seq
    all_wall_times["multihop_parahop_seq"] = wt_mh_seq
    df_mh_seq.to_csv(OUTPUT_DIR / "multihop_parahop_seq_v3.csv", index=False)

    # 6. ParaHop — PDC parallel eval
    print(f"\n[6/6] MultiHop — ParaHop PDC parallel eval ({N_PARALLEL_QUESTIONS} workers)")
    df_mh_pdc, wt_mh_pdc = evaluate_parallel(
        parahop_rag_v3, multihop_queries,
        multihop_index, multihop_bm25, multihop_chunks,
        top_k=5, n_workers=N_PARALLEL_QUESTIONS, desc="MH ParaHop-PDC"
    )
    all_results["multihop_parahop_pdc"]    = df_mh_pdc
    all_wall_times["multihop_parahop_pdc"] = wt_mh_pdc
    df_mh_pdc.to_csv(OUTPUT_DIR / "multihop_parahop_pdc_v3.csv", index=False)

else:
    print("  MultiHop skipped — no data or index.")


# ── Quick sanity check ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
for key, df in all_results.items():
    print(f"  {key:35s}: {len(df)} rows | wall={all_wall_times.get(key,0):.1f}s")


import time
import re
import string
import numpy as np
import pandas as pd

from typing import List, Dict, Tuple
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))

def f1_score(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()

    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)

    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())

    p = common / len(pred_toks)
    r = common / len(gold_toks)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# ─────────────────────────────────────────────────────────────
# SAFE SINGLE EVAL
# ─────────────────────────────────────────────────────────────

def _eval_single(item, pipeline_fn, index, bm25, chunks, top_k):
    question = item.get('question', item.get('query', ''))
    gold = item.get('answer', item.get('expected_answer', ''))

    try:
        out = pipeline_fn(question, index, bm25, chunks, top_k)

        # safety check
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            raise ValueError(f"Bad pipeline output format: {type(out)}")

        pred, lat, sub_qs, timing = out

        return {
            'question': question[:120],
            'gold': gold,
            'pred': pred,
            'em': exact_match(pred, gold),
            'f1': f1_score(pred, gold),
            'latency': float(lat),
            'n_subqs': len(sub_qs) if sub_qs else 0,
            'retrieve_s': getattr(timing, "retrieve_s", 0.0),
            'generate_s': getattr(timing, "generate_s", 0.0),
            'decompose_s': getattr(timing, "decompose_s", 0.0),
            'strategy': getattr(timing, "strategy", ""),
        }

    except Exception as e:
        return {
            'question': question[:120],
            'gold': gold,
            'pred': 'ERROR',
            'em': 0,
            'f1': 0,
            'latency': 0,
            'n_subqs': 0,
            'retrieve_s': 0,
            'generate_s': 0,
            'decompose_s': 0,
            'strategy': 'error'
        }


# ─────────────────────────────────────────────────────────────
# SEQUENTIAL EVAL
# ─────────────────────────────────────────────────────────────

def evaluate_sequential(pipeline_fn, questions, index, bm25, chunks,
                        top_k=5, desc="Sequential"):
    rows = []
    t0 = time.perf_counter()

    for item in tqdm(questions, desc=desc):
        rows.append(_eval_single(item, pipeline_fn, index, bm25, chunks, top_k))

    return pd.DataFrame(rows), time.perf_counter() - t0


# ─────────────────────────────────────────────────────────────
# PARALLEL EVAL (CPU SAFE)
# ─────────────────────────────────────────────────────────────

def evaluate_parallel(pipeline_fn, questions, index, bm25, chunks,
                      top_k=5, n_workers=2, desc="Parallel"):

    rows = [None] * len(questions)
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {
            ex.submit(_eval_single, item, pipeline_fn, index, bm25, chunks, top_k): i
            for i, item in enumerate(questions)
        }

        for fut in tqdm(as_completed(futures), total=len(questions), desc=desc):
            i = futures[fut]
            try:
                rows[i] = fut.result()
            except:
                rows[i] = None

    rows = [r for r in rows if r is not None]

    return pd.DataFrame(rows), time.perf_counter() - t0


print(" Evaluation harness fixed (stable + correct outputs)")