"""
Answer generation module.
Uses flan-t5-large for CPU-compatible extractive QA generation.
"""

from transformers import AutoTokenizer, T5ForConditionalGeneration
import torch, threading

GENERATOR_MODEL = 'google/flan-t5-large'
print(f'Loading generator: {GENERATOR_MODEL}')

tokenizer_gen = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
model_gen = T5ForConditionalGeneration.from_pretrained(
    GENERATOR_MODEL,
    torch_dtype=torch.float16 if GPU_AVAILABLE else torch.float32
)
if GPU_AVAILABLE:
    model_gen = model_gen.cuda()
model_gen.eval()

# Thread-safety lock (model.generate is NOT thread-safe)
_gen_lock = threading.Lock()

def _t5_generate(prompt: str, max_new_tokens: int = 64) -> str:
    """
    Direct model.generate() call — works on ALL transformers versions.
    Avoids pipeline registry entirely (no KeyError on new transformers).
    Encoder-decoder path: tokenize prompt → generate → decode output tokens only.
    """
    inputs = tokenizer_gen(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,          # T5 encoder hard limit
        padding=False,
    )
    if GPU_AVAILABLE:
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model_gen.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=2 if GPU_AVAILABLE else 1,
            early_stopping=True,
            do_sample=False,
        )

    # decode only the generated tokens (not the input echo)
    return tokenizer_gen.decode(output_ids[0], skip_special_tokens=True)

# Warm-up pass (compiles any lazy kernels)
_ = _t5_generate("What is 2 + 2?", max_new_tokens=8)
print(f"Generator ready on {DEVICE} — direct model.generate() (no pipeline, version-safe)")


# ── GENERATION PROMPT (F1-optimised) ────────────────────────────────────────
# The "Maximum 5 words" extractive prompt collapsed F1 from 0.123 → 0.013.
# Root cause: single-token outputs share almost no tokens with multi-word gold
# answers like "Chief of Protocol" or "from 1986 to 2013".
#
# This prompt asks for a concise direct answer WITHOUT hard token limits.
# flan-t5-large handles "concise" much better than flan-t5-base.

GENERATION_PROMPT = (
    "Answer the question based on the context. "
    "Give a concise, direct answer. Do not repeat the question.\n\n"
    "Context: {context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def truncate_context_by_tokens(chunks, max_tokens: int = 400):
    """Token-aware truncation. T5 encoder hard-limits at 512 tokens total."""
    selected, total = [], 0
    for chunk in chunks:
        n = len(tokenizer_gen.encode(chunk, add_special_tokens=False))
        if total + n > max_tokens:
            break
        selected.append(chunk)
        total += n
    return selected if selected else chunks[:1]


def generate_answer(question: str, context_chunks, timing=None) -> str:
    safe    = truncate_context_by_tokens(context_chunks, max_tokens=400)
    context = "\n\n".join(safe)
    prompt  = GENERATION_PROMPT.format(context=context, question=question)

    import time
    t0 = time.perf_counter()

    # Thread-safe generation using direct model.generate()
    with _gen_lock:
        out = _t5_generate(prompt, max_new_tokens=64)

    if timing:
        timing.generate_s = time.perf_counter() - t0

    out = out.strip()
    # Strip any echoed prefix
    for prefix in ["Answer:", "answer:", question.strip()]:
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix):].strip()

    return out if out else "no answer"


print("generate_answer() ready — uses _t5_generate (version-safe, F1-optimised).")
