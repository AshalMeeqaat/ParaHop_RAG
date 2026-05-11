"""
Query decomposition module.
Uses spaCy NER and dependency parsing to split multi-hop questions into sub-queries.
"""

# ── Decomposition cache ───────────────────────────────────────────────────
_decompose_cache: Dict[str, List[str]] = {}
MAX_CACHE_SIZE = 1000


def decompose_query_nlp(question: str) -> Tuple[List[str], float, str]:
    t0 = time.perf_counter()
    key = question.strip().lower()

    # Cache check
    if key in _decompose_cache:
        return _decompose_cache[key], time.perf_counter() - t0, 'cache'

    # Cache control
    if len(_decompose_cache) > MAX_CACHE_SIZE:
        _decompose_cache.clear()

    #  NEW: Avoid unnecessary decomposition
    if len(question.split()) < 8:
        return [question], time.perf_counter() - t0, 'no_split'

    # Precompute docs (BIG speedup)
    doc = nlp(question)
    doc_dep = nlp_dep(question)

    # Strategy 1
    result = _find_conjunction_split(question)
    if result and len(result) >= 2:
        _decompose_cache[key] = result
        return result, time.perf_counter() - t0, 'dep_conj'

    # Strategy 2
    result = _find_bridge_entity_split(question)
    if result and len(result) >= 2:
        _decompose_cache[key] = result
        return result, time.perf_counter() - t0, 'ner_bridge'

    # Strategy 3
    tokens = [t.text.lower() for t in doc]
    for sig in COREF_SIGNALS:
        if sig in tokens:
            idx = tokens.index(sig)
            q1 = ' '.join(tokens[:idx]).strip() + '?'
            q2 = ' '.join(tokens[idx:]).strip() + '?'
            result = [q1.capitalize(), q2.capitalize()]
            _decompose_cache[key] = result
            return result, time.perf_counter() - t0, 'coref'

    # Strategy 4
    result = _semantic_split(question)

    #  SAFER fallback
    if not result or len(result) < 2:
        result = [question]

    _decompose_cache[key] = result
    return result, time.perf_counter() - t0, 'semantic'