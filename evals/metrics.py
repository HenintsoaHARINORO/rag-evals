"""Span-based relevance + retrieval metrics (hit rate, Recall@k, MRR, NDCG@k).

Why spans instead of chunk ids: the grid search re-chunks the corpus for every
(size, overlap) config, so chunk ids are not stable. Each question's gold is a list of
evidence spans {source, page, text}. A retrieved chunk "covers" a span if it is on the
same (source, page) and contains >= COVER_THRESHOLD of the span's word 3-grams.

Spans can carry an optional "group" key. Spans sharing a group are ALTERNATIVES (the same
answer stated in several places, e.g. job title in the agreement and in Attachment A): covering
any one of them satisfies the group. m = number of distinct groups (ungrouped span = own group).

Chunking-independent definitions (m = number of gold groups for the question):
  hit@k     1 if any top-k chunk covers any span
  recall@k  fraction of the m spans covered by at least one top-k chunk
  mrr@k     1 / rank of the first chunk covering any span (0 if none in top k)
  ndcg@k    binary gain, novelty-aware: a chunk earns gain 1 for each span it covers
            that no higher-ranked chunk already covered. IDCG places the m spans at
            ranks 1..min(m, k). Overlapping chunks that repeat the same evidence
            therefore do NOT earn extra credit (they waste context slots).
"""
import math
import re

COVER_THRESHOLD = 0.5


def norm_tokens(text):
    return re.findall(r"\w+", text.lower())


def _ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _shingles(tokens, n=3):
    if not tokens:
        return set()
    return _ngrams(tokens, n) if len(tokens) >= n else {tuple(tokens)}


def containment(span_text, chunk_text, n=3):
    st, ct = norm_tokens(span_text), norm_tokens(chunk_text)
    if not st:
        return 0.0
    if len(st) < n:  # too short for n-grams: require the exact word run to appear in the chunk
        return float(any(ct[i:i + len(st)] == st for i in range(len(ct) - len(st) + 1)))
    s = _ngrams(st, n)
    return len(s & _ngrams(ct, n)) / len(s)


def shares_ngram(a, b, n=4):
    """True if a and b share any run of n consecutive words (used to reject copied wording)."""
    return bool(_ngrams(norm_tokens(a), n) & _ngrams(norm_tokens(b), n))


def covers(chunk, span, thr=COVER_THRESHOLD):
    return (
        chunk["source"] == span["source"]
        and chunk["page"] == span["page"]
        and containment(span["text"], chunk["text"]) >= thr
    )


def group_of(spans, j):
    return spans[j].get("group", f"s{j}")


def n_groups(spans):
    return len({group_of(spans, j) for j in range(len(spans))})


def coverage(chunk, spans):
    """Gold groups satisfied by this chunk."""
    return {group_of(spans, j) for j, s in enumerate(spans) if covers(chunk, s)}


def uncoverable(chunks, qa):
    """Questions with a gold span that NO chunk in this index covers (chunk boundary split it,
    or the text is not in the index). They cap achievable recall for that config."""
    bad = []
    for q in qa:
        ok = {}
        for j, s in enumerate(q["gold"]):
            g = group_of(q["gold"], j)
            ok[g] = ok.get(g, False) or any(covers(c, s) for c in chunks)
        if not all(ok.values()):
            bad.append(q["id"])
    return bad


def rank_metrics(covered, m, k):
    """covered: list (rank order) of sets of satisfied gold groups. m: number of gold groups."""
    seen, dcg, first = set(), 0.0, None
    for rank, cov in enumerate(covered[:k], start=1):
        if cov and first is None:
            first = rank
        dcg += len(cov - seen) / math.log2(rank + 1)
        seen |= cov
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(m, k) + 1))
    return {
        f"hit@{k}": float(bool(seen)),
        f"recall@{k}": len(seen) / m,
        f"mrr@{k}": 1 / first if first else 0.0,
        f"ndcg@{k}": min(1.0, dcg / idcg) if idcg else 0.0,
    }