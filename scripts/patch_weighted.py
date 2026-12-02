from pathlib import Path

def sub(path, old, new):
    p = Path(path); s = p.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path}: expected exactly one match for:\n{old[:70]}..."
    p.write_text(s.replace(old, new), encoding="utf-8")

sub("rag/config.py", "RRF_K = 60\n",
    "RRF_K = 60\nBM25_WEIGHT = 1.0    # fusion weights for the hybrid_w* modes\nDENSE_WEIGHT = 2.0\nRERANK_WEIGHT = 1.0  # weight of the reranker order when blended with the fused order\n")

sub("rag/retrieval.py", 'MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")',
    'MODES = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_w", "hybrid_w_rerank")')

sub("rag/retrieval.py", '''def rrf(rankings, k=config.RRF_K):
    """Reciprocal rank fusion (Cormack et al. 2009). rankings: lists of ids, best first."""
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)''',
'''def rrf(rankings, k=config.RRF_K, weights=None):
    """Reciprocal rank fusion (Cormack et al. 2009). rankings: lists of ids, best first."""
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for w, ranking in zip(weights, rankings):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)''')

sub("rag/retrieval.py", '''            b, d = self._bm25(query, n), self._dense(query, n)
            fused = rrf([[c for c, _ in b], [c for c, _ in d]])
            self.last_candidates = {"bm25": [c for c, _ in b], "dense": [c for c, _ in d]}
            if mode == "hybrid":
                ranked = fused[:k]
            else:
                ranked = self._rerank(query, [c for c, _ in fused[:config.RERANK_INPUT_K]], k)''',
'''            b, d = self._bm25(query, n), self._dense(query, n)
            ids = lambda xs: [c for c, _ in xs]
            self.last_candidates = {"bm25": ids(b), "dense": ids(d)}
            weights = [config.BM25_WEIGHT, config.DENSE_WEIGHT] if mode.startswith("hybrid_w") else None
            fused = rrf([ids(b), ids(d)], weights=weights)
            if mode in ("hybrid", "hybrid_w"):
                ranked = fused[:k]
            else:
                cand = ids(fused[:config.RERANK_INPUT_K])
                reranked = self._rerank(query, cand, len(cand))
                if mode == "hybrid_rerank":
                    ranked = reranked[:k]
                else:  # blend reranker order with fused order, keeping the dense signal
                    ranked = rrf([cand, ids(reranked)], weights=[1.0, config.RERANK_WEIGHT])[:k]''')
print("patched OK")
