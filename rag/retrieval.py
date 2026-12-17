"""BM25 + dense + hybrid (RRF) + cross-encoder reranking. Modes are switchable so Ch. 7 metrics can compare them."""
import json
import re

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from . import config, ollama_client

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_w", "hybrid_w_rerank")


_STEM = snowballstemmer.stemmer("english")
STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
             "be", "been", "am", "do", "does", "did", "i", "me", "my", "we", "you", "your", "it", "its", "this",
             "that", "at", "by", "as", "from", "can", "will", "if", "who", "what", "when", "where", "how",
             "much", "many", "get", "have", "has"}


def tokenize(text):
    """Lowercase, drop question/stop words, stem ('bonuses' -> 'bonus'). Falls back to all words if nothing is left."""
    words = re.findall(r"\w+", text.lower())
    kept = [w for w in words if w not in STOPWORDS] or words
    return _STEM.stemWords(kept)


def rrf(rankings, k=config.RRF_K, weights=None):
    """Reciprocal rank fusion (Cormack et al. 2009). rankings: lists of ids, best first."""
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for w, ranking in zip(weights, rankings):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    _shared_reranker = None

    def __init__(self, index_dir=config.INDEX_DIR):
        lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [json.loads(line) for line in lines if line.strip()]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.emb = np.load(index_dir / "embeddings.npy")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._reranker = Retriever._shared_reranker
        self.last_candidates = {}

    def _bm25(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i]["chunk_id"], float(scores[i])) for i in idx]

    def _dense(self, query, k):
        q = np.array(ollama_client.embed(["search_query: " + query])[0], dtype=np.float32)
        q /= np.linalg.norm(q)
        sims = self.emb @ q
        idx = np.argsort(-sims)[:k]
        return [(self.chunks[i]["chunk_id"], float(sims[i])) for i in idx]

    def _rerank(self, query, chunk_ids, k):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(config.RERANK_MODEL, device=config.RERANK_DEVICE)
            # Workaround: transformers 5 loader leaves weights in memory that
            # produce NaN in Linear layers on macOS CPU. Copy into fresh memory.
            for p in self._reranker.model.parameters():
                p.data = p.data.clone().contiguous()
            for b in self._reranker.model.buffers():
                b.data = b.data.clone().contiguous()
            Retriever._shared_reranker = self._reranker
        scores = np.asarray(
            self._reranker.predict([(query, self.by_id[c]["text"]) for c in chunk_ids]),
            dtype=np.float32,
        )
        if not np.isfinite(scores).all():
            raise RuntimeError("Reranker returned NaN/inf scores.")
        order = np.argsort(-scores)[:k]
        return [(chunk_ids[i], float(scores[i])) for i in order]

    def search(self, query, mode="hybrid_rerank", k=config.FINAL_K):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = config.FIRST_STAGE_K
        self.last_candidates = {}
        if mode == "bm25":
            ranked = self._bm25(query, k)
        elif mode == "dense":
            ranked = self._dense(query, k)
        else:
            b, d = self._bm25(query, n), self._dense(query, n)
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
                    ranked = rrf([cand, ids(reranked)], weights=[1.0, config.RERANK_WEIGHT])[:k]
        return [{**self.by_id[c], "score": s} for c, s in ranked]
