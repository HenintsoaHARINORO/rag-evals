# rag-evals

A local RAG pipeline (PyMuPDF → page-aware chunks → BM25 + dense + RRF + cross-encoder rerank, via Ollama)
with an evaluation harness built from *Evals for AI Engineers*: synthetic and hand-written QA,
retrieval metrics, a chunking grid search, and an LLM judge for generation.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# embeddings: gemini-embedding-2 (default). set a key in .env or the environment:
#   GEMINI_API_KEY=...   (or GEMINI_KEY / GOOGLE_API_KEY)
# generation/judge still use Ollama (see rag/config.py):
ollama pull <GEN_MODEL> <JUDGE_MODEL>

# put your own PDFs in data/corpus/ (not tracked), then:
python -m rag.ingest                    # builds data/idx_200_ctx_gemini768/ (default)
python -m evals.gen_qa                  # synthetic basic + distractor questions
python -m evals.run_eval --tag baseline # 4 modes x hit/recall/MRR/NDCG
python -m evals.failures baseline       # which questions each mode misses
python -m evals.grid --budget-words 1000
```

To use the previous local Ollama embeddings instead, set `EMBED_PROVIDER="ollama"` and
`EMBED_MODEL="nomic-embed-text:latest"` in `rag/config.py` (and pull `nomic-embed-text`), then rebuild the index.

## Retrieval metrics

Modes: `bm25`, `dense`, `hybrid` (RRF), `hybrid_rerank`.

Gold labels are **evidence spans** (`source, page, verbatim text`), not chunk ids, so the same
questions stay valid when the grid search re-chunks the corpus. A chunk covers a span when it is on
the same page and contains at least half of the span's word 3-grams. Spans that share a `group`
are alternatives (same answer stated in several places); other spans are all required.

- `hit@k`: any top-k chunk covers any group
- `recall@k`: fraction of groups covered
- `mrr@k`: reciprocal rank of the first covering chunk
- `ndcg@k`: novelty-aware (repeated evidence earns no extra gain), capped at 1

## Data

No corpus, index, traces or eval sets are committed. Question files hold verbatim excerpts of the
source documents, so keep them local. Format of `evals/manual_qa.jsonl` is described in
`evals/dataset.py`.

## Results

Paste an aggregate table from `evals.run_eval` here (aggregates only, no per-question output).

## Roadmap

- [x] Retrieval evaluation (Ch. 7)
- [ ] CI: unit tests + smoke eval on a small public sample corpus
- [ ] Generation evaluation with an LLM judge
