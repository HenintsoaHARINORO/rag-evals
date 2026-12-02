"""Chunk size x overlap grid search (Table 7-1 style). Sizes are in WORDS (your chunker counts words).

  python -m evals.grid
  python -m evals.grid --sizes 100 200 400 --overlap-fracs 0 0.25 0.5 --k 5

Each config is built into evals/results/grid_indexes/<size>_<overlap>/ (resumable; the
production index in data/index is never touched). Gold labels are evidence spans, so the
same questions are valid for every config.
"""
import argparse
import json
from pathlib import Path

from rag import config
from rag.ingest import build_index
from rag.retrieval import MODES, Retriever

from .dataset import load_dataset
from .metrics import uncoverable
from .run_eval import RESULTS, evaluate, format_table, install_embed_cache, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[100, 200, 400])  # ~128/256/512 tokens
    ap.add_argument("--overlap-fracs", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--tag", default="grid")
    a = ap.parse_args()

    install_embed_cache()
    all_rows = []
    for size in a.sizes:
        for frac in a.overlap_fracs:
            ov = int(size * frac)
            d = RESULTS / "grid_indexes" / f"{size}_{ov}"
            meta = d / "meta.json"
            if not (meta.exists() and json.loads(meta.read_text())["chunk_words"] == size
                    and json.loads(meta.read_text())["overlap"] == ov):
                print(f"building index size={size} overlap={ov} ...")
                build_index(config.CORPUS_DIR, d, size, ov)
            retr = Retriever(Path(d))
            qa = load_dataset(retr.chunks, a.types) if not all_rows else qa  # validate once
            bad = uncoverable(retr.chunks, qa)
            rows, _ = evaluate(retr, qa, a.modes, (a.k,))
            for r in rows:
                all_rows.append({"chunk_words": size, "overlap": ov, "n_chunks": len(retr.chunks),
                                 "uncoverable_q": len(bad), **r})
            print(f"done size={size} overlap={ov}: {len(retr.chunks)} chunks, {len(bad)} uncoverable questions")

    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / f"{a.tag}.csv", all_rows)
    k = a.k
    for group in dict.fromkeys(r["group"] for r in all_rows):
        print(f"\n== group: {group} (k={k}), sorted by ndcg@{k} ==")
        print(f"{'size':>5}{'ovlp':>6}{'chunks':>7}{'unc':>5}  {'mode':<15}{'n':>4}  hit  recall   mrr   ndcg")
        for r in sorted((r for r in all_rows if r["group"] == group), key=lambda r: (r["mode"], -r[f"ndcg@{k}"])):
            print(f"{r['chunk_words']:>5}{r['overlap']:>6}{r['n_chunks']:>7}{r['uncoverable_q']:>5}  {r['mode']:<15}{r['n']:>4}"
                  f"  {r[f'hit@{k}']:.2f}  {r[f'recall@{k}']:.2f}  {r[f'mrr@{k}']:.2f}  {r[f'ndcg@{k}']:.2f}")
    print(f"\nSaved to {RESULTS}/{a.tag}.csv")


if __name__ == "__main__":
    main()
