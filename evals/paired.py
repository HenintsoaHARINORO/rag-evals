"""Paired bootstrap on per-question scores: is a difference real, or one lucky question?

  python -m evals.paired before after --mode bm25                      # same mode, two runs: after - before
  python -m evals.paired after --modes dense hybrid_w_rerank           # two modes, one run: second - first
  python -m evals.paired before after --mode hybrid_w_rerank --types manual --metric mrr@5

Prints the mean difference with a 95% bootstrap interval over questions (paired by id) and how many
questions got better / worse / stayed the same. If the interval contains 0, treat it as a tie.
Uses evals/results/<tag>_per_question.jsonl written by run_eval.
"""
import argparse
import json

import numpy as np

from .dataset import EVAL_DIR


def scores(tag, mode, metric, types):
    path = EVAL_DIR / "results" / f"{tag}_per_question.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r[metric] for r in rows if r["mode"] == mode and (not types or r["type"] in types)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+", help="one tag (with --modes) or two tags (with --mode)")
    ap.add_argument("--mode")
    ap.add_argument("--modes", nargs=2)
    ap.add_argument("--metric", default="ndcg@5")
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    if len(a.tags) == 2 and a.mode:
        base, new = (a.tags[0], a.mode), (a.tags[1], a.mode)
    elif len(a.tags) == 1 and a.modes:
        base, new = (a.tags[0], a.modes[0]), (a.tags[0], a.modes[1])
    else:
        raise SystemExit("use: TAG_BASE TAG_NEW --mode M   or   TAG --modes BASE_MODE NEW_MODE")
    A, B = scores(*base, a.metric, a.types), scores(*new, a.metric, a.types)
    ids = sorted(set(A) & set(B))
    d = np.array([B[i] - A[i] for i in ids])
    rng = np.random.default_rng(0)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    print(f"{a.metric}  base={base[0]}/{base[1]}  new={new[0]}/{new[1]}  (n={len(d)} paired questions)")
    print(f"mean base {np.mean([A[i] for i in ids]):.3f} -> new {np.mean([B[i] for i in ids]):.3f}   diff {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"better {int((d > 1e-9).sum())} | worse {int((d < -1e-9).sum())} | same {int((abs(d) <= 1e-9).sum())}")
    print("=> " + ("real difference" if lo > 0 or hi < 0 else "can't tell apart from noise (interval includes 0)"))


if __name__ == "__main__":
    main()