"""Paired bootstrap comparison of two (tag:mode) runs on the same questions.

  python -m evals.compare baseline:dense baseline:hybrid_rerank --k 5
  python -m evals.compare baseline:hybrid_rerank weighted:hybrid_w_rerank --k 5

Per question group: mean of each run, mean difference (B - A), 95% bootstrap CI over
questions, and wins/losses (questions where B is better/worse than A).
A '*' means the CI excludes 0, i.e. the difference is unlikely to be noise on this question set.
"""
import argparse
import json
import random
from statistics import mean

from .dataset import EVAL_DIR


def load(spec):
    tag, mode = spec.split(":")
    path = EVAL_DIR / "results" / f"{tag}_per_question.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows if r["mode"] == mode}


def boot_ci(diffs, B=10000, seed=0):
    rng, n = random.Random(seed), len(diffs)
    means = sorted(mean(rng.choices(diffs, k=n)) for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--metrics", nargs="+", default=["hit", "ndcg"])
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    ids = sorted(set(A) & set(B))
    types = sorted({A[i]["type"] for i in ids})
    print(f"A = {x.a}   B = {x.b}   (diff = B - A, k={x.k})")
    for g in ["all"] + types:
        gi = [i for i in ids if g == "all" or A[i]["type"] == g]
        for m in x.metrics:
            key = f"{m}@{x.k}"
            d = [B[i][key] - A[i][key] for i in gi]
            lo, hi = boot_ci(d)
            wins, losses = sum(v > 0 for v in d), sum(v < 0 for v in d)
            star = "*" if lo > 0 or hi < 0 else " "
            print(f"{g:<11}{key:<8} n={len(gi):<3} A={mean(A[i][key] for i in gi):.3f} B={mean(B[i][key] for i in gi):.3f} "
                  f"diff={mean(d):+.3f} [{lo:+.3f},{hi:+.3f}]{star} wins={wins} losses={losses}")


if __name__ == "__main__":
    main()
