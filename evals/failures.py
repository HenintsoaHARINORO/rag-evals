"""Show which questions each mode misses or ranks late, and where one mode lost what another found.

  python -m evals.failures baseline            # all modes, k=5
  python -m evals.failures baseline --k 3
"""
import argparse
import json

from .dataset import EVAL_DIR, FILES, load_jsonl


def first_hit(covered, k):
    for r, c in enumerate(covered[:k], 1):
        if c:
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    qs = {q["id"]: q for f in FILES if (EVAL_DIR / f).exists() for q in load_jsonl(EVAL_DIR / f)}
    rows = [json.loads(l) for l in (EVAL_DIR / "results" / f"{a.tag}_per_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_mode = {}
    for r in rows:
        by_mode.setdefault(r["mode"], {})[r["id"]] = first_hit(r["covered"], a.k)
    for mode, d in by_mode.items():
        miss = [i for i, h in d.items() if h is None]
        late = [i for i, h in d.items() if h and h > 1]
        print(f"\\n=== {mode}: {len(miss)} misses, {len(late)} found below rank 1 (k={a.k}) ===")
        for i in miss:
            print(f"  MISS  {i}: {qs[i]['question']}")
    if "dense" in by_mode:
        for mode in by_mode:
            if mode == "dense":
                continue
            lost = [i for i, h in by_mode["dense"].items() if h and by_mode[mode][i] is None]
            print(f"\\ndense found but {mode} missed ({len(lost)}):")
            for i in lost:
                print(f"  {i}: {qs[i]['question']}")


if __name__ == "__main__":
    main()