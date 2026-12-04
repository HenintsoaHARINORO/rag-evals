"""Validate the faithfulness judge against your human labels (TPR/TNR), then estimate a corrected pass rate.

  python -m evals.gen_validate --tag gen1 --split train                 # list the pool for few-shot examples
  python -m evals.gen_validate --tag gen1 --split dev                   # iterate on the prompt; shows disagreements
  python -m evals.gen_validate --tag gen1 --split dev --repeats 5       # judge stability (label flips across runs)
  python -m evals.gen_validate --tag gen1 --split test --final          # ONCE, prompt frozen; metrics only
  python -m evals.gen_validate --tag gen1 --estimate                    # corrected pass rate on unlabeled answers

Splits are stable per id (15% train / 42.5% dev / 42.5% test). Few-shot examples in the judge prompt must
come from train only. The test split never prints disagreements, so you cannot tune on it by accident.
"""
import argparse
import hashlib
import json
import re
import sys

import numpy as np

from rag import config

from .gen_common import RESULTS, format_context, load_labels, read_rows, results_path, split_of
from .gen_qa import chat_json


def render(template, **vals):
    return re.sub(r"\{(context|question|answer)\}", lambda m: vals[m.group(1)], template)


class Judge:
    def __init__(self, tag, template, model, repeats):
        self.template, self.model, self.repeats = template, model, repeats
        self.temp = 0.0 if repeats == 1 else 0.5
        self.path = RESULTS / f"judge_cache_{tag}.jsonl"
        self.cache = {r["key"]: r for r in read_rows(self.path)} if self.path.exists() else {}

    def _one(self, rec, rep):
        key = hashlib.md5(f"{self.template}|{self.model}|{self.temp}|{rep}|{rec['id']}|{rec['output']['answer']}".encode()).hexdigest()
        if key not in self.cache:
            prompt = render(self.template, context=format_context(rec["chunks"]), question=rec["question"],
                            answer=rec["output"]["answer"])
            out = chat_json(self.model, prompt, self.temp)
            v = str((out or {}).get("verdict", "")).strip().lower()
            verdict = {"pass": 1, "fail": 0}.get(v)
            self.cache[key] = {"key": key, "verdict": verdict, "why": (out or {}).get("reasoning", "")}
            if verdict is not None:
                RESULTS.mkdir(exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(self.cache[key], ensure_ascii=False) + "\n")
        return self.cache[key]

    def predict(self, rec):
        rs = [self._one(rec, i) for i in range(self.repeats)]
        vs = [r["verdict"] for r in rs if r["verdict"] is not None]
        if not vs:
            return None, False, rs[0]["why"]
        return (1 if sum(vs) * 2 > len(vs) else 0), len(set(vs)) > 1, rs[0]["why"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def estimate_true_pass_rate(test_labels, test_preds, unlabeled_preds, B=2000, seed=0):
    """Rogan-Gladen correction + bootstrap CI over the test set (same procedure as the book's code)."""
    y, yh, u = (np.asarray(x, dtype=int) for x in (test_labels, test_preds, unlabeled_preds))
    P, F = y.sum(), len(y) - y.sum()
    tpr, tnr = ((y == 1) & (yh == 1)).sum() / P, ((y == 0) & (yh == 0)).sum() / F
    p_obs = u.mean()
    if tpr + tnr - 1 < 0.05:
        raise ValueError("Judge too close to random (TPR + TNR - 1 < 0.05); the correction is unreliable.")
    theta = float(np.clip((p_obs + tnr - 1) / (tpr + tnr - 1), 0, 1))
    rng, samples = np.random.default_rng(seed), []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        yb, pb = y[i], yh[i]
        Pb, Fb = yb.sum(), len(yb) - yb.sum()
        if Pb == 0 or Fb == 0:
            continue
        tp, tn = ((yb == 1) & (pb == 1)).sum() / Pb, ((yb == 0) & (pb == 0)).sum() / Fb
        if tp + tn - 1 < 0.05:
            continue
        samples.append(np.clip((p_obs + tn - 1) / (tp + tn - 1), 0, 1))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return theta, float(lo), float(hi), p_obs, tpr, tnr


def judged_rows(judge, recs, labels, key, split, seed):
    rows = []
    for r in recs:
        lab = labels.get(r["id"], {})
        if key not in lab or (split != "all" and split_of(r["id"], seed) != split):
            continue
        pred, flipped, why = judge.predict(r)
        rows.append({"id": r["id"], "human": int(lab[key]), "pred": pred, "flipped": flipped, "why": why,
                     "note": lab.get("note", ""), "rec": r})
    return rows


def report(rows, show_disagreements):
    ok = [r for r in rows if r["pred"] is not None]
    if len(ok) < len(rows):
        print(f"({len(rows) - len(ok)} judge calls failed and are excluded)")
    P, F = [r for r in ok if r["human"] == 1], [r for r in ok if r["human"] == 0]
    tp, tn = sum(r["pred"] == 1 for r in P), sum(r["pred"] == 0 for r in F)
    print(f"human Pass {len(P)} | human Fail {len(F)}")
    for name, k, n in (("TPR (judge Pass | human Pass)", tp, len(P)), ("TNR (judge Fail | human Fail)", tn, len(F))):
        if n:
            lo, hi = wilson(k, n)
            print(f"  {name} = {k}/{n} = {k / n:.2f}   95% CI [{lo:.2f}, {hi:.2f}]")
        else:
            print(f"  {name}: no examples; label some of that class")
    if len(P) < 30 or len(F) < 30:
        print("  NOTE: the book asks for ~30-50 of each class per split. Read the intervals as 'how unsure we are'.")
    flips = [r for r in ok if r["flipped"]]
    if flips:
        print(f"  unstable: the judge changed its verdict across repeats on {len(flips)}/{len(ok)} items: {[r['id'] for r in flips]}")
    if show_disagreements:
        bad = [r for r in ok if r["pred"] != r["human"]]
        print(f"\n{len(bad)} disagreement(s):")
        for r in bad:
            kind = "FALSE PASS (judge Pass, you Fail)" if r["pred"] == 1 else "FALSE FAIL (judge Fail, you Pass)"
            print(f"\n- {r['id']}  {kind}\n  Q: {r['rec']['question']}\n  A: {r['rec']['output']['answer']}"
                  f"\n  your note: {r['note'] or '-'}\n  judge: {r['why']}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gen1")
    ap.add_argument("--split", choices=["train", "dev", "test", "all"], default="dev")
    ap.add_argument("--final", action="store_true", help="required for the test split")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--label-key", default="faithful")
    ap.add_argument("--prompt", default=str(config.PROMPT_DIR / "judge_faithfulness_v0.txt"))
    ap.add_argument("--model", default=config.JUDGE_MODEL)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    recs = [r for r in read_rows(results_path(a.tag)) if r.get("output") and r["output"].get("answer")]
    labels = load_labels(a.tag)
    template = open(a.prompt, encoding="utf-8").read()
    judge = Judge(a.tag, template, a.model, a.repeats)

    if a.split == "train" and not a.estimate:
        print("TRAIN pool (few-shot candidates). Keep real contract text out of the committed prompt file.\n")
        for r in recs:
            if a.label_key in labels.get(r["id"], {}) and split_of(r["id"], a.seed) == "train":
                print(f"{r['id']}  human={'Pass' if labels[r['id']][a.label_key] else 'Fail'}  Q: {r['question']}\n    A: {r['output']['answer']}\n")
        return

    if a.estimate:
        rows = [r for r in judged_rows(judge, recs, labels, a.label_key, "test", a.seed) if r["pred"] is not None]
        if not any(r["human"] for r in rows) or all(r["human"] for r in rows):
            sys.exit("Need both Pass and Fail human labels in the test split first.")
        unl = [r for r in recs if a.label_key not in labels.get(r["id"], {})]
        preds = [p for p in (judge.predict(r)[0] for r in unl) if p is not None]
        theta, lo, hi, p_obs, tpr, tnr = estimate_true_pass_rate([r["human"] for r in rows], [r["pred"] for r in rows], preds)
        print(f"test split: TPR {tpr:.2f}  TNR {tnr:.2f}  (n={len(rows)})")
        print(f"unlabeled answers judged: {len(preds)}   raw judge pass rate: {p_obs:.2f}")
        print(f"corrected true pass rate: {theta:.2f}   95% CI [{lo:.2f}, {hi:.2f}]")
        return

    if a.split == "test" and not a.final:
        sys.exit("The test split is for ONE final measurement with a frozen prompt. Add --final when you are done iterating on dev.")
    rows = judged_rows(judge, recs, labels, a.label_key, a.split, a.seed)
    print(f"{a.split} split: {len(rows)} labeled items, judge model {a.model}, repeats {a.repeats}\n")
    report(rows, show_disagreements=(a.split != "test"))


if __name__ == "__main__":
    main()