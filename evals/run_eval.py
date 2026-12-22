"""Evaluate the four retrieval modes on the QA set.

  python -m evals.run_eval --tag baseline
  python -m evals.run_eval --tag manual_only --types manual

Writes evals/results/<tag>.csv (aggregates, all k) and <tag>_per_question.jsonl
(retrieved chunk ids + which gold spans each rank covered, for failure analysis).
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from rag import config, ollama_client
from rag.retrieval import MODES, Retriever

from .dataset import EVAL_DIR, load_dataset
from .metrics import coverage, n_groups, rank_metrics, uncoverable

RESULTS = EVAL_DIR / "results"


def install_embed_cache():
    """Query embeddings are identical across modes/configs; cache single-text embed calls."""
    orig, cache = ollama_client.embed, {}

    def cached(texts, *a, **kw):
        if len(texts) == 1:
            key = (texts[0], kw.get("task"), kw.get("model"), kw.get("provider"), kw.get("output_dimensionality"))
            if key not in cache:
                cache[key] = orig(texts, *a, **kw)
            return cache[key]
        return orig(texts, *a, **kw)

    ollama_client.embed = cached


def evaluate(retr, qa, modes=MODES, ks=(1, 3, 5)):
    kmax, per_q = max(ks), []
    for mode in modes:
        for q in qa:
            hits = retr.search(q["question"], mode=mode, k=kmax)
            covered = [coverage(h, q["gold"]) for h in hits]
            row = {"id": q["id"], "type": q["type"], "mode": mode,
                   "retrieved": [h["chunk_id"] for h in hits], "covered": [sorted(c) for c in covered]}
            for k in ks:
                row.update(rank_metrics(covered, n_groups(q["gold"]), k))
            per_q.append(row)
    keys = [f"{n}@{k}" for k in ks for n in ("hit", "recall", "mrr", "ndcg")]
    rows = []
    for mode in modes:
        rs = [r for r in per_q if r["mode"] == mode]
        groups = {"all": rs, **{t: [r for r in rs if r["type"] == t] for t in sorted({r["type"] for r in rs})}}
        for g, items in groups.items():
            rows.append({"mode": mode, "group": g, "n": len(items),
                         **{k: round(mean(r[k] for r in items), 4) for k in keys}})
    return rows, per_q


def format_table(rows, group, k):
    cols = [f"hit@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    out = [f"{'mode':<15}{'n':>4}  " + "  ".join(f"{c:>9}" for c in cols)]
    for r in rows:
        if r["group"] == group:
            out.append(f"{r['mode']:<15}{r['n']:>4}  " + "  ".join(f"{r[c]:>9.3f}" for c in cols))
    return "\n".join(out)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(config.INDEX_DIR))
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    ap.add_argument("--types", nargs="+", help="basic distractor manual")
    ap.add_argument("--tag", default="baseline")
    a = ap.parse_args()

    install_embed_cache()
    retr = Retriever(Path(a.index))
    qa = load_dataset(retr.chunks, a.types)
    bad = uncoverable(retr.chunks, qa)
    print(f"{len(qa)} questions, {len(retr.chunks)} chunks, {len(bad)} with a span no chunk covers {bad[:5]}")

    rows, per_q = evaluate(retr, qa, a.modes, tuple(a.ks))
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / f"{a.tag}.csv", rows)
    (RESULTS / f"{a.tag}_per_question.jsonl").write_text(
        "\n".join(json.dumps(r) for r in per_q) + "\n", encoding="utf-8")
    for g in dict.fromkeys(r["group"] for r in rows):
        print(f"\n== {g} (k={max(a.ks)}) ==\n{format_table(rows, g, max(a.ks))}")
    print(f"\nSaved to {RESULTS}/{a.tag}.csv")


if __name__ == "__main__":
    main()