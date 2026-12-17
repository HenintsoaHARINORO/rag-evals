"""Run the full RAG pipeline (retrieve -> generate) on every eval question and save traces.

  python -m evals.gen_run --tag gen1                  # hybrid_w_rerank, k=5
  python -m evals.gen_run --tag gen1 --mode dense

  # more labelable answers, including some likely Fails (several configs can share one tag):
  python -m evals.gen_run --tag gen1 --include-unanswerable                       # adds u01.. (ids unchanged)
  python -m evals.gen_run --tag gen1 --mode bm25 --k 2 --variant bm25k2 \
      --include-unanswerable --types manual unanswerable                          # ids become d001@bm25k2 ...

Output: evals/results/gen_<tag>.jsonl (one JSON per question). Resumable: re-running with
the same tag + variant skips ids that are already saved. Chunk TEXT is stored in each record, so the
trace stays valid even if you re-chunk / rebuild the index later.

--variant NAME appends "@NAME" to every id, so several configurations share one results/labels file
without id collisions. Train/dev/test splits ignore the suffix (a question stays in one split).

Each record carries two retrieval flags so you can build the retrieval x generation 2x2 table:
  retrieval_complete : every required piece of gold evidence is inside the retrieved chunks
  retrieval_any      : at least one required piece is inside the retrieved chunks
A "required piece" = one ungrouped span, or one whole `group` (any span of a group satisfies it).
Unanswerable questions have no gold, so both flags are null for them.
"""
import argparse
import json
import time

from rag import config, ollama_client
from rag.generate import answer
from rag.retrieval import Retriever

from .dataset import EVAL_DIR, load_dataset, load_jsonl
from .metrics import covers

OUT_DIR = EVAL_DIR / "results"


def evidence_units(gold):
    """Split gold spans into required units: each ungrouped span alone, each group as one any-of unit."""
    units, groups = [], {}
    for s in gold:
        g = s.get("group")
        if g is None:
            units.append([s])
        else:
            groups.setdefault(g, []).append(s)
    return units + list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", default="hybrid_w_rerank")
    ap.add_argument("--k", type=int, default=config.FINAL_K)
    ap.add_argument("--variant", default="", help="id suffix for this configuration, e.g. bm25k2")
    ap.add_argument("--include-unanswerable", action="store_true", help="also run evals/unanswerable_qa.jsonl")
    ap.add_argument("--types", nargs="+", help="only these question types (basic distractor manual unanswerable)")
    a = ap.parse_args()

    retriever = Retriever()
    qa = load_dataset(retriever.chunks, a.types)
    if a.include_unanswerable:
        qa += [q for q in load_jsonl(EVAL_DIR / "unanswerable_qa.jsonl") if not a.types or q["type"] in a.types]
    suffix = f"@{a.variant}" if a.variant else ""
    out_path = OUT_DIR / f"gen_{a.tag}.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(l)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [q for q in qa if q["id"] + suffix not in done]
    print(f"{len(qa)} questions, {len(qa) - len(todo)} already done, {len(todo)} to run (mode={a.mode}, k={a.k}, variant='{a.variant}')")

    digest = ollama_client.model_digest(config.GEN_MODEL)
    with out_path.open("a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            t0 = time.time()
            chunks = retriever.search(q["question"], mode=a.mode, k=a.k)
            t1 = time.time()
            out = answer(q["question"], chunks)
            t2 = time.time()

            units = evidence_units(q["gold"])
            found = [any(covers(c, s) for c in chunks for s in u) for u in units]
            rec = {
                "id": q["id"] + suffix,
                "base_id": q["id"],
                "variant": a.variant,
                "type": q["type"],
                "question": q["question"],
                "note": q.get("note", ""),
                "mode": a.mode,
                "k": a.k,
                "gen_model": config.GEN_MODEL,
                "gen_model_digest": digest,
                "prompt_version": config.PROMPT_VERSION,
                "chunks": [
                    {"chunk_id": c["chunk_id"], "source": c["source"], "page": c["page"],
                     "text": c["text"], "score": float(c["score"])}
                    for c in chunks
                ],
                "gold": q["gold"],
                "retrieval_complete": all(found) if units else None,
                "retrieval_any": any(found) if units else None,
                "output": out,
                "latency_s": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {rec['id']} complete={rec['retrieval_complete']} "
                  f"answerable={out['answerable']} cite_errors={out['citation_errors']}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()