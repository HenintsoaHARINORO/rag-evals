"""Run the full RAG pipeline (retrieve -> generate) on every eval question and save traces.

  python -m evals.gen_run --tag gen1                  # hybrid_w_rerank, k=5
  python -m evals.gen_run --tag gen1 --mode dense

Output: evals/results/gen_<tag>.jsonl (one JSON per question). Resumable: re-running with
the same tag skips ids that are already saved. Chunk TEXT is stored in each record, so the
trace stays valid even if you re-chunk / rebuild the index later.

Each record carries two retrieval flags so you can build the retrieval x generation 2x2 table:
  retrieval_complete : every required piece of gold evidence is inside the retrieved chunks
  retrieval_any      : at least one required piece is inside the retrieved chunks
A "required piece" = one ungrouped span, or one whole `group` (any span of a group satisfies it).
"""
import argparse
import json
import time

from rag import config, ollama_client
from rag.generate import answer
from rag.retrieval import Retriever

from .dataset import EVAL_DIR, load_dataset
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
    a = ap.parse_args()

    retriever = Retriever()
    qa = load_dataset(retriever.chunks)
    out_path = OUT_DIR / f"gen_{a.tag}.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [q for q in qa if q["id"] not in done]
    print(f"{len(qa)} questions, {len(done)} already done, {len(todo)} to run (mode={a.mode}, k={a.k})")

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
                "id": q["id"],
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
                "retrieval_complete": all(found),
                "retrieval_any": any(found),
                "output": out,
                "latency_s": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {q['id']} complete={rec['retrieval_complete']} "
                  f"answerable={out['answerable']} cite_errors={out['citation_errors']}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
