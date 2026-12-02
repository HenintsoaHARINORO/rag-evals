"""Hand-label generation traces: error analysis + ground truth for validating the judge.

  python -m evals.gen_review gen1

For each unlabeled trace it shows the question, the retrieved chunks, the answer and the gold
evidence, then asks:
  faithful?  y = every claim is supported by the retrieved chunks, n = it is not
  relevant?  y = the answer addresses the question that was asked
  note       free text: WHAT went wrong (these notes become your failure-mode list)
Resumable. Labels are appended to evals/gen_labels_<tag>.jsonl.
"""
import json
import sys
import textwrap

from .dataset import EVAL_DIR


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def wrap(text, indent="    "):
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)


def ask(prompt, allowed):
    while True:
        v = input(prompt).strip().lower()
        if v in allowed:
            return v


def show(r):
    out = r["output"]
    print("\n" + "=" * 100)
    print(f"{r['id']} ({r['type']})   retrieval_complete={r['retrieval_complete']}   answerable={out['answerable']}")
    print(f"QUESTION: {r['question']}")
    if r.get("note"):
        print(f"(dataset note: {r['note']})")
    print("\nRETRIEVED CHUNKS:")
    for i, c in enumerate(r["chunks"], 1):
        print(f"  [{i}] {c['source']} p{c['page']}")
        print(wrap(c["text"]))
    print("\nGOLD EVIDENCE:")
    for s in r["gold"]:
        print(wrap(f"- ({s['source']}) {s['text']}", "  "))
    print(f"\nANSWER: {out['answer']}")
    print(f"citations={out['citations']}  citation_errors={out['citation_errors']}")


def main():
    tag = sys.argv[1]
    traces = load(EVAL_DIR / "results" / f"gen_{tag}.jsonl")
    label_path = EVAL_DIR / f"gen_labels_{tag}.jsonl"
    done = {l["id"] for l in load(label_path)}
    todo = [r for r in traces if r["id"] not in done]
    print(f"{len(traces)} traces, {len(done)} labeled, {len(todo)} left. (s = skip, q = quit)")
    for r in todo:
        show(r)
        faithful = ask("\nfaithful? [y/n/s/q] ", {"y", "n", "s", "q"})
        if faithful == "q":
            break
        if faithful == "s":
            continue
        relevant = ask("relevant? [y/n] ", {"y", "n"})
        note = input("note (what went wrong, or empty): ").strip()
        with label_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "faithful": faithful == "y",
                                "relevant": relevant == "y", "note": note}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
