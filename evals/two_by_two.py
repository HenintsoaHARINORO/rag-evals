"""Retrieval x generation 2x2 for a gen run (book Ch. 7, step 4). Needs no labels; uses them if present.

  python -m evals.two_by_two --tag gen1

Rows: did retrieval put ALL required gold evidence in the chunks (retrieval_complete)?
Cols: did the generator answer (answerable=True) or refuse (answerable=False)?
Cells also show how many answers are labeled 'correct' (gen_label --criterion correct), if you did that.
Unanswerable questions are listed apart: refusing is the right outcome there, answering is a red flag.
Reading it: complete+refused = generator problem; incomplete+refused = retrieval problem (honest refusal);
incomplete+answered = answered without full evidence (check it for hallucination or lucky guesses).
"""
import argparse

from .gen_common import load_labels, read_rows, results_path


def cell(rs, labels):
    n = len(rs)
    lab = [labels[r["id"]]["correct"] for r in rs if "correct" in labels.get(r["id"], {})]
    return f"{n}" + (f" ({sum(lab)}/{len(lab)} correct)" if lab else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gen1")
    a = ap.parse_args()
    recs = [r for r in read_rows(results_path(a.tag)) if r.get("output")]
    labels = load_labels(a.tag)
    for v in sorted({r.get("variant", "") for r in recs}):
        rs = [r for r in recs if r.get("variant", "") == v]
        ans = [r for r in rs if r["type"] != "unanswerable"]
        un = [r for r in rs if r["type"] == "unanswerable"]
        print(f"\n=== variant '{v or 'default'}'  mode={rs[0]['mode']} k={rs[0]['k']} ===")
        if ans:
            print(f"{len(ans)} answerable questions\n{'':<24}{'answered':>22}{'refused':>22}")
            for name, flag in (("retrieval complete", True), ("retrieval incomplete", False)):
                row = [r for r in ans if bool(r["retrieval_complete"]) is flag]
                print(f"{name:<24}{cell([r for r in row if r['output']['answerable']], labels):>22}"
                      f"{cell([r for r in row if not r['output']['answerable']], labels):>22}")
        if un:
            bad = [r["id"] for r in un if r["output"]["answerable"]]
            print(f"{len(un)} unanswerable questions: refused {len(un) - len(bad)}, answered {len(bad)} {bad if bad else ''}")


if __name__ == "__main__":
    main()