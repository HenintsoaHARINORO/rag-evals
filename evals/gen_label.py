"""Fast, blind labeling: one criterion, one keypress. Resumable; the judge's verdict is never shown.

  python -m evals.gen_label --tag gen1 --risky-first      # first sessions: surface Fails quickly
  python -m evals.gen_label --tag gen1                    # later: random order for a representative set
  python -m evals.gen_label --tag gen1 --criterion relevant

Keys: p = Pass   f = Fail (+ optional one-line note)   a = show all chunks   s = skip   u = undo   q = quit

Default view shows the ANSWER first, then only the chunks it cites (press a for the rest).
--risky-first sorts answers with code-detectable red flags to the top (numbers not found in the
context, citation errors, incomplete retrieval, refusals). That biases WHICH answers you see, not the
judge validation: TPR and TNR are computed inside each class, so oversampling Fails is fine.
"""
import argparse
import random
import re
import sys
from collections import Counter

from .gen_common import load_labels, read_rows, results_path, save_labels

RUBRIC = {
    "faithful": ("PASS: every claim (numbers, names, conditions, permissions, quotes) is supported by the context.\n"
                 "      FAIL: any claim is unsupported, or distorted (dropped limit/condition, rule applied to the wrong\n"
                 "      thing, reversed permission), or quoted text is not in the context. Ignore style and completeness."),
    "relevant": ("PASS: the answer addresses what was asked (a correct 'not in the documents' also passes).\n"
                 "      FAIL: it answers a different question or misses the point. (Edit this rubric to match yours.)"),
}
NUM = re.compile(r"\d[\d,.]*\d|\d")


def unsupported_numbers(answer, chunks):
    ans = re.sub(r"\[\d+\]", " ", answer)
    ctx = " ".join(c["text"] for c in chunks).replace(",", "")
    return [n for n in NUM.findall(ans) if n.replace(",", "").rstrip(".") not in ctx]


def risk(rec):
    out = rec["output"]
    return (2 * bool(out.get("citation_errors")) + 2 * (rec.get("retrieval_complete") is False)
            + 3 * bool(unsupported_numbers(out["answer"], rec["chunks"])) + (out.get("answerable") is False)
            + 3 * (rec.get("type") == "unanswerable" and bool(out.get("answerable"))))   # answered what the corpus cannot


def getkey():
    try:
        import termios
        import tty
    except ImportError:
        return (input("> ").strip()[:1] or " ").lower()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if ch == "\x03":
        raise KeyboardInterrupt
    return ch.lower() or " "


def cited(rec):
    out, n = rec["output"], len(rec["chunks"])
    ids = {int(c) for c in out.get("citations", []) if str(c).isdigit()} | {int(x) for x in re.findall(r"\[(\d+)\]", out["answer"])}
    return sorted(i for i in ids if 1 <= i <= n)


def show(rec, pos, total, counts, criterion, all_chunks):
    idx = list(range(1, len(rec["chunks"]) + 1)) if all_chunks or not cited(rec) else cited(rec)
    print("\033[2J\033[H", end="")
    print(f"[{pos + 1}/{total}]  labeled so far: pass {counts[True]} | fail {counts[False]}   (aim ~30 of each)   criterion: {criterion}")
    print(f"RULE  {RUBRIC[criterion]}\n")
    print(f"QUESTION: {rec['question']}\n")
    print(f"ANSWER:   {rec['output']['answer']}\n")
    print("CONTEXT " + ("(all chunks)" if all_chunks else f"(cited chunks {idx}; press a for all)"))
    for k in idx:
        c = rec["chunks"][k - 1]
        print(f"\n[{k}] ({c['source']}, p{c['page']})\n{c['text']}")
    print("\n p=Pass  f=Fail  a=all chunks  s=skip  u=undo  q=quit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gen1")
    ap.add_argument("--criterion", default="faithful", choices=list(RUBRIC))
    ap.add_argument("--risky-first", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    recs = [r for r in read_rows(results_path(a.tag)) if r.get("output") and r["output"].get("answer")]
    labels = load_labels(a.tag)
    queue = [r for r in recs if a.criterion not in labels.get(r["id"], {})]
    random.Random(a.seed).shuffle(queue)
    if a.risky_first:
        queue.sort(key=lambda r: -risk(r))
    if a.limit:
        queue = queue[:a.limit]

    pos, show_all, history = 0, False, []
    try:
        while pos < len(queue):
            rec = queue[pos]
            counts = Counter(v[a.criterion] for v in labels.values() if a.criterion in v)
            show(rec, pos, len(queue), counts, a.criterion, show_all)
            k = getkey()
            if k == "q":
                break
            if k == "a":
                show_all = True
            elif k == "s":
                pos, show_all = pos + 1, False
            elif k == "u" and history:
                hpos, qid, prev = history.pop()
                if prev is None:
                    labels.pop(qid, None)
                else:
                    labels[qid] = prev
                save_labels(a.tag, labels)
                pos, show_all = hpos, False
            elif k in ("p", "f"):
                prev = dict(labels[rec["id"]]) if rec["id"] in labels else None
                entry = labels.setdefault(rec["id"], {"id": rec["id"]})
                entry[a.criterion] = (k == "p")
                if k == "f":
                    note = input("\nwhy? (optional, Enter to skip): ").strip()
                    if note:
                        entry["note"] = (entry.get("note", "") + " | " + note).strip(" |")
                history.append((pos, rec["id"], prev))
                save_labels(a.tag, labels)
                pos, show_all = pos + 1, False
    except KeyboardInterrupt:
        pass
    counts = Counter(v[a.criterion] for v in labels.values() if a.criterion in v)
    print(f"\nSaved. {a.criterion}: pass {counts[True]} | fail {counts[False]}")


if __name__ == "__main__":
    main()