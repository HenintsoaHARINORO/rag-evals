"""Load synthetic_qa.jsonl + manual_qa.jsonl and validate gold spans.

Item schema (one JSON per line; lines starting with '#' are ignored):
  {"id": "m01", "type": "manual", "question": "...",
   "gold": [{"source": "Dress Code & Grooming Policy Version 2.0 April 2025.pdf",
             "page": 2, "text": "verbatim excerpt copied from that page (15-40 words)"}]}

Helper to find where an answer lives (prints matching chunks from the current index):
  python -m evals.dataset find "probation period"
"""
import json
import sys
from pathlib import Path

from rag import config

from .metrics import covers, norm_tokens

EVAL_DIR = Path(__file__).resolve().parent
FILES = ("synthetic_qa.jsonl", "manual_qa.jsonl")


def load_jsonl(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(json.loads(line))
    return out


def load_dataset(chunks, types=None):
    qa, ids = [], set()
    for name in FILES:
        p = EVAL_DIR / name
        if p.exists():
            qa += load_jsonl(p)
    if types:
        qa = [q for q in qa if q["type"] in types]
    for q in qa:
        assert q["id"] not in ids, f"duplicate id {q['id']}"
        ids.add(q["id"])
        assert q.get("question") and q.get("gold"), f"{q['id']}: needs question + gold"
        for s in q["gold"]:
            assert {"source", "page", "text"} <= s.keys(), f"{q['id']}: bad gold span"
            if not any(covers(c, s) for c in chunks):
                print(f"WARNING {q['id']}: gold span not found in index "
                      f"({s['source']} p{s['page']}). Is the excerpt verbatim?")
    return qa


def _find(query):
    chunks = [json.loads(l) for l in (config.INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q = " ".join(norm_tokens(query))
    hits = [c for c in chunks if q in " ".join(norm_tokens(c["text"]))]
    for c in hits[:5]:
        print(f"\n[{c['source']} | page {c['page']} | {c['chunk_id']}]\n{c['text']}")
    print(f"\n{len(hits)} matching chunk(s)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "find":
        _find(sys.argv[2])
    else:
        print(__doc__)
