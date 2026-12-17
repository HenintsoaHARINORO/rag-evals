"""Shared helpers for generation-eval labeling and judge validation.

Files (tag = the run name, e.g. gen1):
  evals/results/gen_<tag>.jsonl     generation outputs (gitignored)
  evals/gen_labels_<tag>.jsonl      your human labels (gitignored): {"id", "faithful": bool, "relevant": bool, "note"}
"""
import hashlib
import json
from pathlib import Path

from .dataset import EVAL_DIR

RESULTS = EVAL_DIR / "results"


def results_path(tag):
    return RESULTS / f"gen_{tag}.jsonl"


def labels_path(tag):
    return EVAL_DIR / f"gen_labels_{tag}.jsonl"


def read_rows(path):
    """JSONL reader: skips blank/comment lines and a truncated last line."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def load_labels(tag):
    p = labels_path(tag)
    return {r["id"]: r for r in read_rows(p)} if p.exists() else {}


def save_labels(tag, labels):
    labels_path(tag).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in labels.values()) + "\n", encoding="utf-8")


def format_context(chunks):
    """Numbered passages, same shape as the examples in the judge prompt."""
    return "\n\n".join(f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, 1))


def split_of(qid, seed=7):
    """Stable train/dev/test assignment per id (15% / 42.5% / 42.5%): new labels never move old ones."""
    base = str(qid).split("@")[0]   # variants of one question (d001@bm25k2) share a split
    u = int(hashlib.md5(f"{seed}:{base}".encode()).hexdigest(), 16) % 10_000 / 10_000
    return "train" if u < 0.15 else "dev" if u < 0.575 else "test"