"""Cited answer generation + code-based citation check (usable later as a guardrail and as a CI evaluator)."""
import json
import re

from . import config, ollama_client

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answerable", "answer", "citations"],
}


def load_prompt(version=config.PROMPT_VERSION):
    return (config.PROMPT_DIR / f"{version}.txt").read_text(encoding="utf-8")


def format_context(chunks):
    return "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, start=1)
    )


def check_citations(out, n_chunks):
    """Return a list of error codes (empty list = citations are structurally valid)."""
    errors = []
    cites = set()
    for c in out["citations"]:
        if isinstance(c, bool) or not isinstance(c, int):  # e.g. 3.1: a clause number, not a passage number
            errors.append(f"non_integer_citation:{c}")
        else:
            cites.add(c)
    inline = set()
    for token in re.findall(r"\[([\d.,\s]+)\]", out["answer"]):  # [1], [1][2] and [1, 2] are fine
        for part in (p.strip() for p in token.split(",")):
            if part.isdigit():
                inline.add(int(part))
            elif part:
                errors.append(f"malformed_inline_citation:{part}")
    for c in sorted(cites | inline):
        if not 1 <= c <= n_chunks:
            errors.append(f"invalid_citation_id:{c}")
    if out["answerable"] and not cites:
        errors.append("answerable_without_citations")
    if not out["answerable"] and cites:
        errors.append("citations_on_refusal")
    if inline - cites:
        errors.append("inline_not_in_citations")
    return errors

def normalize_refusal(out):
    """A refusal should carry no citations. Strip stray [n] markers and the citations list.
    Returns True if anything was changed, so the eval can still see it."""
    if out["answerable"]:
        return False
    cleaned = re.sub(r"\s*\[[\d.,\s]+\]", "", out["answer"])
    changed = bool(out["citations"]) or cleaned != out["answer"]
    out["answer"], out["citations"] = cleaned, []
    return changed

def answer(question, chunks, model=None):
    prompt = load_prompt().replace("{context}", format_context(chunks)).replace("{question}", question)
    raw = ollama_client.chat_json([{"role": "user", "content": prompt}], SCHEMA, model)
    try:
        out = json.loads(raw)
        out.setdefault("citations", [])
        out["refusal_normalized"] = normalize_refusal(out)
        errors = check_citations(out, len(chunks))
    except (json.JSONDecodeError, KeyError, TypeError):
        out, errors = {"answerable": False, "answer": raw, "citations": [], "refusal_normalized": False}, ["invalid_json"]
    out["citation_errors"] = errors
    return out
