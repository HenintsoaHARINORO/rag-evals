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
    cites = set(out["citations"])
    inline = {int(m) for m in re.findall(r"\[(\d+)\]", out["answer"])}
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


def answer(question, chunks, model=None):
    prompt = load_prompt().replace("{context}", format_context(chunks)).replace("{question}", question)
    raw = ollama_client.chat_json([{"role": "user", "content": prompt}], SCHEMA, model)
    try:
        out = json.loads(raw)
        out.setdefault("citations", [])
        errors = check_citations(out, len(chunks))
    except (json.JSONDecodeError, KeyError, TypeError):
        out, errors = {"answerable": False, "answer": raw, "citations": []}, ["invalid_json"]
    out["citation_errors"] = errors
    return out
