"""Offline tests: no Ollama, no model downloads (embeddings are faked)."""
import re
import zlib

import fitz
import pytest

from rag import generate, ingest, ollama_client, retrieval
from rag.retrieval import Retriever, rrf


def fake_embed(texts, model=None, batch=32, task=None, provider=None, output_dimensionality=None):
    # provider-agnostic fake: deterministic bag-of-words vector (includes task prefix effect via text)
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"\w+", t.lower()):
            v[zlib.crc32(w.encode()) % 64] += 1.0
        out.append(v)
    return out


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_textbox(fitz.Rect(72, 72, 520, 760), text, fontsize=11)
    doc.save(path)


def test_rrf_rewards_agreement():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] > fused["c"] and fused["b"] > fused["d"]
    assert rrf([["x"], ["x"]])[0][0] == "x"


def test_chunk_overlap_and_coverage():
    words = [f"w{i}" for i in range(50)]
    chunks = list(ingest.chunk_words(" ".join(words), 20, 10))
    assert chunks[0].split()[10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "w49"


def test_check_citations():
    ok = {"answerable": True, "answer": "Cover is 2 years [1].", "citations": [1]}
    assert generate.check_citations(ok, 3) == []
    bad = {"answerable": True, "answer": "X [4].", "citations": []}
    errs = generate.check_citations(bad, 3)
    assert "invalid_citation_id:4" in errs and "answerable_without_citations" in errs
    refusal = {"answerable": False, "answer": "Not found.", "citations": [1]}
    assert "citations_on_refusal" in generate.check_citations(refusal, 3)


def test_end_to_end_retrieval_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(ollama_client, "embed", fake_embed)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    make_pdf(corpus / "policy.pdf", [
        "The death benefit is paid to the named beneficiary within thirty days of the claim.",
        "Premiums are payable monthly by direct debit and a grace period of fifteen days applies.",
        "The company registered office is located in Springfield and its auditors are appointed yearly.",
        "Investment funds are valued daily and unit prices are published on the website.",
        "Customers may lodge a complaint by email and receive a reply within ten working days.",
    ])
    index = tmp_path / "index"
    chunks, empty = ingest.build_index(corpus, index, size=50, overlap=10)
    assert len(chunks) == 5 and not empty and chunks[1]["page"] == 2

    r = Retriever(index)
    q = "grace period for premiums"
    for mode in ("bm25", "dense", "hybrid"):
        assert r.search(q, mode, k=1)[0]["page"] == 2, mode

    monkeypatch.setattr(Retriever, "_rerank", lambda self, query, ids, k: [(i, 1.0) for i in ids[::-1]][:k])
    res = r.search(q, "hybrid_rerank", k=2)
    assert len(res) == 2

    with pytest.raises(ValueError):
        r.search(q, "nope")


def test_check_citations_rejects_clause_numbers():
    bad = {"answerable": True, "answer": "Managers hold a meeting [3.1].", "citations": [3.1]}
    errs = generate.check_citations(bad, 5)
    assert "non_integer_citation:3.1" in errs and "malformed_inline_citation:3.1" in errs
    flagged = generate.check_citations({"answerable": True, "answer": "A [2].", "citations": [True]}, 3)
    assert "non_integer_citation:True" in flagged
    fine = {"answerable": True, "answer": "A [1][2] and B [2, 3].", "citations": [1, 2, 3]}
    assert generate.check_citations(fine, 3) == []

def test_normalize_refusal_strips_citations_and_markers():
    out = {"answerable": False, "answer": "Not stated per month, only per year [2][3].", "citations": [2]}
    assert generate.normalize_refusal(out) is True
    assert out["citations"] == [] and "[" not in out["answer"]
    assert generate.check_citations(out, 5) == []

def test_normalize_refusal_leaves_answers_alone():
    out = {"answerable": True, "answer": "22 days [1].", "citations": [1]}
    assert generate.normalize_refusal(out) is False
    assert out["answer"] == "22 days [1]." and out["citations"] == [1]