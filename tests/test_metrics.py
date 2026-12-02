"""Offline tests for evals.metrics (span matching, groups, ranking metrics). No Ollama, no corpus."""
import math

import pytest

from evals.metrics import containment, coverage, n_groups, rank_metrics, uncoverable


def chunk(text, source="a.pdf", page=1):
    return {"source": source, "page": page, "text": text}


SPAN = {"source": "a.pdf", "page": 1, "text": "the grace period is fifteen days"}


def test_containment():
    assert containment(SPAN["text"], "Note: the grace period is fifteen days, always.") == 1.0
    assert containment(SPAN["text"], "unrelated words entirely here now") == 0.0


def test_short_spans_match_as_exact_word_run():
    assert containment("Jane Smith", "signed by Jane Smith today") == 1.0   # < 3 words
    assert containment("Jane Smith", "Smith Jane") == 0.0


def test_coverage_requires_same_source_and_page():
    assert coverage(chunk(SPAN["text"]), [SPAN]) == {"s0"}
    assert coverage(chunk(SPAN["text"], page=2), [SPAN]) == set()
    assert coverage(chunk(SPAN["text"], source="b.pdf"), [SPAN]) == set()


def test_alternative_groups_count_once():
    alt = [dict(SPAN, group="g"), dict(SPAN, source="b.pdf", group="g")]
    assert n_groups(alt) == 1
    assert coverage(chunk(SPAN["text"], "b.pdf"), alt) == {"g"}
    assert n_groups([SPAN, dict(SPAN, text="payments are due monthly by debit")]) == 2


def test_rank_metrics_single_group():
    m = rank_metrics([set(), {"s0"}, set()], 1, 3)
    assert m["hit@3"] == 1.0 and m["recall@3"] == 1.0 and m["mrr@3"] == 0.5
    assert m["ndcg@3"] == pytest.approx(1 / math.log2(3))
    miss = rank_metrics([set(), set()], 1, 2)
    assert miss == {"hit@2": 0.0, "recall@2": 0.0, "mrr@2": 0.0, "ndcg@2": 0.0}


def test_repeated_evidence_earns_no_extra_gain():
    assert rank_metrics([{"s0"}, {"s0"}], 1, 2)["ndcg@2"] == 1.0


def test_multi_group_recall_and_ndcg_cap():
    assert rank_metrics([{"s0"}, set()], 2, 2)["recall@2"] == 0.5
    both_in_one_chunk = rank_metrics([{"s0", "s1"}], 2, 3)
    assert both_in_one_chunk["recall@3"] == 1.0 and both_in_one_chunk["ndcg@3"] == 1.0   # capped at 1


def test_uncoverable_respects_groups():
    required = [{"id": "q1", "gold": [SPAN, dict(SPAN, page=9)]}]        # page 9 missing, both required
    assert uncoverable([chunk(SPAN["text"])], required) == ["q1"]
    either = [{"id": "q2", "gold": [dict(SPAN, group="g"), dict(SPAN, page=9, group="g")]}]
    assert uncoverable([chunk(SPAN["text"])], either) == []