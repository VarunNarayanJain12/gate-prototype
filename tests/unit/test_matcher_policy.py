"""Matcher and decision policy checks (no models needed)."""
import numpy as np
import pytest

from app.core.face.matcher import GalleryMatcher, WorkerScore
from app.core.face.policy import DecisionPolicy, Thresholds

T = Thresholds(accept=0.50, review=0.35, min_margin=0.08)
POLICY = DecisionPolicy({"m": T}, "test-v1")


def ws(*scores):
    return [WorkerScore(i + 1, s, 3) for i, s in enumerate(scores)]


@pytest.mark.parametrize("scores, outcome, reason", [
    ((0.80, 0.20), "PASS", "MATCH"),                 # clear winner
    ((0.50, 0.20), "PASS", "MATCH"),                 # exactly at accept threshold
    ((0.80, 0.75), "REVIEW", "AMBIGUOUS"),           # two workers look alike
    ((0.80, 0.72), "PASS", "MATCH"),                 # margin exactly 0.08 is enough
    ((0.45, 0.10), "REVIEW", "LOW_CONFIDENCE"),      # between review and accept
    ((0.35, 0.10), "REVIEW", "LOW_CONFIDENCE"),      # exactly at review threshold
    ((0.349, 0.10), "DENY", "NO_MATCH"),             # just under review threshold
    ((0.10,), "DENY", "NO_MATCH"),                   # single worker, weak
    ((0.90,), "PASS", "MATCH"),                      # single worker: margin rule skipped
])
def test_decision_truth_table(scores, outcome, reason):
    d = POLICY.decide(ws(*scores), "m")
    assert (d.outcome, d.reason_code) == (outcome, reason)


def test_no_enrolled_workers_is_denied():
    d = POLICY.decide([], "m")
    assert (d.outcome, d.reason_code, d.worker_id) == ("DENY", "NO_ENROLLED_WORKERS", None)


def test_deny_never_names_a_worker_but_review_does():
    assert POLICY.decide(ws(0.2, 0.1), "m").worker_id is None
    assert POLICY.decide(ws(0.45, 0.1), "m").worker_id == 1


def test_unknown_model_and_bad_thresholds_fail_loudly():
    with pytest.raises(KeyError):
        POLICY.decide(ws(0.9), "other")
    with pytest.raises(ValueError):
        Thresholds(accept=0.3, review=0.5, min_margin=0.1)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_matcher_ranks_workers_and_aggregates():
    m = GalleryMatcher("max")
    ids = np.array([1, 1, 2])
    mat = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0.6, 0.8, 0])])
    m.load(ids, mat)
    top = m.match(_unit([1, 0, 0]))
    assert [w.worker_id for w in top] == [1, 2]
    assert top[0].score == pytest.approx(1.0) and top[0].n_templates == 2

    mean = GalleryMatcher("topk_mean", k=2)
    mean.load(ids, mat)
    # worker 1 templates score 1.0 and 0.0 -> mean 0.5; worker 2 has a single template (0.6)
    scores = {w.worker_id: w.score for w in mean.match(_unit([1, 0, 0]))}
    assert scores[1] == pytest.approx(0.5) and scores[2] == pytest.approx(0.6)


def test_empty_gallery_and_bad_aggregation():
    assert GalleryMatcher().match(_unit([1, 0])) == []
    with pytest.raises(ValueError):
        GalleryMatcher("median")
