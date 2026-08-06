"""Tests for uplift metrics and uplift score construction (numpy only)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teum.metrics.uplift_metrics import (
    UpliftEvaluator,
    auuc,
    auqc,
    compute_uplift_scores,
    uplift_at_k,
)


def _synthetic_ranking(n=4000, seed=0):
    """Samples whose true uplift is known and equal to the score."""
    rng = np.random.default_rng(seed)
    true_uplift = rng.uniform(-0.2, 0.4, size=n)
    treatment = rng.binomial(1, 0.5, size=n)
    base = 0.4
    p = np.clip(base + true_uplift * treatment, 0.0, 1.0)
    outcome = rng.binomial(1, p)
    return outcome, true_uplift, treatment


def test_perfect_ranking_beats_random():
    outcome, true_uplift, treatment = _synthetic_ranking()
    rng = np.random.default_rng(1)
    random_scores = rng.normal(size=len(outcome))

    assert auuc(outcome, true_uplift, treatment) > auuc(outcome, random_scores, treatment)
    assert auqc(outcome, true_uplift, treatment) > auqc(outcome, random_scores, treatment)
    assert (uplift_at_k(outcome, true_uplift, treatment, k=30)
            > uplift_at_k(outcome, random_scores, treatment, k=30))


def test_reversed_ranking_is_negative():
    outcome, true_uplift, treatment = _synthetic_ranking()
    assert auuc(outcome, -true_uplift, treatment) < 0


def test_evaluator_reports_all_metrics():
    outcome, true_uplift, treatment = _synthetic_ranking()
    metrics = UpliftEvaluator(k=30).evaluate(outcome, true_uplift, treatment)
    assert {"auuc", "auqc", "uplift_at_30", "uplift_at_k"} <= set(metrics)
    assert metrics["uplift_at_30"] == metrics["uplift_at_k"]
    assert all(np.isfinite(v) for v in metrics.values())


def test_prob_mode_matches_potential_outcome_definition():
    logit_y00 = np.array([0.0, 2.0])
    logit_y01 = np.array([0.0, 2.0])
    tau_0 = np.array([1.0, 1.0])
    tau_1 = np.array([1.0, 1.0])

    scores = compute_uplift_scores(logit_y00, logit_y01, tau_0, tau_1, mode="prob")
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    expected = sigmoid(logit_y00 + tau_0) - sigmoid(logit_y00)

    np.testing.assert_allclose(scores, expected, rtol=1e-9)
    # The same logit delta is worth less uplift for an already-likely player,
    # which is exactly what the logit-space score cannot express.
    assert scores[0] > scores[1]


def test_logit_mode_averages_taus():
    scores = compute_uplift_scores([0.0], [0.0], [1.0], [3.0], mode="logit")
    np.testing.assert_allclose(scores, [2.0])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="uplift_score_mode"):
        compute_uplift_scores([0.0], [0.0], [0.0], [0.0], mode="nope")
