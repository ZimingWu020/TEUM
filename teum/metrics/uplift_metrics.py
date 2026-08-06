"""Uplift modeling evaluation metrics."""

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def compute_uplift_scores(logit_y00, logit_y01, tau_0, tau_1, mode="prob"):
    """Combine the four head outputs into a single uplift score per sample.

    The heads work in logit space (``Y_1,0 = sigmoid(logit_y00 + tau_0)``), so
    ``tau`` is a logit delta rather than the ITE of Section 3, which is a
    difference of potential outcomes.  Mode ``"prob"`` converts back to
    probability space before averaging the two teammate-treatment branches and
    is therefore the estimand the paper defines; the other modes are provided
    for ablation and diagnostics.

    Args:
        logit_y00: Base outcome logits for (t=0, t_team=0), shape (n,) or (n, 1).
        logit_y01: Base outcome logits for (t=0, t_team=1), shape (n,) or (n, 1).
        tau_0: Uplift logit delta when t_team=0, same shape.
        tau_1: Uplift logit delta when t_team=1, same shape.
        mode: One of ``"prob"``, ``"logit"``, ``"tau0"``, ``"tau1"``.

    Returns:
        Uplift scores of shape (n,).

    Raises:
        ValueError: If *mode* is unknown.
    """
    logit_y00 = np.asarray(logit_y00, dtype=np.float64).ravel()
    logit_y01 = np.asarray(logit_y01, dtype=np.float64).ravel()
    tau_0 = np.asarray(tau_0, dtype=np.float64).ravel()
    tau_1 = np.asarray(tau_1, dtype=np.float64).ravel()

    if mode == "prob":
        ite_0 = _sigmoid(logit_y00 + tau_0) - _sigmoid(logit_y00)
        ite_1 = _sigmoid(logit_y01 + tau_1) - _sigmoid(logit_y01)
        return 0.5 * (ite_0 + ite_1)
    if mode == "logit":
        return 0.5 * (tau_0 + tau_1)
    if mode == "tau0":
        return tau_0
    if mode == "tau1":
        return tau_1
    raise ValueError(
        f"Unknown uplift_score_mode {mode!r}; expected one of "
        f"'prob', 'logit', 'tau0', 'tau1'."
    )


def auuc(y_true, uplift_scores, treatment):
    """Area Under Uplift Curve.

    The curve plots the difference in response rate between the treated and
    control samples within the top-p%% of the ranking, for p = 1..100, and the
    reported value is its average (trapezoidal area divided by 100).  It is
    therefore in the same units as the outcome and can be negative for a
    ranking that is worse than random.

    Args:
        y_true: Ground truth outcomes, shape (n,).
        uplift_scores: Predicted uplift scores, shape (n,).
        treatment: Treatment indicators (0 or 1), shape (n,).

    Returns:
        AUUC value (float).
    """
    y_true = np.asarray(y_true).ravel()
    uplift_scores = np.asarray(uplift_scores).ravel()
    treatment = np.asarray(treatment).ravel()

    # Sort by uplift scores descending
    order = np.argsort(-uplift_scores)
    y_sorted = y_true[order]
    t_sorted = treatment[order]

    n = len(y_true)
    uplift_values = []

    for p in range(1, 101):
        cutoff = int(np.ceil(n * p / 100.0))
        y_slice = y_sorted[:cutoff]
        t_slice = t_sorted[:cutoff]

        treated_mask = t_slice == 1
        control_mask = t_slice == 0

        n_treated = np.sum(treated_mask)
        n_control = np.sum(control_mask)

        if n_treated == 0 or n_control == 0:
            # Skip this percentile if no treated or no control
            if len(uplift_values) > 0:
                uplift_values.append(uplift_values[-1])
            else:
                uplift_values.append(0.0)
            continue

        mean_treated = np.mean(y_slice[treated_mask])
        mean_control = np.mean(y_slice[control_mask])
        uplift_values.append(mean_treated - mean_control)

    # Trapezoidal integration normalized by 100
    uplift_values = np.array(uplift_values)
    area = np.trapz(uplift_values, dx=1.0) / 100.0

    return float(area)


def auqc(y_true, uplift_scores, treatment):
    """Area Under Qini Curve.

    The Qini value at the top-p%% is ``n_t1_y1 - n_t0_y1 * n_t1 / n_t0`` in
    outcome counts; the area under those 100 points is divided by the number of
    samples so that the metric is comparable across dataset sizes.

    Args:
        y_true: Ground truth outcomes, shape (n,).
        uplift_scores: Predicted uplift scores, shape (n,).
        treatment: Treatment indicators (0 or 1), shape (n,).

    Returns:
        AUQC value (float), normalized by total number of samples.
    """
    y_true = np.asarray(y_true).ravel()
    uplift_scores = np.asarray(uplift_scores).ravel()
    treatment = np.asarray(treatment).ravel()

    # Sort by uplift scores descending
    order = np.argsort(-uplift_scores)
    y_sorted = y_true[order]
    t_sorted = treatment[order]

    n = len(y_true)
    qini_values = []

    for p in range(1, 101):
        cutoff = int(np.ceil(n * p / 100.0))
        y_slice = y_sorted[:cutoff]
        t_slice = t_sorted[:cutoff]

        treated_mask = t_slice == 1
        control_mask = t_slice == 0

        n_t1 = np.sum(treated_mask)
        n_t0 = max(np.sum(control_mask), 1)

        # Number of positive outcomes in each group within the slice
        n_t1_y1 = np.sum(y_slice[treated_mask] == 1) if n_t1 > 0 else 0
        n_t0_y1 = np.sum(y_slice[control_mask] == 1) if np.sum(control_mask) > 0 else 0

        qini = n_t1_y1 - n_t0_y1 * n_t1 / n_t0
        qini_values.append(qini)

    # Trapezoidal integration normalized by n
    qini_values = np.array(qini_values, dtype=np.float64)
    area = np.trapz(qini_values, dx=1.0) / n

    return float(area)


def uplift_at_k(y_true, uplift_scores, treatment, k=30):
    """Uplift at top K percentile.

    Args:
        y_true: Ground truth outcomes, shape (n,).
        uplift_scores: Predicted uplift scores, shape (n,).
        treatment: Treatment indicators (0 or 1), shape (n,).
        k: Percentile (0-100) to evaluate, default 30.

    Returns:
        Uplift value (float) at the top k percentile.
    """
    y_true = np.asarray(y_true).ravel()
    uplift_scores = np.asarray(uplift_scores).ravel()
    treatment = np.asarray(treatment).ravel()

    # Sort by uplift scores descending
    order = np.argsort(-uplift_scores)
    y_sorted = y_true[order]
    t_sorted = treatment[order]

    n = len(y_true)
    cutoff = int(np.ceil(n * k / 100.0))

    y_slice = y_sorted[:cutoff]
    t_slice = t_sorted[:cutoff]

    treated_mask = t_slice == 1
    control_mask = t_slice == 0

    n_treated = np.sum(treated_mask)
    n_control = np.sum(control_mask)

    if n_treated == 0 or n_control == 0:
        return 0.0

    mean_treated = np.mean(y_slice[treated_mask])
    mean_control = np.mean(y_slice[control_mask])

    return float(mean_treated - mean_control)


class UpliftEvaluator:
    """Evaluator class that computes all uplift metrics."""

    def __init__(self, k=30):
        """Initialize evaluator.

        Args:
            k: Percentile for uplift_at_k metric, default 30.
        """
        self.k = k

    def evaluate(self, y_true, uplift_scores, treatment):
        """Compute all uplift metrics.

        Args:
            y_true: Ground truth outcomes, shape (n,).
            uplift_scores: Predicted uplift scores, shape (n,).
            treatment: Treatment indicators (0 or 1), shape (n,).

        Returns:
            Dictionary with keys: 'auuc', 'auqc', 'uplift_at_{k}' plus the
            alias 'uplift_at_k' so that configs can select the metric without
            hard-coding the percentile.
        """
        lift = uplift_at_k(y_true, uplift_scores, treatment, k=self.k)
        return {
            "auuc": auuc(y_true, uplift_scores, treatment),
            "auqc": auqc(y_true, uplift_scores, treatment),
            f"uplift_at_{self.k}": lift,
            "uplift_at_k": lift,
        }
