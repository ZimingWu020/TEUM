"""Loss functions for TEUM model training."""

import tensorflow as tf


_EPS = 1e-7
# Variance floor for the Gaussian approximations in kl_divergence_loss; keeps
# the divergence finite for embedding dimensions that are constant in a batch.
_VAR_FLOOR = 1e-6


def _assert_same_shape(a, b, name_a, name_b):
    """Fail loudly on a static shape mismatch instead of broadcasting silently.

    Keras' ``binary_crossentropy`` happily broadcasts ``(batch,)`` against
    ``(batch, 1)``, which produces a finite but meaningless scalar, so shapes
    are checked explicitly wherever labels meet predictions.
    """
    shape_a, shape_b = a.shape, b.shape
    if shape_a.rank is not None and shape_b.rank is not None:
        if shape_a.rank != shape_b.rank or any(
            da is not None and db is not None and da != db
            for da, db in zip(shape_a[1:], shape_b[1:])
        ):
            raise ValueError(
                f"{name_a} and {name_b} must have the same shape, got "
                f"{shape_a} vs {shape_b}."
            )


def _binary_crossentropy(y_true, probs):
    """Elementwise BCE on probabilities, clipped for numerical stability."""
    probs = tf.clip_by_value(probs, _EPS, 1.0 - _EPS)
    return -(y_true * tf.math.log(probs) + (1.0 - y_true) * tf.math.log(1.0 - probs))


def teammate_propensity_loss(e_team_pred, t_team_true):
    """L_ttp: Binary cross-entropy loss for teammate propensity prediction.

    Args:
        e_team_pred: Predicted teammate propensity scores, shape (batch, k-1, 1).
        t_team_true: True teammate treatment indicators, shape (batch, k-1, 1).

    Returns:
        Scalar loss averaged over batch and teammates.
    """
    t_team_true = tf.cast(t_team_true, e_team_pred.dtype)
    _assert_same_shape(e_team_pred, t_team_true, "e_team_pred", "t_team_true")
    return tf.reduce_mean(_binary_crossentropy(t_team_true, e_team_pred))


def player_propensity_loss(e_player_pred, t_true):
    """L_ptp: Binary cross-entropy loss for player propensity prediction.

    Args:
        e_player_pred: Predicted player propensity, shape (batch, 1), sigmoid output.
        t_true: True treatment indicator, shape (batch, 1).

    Returns:
        Scalar loss averaged over batch.
    """
    t_true = tf.cast(t_true, e_player_pred.dtype)
    _assert_same_shape(e_player_pred, t_true, "e_player_pred", "t_true")
    return tf.reduce_mean(_binary_crossentropy(t_true, e_player_pred))


def decoupled_team_effect_loss(y_true, logit_y00, logit_y01, tau_0, tau_1, t,
                               t_team, stop_gradient_base=True):
    """L_team: Decoupled team effect loss.

    Each sample contributes to exactly ONE term based on its (t, t_team) assignment:
        (0,0) -> sigmoid_cross_entropy(y, logit_y00)
        (0,1) -> sigmoid_cross_entropy(y, logit_y01)
        (1,0) -> sigmoid_cross_entropy(y, logit_y00 + tau_0)
        (1,1) -> sigmoid_cross_entropy(y, logit_y01 + tau_1)

    Args:
        y_true: Ground truth labels, shape (batch, 1).
        logit_y00: Base logit for (t=0, t_team=0), shape (batch, 1).
        logit_y01: Base logit for (t=0, t_team=1), shape (batch, 1).
        tau_0: Treatment effect when t_team=0, shape (batch, 1).
        tau_1: Treatment effect when t_team=1, shape (batch, 1).
        t: Player treatment indicator, shape (batch, 1).
        t_team: Teammate treatment indicator, shape (batch, 1).
        stop_gradient_base: If True, the treated branches do not backpropagate
            into the base outcome heads, so f_Y00 / f_Y01 are fit only on their
            own (t=0) samples and the tau heads carry the whole treated
            residual.  This keeps the two estimands decoupled.

    Returns:
        Scalar loss.
    """
    t = tf.cast(t, tf.float32)
    t_team = tf.cast(t_team, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    for name, tensor in (("logit_y00", logit_y00), ("logit_y01", logit_y01),
                         ("tau_0", tau_0), ("tau_1", tau_1),
                         ("t", t), ("t_team", t_team)):
        _assert_same_shape(y_true, tensor, "y_true", name)

    # Masks for each (t, t_team) combination
    mask_00 = (1.0 - t) * (1.0 - t_team)  # t=0, t_team=0
    mask_01 = (1.0 - t) * t_team           # t=0, t_team=1
    mask_10 = t * (1.0 - t_team)           # t=1, t_team=0
    mask_11 = t * t_team                   # t=1, t_team=1

    base_00 = tf.stop_gradient(logit_y00) if stop_gradient_base else logit_y00
    base_01 = tf.stop_gradient(logit_y01) if stop_gradient_base else logit_y01

    # Compute logits for each case
    logits_00 = logit_y00
    logits_01 = logit_y01
    logits_10 = base_00 + tau_0
    logits_11 = base_01 + tau_1

    # Compute per-sample losses
    loss_00 = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits_00)
    loss_01 = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits_01)
    loss_10 = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits_10)
    loss_11 = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits_11)

    # Apply masks and sum
    total_loss = (mask_00 * loss_00 + mask_01 * loss_01 +
                  mask_10 * loss_10 + mask_11 * loss_11)

    return tf.reduce_mean(total_loss)


def decoupled_team_effect_loss_gan(y_true, logit_y00_gen, logit_y01_gen,
                                   tau_0_gen, tau_1_gen, t, t_team,
                                   stop_gradient_base=True):
    """L_team_gan: Same as decoupled_team_effect_loss but for GAN-generated predictions.

    Args:
        y_true: Ground truth labels, shape (batch, 1).
        logit_y00_gen: Generator base logit for (t=0, t_team=0), shape (batch, 1).
        logit_y01_gen: Generator base logit for (t=0, t_team=1), shape (batch, 1).
        tau_0_gen: Generator treatment effect when t_team=0, shape (batch, 1).
        tau_1_gen: Generator treatment effect when t_team=1, shape (batch, 1).
        t: Player treatment indicator, shape (batch, 1).
        t_team: Teammate treatment indicator, shape (batch, 1).
        stop_gradient_base: See ``decoupled_team_effect_loss``.

    Returns:
        Scalar loss.
    """
    return decoupled_team_effect_loss(
        y_true, logit_y00_gen, logit_y01_gen, tau_0_gen, tau_1_gen, t, t_team,
        stop_gradient_base=stop_gradient_base,
    )


def adversarial_loss(disc_real, disc_fake):
    """Adversarial loss for GAN training.

    Args:
        disc_real: Discriminator output for real embeddings (logits), shape (batch, 1).
        disc_fake: Discriminator output for generated embeddings (logits), shape (batch, 1).

    Returns:
        Tuple of (d_loss, g_loss).
        d_loss = -mean(log(D(real))) - mean(log(1 - D(fake)))
        g_loss = -mean(log(D(fake)))  (non-saturating generator loss)
    """
    # Using sigmoid_cross_entropy_with_logits for numerical stability
    # d_loss: real should be classified as 1, fake should be classified as 0
    real_labels = tf.ones_like(disc_real)
    fake_labels = tf.zeros_like(disc_fake)

    d_loss_real = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=real_labels, logits=disc_real
    )
    d_loss_fake = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=fake_labels, logits=disc_fake
    )
    d_loss = tf.reduce_mean(d_loss_real) + tf.reduce_mean(d_loss_fake)

    # g_loss: generator wants fake to be classified as 1 (non-saturating)
    g_loss = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.ones_like(disc_fake), logits=disc_fake
        )
    )

    return d_loss, g_loss


def kl_divergence_loss(x_fused_real, x_fused_gen):
    """L_KL: KL divergence between the generated and real embedding distributions.

    Both distributions are approximated over the mini-batch by a diagonal
    Gaussian and compared per dimension:

        KL(P_G || P_data)
            = 0.5 * mean_d [ log(var_p/var_q) + (var_q + (mu_q-mu_p)^2)/var_p - 1 ]

    The divergence is taken over the generator distribution so that the
    quadratic term is normalised by the (frozen, well-conditioned) variance of
    the teacher embeddings.  The opposite direction divides by the generator
    variance, which collapses towards zero whenever a relu unit dies and makes
    the term explode.  Averaging rather than summing over the D dimensions
    keeps the loss on a comparable scale to the adversarial and outcome terms.

    Args:
        x_fused_real: Fused embedding from the frozen team effect module,
            shape (batch, D).
        x_fused_gen: Generated embedding, shape (batch, D).

    Returns:
        Scalar KL divergence.
    """
    _assert_same_shape(x_fused_real, x_fused_gen, "x_fused_real", "x_fused_gen")
    mu_p, var_p = tf.nn.moments(x_fused_real, axes=[0])
    mu_q, var_q = tf.nn.moments(x_fused_gen, axes=[0])
    var_p = var_p + _VAR_FLOOR
    var_q = var_q + _VAR_FLOOR

    kl = 0.5 * (
        tf.math.log(var_p) - tf.math.log(var_q)
        + (var_q + tf.square(mu_q - mu_p)) / var_p
        - 1.0
    )
    return tf.reduce_mean(kl)


def embedding_mse_loss(x_fused_real, x_fused_gen):
    """Per-sample reconstruction term between real and generated embeddings.

    Unlike ``kl_divergence_loss``, which only matches batch-level moments, this
    pairs each generated embedding with its own teacher embedding.  Off by
    default (weight 0.0); enable it via the ``mse`` phase-2 loss weight when a
    stronger distillation signal is wanted.

    Args:
        x_fused_real: Fused embedding from the frozen team effect module,
            shape (batch, D).
        x_fused_gen: Generated embedding, shape (batch, D).

    Returns:
        Scalar mean squared error.
    """
    _assert_same_shape(x_fused_real, x_fused_gen, "x_fused_real", "x_fused_gen")
    return tf.reduce_mean(tf.square(x_fused_real - x_fused_gen))
