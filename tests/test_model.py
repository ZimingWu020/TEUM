"""Smoke tests for the TEUM model, losses and two-phase trainer.

These require TensorFlow and run on CPU in a few seconds.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tf = pytest.importorskip("tensorflow")

from teum.config import load_config
from teum.data.dataset import build_dataset
from teum.losses.losses import (
    decoupled_team_effect_loss,
    kl_divergence_loss,
    player_propensity_loss,
    teammate_propensity_loss,
)
from teum.models.teum_model import TEUMModel
from teum.training.trainer import TEUMTrainer, _resolve_loss_weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "configs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from make_synthetic_data import generate  # noqa: E402

BATCH = 32
FEATURES = 4
TEAM_SIZE = 4
TEAMMATES = TEAM_SIZE - 1
EMBED = 8


def _small_config(tmp_path, team_size=TEAM_SIZE):
    """A tiny config wired to freshly generated synthetic CSVs."""
    name = "example_2player.yaml" if team_size == 2 else "example_4player.yaml"
    config = load_config(os.path.join(CONFIG_DIR, name))

    df = generate(num_samples=600, team_size=team_size,
                  num_features=FEATURES, seed=0)
    for split, frame in (("train", df.iloc[:400]),
                         ("val", df.iloc[400:500]),
                         ("test", df.iloc[500:])):
        path = os.path.join(tmp_path, f"{split}.csv")
        frame.to_csv(path, index=False)
        setattr(config.data, f"{split}_path", path)

    config.model.embedding_dim = EMBED
    config.model.num_attention_heads = 2
    config.model.ttp_hidden_dims = [4]
    config.model.ptp_hidden_dims = [4]
    config.model.head_hidden_dims = [4]
    config.model.gan_generator_dims = [8]
    config.model.gan_discriminator_dims = [8]
    config.training.phase1.batch_size = 64
    config.training.phase2.batch_size = 64
    config.training.phase1.max_epochs = 1
    config.training.phase2.max_epochs = 1
    config.checkpoint_dir = os.path.join(tmp_path, "checkpoints")
    config.log_dir = os.path.join(tmp_path, "logs")
    return config


def _dummy_batch(team_size=TEAM_SIZE):
    rng = np.random.default_rng(0)
    return {
        "player_features": tf.constant(
            rng.normal(size=(BATCH, FEATURES)), dtype=tf.float32),
        "teammate_features": tf.constant(
            rng.normal(size=(BATCH, team_size - 1, FEATURES)), dtype=tf.float32),
        "treatment": tf.constant(
            rng.integers(0, 2, size=(BATCH, 1)), dtype=tf.float32),
        "team_treatment": tf.constant(
            rng.integers(0, 2, size=(BATCH, 1)), dtype=tf.float32),
        "teammate_treatments": tf.constant(
            rng.integers(0, 2, size=(BATCH, team_size - 1, 1)), dtype=tf.float32),
        "outcome": tf.constant(
            rng.integers(0, 2, size=(BATCH, 1)), dtype=tf.float32),
    }


def _model(**kwargs):
    params = dict(
        embed_dim=EMBED,
        num_heads=2,
        num_teammates=TEAMMATES,
        tm_propensity_hidden_dims=[4],
        player_propensity_hidden_dims=[4],
        head_hidden_dims=[4],
        generator_hidden_dims=[8],
        discriminator_hidden_dims=[8],
    )
    params.update(kwargs)
    return TEUMModel(**params)


# ---------------------------------------------------------------------------
# Forward paths
# ---------------------------------------------------------------------------


def test_phase1_forward_shapes():
    out = _model().phase1_forward(_dummy_batch(), training=False)
    assert out["x_fused"].shape == (BATCH, EMBED)
    assert out["x_p_emb"].shape == (BATCH, EMBED)
    assert out["x_p_pre_emb"].shape == (BATCH, EMBED)
    assert out["e_team"].shape == (BATCH, TEAMMATES, 1)
    for key in ("e_player", "logit_y00", "logit_y01", "tau_0", "tau_1"):
        assert out[key].shape == (BATCH, 1)


def test_phase2_and_inference_shapes():
    model = _model()
    batch = _dummy_batch()
    out = model.phase2_forward(batch, training=False)
    assert out["x_fused_real"].shape == (BATCH, EMBED)
    assert out["x_fused_gen"].shape == (BATCH, EMBED)
    assert out["disc_real"].shape == (BATCH, 1)

    preds = model.inference_forward(batch["player_features"])
    for key in ("logit_y00", "logit_y01", "tau_0", "tau_1"):
        assert preds[key].shape == (BATCH, 1)


def test_inference_uses_the_same_embedding_the_generator_was_trained_on():
    """The player-only path must reproduce the phase-2 generator input."""
    model = _model()
    batch = _dummy_batch()

    phase2 = model.phase2_forward(batch, training=False)
    inference = model.inference_forward(batch["player_features"])

    embedded = model.team_effect_module.embed_player(batch["player_features"])
    np.testing.assert_allclose(
        embedded.numpy(), phase2["x_p_pre_emb"].numpy(), rtol=1e-5, atol=1e-6
    )
    # Same conditioning tensor => identical predictions in both paths.
    np.testing.assert_allclose(
        inference["tau_0"].numpy(), phase2["tau_0"].numpy(), rtol=1e-5, atol=1e-6
    )


def test_teammate_features_do_not_leak_into_inference():
    model = _model()
    batch = _dummy_batch()
    baseline = model.inference_forward(batch["player_features"])["tau_0"].numpy()

    shuffled = dict(batch)
    shuffled["teammate_features"] = tf.reverse(batch["teammate_features"], axis=[1])
    after = model.inference_forward(shuffled["player_features"])["tau_0"].numpy()

    np.testing.assert_allclose(baseline, after)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_losses_reject_rank_mismatched_labels():
    """Rank-1 labels used to broadcast into a meaningless scalar."""
    preds = tf.zeros((BATCH, 1))
    labels_1d = tf.zeros((BATCH,))
    with pytest.raises(ValueError, match="same shape"):
        player_propensity_loss(preds, labels_1d)
    with pytest.raises(ValueError, match="same shape"):
        teammate_propensity_loss(tf.zeros((BATCH, TEAMMATES, 1)), labels_1d)
    with pytest.raises(ValueError, match="same shape"):
        decoupled_team_effect_loss(
            labels_1d, preds, preds, preds, preds, preds, preds
        )


def test_decoupled_loss_selects_one_cell_per_sample():
    y = tf.constant([[1.0], [1.0], [0.0], [0.0]])
    t = tf.constant([[0.0], [0.0], [1.0], [1.0]])
    t_team = tf.constant([[0.0], [1.0], [0.0], [1.0]])
    y00 = tf.constant([[0.5], [9.0], [9.0], [9.0]])
    y01 = tf.constant([[9.0], [0.25], [9.0], [-0.5]])
    tau0 = tf.constant([[9.0], [9.0], [0.75], [9.0]])
    tau1 = tf.constant([[9.0], [9.0], [9.0], [1.5]])

    loss = decoupled_team_effect_loss(y, y00, y01, tau0, tau1, t, t_team)

    # Only the (t, t_team) cell of each sample contributes.
    expected_logits = np.array([0.5, 0.25, 9.0 + 0.75, -0.5 + 1.5])
    expected_labels = np.array([1.0, 1.0, 0.0, 0.0])
    expected = np.mean(
        np.maximum(expected_logits, 0)
        - expected_logits * expected_labels
        + np.log1p(np.exp(-np.abs(expected_logits)))
    )
    np.testing.assert_allclose(loss.numpy(), expected, rtol=1e-5)


def test_stop_gradient_base_isolates_the_outcome_heads():
    y = tf.constant([[1.0]])
    t = tf.constant([[1.0]])
    t_team = tf.constant([[0.0]])
    y00 = tf.Variable([[0.3]])
    tau0 = tf.Variable([[0.2]])
    zeros = tf.constant([[0.0]])

    with tf.GradientTape(persistent=True) as tape:
        detached = decoupled_team_effect_loss(
            y, y00, zeros, tau0, zeros, t, t_team, stop_gradient_base=True)
        attached = decoupled_team_effect_loss(
            y, y00, zeros, tau0, zeros, t, t_team, stop_gradient_base=False)

    assert tape.gradient(detached, y00) is None or np.allclose(
        tape.gradient(detached, y00).numpy(), 0.0)
    assert not np.allclose(tape.gradient(attached, y00).numpy(), 0.0)
    # The tau head is trained either way.
    assert not np.allclose(tape.gradient(detached, tau0).numpy(), 0.0)


def test_kl_is_zero_for_identical_distributions_and_positive_otherwise():
    rng = np.random.default_rng(0)
    x = tf.constant(rng.normal(size=(256, EMBED)), dtype=tf.float32)
    y = tf.constant(rng.normal(loc=3.0, size=(256, EMBED)), dtype=tf.float32)

    assert abs(float(kl_divergence_loss(x, x))) < 1e-4
    assert float(kl_divergence_loss(x, y)) > 1.0


# ---------------------------------------------------------------------------
# Training / checkpointing
# ---------------------------------------------------------------------------


def test_unknown_loss_weight_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown phase1 loss_weights"):
        _resolve_loss_weights({"factual": 1.0}, ("team", "ttp", "ptp"), "phase1")


def test_configured_loss_weights_are_used():
    weights = _resolve_loss_weights({"team": 2.0}, ("team", "ttp", "ptp"), "phase1")
    assert weights == {"team": 2.0, "ttp": 1.0, "ptp": 1.0}


def test_two_phase_training_runs_and_checkpoints(tmp_path):
    tmp_path = str(tmp_path)
    config = _small_config(tmp_path)
    train_ds = build_dataset(config.data, split="train", batch_size=64, shuffle=True)
    val_ds = build_dataset(config.data, split="val", batch_size=64, shuffle=False)

    model = TEUMModel.from_config(config)
    batch = next(iter(train_ds))
    model.phase1_forward(batch, training=False)
    model.inference_forward(batch["player_features"])

    trainer = TEUMTrainer(model, config)
    trainer.train_phase1(train_ds, val_ds)
    trainer.train_phase2(train_ds, val_ds)

    metrics = trainer._evaluate(val_ds, phase="phase2")
    assert np.isfinite(metrics["auuc"])

    # Round-trip the weights through a checkpoint.
    ckpt = os.path.join(tmp_path, "roundtrip")
    model.save_checkpoint(ckpt)
    before = model.inference_forward(batch["player_features"])["tau_0"].numpy()

    restored = TEUMModel.from_config(config)
    restored.phase1_forward(batch, training=False)
    restored.inference_forward(batch["player_features"])
    restored.load_checkpoint(ckpt)
    after = restored.inference_forward(batch["player_features"])["tau_0"].numpy()

    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6)


def test_phase1_step_decreases_loss_on_a_fixed_batch():
    from teum.losses.losses import decoupled_team_effect_loss as dte

    model = _model()
    batch = _dummy_batch()
    optimizer = tf.keras.optimizers.Adam(1e-2)

    losses = []
    for _ in range(10):
        with tf.GradientTape() as tape:
            preds = model.phase1_forward(batch, training=True)
            loss = dte(batch["outcome"], preds["logit_y00"], preds["logit_y01"],
                       preds["tau_0"], preds["tau_1"], batch["treatment"],
                       batch["team_treatment"])
        variables = model.phase1_trainable_variables
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        losses.append(float(loss))

    assert losses[-1] < losses[0]


# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("switch", [
    "use_feature_fusion", "use_propensity_fusion", "use_decoupled_loss",
])
def test_ablation_variants_run(switch):
    model = _model(**{switch: False})
    out = model.phase1_forward(_dummy_batch(), training=False)
    assert out["logit_y00"].shape == (BATCH, 1)

    # Tied heads must not surface the same variable twice to the optimizer.
    variables = model.phase1_trainable_variables
    assert len({id(v) for v in variables}) == len(variables)

    if switch == "use_propensity_fusion":
        assert out["e_team"] is None
    if switch == "use_decoupled_loss":
        # The t_team=1 heads are tied to the t_team=0 heads.
        np.testing.assert_allclose(
            out["logit_y00"].numpy(), out["logit_y01"].numpy())
        np.testing.assert_allclose(out["tau_0"].numpy(), out["tau_1"].numpy())


def test_ablation_without_decoupled_loss_matches_differential_objective():
    """Tying the heads collapses L_team onto the two-outcome S-Learner loss."""
    model = _model(use_decoupled_loss=False)
    batch = _dummy_batch()
    preds = model.phase1_forward(batch, training=False)

    decoupled = decoupled_team_effect_loss(
        batch["outcome"], preds["logit_y00"], preds["logit_y01"],
        preds["tau_0"], preds["tau_1"], batch["treatment"],
        batch["team_treatment"])

    t = batch["treatment"]
    logits = preds["logit_y00"] + t * preds["tau_0"]
    differential = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        labels=batch["outcome"], logits=logits))

    np.testing.assert_allclose(
        decoupled.numpy(), differential.numpy(), rtol=1e-5)
