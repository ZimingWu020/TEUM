"""TEUM Trainer with Phase 1 (supervised) and Phase 2 (GAN distillation)."""

import os
import logging

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from teum.losses.losses import (
    teammate_propensity_loss,
    player_propensity_loss,
    decoupled_team_effect_loss,
    decoupled_team_effect_loss_gan,
    adversarial_loss,
    kl_divergence_loss,
    embedding_mse_loss,
)
from teum.metrics.uplift_metrics import UpliftEvaluator, compute_uplift_scores
from teum.training.lr_schedule import build_lr_schedule


logger = logging.getLogger("teum")

_PHASE1_LOSS_KEYS = ("team", "ttp", "ptp")
_PHASE2_LOSS_KEYS = ("adversarial", "team_gan", "kl", "mse")


def _apply_gradients(optimizer, grads, variables):
    """Apply only the gradients that exist.

    The phase-2 generator objective does not touch the player propensity head,
    which keras would otherwise report as a missing-gradient warning on every
    step.
    """
    pairs = [(g, v) for g, v in zip(grads, variables) if g is not None]
    optimizer.apply_gradients(pairs)


def _resolve_loss_weights(configured, expected_keys, phase):
    """Return the loss weights, rejecting unknown keys.

    Silently ignoring a misspelled weight would leave every term at 1.0 without
    any visible sign, so unknown keys are an error.
    """
    configured = configured or {}
    unknown = set(configured) - set(expected_keys)
    if unknown:
        raise ValueError(
            f"Unknown {phase} loss_weights {sorted(unknown)}; "
            f"expected any of {list(expected_keys)}."
        )
    return {key: float(configured.get(key, 1.0)) for key in expected_keys}


class TEUMTrainer:
    """Trainer for the TEUM model with two-phase training.

    Phase 1: Supervised pre-training of team effect module + uplift heads.
    Phase 2: GAN-based knowledge distillation with frozen team effect module.
    """

    def __init__(self, model, config):
        """Initialize the trainer.

        Args:
            model: TEUMModel instance.
            config: TEUMConfig instance.
        """
        self.model = model
        self.config = config
        self.evaluator = UpliftEvaluator(k=config.evaluation.uplift_k)
        self.uplift_score_mode = config.evaluation.uplift_score_mode

        # Early stopping state
        self._best_metric = -np.inf
        self._patience_counter = 0

    def train(self, train_dataset, val_dataset):
        """Run the full two-phase training pipeline."""
        self.train_phase1(train_dataset, val_dataset)
        self.train_phase2(train_dataset, val_dataset)
        logger.info("Training complete.")

    def train_phase1(self, train_dataset, val_dataset):
        """Phase 1: Train team effect awareness module + uplift forecasting
        network with decoupled team effect loss and propensity losses.
        """
        phase1_cfg = self.config.training.phase1

        lr_schedule = build_lr_schedule(
            initial_learning_rate=phase1_cfg.learning_rate,
            decay_steps=phase1_cfg.lr_decay_steps,
            decay_rate=phase1_cfg.lr_decay_rate,
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

        weights = _resolve_loss_weights(
            phase1_cfg.loss_weights, _PHASE1_LOSS_KEYS, "phase1"
        )

        self._best_metric = -np.inf
        self._patience_counter = 0
        patience = phase1_cfg.early_stopping_patience
        metric_name = phase1_cfg.early_stopping_metric
        best_path = os.path.join(self.config.checkpoint_dir, "phase1_best")

        for epoch in range(phase1_cfg.max_epochs):
            epoch_losses = []

            progress = tqdm(
                train_dataset,
                desc=f"Phase1 Epoch {epoch + 1}/{phase1_cfg.max_epochs}",
            )

            for batch in progress:
                with tf.GradientTape() as tape:
                    preds = self.model.phase1_forward(batch, training=True)

                    l_team = decoupled_team_effect_loss(
                        y_true=batch["outcome"],
                        logit_y00=preds["logit_y00"],
                        logit_y01=preds["logit_y01"],
                        tau_0=preds["tau_0"],
                        tau_1=preds["tau_1"],
                        t=batch["treatment"],
                        t_team=batch["team_treatment"],
                    )

                    # e_team is None when Teammate Propensity Fusion is ablated.
                    if preds["e_team"] is not None:
                        l_ttp = teammate_propensity_loss(
                            e_team_pred=preds["e_team"],
                            t_team_true=batch["teammate_treatments"],
                        )
                    else:
                        l_ttp = tf.constant(0.0)

                    l_ptp = player_propensity_loss(
                        e_player_pred=preds["e_player"],
                        t_true=batch["treatment"],
                    )

                    total_loss = (
                        weights["team"] * l_team
                        + weights["ttp"] * l_ttp
                        + weights["ptp"] * l_ptp
                    )

                trainable_vars = self.model.phase1_trainable_variables
                grads = tape.gradient(total_loss, trainable_vars)
                _apply_gradients(optimizer, grads, trainable_vars)

                epoch_losses.append(total_loss.numpy())
                progress.set_postfix(
                    loss=f"{total_loss.numpy():.4f}",
                    l_team=f"{l_team.numpy():.4f}",
                )

            avg_loss = np.mean(epoch_losses)
            val_metrics = self._evaluate(val_dataset, phase="phase1")

            logger.info(
                f"Phase1 Epoch {epoch + 1}: "
                f"train_loss={avg_loss:.4f}, "
                f"val_auuc={val_metrics['auuc']:.6f}, "
                f"val_auqc={val_metrics['auqc']:.6f}"
            )

            if not self._update_early_stopping(val_metrics, metric_name, best_path):
                if self._patience_counter >= patience:
                    logger.info(
                        f"Phase1 early stopping at epoch {epoch + 1} "
                        f"(best {metric_name}: {self._best_metric:.6f})"
                    )
                    break

        # Always continue from the best epoch rather than the last one.
        self._restore_best(best_path, metric_name)

    def train_phase2(self, train_dataset, val_dataset):
        """Phase 2: GAN knowledge distillation.

        The team effect module only ever runs under ``tf.stop_gradient`` here
        and its variables are excluded from both optimizer steps, so it acts as
        a frozen teacher without any need to flip ``trainable`` flags.
        """
        phase2_cfg = self.config.training.phase2

        lr_gen = build_lr_schedule(
            initial_learning_rate=phase2_cfg.learning_rate_generator,
            decay_steps=phase2_cfg.lr_decay_steps,
            decay_rate=phase2_cfg.lr_decay_rate,
        )
        lr_disc = build_lr_schedule(
            initial_learning_rate=phase2_cfg.learning_rate_discriminator,
            decay_steps=phase2_cfg.lr_decay_steps,
            decay_rate=phase2_cfg.lr_decay_rate,
        )
        optimizer_gen = tf.keras.optimizers.Adam(learning_rate=lr_gen)
        optimizer_disc = tf.keras.optimizers.Adam(learning_rate=lr_disc)

        weights = _resolve_loss_weights(
            phase2_cfg.loss_weights, _PHASE2_LOSS_KEYS, "phase2"
        )
        disc_steps = phase2_cfg.discriminator_steps_per_generator

        self._best_metric = -np.inf
        self._patience_counter = 0
        patience = phase2_cfg.early_stopping_patience
        metric_name = phase2_cfg.early_stopping_metric
        best_path = os.path.join(self.config.checkpoint_dir, "phase2_best")

        for epoch in range(phase2_cfg.max_epochs):
            epoch_d_losses = []
            epoch_g_losses = []

            progress = tqdm(
                train_dataset,
                desc=f"Phase2 Epoch {epoch + 1}/{phase2_cfg.max_epochs}",
            )

            for batch in progress:
                # --- Discriminator update ---
                for _ in range(disc_steps):
                    with tf.GradientTape() as disc_tape:
                        outputs = self.model.phase2_forward(batch, training=True)
                        d_loss, _ = adversarial_loss(
                            disc_real=outputs["disc_real"],
                            disc_fake=outputs["disc_gen"],
                        )
                    disc_vars = self.model.phase2_discriminator_trainable_variables
                    disc_grads = disc_tape.gradient(d_loss, disc_vars)
                    _apply_gradients(optimizer_disc, disc_grads, disc_vars)

                # --- Generator + Uplift heads update ---
                with tf.GradientTape() as gen_tape:
                    outputs = self.model.phase2_forward(batch, training=True)

                    _, g_adv = adversarial_loss(
                        disc_real=outputs["disc_real"],
                        disc_fake=outputs["disc_gen"],
                    )

                    l_team_gan = decoupled_team_effect_loss_gan(
                        y_true=batch["outcome"],
                        logit_y00_gen=outputs["logit_y00"],
                        logit_y01_gen=outputs["logit_y01"],
                        tau_0_gen=outputs["tau_0"],
                        tau_1_gen=outputs["tau_1"],
                        t=batch["treatment"],
                        t_team=batch["team_treatment"],
                    )

                    l_kl = kl_divergence_loss(
                        x_fused_real=outputs["x_fused_real"],
                        x_fused_gen=outputs["x_fused_gen"],
                    )
                    l_mse = embedding_mse_loss(
                        x_fused_real=outputs["x_fused_real"],
                        x_fused_gen=outputs["x_fused_gen"],
                    )

                    gen_loss = (
                        weights["adversarial"] * g_adv
                        + weights["team_gan"] * l_team_gan
                        + weights["kl"] * l_kl
                        + weights["mse"] * l_mse
                    )

                gen_vars = self.model.phase2_generator_trainable_variables
                gen_grads = gen_tape.gradient(gen_loss, gen_vars)
                _apply_gradients(optimizer_gen, gen_grads, gen_vars)

                epoch_d_losses.append(d_loss.numpy())
                epoch_g_losses.append(gen_loss.numpy())
                progress.set_postfix(
                    d_loss=f"{d_loss.numpy():.4f}",
                    g_loss=f"{gen_loss.numpy():.4f}",
                )

            avg_d = np.mean(epoch_d_losses)
            avg_g = np.mean(epoch_g_losses)
            val_metrics = self._evaluate(val_dataset, phase="phase2")

            logger.info(
                f"Phase2 Epoch {epoch + 1}: "
                f"d_loss={avg_d:.4f}, g_loss={avg_g:.4f}, "
                f"val_auuc={val_metrics['auuc']:.6f}, "
                f"val_auqc={val_metrics['auqc']:.6f}"
            )

            if not self._update_early_stopping(val_metrics, metric_name, best_path):
                if self._patience_counter >= patience:
                    logger.info(
                        f"Phase2 early stopping at epoch {epoch + 1} "
                        f"(best {metric_name}: {self._best_metric:.6f})"
                    )
                    break

        self._restore_best(best_path, metric_name)

    def _restore_best(self, best_path, metric_name):
        """Reload the best checkpoint of the phase that just finished."""
        if np.isfinite(self._best_metric):
            self.model.load_checkpoint(best_path)
            logger.info(
                f"Restored best checkpoint from {best_path} "
                f"({metric_name}={self._best_metric:.6f})"
            )

    def _update_early_stopping(self, val_metrics, metric_name, best_path):
        """Track the selection metric and checkpoint on improvement.

        Returns:
            True if the metric improved (patience reset), False otherwise.
        """
        if metric_name not in val_metrics:
            raise ValueError(
                f"early_stopping_metric {metric_name!r} is not produced by the "
                f"evaluator; available: {sorted(val_metrics)}."
            )
        value = val_metrics[metric_name]
        if value > self._best_metric:
            self._best_metric = value
            self._patience_counter = 0
            self.model.save_checkpoint(best_path)
            logger.info(f"Checkpoint saved to {best_path}")
            return True
        self._patience_counter += 1
        return False

    def _evaluate(self, dataset, phase="phase1"):
        """Evaluate the model and return uplift metrics.

        Phase 1 is scored through the full-feature path, phase 2 through the
        player-only inference path, so each phase is selected on the same
        configuration it will be deployed in.
        """
        all_y_true = []
        all_treatment = []
        all_logit_y00 = []
        all_logit_y01 = []
        all_tau_0 = []
        all_tau_1 = []

        for batch in dataset:
            if phase == "phase2":
                preds = self.model.inference_forward(batch["player_features"])
            else:
                preds = self.model.phase1_forward(batch, training=False)

            all_y_true.append(batch["outcome"].numpy().ravel())
            all_treatment.append(batch["treatment"].numpy().ravel())
            all_logit_y00.append(preds["logit_y00"].numpy().ravel())
            all_logit_y01.append(preds["logit_y01"].numpy().ravel())
            all_tau_0.append(preds["tau_0"].numpy().ravel())
            all_tau_1.append(preds["tau_1"].numpy().ravel())

        uplift_scores = compute_uplift_scores(
            logit_y00=np.concatenate(all_logit_y00),
            logit_y01=np.concatenate(all_logit_y01),
            tau_0=np.concatenate(all_tau_0),
            tau_1=np.concatenate(all_tau_1),
            mode=self.uplift_score_mode,
        )

        return self.evaluator.evaluate(
            np.concatenate(all_y_true),
            uplift_scores,
            np.concatenate(all_treatment),
        )
