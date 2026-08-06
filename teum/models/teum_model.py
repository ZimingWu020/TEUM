"""Top-level TEUM model orchestrating all sub-modules.

TEUMModel is a plain Python class (NOT a keras Model) that wires together:
- TeamEffectAwarenessModule  (embedding + MHSA + propensity + fusion)
- UpliftForecastingNetwork   (propensity + 4 prediction heads)
- Generator                  (GAN distillation)
- Discriminator              (GAN distillation)

It exposes three forward paths:
- phase1_forward:     full team features  -> team effect -> uplift predictions
- phase2_forward:     frozen team effect  -> generator  -> discriminator + uplift
- inference_forward:  player features only -> embedding -> generator -> uplift

The generator is conditioned on the player embedding *before* the multi-head
self-attention block, which is the only part of the pipeline computable without
teammate features.  Phase 2 and inference therefore feed the generator the same
tensor, produced by the same (phase-1 trained) embedding weights.
"""

import os
from typing import Dict, List

import tensorflow as tf

from teum.models.gan_distillation import Discriminator, Generator
from teum.models.team_effect import TeamEffectAwarenessModule
from teum.models.uplift_head import UpliftForecastingNetwork


class TEUMModel:
    """TEUM end-to-end model.

    This is a plain class that owns keras layers and exposes forward paths
    and trainable-variable properties for the two training phases plus
    inference.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_teammates: int,
        tm_propensity_hidden_dims: List[int],
        player_propensity_hidden_dims: List[int],
        head_hidden_dims: List[int],
        generator_hidden_dims: List[int],
        discriminator_hidden_dims: List[int],
        attn_dropout_rate: float = 0.0,
        activation: str = "relu",
        generator_output_activation: str = "relu",
        use_feature_fusion: bool = True,
        use_propensity_fusion: bool = True,
        use_decoupled_loss: bool = True,
    ):
        """
        Args:
            embed_dim: Embedding dimension D.
            num_heads: Number of attention heads in TeammateFeatureFusion.
            num_teammates: k-1 (number of teammates).
            tm_propensity_hidden_dims: Hidden dims for
                TeammatePropensityPredictor inside TeamEffectAwarenessModule.
            player_propensity_hidden_dims: Hidden dims for
                PlayerPropensityPredictor inside UpliftForecastingNetwork.
            head_hidden_dims: Hidden dims for the four prediction heads.
            generator_hidden_dims: Hidden dims for Generator MLP.
            discriminator_hidden_dims: Hidden dims for Discriminator MLP.
            attn_dropout_rate: Dropout on MHSA attention weights.
            activation: Hidden layer activation shared by all MLPs.
            generator_output_activation: Output activation of the Generator.
            use_feature_fusion: Ablation switch (w/o TFF).
            use_propensity_fusion: Ablation switch (w/o TPF).
            use_decoupled_loss: Ablation switch (w/o DTE).
        """
        self.num_teammates = num_teammates
        self.embed_dim = embed_dim
        self.use_propensity_fusion = use_propensity_fusion
        self.use_decoupled_loss = use_decoupled_loss

        self.team_effect_module = TeamEffectAwarenessModule(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_teammates=num_teammates,
            propensity_hidden_dims=tm_propensity_hidden_dims,
            attn_dropout_rate=attn_dropout_rate,
            activation=activation,
            use_feature_fusion=use_feature_fusion,
            use_propensity_fusion=use_propensity_fusion,
            name="team_effect",
        )

        self.uplift_network = UpliftForecastingNetwork(
            propensity_hidden_dims=player_propensity_hidden_dims,
            head_hidden_dims=head_hidden_dims,
            activation=activation,
            use_decoupled_loss=use_decoupled_loss,
            name="uplift_network",
        )

        self.generator = Generator(
            hidden_dims=generator_hidden_dims,
            output_dim=embed_dim,
            activation=activation,
            output_activation=generator_output_activation,
            name="generator",
        )

        self.discriminator = Discriminator(
            hidden_dims=discriminator_hidden_dims,
            activation=activation,
            name="discriminator",
        )

    # ------------------------------------------------------------------
    # Feature stacking helper
    # ------------------------------------------------------------------

    def _stack_team_features(self, batch: Dict[str, tf.Tensor]) -> tf.Tensor:
        """Stack player features and teammate features into (batch, k, d).

        Args:
            batch: Dict containing:
                "player_features":   (batch, d)
                "teammate_features": (batch, k-1, d)

        Returns:
            x_all: (batch, k, d) with player at index 0.
        """
        player = batch["player_features"]              # (batch, d)
        teammates = batch["teammate_features"]          # (batch, k-1, d)
        player_expanded = tf.expand_dims(player, axis=1)  # (batch, 1, d)
        x_all = tf.concat([player_expanded, teammates], axis=1)  # (batch, k, d)
        return x_all

    # ------------------------------------------------------------------
    # Phase 1: train team effect module + uplift network jointly
    # ------------------------------------------------------------------

    def phase1_forward(
        self, batch: Dict[str, tf.Tensor], training: bool = True
    ) -> Dict[str, tf.Tensor]:
        """Phase-1 forward pass: full team features through the complete
        pipeline.

        Args:
            batch: Dict with "player_features" and "teammate_features".
            training: Whether in training mode.

        Returns:
            Dict with keys: x_fused, x_p_emb, x_p_pre_emb, e_team, e_player,
                logit_y00, logit_y01, tau_0, tau_1
        """
        x_all = self._stack_team_features(batch)  # (batch, k, d)

        team = self.team_effect_module(x_all, training=training)

        preds = self.uplift_network(team["x_fused"], training=training)

        return {**team, **preds}

    # ------------------------------------------------------------------
    # Phase 2: GAN distillation (team effect module frozen)
    # ------------------------------------------------------------------

    def phase2_forward(
        self, batch: Dict[str, tf.Tensor], training: bool = True
    ) -> Dict[str, tf.Tensor]:
        """Phase-2 forward pass: frozen team effect -> generator ->
        discriminator + uplift network.

        Args:
            batch: Dict with "player_features" and "teammate_features".
            training: Whether in training mode.

        Returns:
            Dict with keys: x_fused_real, x_fused_gen, disc_real, disc_gen,
                x_p_pre_emb, e_player, logit_y00, logit_y01, tau_0, tau_1
        """
        x_all = self._stack_team_features(batch)

        # Frozen team effect module (teacher signal)
        team = self.team_effect_module(x_all, training=False)
        x_fused_real = tf.stop_gradient(team["x_fused"])
        x_p_pre_emb = tf.stop_gradient(team["x_p_pre_emb"])

        # Generator produces synthetic fused embedding from the teammate-free
        # player embedding, i.e. exactly what is available at inference time.
        x_fused_gen = self.generator(x_p_pre_emb, training=training)

        # Discriminator scores both real and generated
        disc_real = self.discriminator(x_fused_real, training=training)
        disc_gen = self.discriminator(x_fused_gen, training=training)

        # Uplift network uses generated embedding
        preds = self.uplift_network(x_fused_gen, training=training)

        return {
            "x_fused_real": x_fused_real,
            "x_fused_gen": x_fused_gen,
            "disc_real": disc_real,
            "disc_gen": disc_gen,
            "x_p_pre_emb": x_p_pre_emb,
            **preds,
        }

    # ------------------------------------------------------------------
    # Inference: player-only path
    # ------------------------------------------------------------------

    def inference_forward(self, player_features: tf.Tensor) -> Dict[str, tf.Tensor]:
        """Inference forward pass using only player features.

        Path: shared EmbeddingLayer (player only) -> Generator -> UpliftNetwork

        Args:
            player_features: (batch, d)

        Returns:
            Dict with keys: e_player, logit_y00, logit_y01, tau_0, tau_1
        """
        x_p_pre_emb = self.team_effect_module.embed_player(
            player_features, training=False
        )  # (batch, D)

        # Generator: player embedding -> synthetic fused embedding
        x_fused_gen = self.generator(x_p_pre_emb, training=False)

        # Uplift predictions
        return self.uplift_network(x_fused_gen, training=False)

    # ------------------------------------------------------------------
    # Trainable variable properties
    # ------------------------------------------------------------------

    @property
    def phase1_trainable_variables(self) -> List[tf.Variable]:
        """All trainable variables for phase-1: team effect module + uplift
        network."""
        return (
            self.team_effect_module.trainable_variables
            + self.uplift_network.trainable_variables
        )

    @property
    def phase2_generator_trainable_variables(self) -> List[tf.Variable]:
        """Trainable variables for phase-2 generator step: generator + uplift
        network."""
        return (
            self.generator.trainable_variables
            + self.uplift_network.trainable_variables
        )

    @property
    def phase2_discriminator_trainable_variables(self) -> List[tf.Variable]:
        """Trainable variables for phase-2 discriminator step."""
        return self.discriminator.trainable_variables

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config) -> "TEUMModel":
        """Create a TEUMModel from a TEUMConfig.

        Args:
            config: TEUMConfig instance.

        Returns:
            A new TEUMModel.
        """
        num_teammates = config.data.team_size - 1

        return cls(
            embed_dim=config.model.embedding_dim,
            num_heads=config.model.num_attention_heads,
            num_teammates=num_teammates,
            tm_propensity_hidden_dims=config.model.ttp_hidden_dims,
            player_propensity_hidden_dims=config.model.ptp_hidden_dims,
            head_hidden_dims=config.model.head_hidden_dims,
            generator_hidden_dims=config.model.gan_generator_dims,
            discriminator_hidden_dims=config.model.gan_discriminator_dims,
            attn_dropout_rate=config.model.tff_dropout,
            activation=config.model.activation,
            generator_output_activation=config.model.gan_generator_output_activation,
            use_feature_fusion=config.model.use_teammate_feature_fusion,
            use_propensity_fusion=config.model.use_teammate_propensity_fusion,
            use_decoupled_loss=config.model.use_decoupled_team_effect_loss,
        )

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    # The sub-modules are keras Layers rather than Models, so they have no
    # save_weights(); tf.train.Checkpoint tracks any of them by variable graph.
    _CHECKPOINT_NAME = "teum"

    def _checkpoint(self) -> tf.train.Checkpoint:
        return tf.train.Checkpoint(
            team_effect_module=self.team_effect_module,
            uplift_network=self.uplift_network,
            generator=self.generator,
            discriminator=self.discriminator,
        )

    def save_checkpoint(self, path: str) -> None:
        """Save all sub-module weights into a directory."""
        os.makedirs(path, exist_ok=True)
        self._checkpoint().write(os.path.join(path, self._CHECKPOINT_NAME))

    def load_checkpoint(self, path: str) -> None:
        """Load sub-module weights from a directory written by save_checkpoint.

        Raises:
            FileNotFoundError: If no checkpoint exists at *path*.
        """
        prefix = os.path.join(path, self._CHECKPOINT_NAME)
        if not tf.io.gfile.exists(prefix + ".index"):
            raise FileNotFoundError(f"No TEUM checkpoint found at {prefix!r}.")
        # Variables of paths that have not been built yet are restored lazily.
        self._checkpoint().read(prefix).expect_partial()
