"""Shared embedding projection layer for TEUM."""

import tensorflow as tf


class EmbeddingLayer(tf.keras.layers.Layer):
    """Shared linear projection W_emb: R^d -> R^D for each player in the team.

    A single Dense(D) layer is applied on the last axis, shared across all k
    players.  Input shape: (batch, k, d) -> Output shape: (batch, k, D).
    """

    def __init__(self, embed_dim: int, **kwargs):
        """
        Args:
            embed_dim: Target embedding dimension D.
        """
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        # TimeDistributed ensures the Dense is shared across the k axis.
        self.projection = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(embed_dim, use_bias=True),
            name="shared_projection",
        )

    def call(self, x, training=None):
        """
        Args:
            x: Tensor of shape (batch, k, d).

        Returns:
            Tensor of shape (batch, k, D).
        """
        return self.projection(x, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim})
        return config
