"""GAN-based knowledge distillation components for TEUM.

Contains:
- Generator:     MLP mapping X_p_emb -> X_fused_gen  (no final activation)
- Discriminator: MLP mapping v -> score              (sigmoid final activation)
"""

from typing import List, Optional

import tensorflow as tf


class Generator(tf.keras.layers.Layer):
    """Generator MLP: maps a player embedding to a synthetic fused embedding.

    Input:  X_p_emb      (batch, D)
    Output: X_fused_gen  (batch, D)

    The real fused embeddings leave TeammatePropertyFusion through a relu, so
    the generator output activation defaults to relu as well and the two
    distributions share a support.
    """

    def __init__(
        self,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = "relu",
        output_activation: Optional[str] = "relu",
        **kwargs,
    ):
        """
        Args:
            hidden_dims: Hidden layer widths.
            output_dim: Output dimension D (should match embed_dim).
            activation: Hidden layer activation.
            output_activation: Output activation; should match the activation
                that produces X_fused (relu) unless the fusion layer changes.
        """
        super().__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation
        self.output_activation = output_activation
        self.hidden_layers: List[tf.keras.layers.Dense] = []
        for i, units in enumerate(hidden_dims):
            self.hidden_layers.append(
                tf.keras.layers.Dense(units, activation=activation, name=f"hidden_{i}")
            )
        self.output_layer = tf.keras.layers.Dense(
            output_dim, activation=output_activation, name="gen_out"
        )

    def call(self, x_p_emb, training=None):
        h = x_p_emb
        for layer in self.hidden_layers:
            h = layer(h, training=training)
        return self.output_layer(h, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "output_dim": self.output_dim,
            "activation": self.activation,
            "output_activation": self.output_activation,
        })
        return config


class Discriminator(tf.keras.layers.Layer):
    """Discriminator MLP: classifies whether an embedding is real or generated.

    Input:  v      (batch, D)
    Output: logits (batch, 1)  – raw logits (no sigmoid).
    """

    def __init__(self, hidden_dims: List[int], activation: str = "relu", **kwargs):
        """
        Args:
            hidden_dims: Hidden layer widths.
            activation: Hidden layer activation.
        """
        super().__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.hidden_layers: List[tf.keras.layers.Dense] = []
        for i, units in enumerate(hidden_dims):
            self.hidden_layers.append(
                tf.keras.layers.Dense(units, activation=activation, name=f"hidden_{i}")
            )
        self.output_layer = tf.keras.layers.Dense(
            1, activation=None, name="disc_out"
        )

    def call(self, v, training=None):
        h = v
        for layer in self.hidden_layers:
            h = layer(h, training=training)
        return self.output_layer(h, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "activation": self.activation,
        })
        return config
