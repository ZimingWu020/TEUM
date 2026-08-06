"""Uplift Forecasting Network for TEUM.

Contains:
- PlayerPropensityPredictor  (MLP with sigmoid output)
- PredictionHead             (generic MLP with configurable output activation)
- UpliftForecastingNetwork   (assembles propensity + 4 prediction heads)
"""

from typing import List, Optional

import tensorflow as tf


class PlayerPropensityPredictor(tf.keras.layers.Layer):
    """MLP predicting player-level propensity score.

    Input:  (batch, D)
    Output: (batch, 1) with sigmoid activation.
    """

    def __init__(self, hidden_dims: List[int], activation: str = "relu", **kwargs):
        super().__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.hidden_layers: List[tf.keras.layers.Dense] = []
        for i, units in enumerate(hidden_dims):
            self.hidden_layers.append(
                tf.keras.layers.Dense(units, activation=activation, name=f"hidden_{i}")
            )
        self.output_layer = tf.keras.layers.Dense(
            1, activation="sigmoid", name="propensity_out"
        )

    def call(self, x, training=None):
        h = x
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


class PredictionHead(tf.keras.layers.Layer):
    """Generic MLP prediction head with configurable output activation.

    Input:  (batch, D)
    Output: (batch, 1)
    """

    def __init__(
        self,
        hidden_dims: List[int],
        output_activation: Optional[str] = None,
        activation: str = "relu",
        **kwargs,
    ):
        """
        Args:
            hidden_dims: Hidden layer widths.
            output_activation: Activation for the output Dense layer.
                None / "linear" for raw logits, "sigmoid" for probabilities, etc.
            activation: Hidden layer activation.
        """
        super().__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.output_activation = output_activation
        self.activation = activation
        self.hidden_layers: List[tf.keras.layers.Dense] = []
        for i, units in enumerate(hidden_dims):
            self.hidden_layers.append(
                tf.keras.layers.Dense(units, activation=activation, name=f"hidden_{i}")
            )
        self.output_layer = tf.keras.layers.Dense(
            1, activation=output_activation, name="head_out"
        )

    def call(self, x, training=None):
        h = x
        for layer in self.hidden_layers:
            h = layer(h, training=training)
        return self.output_layer(h, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "output_activation": self.output_activation,
            "activation": self.activation,
        })
        return config


class UpliftForecastingNetwork(tf.keras.layers.Layer):
    """Uplift Forecasting Network containing a player-level propensity
    predictor and four prediction heads.

    Heads:
        - head_y00, head_y01: output LOGITS (linear final activation)
        - head_tau0, head_tau1: output logit deltas (linear final activation)

    Input:  x_fused (batch, D)
    Output: dict with keys
        "e_player"   (batch, 1) – player propensity (sigmoid)
        "logit_y00"  (batch, 1) – base outcome logit
        "logit_y01"  (batch, 1) – treated outcome logit
        "tau_0"      (batch, 1) – uplift logit delta (control)
        "tau_1"      (batch, 1) – uplift logit delta (treated)
    """

    def __init__(
        self,
        propensity_hidden_dims: List[int],
        head_hidden_dims: List[int],
        activation: str = "relu",
        use_decoupled_loss: bool = True,
        **kwargs,
    ):
        """
        Args:
            propensity_hidden_dims: Hidden dims for PlayerPropensityPredictor.
            head_hidden_dims: Hidden dims shared by all four prediction heads.
            activation: Hidden layer activation for all sub-networks.
            use_decoupled_loss: Ablation switch for the decoupled team effect
                loss.  When False the t_team=1 heads are tied to the t_team=0
                heads, which makes the four-cell objective collapse exactly to
                the usual two-outcome (S-Learner style) differential loss while
                keeping every downstream tensor shape unchanged.
        """
        super().__init__(**kwargs)
        self.use_decoupled_loss = use_decoupled_loss
        self.ptp = PlayerPropensityPredictor(
            propensity_hidden_dims, activation=activation, name="player_propensity"
        )
        # All four heads output logits (linear activation)
        self.head_y00 = PredictionHead(
            head_hidden_dims, output_activation=None, activation=activation,
            name="head_y00",
        )
        self.head_tau0 = PredictionHead(
            head_hidden_dims, output_activation=None, activation=activation,
            name="head_tau0",
        )
        if use_decoupled_loss:
            self.head_y01 = PredictionHead(
                head_hidden_dims, output_activation=None, activation=activation,
                name="head_y01",
            )
            self.head_tau1 = PredictionHead(
                head_hidden_dims, output_activation=None, activation=activation,
                name="head_tau1",
            )
        else:
            self.head_y01 = self.head_y00
            self.head_tau1 = self.head_tau0

    def call(self, x_fused, training=None):
        """
        Args:
            x_fused: (batch, D)

        Returns:
            dict with keys: e_player, logit_y00, logit_y01, tau_0, tau_1
        """
        e_player = self.ptp(x_fused, training=training)       # (batch, 1)
        logit_y00 = self.head_y00(x_fused, training=training)  # (batch, 1)
        tau_0 = self.head_tau0(x_fused, training=training)      # (batch, 1)
        if self.use_decoupled_loss:
            logit_y01 = self.head_y01(x_fused, training=training)  # (batch, 1)
            tau_1 = self.head_tau1(x_fused, training=training)      # (batch, 1)
        else:
            logit_y01 = logit_y00
            tau_1 = tau_0

        return {
            "e_player": e_player,
            "logit_y00": logit_y00,
            "logit_y01": logit_y01,
            "tau_0": tau_0,
            "tau_1": tau_1,
        }
