"""Team Effect Awareness Module for TEUM.

Contains:
- TeammateFeatureFusion  (Multi-Head Self-Attention from scratch)
- TeammatePropensityPredictor
- TeammatePropertyFusion (custom additive attention)
- TeamEffectAwarenessModule (assembles the above with EmbeddingLayer)
"""

from typing import Dict, List, Optional, Tuple

import tensorflow as tf

from teum.models.embedding import EmbeddingLayer


# ---------------------------------------------------------------------------
# TeammateFeatureFusion – Multi-Head Self-Attention (from scratch)
# ---------------------------------------------------------------------------


class TeammateFeatureFusion(tf.keras.layers.Layer):
    """Multi-Head Self-Attention implemented from scratch.

    Input:  X_emb  (batch, k, D)
    Output: X_H    (batch, k, D)

    The output is further split by the caller into:
        X_p_emb  = X_H[:, 0, :]    – primary player embedding  (batch, D)
        X_tm_emb = X_H[:, 1:, :]   – teammate embeddings       (batch, k-1, D)
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = embed_dim // num_heads  # D_h
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        D = self.embed_dim
        # Per-head Q, K, V projection weights
        self.W_Q = self.add_weight(
            name="W_Q", shape=(D, D), initializer="glorot_uniform"
        )
        self.W_K = self.add_weight(
            name="W_K", shape=(D, D), initializer="glorot_uniform"
        )
        self.W_V = self.add_weight(
            name="W_V", shape=(D, D), initializer="glorot_uniform"
        )
        # Output projection
        self.W_H = self.add_weight(
            name="W_H", shape=(D, D), initializer="glorot_uniform"
        )
        self.b_H = self.add_weight(
            name="b_H", shape=(D,), initializer="zeros"
        )
        self.attn_dropout = tf.keras.layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    def _split_heads(self, x):
        """(batch, seq, D) -> (batch, num_heads, seq, depth)."""
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        x = tf.reshape(x, (batch_size, seq_len, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def _merge_heads(self, x):
        """(batch, num_heads, seq, depth) -> (batch, seq, D)."""
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[2]
        x = tf.transpose(x, perm=[0, 2, 1, 3])
        return tf.reshape(x, (batch_size, seq_len, self.embed_dim))

    def call(self, x_emb, training=None):
        """
        Args:
            x_emb: (batch, k, D)

        Returns:
            x_h: (batch, k, D)  – self-attention enriched embeddings.
        """
        # Linear projections
        Q = tf.matmul(x_emb, self.W_Q)  # (batch, k, D)
        K = tf.matmul(x_emb, self.W_K)
        V = tf.matmul(x_emb, self.W_V)

        # Split into heads
        Q = self._split_heads(Q)  # (batch, h, k, D_h)
        K = self._split_heads(K)
        V = self._split_heads(V)

        # Scaled dot-product attention
        scale = tf.math.sqrt(tf.cast(self.depth, tf.float32))
        scores = tf.matmul(Q, K, transpose_b=True) / scale  # (batch, h, k, k)
        attn_weights = tf.nn.softmax(scores, axis=-1)
        attn_weights = self.attn_dropout(attn_weights, training=training)

        context = tf.matmul(attn_weights, V)  # (batch, h, k, D_h)

        # Merge heads
        context = self._merge_heads(context)  # (batch, k, D)

        # Output linear projection
        x_h = tf.matmul(context, self.W_H) + self.b_H  # (batch, k, D)
        return x_h

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ---------------------------------------------------------------------------
# TeammatePropensityPredictor
# ---------------------------------------------------------------------------


class TeammatePropensityPredictor(tf.keras.layers.Layer):
    """MLP predicting propensity from teammate embeddings.

    Input:  X_tm_emb  (batch, k-1, D)
    Output: e_team    (batch, k-1, 1)

    A shared MLP is applied to each of the k-1 teammates via a reshape trick:
    flatten -> MLP -> reshape.
    """

    def __init__(
        self,
        hidden_dims: List[int],
        activation: str = "relu",
        **kwargs,
    ):
        """
        Args:
            hidden_dims: List of hidden-layer widths for the shared MLP.
            activation: Hidden-layer activation.
        """
        super().__init__(**kwargs)
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dense_layers: List[tf.keras.layers.Dense] = []
        for i, units in enumerate(hidden_dims):
            self.dense_layers.append(
                tf.keras.layers.Dense(units, activation=activation, name=f"hidden_{i}")
            )
        self.output_layer = tf.keras.layers.Dense(
            1, activation="sigmoid", name="propensity_out"
        )

    def call(self, x_tm_emb, training=None):
        """
        Args:
            x_tm_emb: (batch, k-1, D)

        Returns:
            e_team: (batch, k-1, 1)
        """
        batch_size = tf.shape(x_tm_emb)[0]
        k_minus_1 = tf.shape(x_tm_emb)[1]
        D = tf.shape(x_tm_emb)[2]

        # Flatten teammates into the batch dimension
        h = tf.reshape(x_tm_emb, (-1, D))  # (batch*(k-1), D)

        for layer in self.dense_layers:
            h = layer(h, training=training)

        h = self.output_layer(h, training=training)  # (batch*(k-1), 1)

        # Reshape back
        e_team = tf.reshape(h, (batch_size, k_minus_1, 1))
        return e_team

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "activation": self.activation,
        })
        return config


# ---------------------------------------------------------------------------
# TeammatePropertyFusion – Custom additive attention
# ---------------------------------------------------------------------------


class TeammatePropertyFusion(tf.keras.layers.Layer):
    """Custom additive attention fusing teammate propensities into the player
    embedding.

    Input:
        X_p_emb  (batch, D)      – primary player embedding
        e_team   (batch, k-1, 1) – teammate propensity scores

    Attention mechanism (per teammate j):
        A^(j) = (X_p_emb @ W_Q_player + e_team_j @ W_K_team_j) @ W_attn
    Aggregated:
        A     = softmax(stack([A^(1), ..., A^(k-1)]))
        V     = e_team @ W_V_team
        weighted_V = A^T @ V
        X_fused = relu(W_f * concat(X_p_emb, weighted_V) + b_f)

    Following Eq. 5, the key projection is indexed by teammate slot, so the
    layer is tied to a fixed number of teammates and is not permutation
    invariant.

    Output: (batch, D)
    """

    def __init__(
        self,
        embed_dim: int,
        num_teammates: int,
        **kwargs,
    ):
        """
        Args:
            embed_dim: Embedding dimension D  (D_k = D_v = D).
            num_teammates: k-1 (number of teammates, excluding the player).
        """
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_teammates = num_teammates
        self.D_k = embed_dim
        self.D_v = embed_dim

    def build(self, input_shape):
        D = self.embed_dim
        D_k = self.D_k
        D_v = self.D_v

        self.W_Q_player = self.add_weight(
            name="W_Q_player", shape=(D, D_k), initializer="glorot_uniform"
        )
        # Separate key projection per teammate
        self.W_K_team = [
            self.add_weight(
                name=f"W_K_team_{j}", shape=(1, D_k), initializer="glorot_uniform"
            )
            for j in range(self.num_teammates)
        ]
        self.W_attn = self.add_weight(
            name="W_attn", shape=(D_k, 1), initializer="glorot_uniform"
        )
        self.W_V_team = self.add_weight(
            name="W_V_team", shape=(1, D_v), initializer="glorot_uniform"
        )
        # Fusion layer
        self.W_f = self.add_weight(
            name="W_f", shape=(D + D_v, D), initializer="glorot_uniform"
        )
        self.b_f = self.add_weight(
            name="b_f", shape=(D,), initializer="zeros"
        )
        super().build(input_shape)

    def call(self, x_p_emb, e_team, training=None):
        """
        Args:
            x_p_emb: (batch, D)
            e_team:  (batch, k-1, 1)

        Returns:
            x_fused: (batch, D)
        """
        # Query from player: (batch, D_k)
        query = tf.matmul(x_p_emb, self.W_Q_player)  # (batch, D_k)

        # Compute attention score per teammate
        attn_scores = []
        for j in range(self.num_teammates):
            e_j = e_team[:, j, :]  # (batch, 1)
            key_j = tf.matmul(e_j, self.W_K_team[j])  # (batch, D_k)
            combined = query + key_j  # (batch, D_k)
            a_j = tf.matmul(combined, self.W_attn)  # (batch, 1)
            attn_scores.append(a_j)

        # Stack and softmax: (batch, k-1, 1)
        A = tf.stack(attn_scores, axis=1)  # (batch, k-1, 1)
        A = tf.nn.softmax(A, axis=1)       # (batch, k-1, 1)

        # Value: (batch, k-1, D_v)
        V = tf.matmul(e_team, self.W_V_team)  # (batch, k-1, D_v)

        # Weighted sum: A^T @ V -> (batch, 1, D_v) -> squeeze -> (batch, D_v)
        weighted_V = tf.matmul(A, V, transpose_a=True)  # (batch, 1, D_v)
        weighted_V = tf.squeeze(weighted_V, axis=1)       # (batch, D_v)

        # Fusion: concat(X_p_emb @ W_Q, weighted_V) as per paper Eq. 6
        concat = tf.concat([query, weighted_V], axis=-1)  # (batch, D_k + D_v)
        x_fused = tf.nn.relu(tf.matmul(concat, self.W_f) + self.b_f)  # (batch, D)
        return x_fused

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_teammates": self.num_teammates,
        })
        return config


# ---------------------------------------------------------------------------
# TeamEffectAwarenessModule – assembles the above
# ---------------------------------------------------------------------------


class TeamEffectAwarenessModule(tf.keras.layers.Layer):
    """Assembles EmbeddingLayer + TeammateFeatureFusion +
    TeammatePropensityPredictor + TeammatePropertyFusion.

    Input:  x_all  (batch, k, d)   – raw features for all k members
    Output: dict with
        x_fused     (batch, D)        – team-effect-aware player embedding
        x_p_emb     (batch, D)        – player embedding after MHSA
        x_p_pre_emb (batch, D)        – player embedding before MHSA, i.e. the
                                        part of the pipeline that needs no
                                        teammate features; this is what the
                                        distillation generator conditions on
        e_team      (batch, k-1, 1)   – teammate propensity scores, or None when
                                        Teammate Propensity Fusion is ablated
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_teammates: int,
        propensity_hidden_dims: List[int],
        attn_dropout_rate: float = 0.0,
        activation: str = "relu",
        use_feature_fusion: bool = True,
        use_propensity_fusion: bool = True,
        **kwargs,
    ):
        """
        Args:
            embed_dim: Target embedding dimension D.
            num_heads: Number of attention heads in TeammateFeatureFusion.
            num_teammates: k-1 (number of teammates).
            propensity_hidden_dims: Hidden layer dims for
                TeammatePropensityPredictor.
            attn_dropout_rate: Dropout rate on attention weights.
            activation: Hidden-layer activation for the propensity MLP.
            use_feature_fusion: Ablation switch for Teammate Feature Fusion.
                When False the MHSA block is skipped and the raw embeddings are
                passed on to Teammate Propensity Fusion.
            use_propensity_fusion: Ablation switch for Teammate Propensity
                Fusion.  When False the player embedding is forwarded to the
                uplift network unchanged and no teammate propensity is
                estimated.
        """
        super().__init__(**kwargs)
        self.use_feature_fusion = use_feature_fusion
        self.use_propensity_fusion = use_propensity_fusion

        self.embedding = EmbeddingLayer(embed_dim, name="embedding")
        self.tff = (
            TeammateFeatureFusion(
                embed_dim,
                num_heads,
                dropout_rate=attn_dropout_rate,
                name="teammate_feature_fusion",
            )
            if use_feature_fusion
            else None
        )
        self.propensity = (
            TeammatePropensityPredictor(
                propensity_hidden_dims,
                activation=activation,
                name="teammate_propensity",
            )
            if use_propensity_fusion
            else None
        )
        self.tpf = (
            TeammatePropertyFusion(
                embed_dim,
                num_teammates,
                name="teammate_property_fusion",
            )
            if use_propensity_fusion
            else None
        )

    def embed_player(self, player_features, training=None):
        """Embed the focal player alone with the shared projection.

        Args:
            player_features: (batch, d)

        Returns:
            (batch, D) – identical to ``x_p_pre_emb`` of the full forward pass.
        """
        x = tf.expand_dims(player_features, axis=1)          # (batch, 1, d)
        x = self.embedding(x, training=training)             # (batch, 1, D)
        return tf.squeeze(x, axis=1)                         # (batch, D)

    def call(self, x_all, training=None) -> Dict[str, tf.Tensor]:
        """
        Args:
            x_all: (batch, k, d)

        Returns:
            Dict with keys x_fused, x_p_emb, x_p_pre_emb, e_team.
        """
        # 1. Shared embedding projection
        x_emb = self.embedding(x_all, training=training)  # (batch, k, D)
        x_p_pre_emb = x_emb[:, 0, :]                      # (batch, D)

        # 2. Multi-Head Self-Attention
        if self.tff is not None:
            x_h = self.tff(x_emb, training=training)  # (batch, k, D)
        else:
            x_h = x_emb

        # Split player vs. teammates
        x_p_emb = x_h[:, 0, :]    # (batch, D)
        x_tm_emb = x_h[:, 1:, :]  # (batch, k-1, D)

        if self.tpf is None:
            return {
                "x_fused": x_p_emb,
                "x_p_emb": x_p_emb,
                "x_p_pre_emb": x_p_pre_emb,
                "e_team": None,
            }

        # 3. Teammate propensity prediction
        e_team = self.propensity(x_tm_emb, training=training)  # (batch, k-1, 1)

        # 4. Teammate property fusion
        x_fused = self.tpf(x_p_emb, e_team, training=training)  # (batch, D)

        return {
            "x_fused": x_fused,
            "x_p_emb": x_p_emb,
            "x_p_pre_emb": x_p_pre_emb,
            "e_team": e_team,
        }
