"""Configuration dataclasses and utilities for TEUM."""

import copy
from dataclasses import dataclass, field, fields, asdict
from typing import Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    """Configuration for data loading and column mapping."""
    format: str = "csv"
    train_path: str = ""
    val_path: str = ""
    test_path: str = ""
    player_feature_columns: List[str] = field(default_factory=list)
    teammate_feature_columns: List[List[str]] = field(default_factory=list)
    treatment_column: str = "treatment"
    team_treatment_column: str = "team_treatment"
    # Optional per-teammate treatment columns, one per teammate (length k-1).
    # Paper Eq. 4 supervises each teammate's propensity with that teammate's own
    # treatment.  When left empty, the aggregated ``team_treatment_column`` is
    # broadcast to all teammates instead.
    teammate_treatment_columns: List[str] = field(default_factory=list)
    outcome_column: str = "outcome"
    team_size: int = 2


@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    embedding_dim: int = 128
    num_attention_heads: int = 4
    tff_dropout: float = 0.1
    ttp_hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    ptp_hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    head_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    gan_generator_dims: List[int] = field(default_factory=lambda: [256, 128])
    gan_discriminator_dims: List[int] = field(default_factory=lambda: [128, 64])
    activation: str = "relu"
    # X_fused is a relu output, so the generator shares its support by default.
    gan_generator_output_activation: str = "relu"
    # Ablation switches (Section 5.4).
    use_teammate_feature_fusion: bool = True
    use_teammate_propensity_fusion: bool = True
    use_decoupled_team_effect_loss: bool = True


@dataclass
class Phase1Config:
    """Configuration for Phase 1 (supervised pre-training)."""
    learning_rate: float = 5e-4
    lr_decay_steps: int = 1000
    lr_decay_rate: float = 0.96
    batch_size: int = 1024
    max_epochs: int = 20
    early_stopping_patience: int = 5
    early_stopping_metric: str = "auuc"
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "team": 1.0,
        "ttp": 1.0,
        "ptp": 1.0,
    })


@dataclass
class Phase2Config:
    """Configuration for Phase 2 (GAN-based knowledge distillation)."""
    learning_rate_generator: float = 1e-4
    learning_rate_discriminator: float = 1e-4
    lr_decay_steps: int = 1000
    lr_decay_rate: float = 0.96
    batch_size: int = 1024
    max_epochs: int = 20
    early_stopping_patience: int = 5
    early_stopping_metric: str = "auuc"
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "adversarial": 1.0,
        "team_gan": 1.0,
        "kl": 1.0,
        "mse": 0.0,
    })
    discriminator_steps_per_generator: int = 1


@dataclass
class TrainingConfig:
    """Configuration for the full training pipeline."""
    phase1: Phase1Config = field(default_factory=Phase1Config)
    phase2: Phase2Config = field(default_factory=Phase2Config)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    uplift_k: int = 30
    # How tau_0 / tau_1 are combined into a single uplift score.
    # "prob"        – average ITE in probability space (paper definition of tau)
    # "logit"       – average of the raw logit deltas
    # "tau0"/"tau1" – single-branch scores
    uplift_score_mode: str = "prob"


@dataclass
class TEUMConfig:
    """Top-level configuration for the TEUM framework."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    seed: int = 42
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"


# Mapping from config section names to their dataclass types.
_SECTION_CLS = {
    "data": DataConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "evaluation": EvaluationConfig,
    "phase1": Phase1Config,
    "phase2": Phase2Config,
}


def _dict_to_dataclass(cls, data: dict):
    """Recursively convert a nested dict into the target dataclass."""
    if not isinstance(data, dict):
        return data
    kwargs = {}
    field_map = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key in field_map:
            f = field_map[key]
            # Check if the field type is itself a known config dataclass.
            if f.name in _SECTION_CLS and isinstance(value, dict):
                kwargs[key] = _dict_to_dataclass(_SECTION_CLS[f.name], value)
            else:
                kwargs[key] = value
    return cls(**kwargs)


def load_config(yaml_path: str) -> TEUMConfig:
    """Load a YAML configuration file and return a TEUMConfig instance.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        A fully-populated TEUMConfig dataclass.
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    return _dict_to_dataclass(TEUMConfig, raw)


def _cast_like(value, reference):
    """Cast a string *value* to the type of *reference* when possible."""
    if not isinstance(value, str) or reference is None:
        return value
    ref_type = type(reference)
    if ref_type is bool:
        return value.lower() in ("true", "1", "yes")
    if ref_type is int:
        return int(value)
    if ref_type is float:
        return float(value)
    if ref_type in (list, dict):
        return yaml.safe_load(value)
    return value


def parse_overrides(override_list) -> Dict[str, str]:
    """Turn ``["model.embedding_dim=256"]`` into ``{"model.embedding_dim": "256"}``.

    Values stay strings; ``merge_configs`` casts each one to the type of the
    field it addresses.

    Raises:
        ValueError: If an item is not of the form ``section.field=value``.
    """
    overrides = {}
    for item in override_list:
        if "=" not in item:
            raise ValueError(
                f"Malformed override {item!r}; expected 'section.field=value'."
            )
        key, value = item.split("=", 1)
        overrides[key.strip()] = value
    return overrides


def merge_configs(base: TEUMConfig, overrides_dict: Dict[str, str]) -> TEUMConfig:
    """Merge CLI overrides into an existing TEUMConfig.

    Overrides use dot-notation keys, e.g.::

        {"model.embedding_dim": "256", "training.phase1.learning_rate": "1e-3"}

    Only the addressed leaf is replaced; sibling fields keep their configured
    values.

    Args:
        base: The base TEUMConfig to override.
        overrides_dict: Mapping of dot-notation keys to values.

    Returns:
        A new TEUMConfig with overrides applied.

    Raises:
        KeyError: If a dotted key does not address an existing config field.
    """
    base_dict = asdict(base)

    for dotted_key, value in overrides_dict.items():
        parts = dotted_key.split(".")
        target = base_dict
        for i, part in enumerate(parts[:-1]):
            if part not in target or not isinstance(target[part], dict):
                raise KeyError(
                    f"Unknown config section {'.'.join(parts[:i + 1])!r} "
                    f"in override {dotted_key!r}."
                )
            target = target[part]
        leaf = parts[-1]
        if leaf not in target:
            raise KeyError(f"Unknown config field in override {dotted_key!r}.")
        target[leaf] = _cast_like(value, target[leaf])

    return _dict_to_dataclass(TEUMConfig, base_dict)
