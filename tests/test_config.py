"""Tests for config loading, overriding and schema validation."""

import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teum.config import load_config, merge_configs, parse_overrides
from teum.data.schema import build_schema_from_config, validate_schema

CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs"
)


@pytest.mark.parametrize(
    "name", ["default.yaml", "example_2player.yaml", "example_4player.yaml"]
)
def test_shipped_configs_load(name):
    config = load_config(os.path.join(CONFIG_DIR, name))
    assert config.model.embedding_dim > 0
    assert config.training.phase1.early_stopping_metric in (
        "auuc", "auqc", "uplift_at_k"
    )
    assert set(config.training.phase1.loss_weights) == {"team", "ttp", "ptp"}
    assert set(config.training.phase2.loss_weights) == {
        "adversarial", "team_gan", "kl", "mse"
    }


def test_example_configs_match_schema():
    for name in ("example_2player.yaml", "example_4player.yaml"):
        config = load_config(os.path.join(CONFIG_DIR, name))
        schema = build_schema_from_config(config.data)
        validate_schema(schema, config.data.team_size)


def test_override_keeps_sibling_fields():
    config = load_config(os.path.join(CONFIG_DIR, "example_4player.yaml"))
    merged = merge_configs(config, {"model.embedding_dim": "256"})

    assert merged.model.embedding_dim == 256
    # Everything else in the section survives the override.
    assert merged.model.num_attention_heads == config.model.num_attention_heads
    assert merged.model.head_hidden_dims == config.model.head_hidden_dims
    assert merged.data.team_size == config.data.team_size


def test_override_nested_and_typed():
    config = load_config(os.path.join(CONFIG_DIR, "default.yaml"))
    merged = merge_configs(config, {
        "training.phase1.learning_rate": "1e-3",
        "model.use_teammate_feature_fusion": "false",
    })

    assert merged.training.phase1.learning_rate == pytest.approx(1e-3)
    assert merged.model.use_teammate_feature_fusion is False
    assert merged.training.phase2.max_epochs == config.training.phase2.max_epochs
    assert merged.training.phase1.batch_size == config.training.phase1.batch_size


def test_parse_overrides_keeps_dotted_keys():
    parsed = parse_overrides(["model.embedding_dim=256", "data.train_path=a=b.csv"])
    assert parsed == {"model.embedding_dim": "256", "data.train_path": "a=b.csv"}

    with pytest.raises(ValueError, match="Malformed override"):
        parse_overrides(["model.embedding_dim"])


def test_override_unknown_key_raises():
    config = load_config(os.path.join(CONFIG_DIR, "default.yaml"))
    with pytest.raises(KeyError):
        merge_configs(config, {"model.no_such_field": "1"})


def test_schema_rejects_mismatched_feature_counts(tmp_path):
    config = load_config(os.path.join(CONFIG_DIR, "example_2player.yaml"))
    config.data.teammate_feature_columns = [["teammate1_f0"]]
    schema = build_schema_from_config(config.data)
    with pytest.raises(ValueError, match="same feature dimension"):
        validate_schema(schema, config.data.team_size)


def test_schema_rejects_wrong_teammate_count():
    config = load_config(os.path.join(CONFIG_DIR, "example_2player.yaml"))
    schema = build_schema_from_config(config.data)
    with pytest.raises(ValueError, match="teammate feature lists"):
        validate_schema(schema, team_size=4)
