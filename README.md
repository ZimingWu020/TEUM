# TEUM: Team Effect-aware Uplift Modeling for Online Games

This is the official implementation of the paper:

> **TEUM: Team Effect-aware Uplift Modeling for Online Games**
> Ziming Wu, Peicheng Yao, Hanwen Zhong, Xiaohan Hou, Fuming Lai, Shaobing Lian
> KDD 2026

## Overview

TEUM is an uplift modeling framework that incorporates team effect awareness for team-based multiplayer games. It addresses the violation of the Stable Unit Treatment Value Assumption (SUTVA) arising from teammates' treatment propensity and its influence on individual players' responses.

The framework consists of three key components:
1. **Team Effect Awareness Module**: Integrates teammate features and estimated treatment propensity into player embeddings via multi-head self-attention and a specialized propensity fusion mechanism.
2. **Uplift Forecasting Network**: Guided by a decoupled team effect loss that explicitly models potential outcomes under different teammate treatment conditions.
3. **GAN-based Knowledge Distillation**: Removes dependency on teammate information during inference for efficient deployment.

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- TensorFlow >= 2.7.0, < 2.16.0
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- PyArrow >= 6.0.0
- PyYAML >= 5.4.0
- scikit-learn >= 1.0.0
- tqdm >= 4.62.0

## Quick start

The industrial datasets of the paper cannot be released, so the repository ships
a synthetic generator with the same schema and a known team effect. This runs
the full pipeline end to end:

```bash
python scripts/make_synthetic_data.py --out_dir data --team_size 2
python scripts/train.py --config configs/example_2player.yaml
python scripts/evaluate.py --config configs/example_2player.yaml \
    --checkpoint checkpoints --mode gan
```

## Data Format

TEUM expects tabular data in CSV or Parquet format with the following columns:

| Column Type | Description |
|---|---|
| Player features | 461 features per player (e.g., player level, win rate, kills) |
| Teammate features | 461 features per teammate, repeated for k-1 teammates |
| Treatment | Binary indicator: 1 if player received treatment, 0 otherwise |
| Team treatment | Binary indicator: 1 if any teammate received treatment, 0 otherwise |
| Teammate treatments | Optional, one binary column per teammate |
| Outcome | Binary indicator: next-day player engagement |

Every team member must contribute the same number of features, since a single
projection is shared across the team.

`teammate_treatment_columns` is optional. When provided, the teammate propensity
loss `L_ttp` supervises each teammate's estimated propensity with that
teammate's own treatment, as defined in the paper; when omitted, the aggregated
team treatment indicator is used for all teammates (equivalent for 2-player
teams, an approximation for larger ones).

Configure column names in the YAML config file (see `configs/example_2player.yaml`).

## Usage

### Training

```bash
# Full training (Phase 1 + Phase 2)
python scripts/train.py --config configs/default.yaml

# Phase 1 only (main model)
python scripts/train.py --config configs/default.yaml --phase 1

# Phase 2 only (GAN distillation, requires Phase 1 checkpoint)
python scripts/train.py --config configs/default.yaml --phase 2 --checkpoint checkpoints/phase1_best

# Override hyperparameters via CLI (dot-notation; only the addressed field changes)
python scripts/train.py --config configs/default.yaml \
    --override model.embedding_dim=256 training.phase1.learning_rate=5e-3
```

Phase 1 is model-selected on the full-feature path and phase 2 on the
player-only inference path, so each phase is early-stopped on the configuration
it is deployed in. Both phases restore their best checkpoint when they finish.

### Evaluation

```bash
# Full features: the "w/o GAN" variant of Table 2
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints --mode full

# Player features only: the deployed TEUM variant of Table 2
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints --mode gan
```

### Inference

```bash
# Inference with player features only (GAN mode)
python scripts/predict.py --config configs/default.yaml \
    --checkpoint checkpoints \
    --data_path input.csv --output_path predictions.csv
```

### Ablations

The three variants of Section 5.4 are config switches:

```bash
python scripts/train.py --config configs/example_4player.yaml \
    --override model.use_teammate_feature_fusion=false      # w/o TFF
python scripts/train.py --config configs/example_4player.yaml \
    --override model.use_teammate_propensity_fusion=false   # w/o TPF
python scripts/train.py --config configs/example_4player.yaml \
    --override model.use_decoupled_team_effect_loss=false   # w/o DTE
```

`w/o DTE` ties the `t_team=1` heads to the `t_team=0` heads, which makes the
four-cell objective collapse exactly onto the usual two-outcome differential
loss.

### Tests

```bash
pip install pytest && pytest tests -q
```

## Model Architecture

```
Input: Player Features (d) + Teammate Features (k-1, d)
  |
  v
[Embedding Layer] -- Shared linear projection to D dimensions
  |                  (the player's slice, X_p_pre_emb, needs no teammates)
  v
[Team Effect Awareness Module]
  |-- Teammate Feature Fusion (Multi-Head Self-Attention)
  |-- Teammate Propensity Fusion (Specialized Attention)
  |
  v
X_fused (Team Effect-aware Player Embedding)
  |
  v
[Uplift Forecasting Network]
  |-- Player Treatment Propensity Predictor
  |-- Y_00 Head (T=0, T_team=0)
  |-- Y_01 Head (T=0, T_team=1)
  |-- tau_0 Head (uplift when T_team=0)
  |-- tau_1 Head (uplift when T_team=1)
  |
  v
Uplift Score

[GAN Knowledge Distillation] (Phase 2)
  |-- Generator: X_p_pre_emb -> X_fused_gen (replaces team module at inference)
  |-- Discriminator: distinguishes real vs generated embeddings
```

The generator is conditioned on `X_p_pre_emb`, the embedding of the focal player
before self-attention, because it is the only representation available when
teammate features are withheld at serving time. Phase 2 and inference feed the
generator the same tensor from the same (phase-1 trained) embedding weights.

## Uplift scores

The four heads work in logit space, i.e. `Y_1,0 = sigmoid(logit_y00 + tau_0)`,
so `tau` is a logit delta rather than the ITE. `evaluation.uplift_score_mode`
controls the conversion:

| Mode | Score |
|---|---|
| `prob` (default) | `mean_j [ sigmoid(logit_y0j + tau_j) - sigmoid(logit_y0j) ]`, the potential-outcome difference of Section 3 |
| `logit` | `0.5 * (tau_0 + tau_1)` |
| `tau0` / `tau1` | single-branch score |

## Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `embedding_dim` | 128 | Embedding dimension D |
| `num_attention_heads` | 4 | Number of attention heads in TFF |
| `batch_size` | 1024 | Training batch size |
| `learning_rate` | 5e-4 | Initial learning rate |
| `lr_decay_steps` | 1000 | LR decay steps (Inverse Time Decay) |
| `lr_decay_rate` | 0.96 | LR decay rate |
| `max_epochs` | 20 | Maximum training epochs per phase |
| `early_stopping_patience` | 5 | Early stopping patience |
| `early_stopping_metric` | `auuc` | Metric used for selection (`auuc`, `auqc`, `uplift_at_k`) |

Loss weights are named after the terms of the paper. Phase 1 optimizes
`team * L_team + ttp * L_ttp + ptp * L_ptp`; the phase-2 generator optimizes
`adversarial * L_adv + team_gan * L_team^GAN + kl * L_KL + mse * L_MSE`, where
`L_KL` is `KL(P_G || P_data)` between the batch-level Gaussian approximations of
the generated and real embedding distributions, and the optional `L_MSE` pairs
each generated embedding with its own teacher embedding (weight 0 by default).
Unknown loss-weight keys raise an error rather than falling back to 1.0.

See `configs/default.yaml` for the full list.

## Evaluation Metrics

- **AUUC**: Area Under the Uplift Curve — the mean, over the top-p% for p = 1..100, of the response-rate difference between treated and control samples. Same units as the outcome; negative for worse-than-random rankings.
- **AUQC**: Area Under the Qini Curve — area under `n_t1_y1 - n_t0_y1 * n_t1 / n_t0`, divided by the number of samples.
- **Uplift@K**: Uplift at top K percentile (default K=30).

## Citation

```bibtex
@inproceedings{wu2026teum,
  title={TEUM: Team Effect-aware Uplift Modeling for Online Games},
  author={Wu, Ziming and Yao, Peicheng and Zhong, Hanwen and Hou, Xiaohan and Lai, Fuming and Lian, Shaobing},
  booktitle={Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year={2026}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
