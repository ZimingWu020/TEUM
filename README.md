# TEUM: Team Effect-aware Uplift Modeling for Online Games

This is the implementation details of the paper (The full code is coming soon!)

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

## Data Format

TEUM expects tabular data in CSV or Parquet format with the following columns:

| Column Type | Description |
|---|---|
| Player features | features per player (e.g., player level, win rate, kills) |
| Teammate features | features per teammate, repeated for k-1 teammates |
| Treatment | Binary indicator|
| Team treatment | Binary indicator|
| Outcome | Binary indicator|

Configure column names in the YAML config file (see `configs/example_2player.yaml`).

## Usage

### Training

```bash
# Full training (Phase 1 + Phase 2)
python scripts/train.py --config configs/default.yaml

# Phase 1 only (main model)
python scripts/train.py --config configs/default.yaml --phase 1

# Phase 2 only (GAN distillation, requires Phase 1 checkpoint)
python scripts/train.py --config configs/default.yaml --phase 2 --checkpoint checkpoints/phase1

# Override hyperparameters via CLI
python scripts/train.py --config configs/default.yaml \
    --override model.embedding_dim=256 training.phase1.learning_rate=5e-3
```

### Evaluation

```bash
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints/best \
    --data_path test.csv

# Evaluate with GAN inference (player features only)
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints/best \
    --data_path test.csv \
    --mode gan
```

### Inference

```bash
# Inference with player features only (GAN mode)
python scripts/predict.py --config configs/default.yaml \
    --checkpoint checkpoints/best \
    --data_path input.csv \
    --output_path predictions.csv
```

## Model Architecture

```
Input: Player Features (d) + Teammate Features (k-1, d)
  |
  v
[Embedding Layer] -- Shared linear projection to D dimensions
  |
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
  |-- Generator: X_p_emb -> X_fused_gen (replaces team module at inference)
  |-- Discriminator: distinguishes real vs generated embeddings
```


## Evaluation Metrics

- **AUUC**: Area Under the Uplift Curve
- **AUQC**: Area Under the Qini Curve
- **Uplift@K**: Uplift at top K percentile (default K=30)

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
