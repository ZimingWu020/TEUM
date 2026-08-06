"""
TEUM Prediction Script (GAN inference mode - player features only).

Usage:
    python scripts/predict.py --config configs/default.yaml --checkpoint checkpoints/best \
        --data_path input.csv --output_path predictions.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teum.config import load_config, merge_configs, parse_overrides
from teum.data.schema import build_schema_from_config
from teum.metrics.uplift_metrics import compute_uplift_scores
from teum.models.teum_model import TEUMModel
from teum.utils.helpers import set_seed


def main():
    parser = argparse.ArgumentParser(
        description="Run TEUM inference (player features only)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to input data (CSV or Parquet)")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save predictions CSV")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config values, e.g. model.embedding_dim=256")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.override:
        config = merge_configs(config, parse_overrides(args.override))
    set_seed(config.seed)
    schema = build_schema_from_config(config.data)

    # Load data
    print(f"Loading data from {args.data_path}...")
    if args.data_path.endswith(".parquet"):
        df = pd.read_parquet(args.data_path)
    else:
        df = pd.read_csv(args.data_path)

    player_features = df[schema.player_features].values.astype(np.float32)

    # Build model and load checkpoint
    model = TEUMModel.from_config(config)
    dummy = tf.constant(player_features[:1])
    _ = model.inference_forward(dummy)
    model.load_checkpoint(args.checkpoint)

    # Run inference in batches
    print("Running inference...")
    all_tau_0 = []
    all_tau_1 = []
    all_logit_y00 = []
    all_logit_y01 = []

    num_samples = len(player_features)
    for start in range(0, num_samples, args.batch_size):
        end = min(start + args.batch_size, num_samples)
        batch_features = tf.constant(player_features[start:end])
        preds = model.inference_forward(batch_features)
        all_tau_0.append(preds["tau_0"].numpy())
        all_tau_1.append(preds["tau_1"].numpy())
        all_logit_y00.append(preds["logit_y00"].numpy())
        all_logit_y01.append(preds["logit_y01"].numpy())

    tau_0 = np.concatenate(all_tau_0, axis=0).flatten()
    tau_1 = np.concatenate(all_tau_1, axis=0).flatten()
    logit_y00 = np.concatenate(all_logit_y00, axis=0).flatten()
    logit_y01 = np.concatenate(all_logit_y01, axis=0).flatten()
    uplift_score = compute_uplift_scores(
        logit_y00=logit_y00,
        logit_y01=logit_y01,
        tau_0=tau_0,
        tau_1=tau_1,
        mode=config.evaluation.uplift_score_mode,
    )

    results = pd.DataFrame({
        "uplift_score": uplift_score,
        "tau_0": tau_0,
        "tau_1": tau_1,
        "logit_y00": logit_y00,
        "logit_y01": logit_y01,
    })

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    results.to_csv(args.output_path, index=False)
    print(f"Predictions saved to {args.output_path}")
    print(f"  Samples: {num_samples}")
    print(f"  Mean uplift score: {uplift_score.mean():.6f}")


if __name__ == "__main__":
    main()
