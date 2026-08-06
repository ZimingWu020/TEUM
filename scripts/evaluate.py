"""
TEUM Evaluation Script.

Usage:
    python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best
    python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best --mode gan

``--mode full`` scores the full-feature path (the "w/o GAN" variant of the
paper), ``--mode gan`` scores the deployed player-only path (TEUM).
"""
import argparse
import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teum.config import load_config, merge_configs, parse_overrides
from teum.data.dataset import build_dataset
from teum.models.teum_model import TEUMModel
from teum.metrics.uplift_metrics import UpliftEvaluator, compute_uplift_scores
from teum.utils.helpers import set_seed


def main():
    parser = argparse.ArgumentParser(description="Evaluate TEUM model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Data split to evaluate on (default: test)")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "gan"],
                        help="'full' uses team features, 'gan' uses player only")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config values, e.g. data.test_path=x.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.override:
        config = merge_configs(config, parse_overrides(args.override))
    set_seed(config.seed)

    batch_size = config.training.phase1.batch_size

    print(f"Loading {args.split} data...")
    dataset = build_dataset(config.data, split=args.split, batch_size=batch_size,
                            shuffle=False)

    model = TEUMModel.from_config(config)
    # Build every path before loading weights.
    dummy_batch = next(iter(dataset))
    _ = model.phase1_forward(dummy_batch, training=False)
    _ = model.inference_forward(dummy_batch["player_features"])
    model.load_checkpoint(args.checkpoint)

    print("Running evaluation...")
    collected = {key: [] for key in
                 ("outcome", "treatment", "logit_y00", "logit_y01", "tau_0", "tau_1")}

    for batch in dataset:
        if args.mode == "gan":
            preds = model.inference_forward(batch["player_features"])
        else:
            preds = model.phase1_forward(batch, training=False)

        collected["outcome"].append(batch["outcome"].numpy().ravel())
        collected["treatment"].append(batch["treatment"].numpy().ravel())
        for key in ("logit_y00", "logit_y01", "tau_0", "tau_1"):
            collected[key].append(preds[key].numpy().ravel())

    merged = {key: np.concatenate(value) for key, value in collected.items()}

    uplift_scores = compute_uplift_scores(
        logit_y00=merged["logit_y00"],
        logit_y01=merged["logit_y01"],
        tau_0=merged["tau_0"],
        tau_1=merged["tau_1"],
        mode=config.evaluation.uplift_score_mode,
    )

    evaluator = UpliftEvaluator(k=config.evaluation.uplift_k)
    metrics = evaluator.evaluate(
        merged["outcome"], uplift_scores, merged["treatment"]
    )

    print("\n" + "=" * 40)
    print(f"Evaluation Results ({args.mode} features)")
    print("=" * 40)
    for name, value in metrics.items():
        if name == "uplift_at_k":  # alias of uplift_at_{k}
            continue
        print(f"  {name}: {value:.6f}")
    print("=" * 40)


if __name__ == "__main__":
    main()
