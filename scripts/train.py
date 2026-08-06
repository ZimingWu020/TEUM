"""
TEUM Training Script.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/example_2player.yaml --phase 1
    python scripts/train.py --config configs/default.yaml --phase 2 --checkpoint checkpoints/phase1
    python scripts/train.py --config configs/default.yaml --override model.embedding_dim=256
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teum.config import load_config, merge_configs, parse_overrides
from teum.data.dataset import build_dataset
from teum.models.teum_model import TEUMModel
from teum.training.trainer import TEUMTrainer
from teum.utils.helpers import set_seed, setup_logging, count_parameters


def main():
    parser = argparse.ArgumentParser(description="Train TEUM model")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Override config values, e.g. model.embedding_dim=256")
    parser.add_argument("--phase", type=str, default="both",
                        choices=["1", "2", "both"],
                        help="Which training phase to run (default: both)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.override:
        config = merge_configs(config, parse_overrides(args.override))

    set_seed(config.seed)
    setup_logging(config.log_dir)

    def load_split(split, batch_size, shuffle):
        return build_dataset(
            config.data, split=split, batch_size=batch_size,
            shuffle=shuffle, seed=config.seed if shuffle else None,
        )

    phase1_bs = config.training.phase1.batch_size
    phase2_bs = config.training.phase2.batch_size

    print("Loading training data...")
    train_ds = load_split("train", phase1_bs, shuffle=True)
    print("Loading validation data...")
    val_ds = load_split("val", phase1_bs, shuffle=False)

    if phase2_bs == phase1_bs:
        train_ds2, val_ds2 = train_ds, val_ds
    else:
        print(f"Re-batching data for phase 2 (batch_size={phase2_bs})...")
        train_ds2 = load_split("train", phase2_bs, shuffle=True)
        val_ds2 = load_split("val", phase2_bs, shuffle=False)

    model = TEUMModel.from_config(config)

    # Build model by running a dummy forward pass
    dummy_batch = next(iter(train_ds))
    _ = model.phase1_forward(dummy_batch, training=False)
    _ = model.inference_forward(dummy_batch["player_features"])
    print(f"Total trainable parameters: {count_parameters(model.phase1_trainable_variables):,}")

    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}...")
        model.load_checkpoint(args.checkpoint)

    trainer = TEUMTrainer(model, config)

    if args.phase in ("1", "both"):
        print("\n" + "=" * 60)
        print("Phase 1: Main Model Training")
        print("=" * 60)
        trainer.train_phase1(train_ds, val_ds)

    if args.phase in ("2", "both"):
        print("\n" + "=" * 60)
        print("Phase 2: GAN Knowledge Distillation")
        print("=" * 60)
        trainer.train_phase2(train_ds2, val_ds2)

    save_path = config.checkpoint_dir
    print(f"\nSaving final checkpoint to {save_path}...")
    model.save_checkpoint(save_path)
    print("Training complete.")


if __name__ == "__main__":
    main()
