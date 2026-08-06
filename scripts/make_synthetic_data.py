"""
Generate a small synthetic team-based uplift dataset.

The industrial datasets of the paper cannot be released, so this script
produces data with the same schema (player features, per-teammate features,
treatments and a binary next-day engagement outcome) and a known team effect,
which makes the training pipeline runnable end to end:

    python scripts/make_synthetic_data.py --out_dir data --team_size 2
    python scripts/train.py --config configs/example_2player.yaml

The data generating process is
    logit(Y) = f(X) + tau(X) * T + gamma(X) * T_team
so the true team effect is ``gamma`` and the true individual uplift is ``tau``,
both heterogeneous in the player features.

Usage:
    python scripts/make_synthetic_data.py --out_dir data --team_size 4 \
        --num_samples 20000 --num_features 4
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(num_samples, team_size, num_features, seed):
    """Build a DataFrame matching the schema expected by ``build_dataset``."""
    rng = np.random.default_rng(seed)
    num_teammates = team_size - 1

    player = rng.normal(size=(num_samples, num_features))
    teammates = rng.normal(size=(num_samples, num_teammates, num_features))
    # Matchmaking pairs similar players, so teammates correlate with the player.
    teammates = 0.6 * player[:, None, :] + 0.8 * teammates

    # Non-random treatment assignment (observational, as in the paper).
    w_t = rng.normal(size=num_features)
    e_player = _sigmoid(player @ w_t)
    treatment = rng.binomial(1, e_player)

    e_teammates = _sigmoid(teammates @ w_t)
    teammate_treatments = rng.binomial(1, e_teammates)  # (n, k-1)
    team_treatment = teammate_treatments.max(axis=1)

    w_y = rng.normal(size=num_features)
    w_tau = rng.normal(size=num_features) * 0.3
    w_gamma = rng.normal(size=num_features) * 0.3

    base = player @ w_y
    tau = 0.4 + player @ w_tau            # individual uplift
    gamma = 0.3 + player @ w_gamma        # team effect

    logit = base + tau * treatment + gamma * team_treatment
    outcome = rng.binomial(1, _sigmoid(logit))

    data = {f"player_f{j}": player[:, j] for j in range(num_features)}
    for i in range(num_teammates):
        for j in range(num_features):
            data[f"teammate{i + 1}_f{j}"] = teammates[:, i, j]
        data[f"teammate{i + 1}_treatment"] = teammate_treatments[:, i]
    data["treatment"] = treatment
    data["team_treatment"] = team_treatment
    data["outcome"] = outcome
    # Oracle columns, useful for sanity-checking a run; not read by the model.
    data["true_tau"] = _sigmoid(base + tau) - _sigmoid(base)

    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic TEUM data")
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--team_size", type=int, default=2)
    parser.add_argument("--num_features", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate(args.num_samples, args.team_size, args.num_features, args.seed)

    n = len(df)
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    splits = {
        "train": df.iloc[:n_train],
        "val": df.iloc[n_train:n_train + n_val],
        "test": df.iloc[n_train + n_val:],
    }

    os.makedirs(args.out_dir, exist_ok=True)
    for split, frame in splits.items():
        path = os.path.join(args.out_dir, f"{split}.csv")
        frame.to_csv(path, index=False)
        print(f"{split}: {len(frame):,} rows -> {path}")

    print(
        f"\nTreatment ratio: {df['treatment'].mean():.3f}, "
        f"team treatment ratio: {df['team_treatment'].mean():.3f}, "
        f"positive outcome: {df['outcome'].mean():.3f}, "
        f"average true uplift: {df['true_tau'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
