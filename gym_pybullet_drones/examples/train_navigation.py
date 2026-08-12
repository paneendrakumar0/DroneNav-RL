"""Command-line entry point for PPO navigation training."""

import argparse
from pathlib import Path

from gym_pybullet_drones.navigation.training import TrainingConfig, train_navigation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a curriculum PPO policy for autonomous drone navigation."
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/navigation"))
    parser.add_argument("--run-name")
    args = parser.parse_args()

    config = TrainingConfig(
        total_timesteps=args.timesteps,
        seed=args.seed,
        n_envs=args.n_envs,
        device=args.device,
        output_dir=args.output,
    )
    model_path = train_navigation(config, run_name=args.run_name)
    print(f"Saved trained policy to {model_path}")


if __name__ == "__main__":
    main()
