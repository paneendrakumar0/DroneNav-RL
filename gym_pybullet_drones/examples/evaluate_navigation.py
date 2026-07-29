"""Benchmark navigation policies and write a reproducible report."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from gym_pybullet_drones.navigation.controllers import (
    RandomNavigationController,
    ReactiveNavigationController,
)
from gym_pybullet_drones.navigation.evaluation import (
    evaluate_controller,
    save_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate drone navigation controllers on shared course seeds."
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--difficulty", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()

    seeds = range(args.seed, args.seed + args.episodes)
    controllers = [
        ("random", RandomNavigationController(args.seed)),
        ("reactive", ReactiveNavigationController()),
    ]
    if args.model:
        controllers.append(("ppo", PPO.load(args.model)))

    results = [
        evaluate_controller(
            controller,
            name=name,
            seeds=seeds,
            difficulty=args.difficulty,
            max_steps=args.max_steps,
        )
        for name, controller in controllers
    ]
    paths = save_benchmark(results, args.output)
    for result in results:
        print(result.summary())
    print(f"Saved benchmark report to {paths['summary']}")


if __name__ == "__main__":
    main()
