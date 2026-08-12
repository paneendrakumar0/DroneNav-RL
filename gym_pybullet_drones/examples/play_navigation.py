"""Play one visible navigation episode."""

import argparse
from pathlib import Path
import time

from stable_baselines3 import PPO

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary
from gym_pybullet_drones.navigation.controllers import (
    RandomNavigationController,
    ReactiveNavigationController,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a navigation controller.")
    parser.add_argument(
        "--controller",
        choices=("reactive", "random", "ppo"),
        default="reactive",
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--difficulty", type=int, default=3)
    args = parser.parse_args()

    if args.controller == "ppo":
        if args.model is None:
            parser.error("--model is required when --controller=ppo")
        controller = PPO.load(args.model)
    elif args.controller == "random":
        controller = RandomNavigationController(args.seed)
    else:
        controller = ReactiveNavigationController()

    environment = NavigationAviary(gui=True, difficulty=args.difficulty)
    try:
        observation, info = environment.reset(seed=args.seed)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = controller.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = environment.step(action)
            time.sleep(environment.CTRL_TIMESTEP)
        print(info)
    finally:
        environment.close()


if __name__ == "__main__":
    main()
