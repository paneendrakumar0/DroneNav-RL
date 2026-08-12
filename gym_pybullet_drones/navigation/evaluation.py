"""Repeatable evaluation and reporting for navigation controllers."""

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Protocol

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary


class NavigationController(Protocol):
    """The controller interface shared by baselines and learned policies."""

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, object]:
        ...


@dataclass(frozen=True)
class EpisodeResult:
    """Metrics and trajectory collected during one evaluation episode."""

    seed: int
    success: bool
    collision: bool
    steps: int
    total_reward: float
    final_distance: float
    path_length: float
    minimum_clearance: float
    mean_action_magnitude: float
    trajectory: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class BenchmarkResult:
    """All evaluation episodes for one named controller."""

    controller: str
    episodes: tuple[EpisodeResult, ...]

    def summary(self) -> dict[str, float | int | str]:
        success = np.asarray([episode.success for episode in self.episodes])
        collision = np.asarray([episode.collision for episode in self.episodes])
        steps = np.asarray([episode.steps for episode in self.episodes])
        rewards = np.asarray([episode.total_reward for episode in self.episodes])
        distance = np.asarray([episode.final_distance for episode in self.episodes])
        clearance = np.asarray(
            [episode.minimum_clearance for episode in self.episodes]
        )
        return {
            "controller": self.controller,
            "episodes": len(self.episodes),
            "success_rate": float(np.mean(success)),
            "collision_rate": float(np.mean(collision)),
            "mean_steps": float(np.mean(steps)),
            "mean_reward": float(np.mean(rewards)),
            "mean_final_distance": float(np.mean(distance)),
            "mean_minimum_clearance": float(np.mean(clearance)),
        }


def evaluate_controller(
    controller: NavigationController,
    *,
    name: str,
    seeds: list[int] | range,
    difficulty: int = 3,
    max_steps: int = 600,
) -> BenchmarkResult:
    """Evaluate a controller on the same deterministic seed suite."""
    environment = NavigationAviary(difficulty=difficulty)
    episodes: list[EpisodeResult] = []
    try:
        for seed in seeds:
            reset = getattr(controller, "reset", None)
            if callable(reset):
                reset(seed)
            episodes.append(
                _run_episode(
                    environment,
                    controller,
                    seed=seed,
                    max_steps=max_steps,
                )
            )
    finally:
        environment.close()
    return BenchmarkResult(controller=name, episodes=tuple(episodes))


def save_benchmark(
    results: list[BenchmarkResult],
    output_directory: Path,
) -> dict[str, Path]:
    """Write machine-readable metrics and comparison plots."""
    if not results:
        raise ValueError("At least one benchmark result is required")
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "summary.json"
    episodes_path = output_directory / "episodes.csv"
    comparison_path = output_directory / "comparison.png"
    trajectories_path = output_directory / "trajectories.png"

    payload = {
        "summary": [result.summary() for result in results],
        "episodes": [
            {
                "controller": result.controller,
                **asdict(episode),
            }
            for result in results
            for episode in result.episodes
        ],
    }
    summary_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_episode_csv(results, episodes_path)
    _plot_comparison(results, comparison_path)
    _plot_trajectories(results, trajectories_path)
    return {
        "summary": summary_path,
        "episodes": episodes_path,
        "comparison": comparison_path,
        "trajectories": trajectories_path,
    }


def _run_episode(
    environment: NavigationAviary,
    controller: NavigationController,
    *,
    seed: int,
    max_steps: int,
) -> EpisodeResult:
    observation, info = environment.reset(seed=seed)
    previous_position = environment.pos[0].copy()
    trajectory = [tuple(float(value) for value in previous_position)]
    total_reward = 0.0
    path_length = 0.0
    action_magnitudes: list[float] = []
    minimum_clearance = float("inf")
    terminated = False
    truncated = False
    steps = 0

    while steps < max_steps and not (terminated or truncated):
        action, _ = controller.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = environment.step(action)
        position = environment.pos[0].copy()
        path_length += float(np.linalg.norm(position - previous_position))
        previous_position = position
        trajectory.append(tuple(float(value) for value in position))
        total_reward += float(reward)
        action_magnitudes.append(float(np.linalg.norm(action)))
        minimum_clearance = min(minimum_clearance, info["minimum_clearance"])
        steps += 1

    return EpisodeResult(
        seed=seed,
        success=bool(info["is_success"]),
        collision=bool(info["collision"]),
        steps=steps,
        total_reward=total_reward,
        final_distance=float(info["distance_to_goal"]),
        path_length=path_length,
        minimum_clearance=minimum_clearance,
        mean_action_magnitude=float(np.mean(action_magnitudes)),
        trajectory=tuple(trajectory),
    )


def _write_episode_csv(
    results: list[BenchmarkResult],
    path: Path,
) -> None:
    fieldnames = [
        "controller",
        "seed",
        "success",
        "collision",
        "steps",
        "total_reward",
        "final_distance",
        "path_length",
        "minimum_clearance",
        "mean_action_magnitude",
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for episode in result.episodes:
                row = asdict(episode)
                row.pop("trajectory")
                writer.writerow({"controller": result.controller, **row})


def _plot_comparison(
    results: list[BenchmarkResult],
    path: Path,
) -> None:
    summaries = [result.summary() for result in results]
    names = [str(summary["controller"]) for summary in summaries]
    metrics = (
        ("success_rate", "Success rate", (0.0, 1.0)),
        ("collision_rate", "Collision rate", (0.0, 1.0)),
        ("mean_final_distance", "Final distance (m)", None),
    )
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    colors = ["#2563eb", "#16a34a", "#ea580c", "#7c3aed"]
    for axis, (key, title, limits) in zip(axes, metrics):
        values = [float(summary[key]) for summary in summaries]
        axis.bar(names, values, color=colors[: len(names)])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
        if limits:
            axis.set_ylim(*limits)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_trajectories(
    results: list[BenchmarkResult],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(6, 6))
    for result in results:
        for index, episode in enumerate(result.episodes):
            trajectory = np.asarray(episode.trajectory)
            label = result.controller if index == 0 else None
            axis.plot(
                trajectory[:, 0],
                trajectory[:, 1],
                alpha=0.7,
                label=label,
            )
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title("Evaluation trajectories")
    axis.axis("equal")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
