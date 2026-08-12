"""PPO training utilities for autonomous drone navigation."""

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary
from gym_pybullet_drones.navigation.curriculum import DIFFICULTY_PRESETS


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible settings for one PPO experiment."""

    total_timesteps: int = 100_000
    seed: int = 7
    n_envs: int = 1
    n_steps: int = 256
    batch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    checkpoint_freq: int = 10_000
    eval_freq: int = 5_000
    eval_episodes: int = 10
    device: str = "auto"
    output_dir: Path = Path("results/navigation")

    def __post_init__(self) -> None:
        if self.total_timesteps <= 0:
            raise ValueError("total_timesteps must be positive")
        if self.n_envs <= 0 or self.n_steps <= 0:
            raise ValueError("n_envs and n_steps must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        rollout_size = self.n_envs * self.n_steps
        if self.batch_size > rollout_size:
            raise ValueError("batch_size cannot exceed the rollout size")


class CurriculumCallback(BaseCallback):
    """Advance the obstacle and randomization difficulty during training."""

    def __init__(self, total_timesteps: int) -> None:
        super().__init__(verbose=0)
        self.total_timesteps = total_timesteps
        self.current_level = -1

    def _on_step(self) -> bool:
        progress = min(self.num_timesteps / self.total_timesteps, 0.999999)
        level = min(
            int(progress * len(DIFFICULTY_PRESETS)),
            len(DIFFICULTY_PRESETS) - 1,
        )
        if level != self.current_level:
            self.training_env.env_method("set_difficulty", level)
            self.current_level = level
            self.logger.record("curriculum/difficulty", level)
        return True


def train_navigation(
    config: TrainingConfig,
    *,
    run_name: str | None = None,
    verbose: int = 1,
) -> Path:
    """Train PPO and return the saved final-model path."""
    run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_directory = Path(config.output_dir) / run_name
    run_directory.mkdir(parents=True, exist_ok=False)
    _write_config(config, run_directory / "config.json")

    training_env = make_vec_env(
        NavigationAviary,
        n_envs=config.n_envs,
        seed=config.seed,
        env_kwargs={"difficulty": 0},
        monitor_dir=str(run_directory / "monitor"),
    )
    evaluation_env: VecEnv | None = None
    try:
        callbacks: list[BaseCallback] = [
            CurriculumCallback(config.total_timesteps)
        ]
        if config.checkpoint_freq > 0:
            callbacks.append(
                CheckpointCallback(
                    save_freq=max(config.checkpoint_freq // config.n_envs, 1),
                    save_path=str(run_directory / "checkpoints"),
                    name_prefix="ppo_navigation",
                )
            )
        if config.eval_freq > 0:
            evaluation_env = make_vec_env(
                NavigationAviary,
                n_envs=1,
                seed=config.seed + 10_000,
                env_kwargs={"difficulty": len(DIFFICULTY_PRESETS) - 1},
            )
            callbacks.append(
                EvalCallback(
                    evaluation_env,
                    best_model_save_path=str(run_directory / "best_model"),
                    log_path=str(run_directory / "evaluation"),
                    eval_freq=max(config.eval_freq // config.n_envs, 1),
                    n_eval_episodes=config.eval_episodes,
                    deterministic=True,
                )
            )

        model = PPO(
            "MlpPolicy",
            training_env,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            gamma=config.gamma,
            seed=config.seed,
            device=config.device,
            verbose=verbose,
        )
        model.learn(
            total_timesteps=config.total_timesteps,
            callback=CallbackList(callbacks),
        )
        model_path = run_directory / "final_model"
        model.save(model_path)
        return model_path.with_suffix(".zip")
    finally:
        training_env.close()
        if evaluation_env is not None:
            evaluation_env.close()


def _write_config(config: TrainingConfig, path: Path) -> None:
    payload: dict[str, Any] = asdict(config)
    payload["output_dir"] = str(config.output_dir)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
