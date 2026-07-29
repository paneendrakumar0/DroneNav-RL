"""Reference controllers for navigation benchmarks."""

import numpy as np
from gymnasium import spaces


class RandomNavigationController:
    """Uniform random actions used as a lower-bound benchmark."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        del observation, deterministic
        action = self._rng.uniform(-1.0, 1.0, size=(1, 4)).astype(np.float32)
        return action, None


class ReactiveNavigationController:
    """Steer toward the goal while repelling away from nearby obstacles."""

    def __init__(
        self,
        horizontal_ray_count: int = 8,
        avoidance_threshold: float = 0.45,
        avoidance_gain: float = 1.8,
    ) -> None:
        self.horizontal_ray_count = horizontal_ray_count
        self.avoidance_threshold = avoidance_threshold
        self.avoidance_gain = avoidance_gain
        angles = np.linspace(
            0.0,
            2.0 * np.pi,
            horizontal_ray_count,
            endpoint=False,
        )
        self._horizontal_directions = np.column_stack(
            (np.cos(angles), np.sin(angles))
        )

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        """Match the Stable-Baselines3 prediction interface."""
        del deterministic
        values = np.asarray(observation, dtype=np.float64).reshape(-1)
        if values.size < 15 + self.horizontal_ray_count:
            raise ValueError("Navigation observation does not contain range readings")

        goal_vector = values[3:6]
        goal_norm = np.linalg.norm(goal_vector)
        desired_velocity = (
            goal_vector / goal_norm if goal_norm > 1e-8 else np.zeros(3)
        )

        ranges = values[15 : 15 + self.horizontal_ray_count]
        nearby = ranges < self.avoidance_threshold
        if np.any(nearby):
            strengths = (
                (self.avoidance_threshold - ranges[nearby])
                / self.avoidance_threshold
            ) ** 2
            body_repulsion = -np.sum(
                self._horizontal_directions[nearby] * strengths[:, None],
                axis=0,
            )
            yaw = values[11] * np.pi
            yaw_rotation = np.array(
                [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
            )
            desired_velocity[:2] += (
                self.avoidance_gain * yaw_rotation @ body_repulsion
            )

        velocity_norm = np.linalg.norm(desired_velocity)
        if velocity_norm > 1.0:
            desired_velocity /= velocity_norm

        nearest_obstacle = float(np.min(ranges))
        speed = np.clip(nearest_obstacle / self.avoidance_threshold, 0.2, 1.0)
        action = np.concatenate((desired_velocity, [speed]))
        return action.astype(np.float32).reshape(1, 4), None

    def supports(self, action_space: spaces.Space) -> bool:
        """Return whether this controller can command the supplied environment."""
        return (
            isinstance(action_space, spaces.Box)
            and action_space.shape == (1, 4)
            and np.all(action_space.low <= -1.0)
            and np.all(action_space.high >= 1.0)
        )
