"""Lightweight range sensing built on PyBullet ray casting."""

from dataclasses import dataclass

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class RangeSensorConfig:
    """Geometry of the simulated range sensor array."""

    max_distance: float = 2.0
    origin_offset: float = 0.08
    horizontal_ray_count: int = 8

    def __post_init__(self) -> None:
        if self.max_distance <= 0:
            raise ValueError("max_distance must be positive")
        if self.origin_offset < 0 or self.origin_offset >= self.max_distance:
            raise ValueError("origin_offset must be within the sensor range")
        if self.horizontal_ray_count < 4:
            raise ValueError("At least four horizontal rays are required")


class RangeSensorArray:
    """Cast horizontal and vertical rays from the drone body frame."""

    def __init__(self, config: RangeSensorConfig | None = None) -> None:
        self.config = config or RangeSensorConfig()
        self.local_directions = self._build_directions()

    @property
    def ray_count(self) -> int:
        return int(self.local_directions.shape[0])

    def read(
        self,
        client_id: int,
        position: np.ndarray,
        quaternion: np.ndarray,
        ignored_body_id: int | None = None,
    ) -> np.ndarray:
        """Return hit distances normalized to the interval ``[0, 1]``."""
        rotation = np.asarray(
            p.getMatrixFromQuaternion(quaternion),
            dtype=np.float64,
        ).reshape(3, 3)
        world_directions = (rotation @ self.local_directions.T).T
        position = np.asarray(position, dtype=np.float64)
        starts = position + self.config.origin_offset * world_directions
        ends = position + self.config.max_distance * world_directions
        results = p.rayTestBatch(
            starts.tolist(),
            ends.tolist(),
            physicsClientId=client_id,
        )

        readings = np.ones(self.ray_count, dtype=np.float32)
        usable_distance = self.config.max_distance - self.config.origin_offset
        for index, result in enumerate(results):
            hit_body_id = int(result[0])
            if hit_body_id < 0 or hit_body_id == ignored_body_id:
                continue
            hit_fraction = float(result[2])
            hit_distance = hit_fraction * self.config.max_distance
            readings[index] = np.clip(
                (hit_distance - self.config.origin_offset) / usable_distance,
                0.0,
                1.0,
            )
        return readings

    def _build_directions(self) -> np.ndarray:
        angles = np.linspace(
            0.0,
            2.0 * np.pi,
            self.config.horizontal_ray_count,
            endpoint=False,
        )
        horizontal = np.column_stack(
            (np.cos(angles), np.sin(angles), np.zeros_like(angles))
        )
        vertical = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        vertical /= np.linalg.norm(vertical, axis=1, keepdims=True)
        return np.vstack((horizontal, vertical))
