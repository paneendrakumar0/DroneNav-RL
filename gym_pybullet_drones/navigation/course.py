"""Deterministic obstacle-course generation for drone navigation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoxObstacle:
    """A static axis-aligned obstacle described in PyBullet dimensions."""

    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]


@dataclass(frozen=True)
class CourseLayout:
    """The start, destination, and obstacles for one episode."""

    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    obstacles: tuple[BoxObstacle, ...]


@dataclass(frozen=True)
class CourseConfig:
    """Bounds and sampling rules used to construct a course."""

    arena_half_extent: float = 2.5
    ceiling_height: float = 2.5
    flight_altitude: float = 1.0
    obstacle_count: int = 4
    obstacle_half_width_range: tuple[float, float] = (0.18, 0.34)
    obstacle_half_height_range: tuple[float, float] = (0.45, 0.9)
    endpoint_clearance: float = 0.55
    obstacle_clearance: float = 0.25
    max_sampling_attempts: int = 500

    def __post_init__(self) -> None:
        if self.arena_half_extent <= 1.0:
            raise ValueError("arena_half_extent must be greater than 1 metre")
        if self.obstacle_count < 0:
            raise ValueError("obstacle_count cannot be negative")
        if self.ceiling_height <= self.flight_altitude:
            raise ValueError("ceiling_height must exceed the flight altitude")


def generate_course(
    rng: np.random.Generator,
    config: CourseConfig = CourseConfig(),
) -> CourseLayout:
    """Generate a reproducible course with clear start and goal regions."""
    endpoint_x = config.arena_half_extent - 0.55
    start = (-endpoint_x, 0.0, config.flight_altitude)
    goal = (endpoint_x, 0.0, config.flight_altitude)
    obstacles: list[BoxObstacle] = []

    for _ in range(config.max_sampling_attempts):
        if len(obstacles) == config.obstacle_count:
            break

        half_width = float(rng.uniform(*config.obstacle_half_width_range))
        half_depth = float(rng.uniform(*config.obstacle_half_width_range))
        half_height = float(rng.uniform(*config.obstacle_half_height_range))
        margin = max(half_width, half_depth) + 0.2
        center = (
            float(rng.uniform(-endpoint_x + margin, endpoint_x - margin)),
            float(
                rng.uniform(
                    -config.arena_half_extent + margin,
                    config.arena_half_extent - margin,
                )
            ),
            half_height,
        )
        candidate = BoxObstacle(
            center=center,
            half_extents=(half_width, half_depth, half_height),
        )

        if not _is_clear_of_point(candidate, start, config.endpoint_clearance):
            continue
        if not _is_clear_of_point(candidate, goal, config.endpoint_clearance):
            continue
        if any(
            _boxes_overlap(candidate, obstacle, config.obstacle_clearance)
            for obstacle in obstacles
        ):
            continue
        obstacles.append(candidate)

    if len(obstacles) != config.obstacle_count:
        raise RuntimeError(
            f"Could only place {len(obstacles)} of {config.obstacle_count} obstacles"
        )

    return CourseLayout(start=start, goal=goal, obstacles=tuple(obstacles))


def _is_clear_of_point(
    obstacle: BoxObstacle,
    point: tuple[float, float, float],
    clearance: float,
) -> bool:
    dx = abs(obstacle.center[0] - point[0])
    dy = abs(obstacle.center[1] - point[1])
    return (
        dx > obstacle.half_extents[0] + clearance
        or dy > obstacle.half_extents[1] + clearance
    )


def _boxes_overlap(
    first: BoxObstacle,
    second: BoxObstacle,
    clearance: float,
) -> bool:
    overlaps_x = abs(first.center[0] - second.center[0]) <= (
        first.half_extents[0] + second.half_extents[0] + clearance
    )
    overlaps_y = abs(first.center[1] - second.center[1]) <= (
        first.half_extents[1] + second.half_extents[1] + clearance
    )
    return overlaps_x and overlaps_y
