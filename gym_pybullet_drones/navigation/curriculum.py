"""Difficulty presets used by curriculum training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DifficultyPreset:
    """Course and dynamics settings for one curriculum stage."""

    obstacle_count: int
    sensor_noise_std: float
    wind_force: float
    mass_scale_range: tuple[float, float]
    motor_scale_range: tuple[float, float]


DIFFICULTY_PRESETS = (
    DifficultyPreset(
        obstacle_count=0,
        sensor_noise_std=0.0,
        wind_force=0.0,
        mass_scale_range=(1.0, 1.0),
        motor_scale_range=(1.0, 1.0),
    ),
    DifficultyPreset(
        obstacle_count=2,
        sensor_noise_std=0.005,
        wind_force=0.002,
        mass_scale_range=(0.98, 1.02),
        motor_scale_range=(0.98, 1.02),
    ),
    DifficultyPreset(
        obstacle_count=4,
        sensor_noise_std=0.015,
        wind_force=0.006,
        mass_scale_range=(0.94, 1.06),
        motor_scale_range=(0.95, 1.05),
    ),
    DifficultyPreset(
        obstacle_count=6,
        sensor_noise_std=0.03,
        wind_force=0.012,
        mass_scale_range=(0.9, 1.1),
        motor_scale_range=(0.92, 1.08),
    ),
)


def difficulty_preset(level: int) -> DifficultyPreset:
    """Return a validated curriculum preset."""
    if level < 0 or level >= len(DIFFICULTY_PRESETS):
        raise ValueError(
            f"difficulty must be between 0 and {len(DIFFICULTY_PRESETS) - 1}"
        )
    return DIFFICULTY_PRESETS[level]
