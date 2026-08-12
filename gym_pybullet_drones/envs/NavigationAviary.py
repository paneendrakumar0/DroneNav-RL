"""A single-drone obstacle navigation environment."""

from dataclasses import replace
from typing import Any

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.navigation.course import CourseConfig, CourseLayout, generate_course
from gym_pybullet_drones.navigation.curriculum import difficulty_preset
from gym_pybullet_drones.navigation.sensors import RangeSensorArray, RangeSensorConfig
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


class NavigationAviary(BaseRLAviary):
    """Train a velocity-controlled drone to reach a goal without colliding."""

    GOAL_RADIUS = 0.22
    EPISODE_LENGTH_SECONDS = 20.0
    WALL_THICKNESS = 0.05
    OUT_OF_BOUNDS_PENALTY = 10.0
    TIMEOUT_PENALTY = 2.0
    ALTITUDE_ERROR_WEIGHT = 0.05

    def __init__(
        self,
        course_config: CourseConfig | None = None,
        drone_model: DroneModel = DroneModel.CF2X,
        physics: Physics = Physics.PYB,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui: bool = False,
        record: bool = False,
        difficulty: int | None = None,
    ) -> None:
        self._base_course_config = course_config or CourseConfig()
        self.course_config = self._base_course_config
        self.difficulty = difficulty
        self._sensor_noise_std = 0.0
        self._wind_force_limit = 0.0
        self._mass_scale_range = (1.0, 1.0)
        self._motor_scale_range = (1.0, 1.0)
        self._wind_force = np.zeros(3, dtype=np.float64)
        self._mass_scale = 1.0
        self._motor_scale = 1.0
        if difficulty is not None:
            self.set_difficulty(difficulty)

        endpoint_x = self.course_config.arena_half_extent - 0.55
        initial_xyzs = np.array(
            [[-endpoint_x, 0.0, self.course_config.flight_altitude]],
            dtype=np.float64,
        )
        self.course_layout: CourseLayout | None = None
        self.range_sensor = RangeSensorArray(RangeSensorConfig())
        self.obstacle_ids: list[int] = []
        self.wall_ids: list[int] = []
        self.goal_marker_id = -1
        self._previous_distance = 0.0
        self._latest_ranges = np.ones(self.range_sensor.ray_count, dtype=np.float32)

        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_xyzs,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,
            act=ActionType.VEL,
        )
        self._previous_distance = self._distance_to_goal()

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset physics and the stateful velocity controller."""
        for controller in self.ctrl:
            controller.reset()
        self.action_buffer.clear()
        for _ in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.zeros((1, 4), dtype=np.float32))

        observation, info = super().reset(seed=seed, options=options)
        self._sample_domain_parameters()
        self._previous_distance = self._distance_to_goal()
        return observation, self._computeInfo()

    def set_difficulty(self, level: int) -> None:
        """Apply a curriculum stage to subsequent episodes."""
        preset = difficulty_preset(level)
        self.difficulty = level
        self.course_config = replace(
            self._base_course_config,
            obstacle_count=preset.obstacle_count,
        )
        self._sensor_noise_std = preset.sensor_noise_std
        self._wind_force_limit = preset.wind_force
        self._mass_scale_range = preset.mass_scale_range
        self._motor_scale_range = preset.motor_scale_range

    def _sample_domain_parameters(self) -> None:
        self._mass_scale = float(self.np_random.uniform(*self._mass_scale_range))
        self._motor_scale = float(self.np_random.uniform(*self._motor_scale_range))
        p.changeDynamics(
            int(self.DRONE_IDS[0]),
            -1,
            mass=self.M * self._mass_scale,
            physicsClientId=self.CLIENT,
        )

        direction = self.np_random.normal(size=3)
        direction[2] *= 0.25
        norm = np.linalg.norm(direction)
        magnitude = float(self.np_random.uniform(0.0, self._wind_force_limit))
        self._wind_force = (
            magnitude * direction / norm if norm > 1e-9 else np.zeros(3)
        )

    def _addObstacles(self) -> None:
        """Build a freshly sampled course in the current physics world."""
        self.course_layout = generate_course(self.np_random, self.course_config)
        self.obstacle_ids = [
            self._create_box(
                obstacle.center,
                obstacle.half_extents,
                color=(0.78, 0.2, 0.16, 1.0),
            )
            for obstacle in self.course_layout.obstacles
        ]
        self.wall_ids = self._create_boundary_walls()
        self.goal_marker_id = self._create_goal_marker(self.course_layout.goal)
        self._previous_distance = self._distance_to_goal()

    def _create_box(
        self,
        center: tuple[float, float, float],
        half_extents: tuple[float, float, float],
        color: tuple[float, float, float, float],
    ) -> int:
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.CLIENT,
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
            physicsClientId=self.CLIENT,
        )
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=center,
            physicsClientId=self.CLIENT,
        )

    def _create_boundary_walls(self) -> list[int]:
        extent = self.course_config.arena_half_extent
        height = self.course_config.ceiling_height / 2
        thickness = self.WALL_THICKNESS
        wall_color = (0.18, 0.35, 0.55, 0.18)
        return [
            self._create_box(
                (extent + thickness, 0.0, height),
                (thickness, extent + thickness, height),
                wall_color,
            ),
            self._create_box(
                (-extent - thickness, 0.0, height),
                (thickness, extent + thickness, height),
                wall_color,
            ),
            self._create_box(
                (0.0, extent + thickness, height),
                (extent + thickness, thickness, height),
                wall_color,
            ),
            self._create_box(
                (0.0, -extent - thickness, height),
                (extent + thickness, thickness, height),
                wall_color,
            ),
        ]

    def _create_goal_marker(self, goal: tuple[float, float, float]) -> int:
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.GOAL_RADIUS,
            rgbaColor=(0.1, 0.85, 0.25, 0.55),
            physicsClientId=self.CLIENT,
        )
        return p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=visual,
            basePosition=goal,
            physicsClientId=self.CLIENT,
        )

    def _observationSpace(self) -> spaces.Box:
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1, 15 + self.range_sensor.ray_count),
            dtype=np.float32,
        )

    def _actionSpace(self) -> spaces.Box:
        self.action_buffer.clear()
        for _ in range(self.ACTION_BUFFER_SIZE):
            self.action_buffer.append(np.zeros((1, 4), dtype=np.float32))
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1, 4),
            dtype=np.float32,
        )

    def _preprocessAction(self, action: np.ndarray) -> np.ndarray:
        """Map normalized navigation speed to a non-negative PID command."""
        navigation_action = np.asarray(action, dtype=np.float32).copy()
        navigation_action[:, 3] = self._speed_fraction(navigation_action[:, 3])
        return super()._preprocessAction(navigation_action)

    @staticmethod
    def _speed_fraction(command: np.ndarray) -> np.ndarray:
        """Map the policy's ``[-1, 1]`` speed channel continuously to ``[0, 1]``."""
        return (np.clip(command, -1.0, 1.0) + 1.0) / 2.0

    def _computeObs(self) -> np.ndarray:
        state = self._getDroneStateVector(0)
        position = state[0:3]
        relative_goal = np.asarray(self.course_layout.goal) - position
        extent = self.course_config.arena_half_extent
        ceiling = self.course_config.ceiling_height

        normalized_position = np.array(
            [position[0] / extent, position[1] / extent, position[2] / ceiling]
        )
        normalized_goal = relative_goal / (2 * extent)
        normalized_velocity = state[10:13] / 3.0
        normalized_attitude = state[7:10] / np.pi
        normalized_angular_velocity = state[13:16] / 10.0
        self._latest_ranges = self.range_sensor.read(
            client_id=self.CLIENT,
            position=position,
            quaternion=state[3:7],
            ignored_body_id=int(self.DRONE_IDS[0]),
        )
        if self._sensor_noise_std:
            self._latest_ranges = np.clip(
                self._latest_ranges
                + self.np_random.normal(
                    0.0,
                    self._sensor_noise_std,
                    size=self._latest_ranges.shape,
                ),
                0.0,
                1.0,
            ).astype(np.float32)
        observation = np.concatenate(
            (
                normalized_position,
                normalized_goal,
                normalized_velocity,
                normalized_attitude,
                normalized_angular_velocity,
                self._latest_ranges,
            )
        )
        return (
            np.clip(observation, -1.0, 1.0)
            .astype(np.float32)
            .reshape(1, 15 + self.range_sensor.ray_count)
        )

    def _computeReward(self) -> float:
        distance = self._distance_to_goal()
        progress = self._previous_distance - distance
        self._previous_distance = distance

        reward = 4.0 * progress - 0.01
        reward -= 0.03 * float(np.linalg.norm(self.rpy[0, :2]))
        goal_altitude = float(self.course_layout.goal[2])
        reward -= self.ALTITUDE_ERROR_WEIGHT * abs(self.pos[0, 2] - goal_altitude)
        nearest_clearance = float(np.min(self._latest_ranges))
        if nearest_clearance < 0.2:
            reward -= 0.2 * (0.2 - nearest_clearance) / 0.2
        if distance <= self.GOAL_RADIUS:
            reward += 10.0
        if self._has_collision():
            reward -= 10.0
        elif self._is_outside_arena():
            reward -= self.OUT_OF_BOUNDS_PENALTY
        elif self._has_timed_out():
            reward -= self.TIMEOUT_PENALTY
        return float(reward)

    def _computeTerminated(self) -> bool:
        return (
            self._distance_to_goal() <= self.GOAL_RADIUS
            or self._has_collision()
            or self._is_outside_arena()
        )

    def _computeTruncated(self) -> bool:
        return self._has_timed_out()

    def _is_outside_arena(self) -> bool:
        """Return whether the drone has left the navigable flight volume."""
        position = self.pos[0]
        extent = self.course_config.arena_half_extent
        return bool(
            abs(position[0]) > extent
            or abs(position[1]) > extent
            or position[2] < 0.05
            or position[2] > self.course_config.ceiling_height
        )

    def _has_timed_out(self) -> bool:
        """Return whether the episode has exhausted its simulation time."""
        return bool(
            self.step_counter / self.PYB_FREQ >= self.EPISODE_LENGTH_SECONDS
        )

    def _computeInfo(self) -> dict[str, Any]:
        distance = self._distance_to_goal()
        collision = self._has_collision()
        return {
            "distance_to_goal": distance,
            "is_success": distance <= self.GOAL_RADIUS,
            "collision": collision,
            "minimum_clearance": float(np.min(self._latest_ranges))
            * self.range_sensor.config.max_distance,
            "difficulty": self.difficulty,
            "mass_scale": self._mass_scale,
            "motor_scale": self._motor_scale,
            "wind_force": self._wind_force.copy(),
        }

    def _distance_to_goal(self) -> float:
        if self.course_layout is None:
            return 0.0
        return float(
            np.linalg.norm(np.asarray(self.course_layout.goal) - self.pos[0])
        )

    def _has_collision(self) -> bool:
        if not hasattr(self, "DRONE_IDS"):
            return False
        collidable_bodies = [self.PLANE_ID, *self.obstacle_ids, *self.wall_ids]
        return any(
            p.getContactPoints(
                bodyA=int(self.DRONE_IDS[0]),
                bodyB=body_id,
                physicsClientId=self.CLIENT,
            )
            for body_id in collidable_bodies
        )

    def _physics(self, rpm: np.ndarray, nth_drone: int) -> None:
        scaled_rpm = np.asarray(rpm) * np.sqrt(self._motor_scale)
        super()._physics(scaled_rpm, nth_drone)
        if np.any(self._wind_force):
            p.applyExternalForce(
                int(self.DRONE_IDS[nth_drone]),
                -1,
                forceObj=self._wind_force,
                posObj=self.pos[nth_drone],
                flags=p.WORLD_FRAME,
                physicsClientId=self.CLIENT,
            )
