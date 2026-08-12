import numpy as np
import pybullet as p
from gymnasium.utils.env_checker import check_env

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary


def test_navigation_environment_matches_gymnasium_api():
    environment = NavigationAviary()
    try:
        check_env(environment, skip_render_check=True)
    finally:
        environment.close()


def test_seed_reproduces_obstacle_layout():
    environment = NavigationAviary()
    try:
        first_observation, _ = environment.reset(seed=42)
        first_layout = environment.course_layout
        second_observation, _ = environment.reset(seed=42)

        assert first_layout == environment.course_layout
        np.testing.assert_allclose(first_observation, second_observation)
        assert environment.observation_space.contains(second_observation)
    finally:
        environment.close()


def test_normalized_speed_command_maps_continuously_to_fraction():
    commands = np.array([-1.0, 0.0, 1.0], dtype=np.float32)

    np.testing.assert_allclose(
        NavigationAviary._speed_fraction(commands),
        [0.0, 0.5, 1.0],
    )


def test_reward_penalizes_altitude_error_before_boundary_escape():
    environment = NavigationAviary(difficulty=0)
    try:
        environment.reset(seed=5)
        goal_altitude = environment.course_layout.goal[2]
        environment._previous_distance = environment._distance_to_goal()
        reward_at_goal_altitude = environment._computeReward()

        elevated_position = environment.pos[0].copy()
        elevated_position[2] = goal_altitude + 0.5
        p.resetBasePositionAndOrientation(
            int(environment.DRONE_IDS[0]),
            elevated_position,
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=environment.CLIENT,
        )
        environment._updateAndStoreKinematicInformation()
        environment._previous_distance = environment._distance_to_goal()
        reward_above_goal_altitude = environment._computeReward()

        assert reward_above_goal_altitude < reward_at_goal_altitude
        np.testing.assert_allclose(
            reward_at_goal_altitude - reward_above_goal_altitude,
            environment.ALTITUDE_ERROR_WEIGHT * 0.5,
            atol=1e-6,
        )
    finally:
        environment.close()


def test_collision_ends_episode():
    environment = NavigationAviary()
    try:
        environment.reset(seed=3)
        obstacle_position = environment.course_layout.obstacles[0].center
        p.resetBasePositionAndOrientation(
            int(environment.DRONE_IDS[0]),
            obstacle_position,
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=environment.CLIENT,
        )
        p.performCollisionDetection(physicsClientId=environment.CLIENT)
        environment._updateAndStoreKinematicInformation()

        assert environment._has_collision()
        assert environment._computeTerminated()
    finally:
        environment.close()


def test_leaving_flight_volume_is_penalized_and_terminated():
    environment = NavigationAviary(difficulty=0)
    try:
        environment.reset(seed=5)
        outside_position = [
            0.0,
            0.0,
            environment.course_config.ceiling_height + 0.1,
        ]
        p.resetBasePositionAndOrientation(
            int(environment.DRONE_IDS[0]),
            outside_position,
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=environment.CLIENT,
        )
        environment._updateAndStoreKinematicInformation()
        environment._previous_distance = environment._distance_to_goal()

        assert environment._is_outside_arena()
        assert environment._computeTerminated()
        assert not environment._computeTruncated()
        assert environment._computeReward() <= -environment.OUT_OF_BOUNDS_PENALTY
    finally:
        environment.close()
