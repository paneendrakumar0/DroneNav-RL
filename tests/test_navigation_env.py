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
