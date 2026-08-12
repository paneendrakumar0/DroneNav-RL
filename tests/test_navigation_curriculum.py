import numpy as np

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary


def test_difficulty_changes_course_and_randomization():
    environment = NavigationAviary(difficulty=0)
    try:
        environment.set_difficulty(3)
        _, info = environment.reset(seed=17)

        assert environment.difficulty == 3
        assert len(environment.course_layout.obstacles) == 6
        assert 0.9 <= info["mass_scale"] <= 1.1
        assert 0.92 <= info["motor_scale"] <= 1.08
        assert np.linalg.norm(info["wind_force"]) <= 0.012 + 1e-12
    finally:
        environment.close()


def test_domain_randomization_is_seeded():
    environment = NavigationAviary(difficulty=3)
    try:
        _, first_info = environment.reset(seed=22)
        _, second_info = environment.reset(seed=22)

        assert first_info["mass_scale"] == second_info["mass_scale"]
        assert first_info["motor_scale"] == second_info["motor_scale"]
        np.testing.assert_allclose(
            first_info["wind_force"],
            second_info["wind_force"],
        )
    finally:
        environment.close()
