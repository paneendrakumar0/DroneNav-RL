import numpy as np

from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary
from gym_pybullet_drones.navigation.controllers import ReactiveNavigationController


def test_reactive_controller_produces_valid_action():
    environment = NavigationAviary()
    try:
        observation, _ = environment.reset(seed=8)
        controller = ReactiveNavigationController()
        action, state = controller.predict(observation)

        assert state is None
        assert controller.supports(environment.action_space)
        assert environment.action_space.contains(action)
    finally:
        environment.close()


def test_reactive_controller_responds_to_front_obstacle():
    controller = ReactiveNavigationController()
    clear_observation = np.zeros((1, 27), dtype=np.float32)
    clear_observation[0, 3] = 1.0
    clear_observation[0, 15:] = 1.0
    blocked_observation = clear_observation.copy()
    blocked_observation[0, 15] = 0.05

    clear_action, _ = controller.predict(clear_observation)
    blocked_action, _ = controller.predict(blocked_observation)

    assert blocked_action[0, 0] < clear_action[0, 0]
    assert blocked_action[0, 3] < clear_action[0, 3]
