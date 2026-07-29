import json

from gym_pybullet_drones.navigation.controllers import (
    RandomNavigationController,
    ReactiveNavigationController,
)
from gym_pybullet_drones.navigation.evaluation import (
    evaluate_controller,
    save_benchmark,
)


def test_random_controller_is_reproducible():
    controller = RandomNavigationController()
    controller.reset(5)
    first, _ = controller.predict(None)
    controller.reset(5)
    second, _ = controller.predict(None)

    assert (first == second).all()


def test_evaluation_writes_metrics_and_plots(tmp_path):
    reactive = evaluate_controller(
        ReactiveNavigationController(),
        name="reactive",
        seeds=[4],
        difficulty=0,
        max_steps=10,
    )
    paths = save_benchmark([reactive], tmp_path)

    assert all(path.is_file() for path in paths.values())
    payload = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert payload["summary"][0]["controller"] == "reactive"
    assert payload["summary"][0]["episodes"] == 1
