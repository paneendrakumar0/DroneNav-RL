from pathlib import Path


def test_imports():
    import gym_pybullet_drones
    import gym_pybullet_drones.control
    import gym_pybullet_drones.envs
    import gym_pybullet_drones.examples
    import gym_pybullet_drones.utils


def test_packaged_assets_are_available():
    from gym_pybullet_drones.utils.assets import asset_path

    assert Path(asset_path("cf2x.urdf")).is_file()
