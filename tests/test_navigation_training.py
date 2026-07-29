from gym_pybullet_drones.navigation.training import TrainingConfig, train_navigation


def test_ppo_training_smoke_run(tmp_path):
    config = TrainingConfig(
        total_timesteps=64,
        n_steps=32,
        batch_size=16,
        checkpoint_freq=0,
        eval_freq=0,
        output_dir=tmp_path,
    )

    model_path = train_navigation(config, run_name="smoke", verbose=0)

    assert model_path.is_file()
    assert (tmp_path / "smoke" / "config.json").is_file()
