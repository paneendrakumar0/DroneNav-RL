# DroneNav-RL

Autonomous quadcopter navigation with reinforcement learning, range sensing,
curriculum training, and reproducible PyBullet evaluation.

DroneNav-RL extends
[`gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones) with a
complete obstacle-navigation task. It runs without physical hardware and keeps
the learning policy above a conventional velocity PID flight controller.

## Project Snapshot

| | |
| --- | --- |
| **My work** | Built the navigation environment, range-sensor observation model, reward design, curriculum, domain randomization, baselines, evaluation tools, and tests |
| **Stack** | Python, PyBullet, Gymnasium, Stable-Baselines3 PPO, NumPy |
| **Demo** | Install the package, then follow [Visualize](#visualize) for an interactive flight or [Evaluate](#evaluate) for reproducible metrics |

## Highlights

- Seeded 3D obstacle-course generation with physical walls and collisions
- Twelve body-frame range rays for horizontal and vertical perception
- Goal, pose, velocity, attitude, angular-rate, and clearance observations
- Dense progress rewards with explicit success and collision outcomes
- Four-stage PPO curriculum from clear air to randomized dense courses
- Mass, motor, wind, and sensor-noise domain randomization
- Reactive PID-guidance and random-policy baselines
- Repeatable evaluation seeds, JSON/CSV metrics, and comparison plots
- Headless tests and optional real-time PyBullet visualization

## How it works

```text
course generator ──> PyBullet world ──> range + state observation
                                              │
                         ┌────────────────────┼────────────────────┐
                         │                    │                    │
                    random policy      reactive baseline       PPO policy
                         │                    │                    │
                         └────────────────────┼────────────────────┘
                                              │
                                  velocity PID flight control
                                              │
                                   metrics and trajectory plots
```

The policy emits a desired 3D velocity direction and speed. The simulator's PID
controller converts that command into individual motor RPMs, keeping the
learning problem focused on navigation rather than low-level attitude control.

## Installation

Python 3.10 through 3.12 is recommended.

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### Linux or macOS

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e .
```

PyBullet may compile from source when a wheel is unavailable for the selected
Python and operating-system combination.

## Train

```powershell
.\.venv\Scripts\python.exe -m gym_pybullet_drones.examples.train_navigation `
  --timesteps 100000 `
  --run-name first-run
```

Equivalent installed command:

```text
dronenav-train --timesteps 100000 --run-name first-run
```

Training outputs are stored under `results/navigation/<run-name>/`:

- `config.json` — complete experiment configuration
- `monitor/` — episode logs
- `checkpoints/` — periodic PPO checkpoints
- `best_model/` — best evaluation checkpoint
- `evaluation/` — evaluation history
- `final_model.zip` — final policy

The curriculum automatically advances through:

| Stage | Obstacles | Sensor noise | Wind | Physics variation |
|---:|---:|---:|---:|---:|
| 0 | 0 | none | none | none |
| 1 | 2 | low | low | ±2% |
| 2 | 4 | medium | medium | approximately ±5% |
| 3 | 6 | high | high | up to ±10% |

## Evaluate

Benchmark the random and reactive baselines:

```powershell
.\.venv\Scripts\python.exe -m gym_pybullet_drones.examples.evaluate_navigation `
  --episodes 20 `
  --difficulty 3 `
  --output results\benchmark
```

Include a trained PPO model:

```powershell
.\.venv\Scripts\python.exe -m gym_pybullet_drones.examples.evaluate_navigation `
  --model results\navigation\first-run\final_model.zip `
  --episodes 20
```

The report contains:

- Success and collision rates
- Total reward and final goal distance
- Path length and episode duration
- Minimum obstacle clearance
- Mean action magnitude
- Per-episode CSV data
- Controller comparison and trajectory plots

## Visualize

Play the reactive controller:

```text
dronenav-play --controller reactive --difficulty 3 --seed 100
```

Play a learned policy:

```text
dronenav-play --controller ppo --model results/navigation/first-run/final_model.zip
```

## Environment interface

`NavigationAviary` follows the Gymnasium API.

The 27-value observation contains:

- Normalized position: 3
- Relative goal vector: 3
- Linear velocity: 3
- Roll, pitch, and yaw: 3
- Angular velocity: 3
- Normalized range readings: 12

The four-value action contains:

- Desired velocity direction: x, y, z
- Speed fraction

Example:

```python
from gym_pybullet_drones.envs.NavigationAviary import NavigationAviary

environment = NavigationAviary(difficulty=2)
observation, info = environment.reset(seed=42)

action = environment.action_space.sample()
observation, reward, terminated, truncated, info = environment.step(action)
environment.close()
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite covers course reproducibility, asset loading, Gymnasium compliance,
collision termination, range sensing, reactive control, curriculum
randomization, PPO training and saving, evaluation reports, and the original
simulator examples.

## Project structure

```text
gym_pybullet_drones/
├── envs/NavigationAviary.py
├── navigation/
│   ├── controllers.py
│   ├── course.py
│   ├── curriculum.py
│   ├── evaluation.py
│   ├── sensors.py
│   └── training.py
└── examples/
    ├── train_navigation.py
    ├── evaluate_navigation.py
    └── play_navigation.py
tests/
```

## Upstream and license

This repository is derived from
[`utiasDSL/gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones),
which provides the Crazyflie models, PyBullet flight physics, controllers, and
original examples. The upstream IROS 2021 work is described in:

> Jacopo Panerati, Hehui Zheng, SiQi Zhou, James Xu, Amanda Prorok, and Angela
> P. Schoellig. “Learning to Fly—a Gym Environment with PyBullet Physics for
> Reinforcement Learning of Multi-agent Quadcopter Control.”

DroneNav-RL remains available under the included MIT license. See
[`CITATION.cff`](CITATION.cff) for the upstream citation metadata.
