# VLA Sim

Reproducible language-directed Franka pick-and-place pipeline for Isaac Sim 6.0, implementing roadmap items 01–07 from scene construction through LeRobot export, ACT/SmolVLA training, closed-loop deployment, and generalization reporting.

New to robotics and imitation learning? Start with the Chinese [zero-background project guide](docs/BEGINNER_GUIDE_CN.md).

Start with [the simulation and pipeline guide](sim_examples/README.md). The implementation is deliberately split into two environments:

- `env_isaaclab` runs Isaac Sim, physics, cameras, recording, replay, and closed-loop control.
- `env_lerobot` uses the locked versions in `environments/lerobot.txt` for dataset export and model training.

Quick verification:

```powershell
$env:PYTHONPATH='src'
.\env_isaaclab\Scripts\python.exe -m pytest tests
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --seed 42
```
