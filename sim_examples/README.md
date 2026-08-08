# VLA pick-and-place simulation (roadmap 01–07)

This standalone project runs directly on Isaac Sim 6.0 and never imports Isaac Lab. It provides a physically verified Franka scene, language-selected tasks, LeRobot-compatible episode exports, resumable data generation, ACT/SmolVLA training configurations, and a common benchmark schema.

## 1. Run and verify the scene

```powershell
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --seed 42
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --benchmark-100
```

Add `--keep-open` to a graphical run to leave the final scene open until the
Isaac Sim window is closed manually. Multiple tested layouts can be watched in
one session with `--seeds 0,2,50 --keep-open`.

The scene contains the official NVIDIA Franka Panda, red and green dynamic cubes, blue and yellow open-top boxes, a ground plane, dome light, and fixed 320×240 RGB camera. A seed changes reachable cube/box positions. The seven logged phases are approach, descend, grasp, lift, transport, release, and retreat.

Success is not inferred from finishing the script. The selected cube must be inside the selected box, below 11 cm, moving below 3 cm/s, for 30 consecutive physics frames. Results are written to `artifacts/last-run.json`; the fixed benchmark uses seeds 0–99 and must reach at least 95%.

## 2. Language tasks and safe rejection

```powershell
$env:PYTHONPATH='src'
.\env_isaaclab\Scripts\python.exe -m vla_sim.cli parse '把绿色积木放到黄色容器'
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --instruction 'pick up the red block and place it in the yellow bin'
```

Only a validated `{object_id, target_id, instruction}` reaches execution. Missing, ambiguous, and unsupported colors exit before Isaac Sim starts, leaving the robot untouched.

## 3. Record, inspect, and replay

```powershell
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --seed 7 --record-dir .\data\demo
$env:PYTHONPATH='src'
.\env_isaaclab\Scripts\python.exe -m vla_sim.cli inspect .\data\demo\red_cube_to_blue_box-seed-000007.npz
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --replay-episode .\data\demo\red_cube_to_blue_box-seed-000007.npz
```

Each 20 Hz episode stores RGB, nine robot/gripper joint states, 7D end-effector delta-pose plus binary-gripper actions, timestamps, language, task, seed, result, and randomization metadata. Validation catches length mismatch, empty/truncated arrays, bad image/action shapes, NaN/Inf, and non-monotonic timestamps. The format is a portable capture plus a locked `lerobot==0.4.3` export contract; simulation and training environments are intentionally separate.

Export inside the isolated LeRobot environment. The exporter uses the official v0.4.3 `create → add_frame → save_episode → finalize` lifecycle, reloads the resulting dataset, and writes `integrity-check.json`.

```powershell
$env:PYTHONPATH='src'
.\env_lerobot\Scripts\python.exe .\scripts\export_lerobot.py .\data\vla_multitask\success .\data\lerobot_v3 --repo-id local/vla_multitask
```

## 4. Generate the four-task dataset

```powershell
.\env_isaaclab\Scripts\python.exe .\scripts\generate_dataset.py --episodes-per-task 100 --output .\data\vla_multitask
```

Generation is seed-addressed and resumable: valid existing IDs are skipped, only physically successful episodes enter `success/`, and failures are retained separately with reasons. `quality-report.json` summarizes task counts, lengths, success/failure counts, action ranges, and integrity anomalies. Use `vla_sim.splits.make_splits` for seed-disjoint 80/10/10 partitions and an explicit held-out language rewrite.

## 5–6. Train ACT and SmolVLA

Create a separate Python 3.12 environment from `environments/lerobot.txt`; do not install LeRobot into the Isaac Sim environment. The supplied configs use small batches and gradient accumulation for a 12 GB RTX 4070 Ti, and SmolVLA freezes its vision encoder.

```powershell
.\env_lerobot\Scripts\python.exe .\scripts\train_policy.py act --dataset-repo-id local/vla_multitask --dataset-root .\data\lerobot_v3 --output .\outputs\act
.\env_lerobot\Scripts\python.exe .\scripts\train_policy.py smolvla --dataset-repo-id local/vla_multitask --dataset-root .\data\lerobot_v3 --output .\outputs\smolvla
```

Policy inputs are restricted to fixed-camera RGB, deployable robot state, and (SmolVLA only) language. Object pose, segmentation, and scripted phase are explicitly excluded. The deployment adapter accepts either TorchScript or a native LeRobot checkpoint directory and applies translation, rotation, and gripper safety constraints before control.

Run a fully automatic closed-loop deployment directly from a native training checkpoint (the policy worker remains in the isolated LeRobot environment):

```powershell
.\env_isaaclab\Scripts\python.exe .\sim_examples\minimal_franka_pick_place.py --headless --instruction '抓起红色方块，放入蓝色盒子里' --policy-checkpoint .\outputs\act\checkpoints\last\pretrained_model --policy-python .\env_lerobot\Scripts\python.exe
```

## 7. Generalization benchmark

`configs/benchmark.yaml` fixes 50 episodes per split, 600 steps, the common physical criterion, seven distribution shifts, three policies, and all required metrics. Run the complete configured matrix and produce machine-readable JSON plus a Markdown scorecard:

```powershell
$env:PYTHONPATH='src'
.\env_isaaclab\Scripts\python.exe .\scripts\run_benchmark.py --output .\artifacts\benchmark-report --act-checkpoint .\outputs\act\checkpoints\last\pretrained_model --smolvla-checkpoint .\outputs\smolvla\checkpoints\last\pretrained_model
```

For learned policies, retain the checkpoint ID, data version, code commit, latency/VRAM measurements, and representative success/failure videos alongside each run. Compare correct-language and shuffled-language SmolVLA runs; the target gap is at least 20 percentage points.
