from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch a reproducible LeRobot ACT or SmolVLA training run"
    )
    parser.add_argument("policy", choices=("act", "smolvla"))
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="local LeRobotDataset root; omit for a Hub dataset",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if importlib.util.find_spec("lerobot") is None:
        raise SystemExit(
            "LeRobot is not installed in this interpreter; use the isolated env_lerobot environment."
        )
    config = yaml.safe_load(
        (ROOT / "configs" / f"{args.policy}.yaml").read_text(encoding="utf-8")
    )
    policy_argument = (
        "--policy.type=act"
        if args.policy == "act"
        else "--policy.path=lerobot/smolvla_base"
    )
    accumulation = int(config["gradient_accumulation_steps"])
    command = [
        sys.executable,
        str(ROOT / "scripts/train_with_accumulation.py"),
        "--accumulation-steps",
        str(accumulation),
        "--",
        policy_argument,
        "--policy.device=cuda",
        f"--dataset.repo_id={args.dataset_repo_id}",
        f"--output_dir={args.output}",
        f"--batch_size={config['batch_size']}",
        f"--steps={int(config['steps']) * accumulation}",
        f"--seed={config['seed']}",
        f"--save_freq={int(config['save_every_steps']) * accumulation}",
        "--wandb.enable=false",
    ]
    if args.dataset_root:
        command.append(f"--dataset.root={args.dataset_root}")
    if args.policy == "smolvla":
        command.append(
            f"--policy.freeze_vision_encoder={str(config['freeze_vision_encoder']).lower()}"
        )
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
