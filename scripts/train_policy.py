from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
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
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="checkpoint pretrained_model/train_config.json to resume",
    )
    parser.add_argument(
        "--steps", type=int, help="optimizer steps; defaults to the policy config"
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        help="optimizer-step checkpoint interval; defaults to the policy config",
    )
    args = parser.parse_args()
    if importlib.util.find_spec("lerobot") is None:
        raise SystemExit(
            "LeRobot is not installed in this interpreter; use the isolated env_lerobot environment."
        )
    config = yaml.safe_load(
        (ROOT / "configs" / f"{args.policy}.yaml").read_text(encoding="utf-8")
    )
    base_model = None
    if args.policy == "act":
        policy_argument = "--policy.type=act"
    else:
        from huggingface_hub import snapshot_download

        base_model = snapshot_download(
            "lerobot/smolvla_base", local_files_only=True
        )
        policy_argument = f"--policy.path={base_model}"
    accumulation = int(config["gradient_accumulation_steps"])
    optimizer_steps = args.steps or int(config["steps"])
    save_every_steps = args.save_every_steps or int(config["save_every_steps"])
    starting_micro_step = 0
    if args.resume_from:
        training_state = args.resume_from.parent.parent / "training_state"
        starting_micro_step = int(
            json.loads(
                (training_state / "training_step.json").read_text(encoding="utf-8")
            )["step"]
        )
    target_micro_step = starting_micro_step + optimizer_steps * accumulation
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    launch = {
        "policy": args.policy,
        "dataset_repo_id": args.dataset_repo_id,
        "dataset_root": str(args.dataset_root or "hub"),
        "output": str(args.output),
        "code_version": revision or "uncommitted",
        "seed": config["seed"],
        "batch_size": config["batch_size"],
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": int(config["batch_size"]) * accumulation,
        "optimizer_steps": optimizer_steps,
        "starting_micro_step": starting_micro_step,
        "target_micro_step": target_micro_step,
        "resume_from": str(args.resume_from or "new_run"),
        "save_every_optimizer_steps": save_every_steps,
        "policy_config": config,
        "base_model": base_model or "new_act",
        "environment_lock": str(ROOT / "environments" / "lerobot.txt"),
    }
    launch_suffix = (
        f"resume-{target_micro_step}" if args.resume_from else "launch-config"
    )
    launch_path = args.output.with_name(f"{args.output.name}-{launch_suffix}.json")
    launch_path.parent.mkdir(parents=True, exist_ok=True)
    launch_path.write_text(
        json.dumps(launch, indent=2), encoding="utf-8"
    )
    report_path = args.output / "training-run.json"
    if args.resume_from and report_path.exists():
        shutil.copy2(
            report_path,
            args.output / f"training-run-through-step-{starting_micro_step}.json",
        )
    training_arguments = (
        [
            f"--config_path={args.resume_from}",
            "--resume=true",
            f"--steps={target_micro_step}",
            f"--save_freq={save_every_steps * accumulation}",
            "--wandb.enable=false",
        ]
        if args.resume_from
        else [
            policy_argument,
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            f"--policy.chunk_size={config['action_chunk_size']}",
            f"--policy.n_action_steps={config['n_action_steps']}",
            f"--dataset.repo_id={args.dataset_repo_id}",
            f"--output_dir={args.output}",
            f"--batch_size={config['batch_size']}",
            f"--steps={target_micro_step}",
            f"--seed={config['seed']}",
            f"--save_freq={save_every_steps * accumulation}",
            "--wandb.enable=false",
        ]
    )
    command = [
        sys.executable,
        str(ROOT / "scripts/train_with_accumulation.py"),
        "--accumulation-steps",
        str(accumulation),
        "--run-report",
        str(report_path),
        "--",
        *training_arguments,
    ]
    if args.dataset_root and not args.resume_from:
        command.append(f"--dataset.root={args.dataset_root}")
    if args.policy == "smolvla" and not args.resume_from:
        command.extend(
            [
                f"--policy.freeze_vision_encoder={str(config['freeze_vision_encoder']).lower()}",
                "--policy.input_features=null",
            ]
        )
    if config.get("temporal_ensemble_coeff") is not None and not args.resume_from:
        command.append(
            "--policy.temporal_ensemble_coeff="
            f"{config['temporal_ensemble_coeff']}"
        )
    completed = subprocess.run(command, check=False)
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.exists()
        else {}
    )
    checkpoint = args.output / "checkpoints" / "last" / "pretrained_model"
    report.update(
        {
            "returncode": completed.returncode,
            "checkpoint": str(checkpoint),
            "checkpoint_exists": checkpoint.exists(),
        }
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output.exists():
        (args.output / "launch-config.json").write_text(
            json.dumps(launch, indent=2), encoding="utf-8"
        )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
