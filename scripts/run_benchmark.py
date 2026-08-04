from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from vla_sim.benchmark import Benchmark, EpisodeMetrics

ROOT = Path(__file__).resolve().parents[1]


def split_arguments(split: str) -> list[str]:
    """Map each declared generalization split to an observable scene/control change."""
    if split == "unseen_language":
        return ["--instruction", "请把红色积木拿起来放到蓝色容器中"]
    if split == "shuffled_language_control":
        return ["--policy-instruction", "抓起绿色方块，放入黄色盒子里"]
    if split == "distractors":
        return ["--distractors", "2"]
    if split == "unseen_color_combination":
        return ["--instruction", "抓起绿色方块，放入黄色盒子里"]
    if split in {"unseen_position", "lighting", "camera_perturbation"}:
        return ["--variation-profile", split]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the complete VLA benchmark matrix"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--python", type=Path, default=ROOT / "env_isaaclab/Scripts/python.exe"
    )
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--smolvla-checkpoint", type=Path)
    parser.add_argument("--policies", nargs="+")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    policies = args.policies or config["policies"]
    checkpoints = {"act": args.act_checkpoint, "smolvla": args.smolvla_checkpoint}
    for policy in policies:
        if policy != "scripted" and checkpoints.get(policy) is None:
            parser.error(f"--{policy}-checkpoint is required for policy {policy}")

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    benchmark = Benchmark(
        args.output,
        {
            "code_version": revision or "uncommitted",
            "config": str(args.config),
            "data_version": "lerobot-0.4.3",
            "act_checkpoint": str(args.act_checkpoint or "not-run"),
            "smolvla_checkpoint": str(args.smolvla_checkpoint or "not-run"),
        },
    )
    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    count = int(config["seeds_per_split"])
    for split_index, split in enumerate(config["splits"]):
        seeds = [split_index * 10_000 + seed for seed in range(count)]
        for policy in policies:
            result_path = raw_dir / f"{policy}-{split}.json"
            command = [
                str(args.python),
                str(ROOT / "sim_examples/minimal_franka_pick_place.py"),
                "--headless",
                "--seeds",
                ",".join(map(str, seeds)),
                "--max-steps",
                str(config["max_steps"]),
                "--stable-frames",
                str(config["stable_frames"]),
                "--result-file",
                str(result_path),
                *split_arguments(split),
            ]
            if policy != "scripted":
                checkpoint = checkpoints[policy]
                command += ["--policy-checkpoint", str(checkpoint)]
                if checkpoint.is_dir():
                    command += [
                        "--policy-python",
                        str(ROOT / "env_lerobot/Scripts/python.exe"),
                    ]
            subprocess.run(command, cwd=ROOT, check=True)
            results = json.loads(result_path.read_text(encoding="utf-8"))["results"]
            for result in results:
                benchmark.add(
                    EpisodeMetrics(
                        policy=policy,
                        split=split,
                        seed=result["seed"],
                        grasp_success=result["grasp_success"],
                        place_success=result["place_success"],
                        task_success=result["success"],
                        timeout=result["timeout"],
                        duration_s=result["duration_s"],
                        inference_latency_ms=result["mean_inference_latency_ms"],
                        peak_vram_mb=result["peak_vram_mb"],
                        action_roughness=result["action_roughness"],
                    )
                )
            benchmark.write()
    paths = benchmark.write()
    print(paths.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
