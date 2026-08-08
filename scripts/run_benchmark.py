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


def replace_option(command: list[str], option: str, value: str) -> list[str]:
    updated = command.copy()
    index = updated.index(option)
    updated[index + 1] = value
    return updated


def capture_representative_videos(
    args: argparse.Namespace,
    command: list[str],
    policy: str,
    split: str,
    results: list[dict[str, object]],
) -> None:
    if args.skip_representative_videos:
        return
    index_path = args.output / "videos" / "index.json"
    entries = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.exists()
        else []
    )
    existing_labels = {
        str(item["expected_result"])
        for item in entries
        if item["policy"] == policy and item["split"] == split
    }
    for expected, label in ((True, "success"), (False, "failure")):
        if label in existing_labels:
            continue
        candidate = next(
            (item for item in results if bool(item["success"]) is expected), None
        )
        if candidate is None:
            continue
        seed = int(candidate["seed"])
        episode_dir = args.output / "representative_episodes" / policy / split / label
        result_path = episode_dir / "result.json"
        single_command = replace_option(command, "--seeds", str(seed))
        single_command = replace_option(
            single_command, "--result-file", str(result_path)
        )
        single_command += ["--record-dir", str(episode_dir)]
        subprocess.run(single_command, cwd=ROOT, check=True)
        episode_paths = list(episode_dir.glob("*.npz"))
        if len(episode_paths) != 1:
            raise RuntimeError(
                f"Expected one representative episode in {episode_dir}, "
                f"found {len(episode_paths)}"
            )
        video_path = args.output / "videos" / (
            f"{policy}-{split}-{label}-seed-{seed:06d}.mp4"
        )
        subprocess.run(
            [
                str(args.python),
                str(ROOT / "scripts" / "episode_to_video.py"),
                str(episode_paths[0]),
                str(video_path),
            ],
            cwd=ROOT,
            check=True,
        )
        rerun = json.loads(result_path.read_text(encoding="utf-8"))["results"][0]
        entries.append(
            {
                "policy": policy,
                "split": split,
                "seed": seed,
                "expected_result": label,
                "rerun_success": bool(rerun["success"]),
                "video": str(video_path),
                "episode": str(episode_paths[0]),
            }
        )
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the complete VLA benchmark matrix"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--python", type=Path, default=ROOT / "env_isaaclab/Scripts/python.exe"
    )
    parser.add_argument(
        "--policy-python", type=Path, default=ROOT / "env_lerobot/Scripts/python.exe"
    )
    parser.add_argument("--act-checkpoint", type=Path)
    parser.add_argument("--act-rgb-calibration", type=Path)
    parser.add_argument("--smolvla-checkpoint", type=Path)
    parser.add_argument("--policy-action-steps", type=int)
    parser.add_argument("--policy-temporal-ensemble-coeff", type=float)
    parser.add_argument("--act-policy-temporal-ensemble-coeff", type=float)
    parser.add_argument("--smolvla-policy-temporal-ensemble-coeff", type=float)
    parser.add_argument(
        "--policy-action-representation",
        choices=("eef_delta", "eef_offset"),
    )
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--skip-representative-videos", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    policy_action_steps = args.policy_action_steps or config.get(
        "policy_action_steps"
    )
    shared_temporal_ensemble_coeff = (
        args.policy_temporal_ensemble_coeff
        if args.policy_temporal_ensemble_coeff is not None
        else config.get("policy_temporal_ensemble_coeff")
    )
    temporal_ensemble_coefficients = {
        "act": (
            args.act_policy_temporal_ensemble_coeff
            if args.act_policy_temporal_ensemble_coeff is not None
            else shared_temporal_ensemble_coeff
        ),
        "smolvla": (
            args.smolvla_policy_temporal_ensemble_coeff
            if args.smolvla_policy_temporal_ensemble_coeff is not None
            else shared_temporal_ensemble_coeff
        ),
    }
    action_representation = (
        args.policy_action_representation
        or config.get("policy_action_representation", "eef_delta")
    )
    policies = args.policies or config["policies"]
    checkpoints = {"act": args.act_checkpoint, "smolvla": args.smolvla_checkpoint}
    for policy in policies:
        if policy != "scripted" and checkpoints.get(policy) is None:
            parser.error(f"--{policy}-checkpoint is required for policy {policy}")
        if policy != "scripted" and not checkpoints[policy].exists():
            parser.error(f"checkpoint does not exist: {checkpoints[policy]}")

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip()
    )
    provenance = {
        "code_version": f"{revision or 'uncommitted'}{'+dirty' if dirty else ''}",
        "config": str(args.config),
        "data_version": "lerobot-0.4.3",
        "act_checkpoint": str(args.act_checkpoint or "not-run"),
        "act_rgb_calibration": str(args.act_rgb_calibration or "not-used"),
        "smolvla_checkpoint": str(args.smolvla_checkpoint or "not-run"),
        "policy_action_steps": str(policy_action_steps or "checkpoint_default"),
        "act_policy_temporal_ensemble_coeff": str(
            temporal_ensemble_coefficients["act"] or "checkpoint_default"
        ),
        "smolvla_policy_temporal_ensemble_coeff": str(
            temporal_ensemble_coefficients["smolvla"] or "checkpoint_default"
        ),
        "policy_action_representation": action_representation,
    }
    benchmark = Benchmark(args.output, provenance)
    existing_path = args.output / "results.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        existing_provenance = existing.get("provenance", {})
        legacy_provenance = provenance.copy()
        legacy_provenance["policy_temporal_ensemble_coeff"] = (
            legacy_provenance.pop("act_policy_temporal_ensemble_coeff")
        )
        legacy_provenance.pop("smolvla_policy_temporal_ensemble_coeff")
        contains_smolvla = any(
            item.get("policy") == "smolvla" for item in existing.get("episodes", [])
        )
        legacy_upgrade = (
            not contains_smolvla and existing_provenance == legacy_provenance
        )
        if existing_provenance != provenance and not legacy_upgrade:
            raise SystemExit(
                "Existing benchmark provenance differs; use a new --output directory"
            )
        for item in existing.get("episodes", []):
            benchmark.add(EpisodeMetrics(**item))
    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    count = int(config["seeds_per_split"])
    for split_index, split in enumerate(config["splits"]):
        seeds = [split_index * 10_000 + seed for seed in range(count)]
        for policy in policies:
            completed = [
                item
                for item in benchmark.episodes
                if item.policy == policy and item.split == split
            ]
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
                "--resume-result-file",
                *split_arguments(split),
            ]
            if policy != "scripted":
                checkpoint = checkpoints[policy]
                temporal_ensemble_coeff = temporal_ensemble_coefficients[policy]
                command += ["--policy-checkpoint", str(checkpoint)]
                if checkpoint.is_dir():
                    command += [
                        "--policy-python",
                        str(args.policy_python),
                    ]
                    if policy_action_steps is not None:
                        command += [
                            "--policy-action-steps",
                            str(policy_action_steps),
                        ]
                    if temporal_ensemble_coeff is not None:
                        command += [
                            "--policy-temporal-ensemble-coeff",
                            str(temporal_ensemble_coeff),
                        ]
                    command += [
                        "--policy-action-representation",
                        action_representation,
                    ]
                    if policy == "act" and args.act_rgb_calibration is not None:
                        command += [
                            "--rgb-task-calibration",
                            str(args.act_rgb_calibration),
                        ]
            if len(completed) == count:
                capture_representative_videos(
                    args,
                    command,
                    policy,
                    split,
                    [
                        {"seed": item.seed, "success": item.task_success}
                        for item in completed
                    ],
                )
                continue
            subprocess.run(command, cwd=ROOT, check=True)
            results = json.loads(result_path.read_text(encoding="utf-8"))["results"]
            completed_seeds = {item.seed for item in completed}
            for result in results:
                if int(result["seed"]) in completed_seeds:
                    continue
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
            capture_representative_videos(
                args, command, policy, split, results
            )
            benchmark.write()
    paths = benchmark.write()
    print(paths.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
