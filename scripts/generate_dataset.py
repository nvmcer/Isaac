from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_sim.dataset import load_episode_metadata
from vla_sim.generation import DatasetManager
from vla_sim.language import supported_instructions
from vla_sim.splits import make_splits


def episode_seeds(directory: Path, task_id: str) -> set[int]:
    return {
        int(load_episode_metadata(path)["seed"])
        for path in directory.glob(f"{task_id}-*.npz")
    }


def failed_seeds(manager: DatasetManager, task_id: str, partition: str) -> set[int]:
    seeds: set[int] = set()
    for path in manager.failure_dir.glob(f"{task_id}-*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("partition", "success") == partition:
            seeds.add(int(record["seed"]))
    return seeds


def next_seeds(excluded: set[int], count: int) -> list[int]:
    result: list[int] = []
    candidate = 0
    while len(result) < count:
        if candidate not in excluded:
            result.append(candidate)
        candidate += 1
    return result


def run_batch(
    args: argparse.Namespace,
    manager: DatasetManager,
    task_id: str,
    wording: str,
    seeds: list[int],
    partition: str,
    batch_index: int,
) -> None:
    attempts = args.output / "attempts"
    destination = manager.success_dir
    if partition == "unseen_language":
        attempts /= "unseen_language"
        destination = manager.unseen_language_dir
    result_file = args.output / f"{task_id}-{partition}-{batch_index}.json"
    command = [
        str(args.python),
        str(ROOT / "sim_examples" / "minimal_franka_pick_place.py"),
        "--headless",
        "--instruction",
        wording,
        "--seeds",
        ",".join(map(str, seeds)),
        "--record-dir",
        str(attempts),
        "--result-file",
        str(result_file),
        "--distractors",
        str(args.distractors),
        "--variation-profile",
        args.variation_profile,
    ]
    subprocess.run(command, check=True)
    if not result_file.exists():
        raise RuntimeError(f"Simulator did not write {result_file}")
    for result in json.loads(result_file.read_text(encoding="utf-8"))["results"]:
        reservation = (
            manager.reserve(task_id, result["seed"])
            if partition == "success"
            else manager.reserve_unseen_language(task_id, result["seed"])
        )
        attempt = attempts / f"{reservation.episode_id}.npz"
        if result["success"]:
            destination.mkdir(parents=True, exist_ok=True)
            attempt.replace(reservation.path)
        else:
            manager.log_failure(
                task_id,
                result["seed"],
                "physical_success_condition_failed",
                partition=partition,
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate resumable four-task expert demonstrations"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "vla_multitask")
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument("--language-holdout-per-task", type=int, default=10)
    parser.add_argument("--distractors", type=int, default=0)
    parser.add_argument(
        "--variation-profile",
        choices=("training", "unseen_position", "lighting", "camera_perturbation"),
        default="training",
    )
    parser.add_argument(
        "--python", type=Path, default=ROOT / "env_isaaclab" / "Scripts" / "python.exe"
    )
    args = parser.parse_args()
    if args.episodes_per_task < 10:
        parser.error("--episodes-per-task must be at least 10")
    manager = DatasetManager(args.output)

    for task_id, paraphrases in supported_instructions().items():
        batch_index = 0
        while True:
            successes = episode_seeds(manager.success_dir, task_id)
            needed = args.episodes_per_task - len(successes)
            if needed <= 0:
                break
            failures = failed_seeds(manager, task_id, "success")
            pending = next_seeds(successes | failures, needed)
            groups: dict[str, list[int]] = {}
            train_wordings = paraphrases[:-1]
            for seed in pending:
                wording = train_wordings[seed % len(train_wordings)]
                groups.setdefault(wording, []).append(seed)
            for wording, seeds in groups.items():
                run_batch(
                    args, manager, task_id, wording, seeds, "success", batch_index
                )
                batch_index += 1

        base_seeds = sorted(episode_seeds(manager.success_dir, task_id))[
            : args.episodes_per_task
        ]
        split = make_splits(base_seeds, paraphrases, held_out_language=paraphrases[-1])
        valid_language_seeds = episode_seeds(
            manager.unseen_language_dir, task_id
        ) & set(split.train_seeds)
        while len(valid_language_seeds) < args.language_holdout_per_task:
            failures = failed_seeds(manager, task_id, "unseen_language")
            candidates = [
                seed
                for seed in split.train_seeds
                if seed not in valid_language_seeds and seed not in failures
            ]
            needed = args.language_holdout_per_task - len(valid_language_seeds)
            pending = candidates[:needed]
            if not pending:
                raise RuntimeError(f"No holdout candidates remain for {task_id}")
            run_batch(
                args,
                manager,
                task_id,
                paraphrases[-1],
                pending,
                "unseen_language",
                batch_index,
            )
            batch_index += 1
            valid_language_seeds = episode_seeds(
                manager.unseen_language_dir, task_id
            ) & set(split.train_seeds)

        split_path = args.output / f"{task_id}-splits.json"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(
                {
                    "train_seeds": split.train_seeds,
                    "validation_seeds": split.validation_seeds,
                    "test_seeds": split.test_seeds,
                    "unseen_position_seeds": split.test_seeds,
                    "train_instructions": split.train_instructions,
                    "test_instructions": split.test_instructions,
                    "unseen_language_seeds": sorted(valid_language_seeds)[
                        : args.language_holdout_per_task
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print(json.dumps(manager.quality_report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
