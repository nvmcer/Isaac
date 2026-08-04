from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_sim.generation import DatasetManager
from vla_sim.language import supported_instructions
from vla_sim.splits import make_splits


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate resumable four-task expert demonstrations"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "vla_multitask")
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument(
        "--python", type=Path, default=ROOT / "env_isaaclab" / "Scripts" / "python.exe"
    )
    args = parser.parse_args()
    manager = DatasetManager(args.output)
    for task_id, paraphrases in supported_instructions().items():
        split = make_splits(
            range(args.episodes_per_task),
            paraphrases,
            held_out_language=paraphrases[-1],
        )
        split_path = args.output / f"{task_id}-splits.json"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(
            json.dumps(
                {
                    "train_seeds": split.train_seeds,
                    "validation_seeds": split.validation_seeds,
                    "test_seeds": split.test_seeds,
                    "train_instructions": split.train_instructions,
                    "test_instructions": split.test_instructions,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        pending = [
            seed
            for seed in range(args.episodes_per_task)
            if not manager.reserve(task_id, seed).exists
        ]
        if not pending:
            continue
        groups: dict[str, list[int]] = {}
        for seed in pending:
            wording = (
                paraphrases[-1]
                if seed in split.test_seeds
                else split.train_instructions[seed % len(split.train_instructions)]
            )
            groups.setdefault(wording, []).append(seed)
        attempts = args.output / "attempts"
        for group_index, (wording, seeds) in enumerate(groups.items()):
            result_file = args.output / f"{task_id}-generation-{group_index}.json"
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
            ]
            subprocess.run(command, check=True)
            if not result_file.exists():
                raise RuntimeError(f"Simulator did not write {result_file}")
            for result in json.loads(result_file.read_text(encoding="utf-8"))[
                "results"
            ]:
                reservation = manager.reserve(task_id, result["seed"])
                attempt = attempts / f"{reservation.episode_id}.npz"
                if result["success"]:
                    manager.success_dir.mkdir(parents=True, exist_ok=True)
                    attempt.replace(reservation.path)
                else:
                    manager.log_failure(
                        task_id, result["seed"], "physical_success_condition_failed"
                    )
    print(json.dumps(manager.quality_report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
