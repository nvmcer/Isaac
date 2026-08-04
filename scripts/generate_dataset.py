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
        pending = [
            seed
            for seed in range(args.episodes_per_task)
            if not manager.reserve(task_id, seed).exists
        ]
        if not pending:
            continue
        result_file = args.output / f"{task_id}-generation.json"
        command = [
            str(args.python),
            str(ROOT / "sim_examples" / "minimal_franka_pick_place.py"),
            "--headless",
            "--instruction",
            paraphrases[0],
            "--seeds",
            ",".join(map(str, pending)),
            "--record-dir",
            str(manager.success_dir),
            "--result-file",
            str(result_file),
        ]
        subprocess.run(command, check=False)
        if not result_file.exists():
            raise RuntimeError(f"Simulator did not write {result_file}")
        for result in json.loads(result_file.read_text(encoding="utf-8"))["results"]:
            if not result["success"]:
                manager.log_failure(
                    task_id, result["seed"], "physical_success_condition_failed"
                )
    print(json.dumps(manager.quality_report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
