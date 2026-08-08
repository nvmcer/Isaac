"""Validate the complete four-task dataset against roadmap item 04."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_sim.dataset import Episode, validate_episode
from vla_sim.generation import DatasetManager
from vla_sim.language import supported_instructions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument("--language-holdout-per-task", type=int, default=10)
    args = parser.parse_args()

    errors: list[str] = []
    task_checks: dict[str, object] = {}
    for task_id in supported_instructions():
        manifest_path = args.dataset / f"{task_id}-splits.json"
        if not manifest_path.exists():
            errors.append(f"missing manifest: {manifest_path.name}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train = set(map(int, manifest["train_seeds"]))
        validation = set(map(int, manifest["validation_seeds"]))
        unseen_position = set(map(int, manifest["unseen_position_seeds"]))
        unseen_language = set(map(int, manifest["unseen_language_seeds"]))
        if train & validation or train & unseen_position or validation & unseen_position:
            errors.append(f"{task_id}: seed leakage between base partitions")
        if not unseen_language.issubset(train):
            errors.append(
                f"{task_id}: unseen-language scenes are not isolated to seen positions"
            )

        base_paths = sorted((args.dataset / "success").glob(f"{task_id}-*.npz"))
        language_paths = sorted(
            (args.dataset / "unseen_language").glob(f"{task_id}-*.npz")
        )
        if len(base_paths) < args.episodes_per_task:
            errors.append(
                f"{task_id}: {len(base_paths)} base episodes, expected at least "
                f"{args.episodes_per_task}"
            )
        if len(language_paths) < args.language_holdout_per_task:
            errors.append(
                f"{task_id}: {len(language_paths)} language holdouts, expected at least "
                f"{args.language_holdout_per_task}"
            )

        heldout_wording = set(map(str, manifest["test_instructions"]))
        for path in base_paths:
            episode = Episode.load(path)
            report = validate_episode(episode)
            if not report.ok or not episode.metadata.get("success"):
                errors.append(f"{path.name}: invalid base episode {report.errors}")
            if str(episode.metadata["instruction"]) in heldout_wording:
                errors.append(f"{path.name}: held-out wording leaked into base data")
        for path in language_paths:
            episode = Episode.load(path)
            report = validate_episode(episode)
            if not report.ok or not episode.metadata.get("success"):
                errors.append(f"{path.name}: invalid language episode {report.errors}")
            if str(episode.metadata["instruction"]) not in heldout_wording:
                errors.append(f"{path.name}: language holdout uses seen wording")
        available_language_seeds = {
            int(Episode.load(path).metadata["seed"]) for path in language_paths
        }
        if not unseen_language.issubset(available_language_seeds):
            errors.append(f"{task_id}: manifest references missing language episodes")

        task_checks[task_id] = {
            "base_episodes": len(base_paths),
            "unseen_language_episodes": len(language_paths),
            "train_seeds": len(train),
            "validation_seeds": len(validation),
            "unseen_position_seeds": len(unseen_position),
        }

    quality = DatasetManager(args.dataset).quality_report()
    if quality["anomalies"]:
        errors.append(f"quality report contains {quality['anomalies']} anomalies")
    payload = {
        "ok": not errors,
        "errors": errors,
        "task_checks": task_checks,
        "quality_report": quality,
    }
    output = args.dataset / "validation-report.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
