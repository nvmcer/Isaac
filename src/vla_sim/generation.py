from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dataset import Episode, validate_episode


@dataclass(frozen=True)
class EpisodeReservation:
    episode_id: str
    path: Path
    exists: bool


class DatasetManager:
    """Provide resumable, duplicate-safe episode allocation and quality reporting."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.success_dir = self.root / "success"
        self.failure_dir = self.root / "failures"

    def reserve(self, task_id: str, seed: int) -> EpisodeReservation:
        episode_id = f"{task_id}-seed-{seed:06d}"
        path = self.success_dir / f"{episode_id}.npz"
        return EpisodeReservation(episode_id, path, path.exists())

    def log_failure(self, task_id: str, seed: int, reason: str) -> Path:
        self.failure_dir.mkdir(parents=True, exist_ok=True)
        path = self.failure_dir / f"{task_id}-seed-{seed:06d}.json"
        if not path.exists():
            path.write_text(
                json.dumps({"task_id": task_id, "seed": seed, "reason": reason}),
                encoding="utf-8",
            )
        return path

    def quality_report(self) -> dict[str, object]:
        tasks: Counter[str] = Counter()
        lengths: list[int] = []
        action_min: np.ndarray | None = None
        action_max: np.ndarray | None = None
        anomalies = 0
        for path in sorted(self.success_dir.glob("*.npz")):
            episode = Episode.load(path)
            if not episode.metadata.get("success"):
                anomalies += 1
                continue
            report = validate_episode(episode)
            anomalies += len(report.errors)
            tasks[str(episode.metadata["task_id"])] += 1
            lengths.append(len(episode.actions))
            current_min, current_max = (
                episode.actions.min(axis=0),
                episode.actions.max(axis=0),
            )
            action_min = (
                current_min
                if action_min is None
                else np.minimum(action_min, current_min)
            )
            action_max = (
                current_max
                if action_max is None
                else np.maximum(action_max, current_max)
            )
        failures = list(self.failure_dir.glob("*.json"))
        report = {
            "successful_episodes": sum(tasks.values()),
            "failed_attempts": len(failures),
            "task_distribution": dict(tasks),
            "episode_length": {
                "minimum": min(lengths, default=0),
                "maximum": max(lengths, default=0),
                "mean": float(np.mean(lengths)) if lengths else 0.0,
            },
            "action_min": action_min.tolist() if action_min is not None else [],
            "action_max": action_max.tolist() if action_max is not None else [],
            "anomalies": anomalies,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "quality-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
