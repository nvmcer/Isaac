import importlib.util
import json
from pathlib import Path

import numpy as np

from vla_sim.dataset import EpisodeRecorder

SPEC = importlib.util.spec_from_file_location(
    "export_lerobot", Path(__file__).parents[1] / "scripts" / "export_lerobot.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _episode(root: Path, task: str, seed: int) -> Path:
    recorder = EpisodeRecorder(root, f"{task}-{seed}", task, seed)
    recorder.append(
        np.zeros((2, 2, 3), dtype=np.uint8), np.zeros(9), np.zeros(7), 0.0
    )
    return recorder.finish(True, "instruction")


def test_select_partition_uses_task_manifest_without_seed_leakage(tmp_path: Path):
    source = tmp_path / "success"
    paths = [_episode(source, "task", seed) for seed in range(3)]
    (tmp_path / "task-splits.json").write_text(
        json.dumps(
            {
                "train_seeds": [0],
                "validation_seeds": [1],
                "unseen_position_seeds": [2],
                "unseen_language_seeds": [0],
            }
        ),
        encoding="utf-8",
    )
    selected = MODULE.select_partition(paths, tmp_path, "train")
    assert [path.name for path in selected] == ["task-0.npz"]


def test_select_partition_filters_tasks(tmp_path: Path):
    paths = [_episode(tmp_path, "first", 0), _episode(tmp_path, "second", 0)]
    selected = MODULE.select_partition(
        paths, None, "all", exclude_tasks={"second"}
    )
    assert [path.name for path in selected] == ["first-0.npz"]
