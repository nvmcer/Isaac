from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from vla_sim.dataset import (
    Episode,
    actions_to_eef_offsets,
    load_episode_metadata,
    validate_episode,
)


def select_partition(
    paths: list[Path],
    manifest_root: Path | None,
    partition: str,
    include_tasks: set[str] | None = None,
    exclude_tasks: set[str] | None = None,
) -> list[Path]:
    if partition != "all" and manifest_root is None:
        raise ValueError("--manifest-root is required when --partition is not all")
    seed_key = (
        {
            "train": "train_seeds",
            "validation": "validation_seeds",
            "unseen_position": "unseen_position_seeds",
            "unseen_language": "unseen_language_seeds",
        }.get(partition)
    )
    manifests: dict[str, set[int]] = {}
    selected: list[Path] = []
    for path in paths:
        metadata = load_episode_metadata(path)
        task_id = str(metadata["task_id"])
        if include_tasks and task_id not in include_tasks:
            continue
        if exclude_tasks and task_id in exclude_tasks:
            continue
        if seed_key is None:
            selected.append(path)
            continue
        if task_id not in manifests:
            manifest = json.loads(
                (manifest_root / f"{task_id}-splits.json").read_text(encoding="utf-8")
            )
            manifests[task_id] = {int(seed) for seed in manifest[seed_key]}
        if int(metadata["seed"]) in manifests[task_id]:
            selected.append(path)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export captured NPZ episodes to LeRobotDataset v3 (LeRobot 0.4.3)"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo-id", default="local/vla_multitask")
    parser.add_argument(
        "--partition",
        choices=("all", "train", "validation", "unseen_position", "unseen_language"),
        default="all",
    )
    parser.add_argument("--manifest-root", type=Path)
    parser.add_argument("--include-task", action="append", default=[])
    parser.add_argument("--exclude-task", action="append", default=[])
    parser.add_argument(
        "--action-representation",
        choices=("eef_delta", "eef_offset"),
        default="eef_delta",
    )
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    paths = select_partition(
        sorted(args.source.glob("*.npz")),
        args.manifest_root,
        args.partition,
        set(args.include_task) or None,
        set(args.exclude_task) or None,
    )
    if not paths:
        raise SystemExit(f"No episodes found in {args.source}")
    first = Episode.load(paths[0])
    height, width = first.rgb.shape[1:3]
    features = {
        "observation.images.fixed": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (9,),
            "names": [f"joint_{i}" for i in range(9)],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"],
        },
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.output,
        fps=int(first.metadata["fps"]),
        features=features,
        robot_type="franka_panda_sim",
        use_videos=True,
        vcodec="h264",
    )
    tasks: Counter[str] = Counter()
    instructions: Counter[str] = Counter()
    for path in paths:
        episode = Episode.load(path)
        report = validate_episode(episode)
        if not report.ok or not episode.metadata.get("success"):
            continue
        tasks[str(episode.metadata["task_id"])] += 1
        instructions[str(episode.metadata["instruction"])] += 1
        actions = (
            actions_to_eef_offsets(episode.actions)
            if args.action_representation == "eef_offset"
            else episode.actions
        )
        for rgb, state, action in zip(
            episode.rgb, episode.joint_states, actions, strict=True
        ):
            dataset.add_frame(
                {
                    "observation.images.fixed": rgb,
                    "observation.state": state,
                    "action": action,
                    "task": str(episode.metadata["instruction"]),
                }
            )
        dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    loaded = LeRobotDataset(repo_id=args.repo_id, root=args.output)
    check = {
        "episodes": loaded.num_episodes,
        "frames": loaded.num_frames,
        "features": sorted(loaded.features),
        "first_action_shape": list(loaded[0]["action"].shape),
        "partition": args.partition,
        "task_distribution": dict(tasks),
        "instruction_distribution": dict(instructions),
        "source": str(args.source),
        "repo_id": args.repo_id,
        "action_representation": args.action_representation,
    }
    (args.output / "integrity-check.json").write_text(
        json.dumps(check, indent=2), encoding="utf-8"
    )
    print(json.dumps(check, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
