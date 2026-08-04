from __future__ import annotations

import argparse
import json
from pathlib import Path

from vla_sim.dataset import Episode, validate_episode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export captured NPZ episodes to LeRobotDataset v3 (LeRobot 0.4.3)"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo-id", default="local/vla_multitask")
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    paths = sorted(args.source.glob("*.npz"))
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
    for path in paths:
        episode = Episode.load(path)
        report = validate_episode(episode)
        if not report.ok or not episode.metadata.get("success"):
            continue
        for rgb, state, action in zip(
            episode.rgb, episode.joint_states, episode.actions, strict=True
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
    }
    (args.output / "integrity-check.json").write_text(
        json.dumps(check, indent=2), encoding="utf-8"
    )
    print(json.dumps(check, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
