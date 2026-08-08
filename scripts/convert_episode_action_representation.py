from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_sim.dataset import Episode, actions_to_eef_offsets, validate_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    episode = Episode.load(args.source)
    report = validate_episode(episode)
    if not report.ok:
        raise ValueError(report.errors)
    metadata = dict(episode.metadata)
    metadata.update(
        action_representation="eef_offset",
        action_format="episode_relative_eef_offset_xyz_m+rotvec_rad+gripper_binary",
    )
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.destination,
        rgb=episode.rgb,
        joint_states=episode.joint_states,
        actions=actions_to_eef_offsets(episode.actions),
        timestamps=episode.timestamps,
        metadata=json.dumps(metadata, ensure_ascii=False),
    )
    print(args.destination)


if __name__ == "__main__":
    main()
