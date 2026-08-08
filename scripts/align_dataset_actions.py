from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_sim.dataset import Episode, align_transition_actions, validate_episode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Correct legacy post-transition action/observation alignment."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if source == destination or source in destination.parents:
        raise ValueError("destination must be separate from and outside source")

    paths = sorted(source.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no episodes found under {source}")

    converted = 0
    skipped = 0
    for path in paths:
        output = destination / path.relative_to(source)
        if output.exists():
            try:
                report = validate_episode(Episode.load(output))
            except (EOFError, OSError, ValueError):
                output.unlink()
            else:
                if report.ok:
                    skipped += 1
                    continue
        episode = align_transition_actions(Episode.load(path))
        report = validate_episode(episode)
        if not report.ok:
            raise ValueError(f"{path}: {report.errors}")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            rgb=episode.rgb,
            joint_states=episode.joint_states,
            actions=episode.actions,
            timestamps=episode.timestamps,
            metadata=json.dumps(episode.metadata, ensure_ascii=False),
        )
        converted += 1

    print(
        json.dumps(
            {
                "source": str(source),
                "destination": str(destination),
                "converted_episodes": converted,
                "previously_converted_episodes": skipped,
                "total_episodes": converted + skipped,
                "alignment": "observation_t_to_observation_t_plus_1",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
