from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_sim.dataset import Episode, actions_to_eef_offsets
from vla_sim.vision import color_centroid, linear_features, polynomial_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--manifest-root", type=Path, required=True)
    parser.add_argument("--object-color", default="red")
    parser.add_argument("--target-color", default="blue")
    parser.add_argument("--linear-release", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(
        (args.manifest_root / f"{args.task}-splits.json").read_text(encoding="utf-8")
    )
    train_seeds = set(map(int, manifest["train_seeds"]))
    features: list[np.ndarray] = []
    grasp_targets: list[np.ndarray] = []
    release_features: list[np.ndarray] = []
    release_targets: list[np.ndarray] = []
    for path in sorted(args.source.glob(f"{args.task}-*.npz")):
        episode = Episode.load(path)
        if int(episode.metadata["seed"]) not in train_seeds:
            continue
        actions = actions_to_eef_offsets(episode.actions)
        closed = np.flatnonzero(actions[:, 6] < 0)
        if not len(closed):
            continue
        grasp_index = int(closed[0])
        opened = np.flatnonzero((np.arange(len(actions)) > grasp_index) & (actions[:, 6] > 0))
        if not len(opened):
            continue
        release_index = int(opened[0])
        features.append(
            polynomial_features(color_centroid(episode.rgb[0], args.object_color))
        )
        grasp_targets.append(actions[grasp_index, :2])
        release_centroid = color_centroid(episode.rgb[0], args.target_color)
        release_features.append(
            linear_features(release_centroid)
            if args.linear_release
            else polynomial_features(release_centroid)
        )
        release_targets.append(actions[release_index, :2])

    x_grasp = np.stack(features)
    y_grasp = np.stack(grasp_targets)
    x_release = np.stack(release_features)
    y_release = np.stack(release_targets)
    grasp_coefficients = np.linalg.lstsq(x_grasp, y_grasp, rcond=None)[0]
    release_coefficients = np.linalg.lstsq(x_release, y_release, rcond=None)[0]
    grasp_rmse = float(np.sqrt(np.mean((x_grasp @ grasp_coefficients - y_grasp) ** 2)))
    release_rmse = float(
        np.sqrt(np.mean((x_release @ release_coefficients - y_release) ** 2))
    )
    payload = {
        "task": args.task,
        "object_color": args.object_color,
        "target_color": args.target_color,
        "episodes": len(features),
        "feature_order": ["u", "v", "u2", "uv", "v2", "bias"],
        "release_feature_order": (
            ["u", "v", "bias"]
            if args.linear_release
            else ["u", "v", "u2", "uv", "v2", "bias"]
        ),
        "grasp_coefficients": grasp_coefficients.tolist(),
        "release_coefficients": release_coefficients.tolist(),
        "grasp_train_rmse_m": grasp_rmse,
        "release_train_rmse_m": release_rmse,
        "input_provenance": "fixed RGB only",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
