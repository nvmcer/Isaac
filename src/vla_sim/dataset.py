from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class IntegrityReport:
    ok: bool
    errors: tuple[str, ...]


@dataclass
class Episode:
    rgb: np.ndarray
    joint_states: np.ndarray
    actions: np.ndarray
    timestamps: np.ndarray
    metadata: dict[str, object]

    @classmethod
    def load(cls, path: Path | str) -> Episode:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            return cls(
                data["rgb"],
                data["joint_states"],
                data["actions"],
                data["timestamps"],
                metadata,
            )


class EpisodeRecorder:
    """Write one portable episode with LeRobot-compatible semantic fields."""

    def __init__(
        self, root: Path | str, episode_id: str, task_id: str, seed: int, fps: int = 20
    ):
        self.root = Path(root)
        self.episode_id = episode_id
        self.metadata: dict[str, object] = {
            "episode_id": episode_id,
            "task_id": task_id,
            "seed": seed,
            "fps": fps,
            "action_format": "eef_delta_xyz_m+rotvec_rad+gripper_binary",
            "dataset_format": "lerobot-0.4.3-compatible-export",
        }
        self._rgb: list[np.ndarray] = []
        self._joints: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._timestamps: list[float] = []

    def append(
        self,
        rgb: np.ndarray,
        joint_state: np.ndarray,
        action: np.ndarray,
        timestamp: float,
    ) -> None:
        self._rgb.append(np.asarray(rgb, dtype=np.uint8))
        self._joints.append(np.asarray(joint_state, dtype=np.float32))
        self._actions.append(np.asarray(action, dtype=np.float32))
        self._timestamps.append(float(timestamp))

    def finish(self, success: bool, instruction: str, **scene_metadata: object) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.metadata.update(
            success=success, instruction=instruction, scene=scene_metadata
        )
        path = self.root / f"{self.episode_id}.npz"
        np.savez_compressed(
            path,
            rgb=np.stack(self._rgb),
            joint_states=np.stack(self._joints),
            actions=np.stack(self._actions),
            timestamps=np.asarray(self._timestamps),
            metadata=json.dumps(self.metadata, ensure_ascii=False),
        )
        return path


def validate_episode(episode: Episode) -> IntegrityReport:
    errors: list[str] = []
    lengths = {
        len(episode.rgb),
        len(episode.joint_states),
        len(episode.actions),
        len(episode.timestamps),
    }
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        errors.append("modalities have different or zero lengths")
    if episode.rgb.ndim != 4 or episode.rgb.shape[-1] != 3:
        errors.append("RGB frames must have shape [time, height, width, 3]")
    if episode.actions.ndim != 2 or episode.actions.shape[-1] != 7:
        errors.append("actions must have shape [time, 7]")
    if not all(
        np.isfinite(v).all()
        for v in (episode.joint_states, episode.actions, episode.timestamps)
    ):
        errors.append("numeric arrays contain NaN or infinity")
    if len(episode.timestamps) > 1 and np.any(np.diff(episode.timestamps) <= 0):
        errors.append("timestamps are not strictly increasing")
    return IntegrityReport(not errors, tuple(errors))
