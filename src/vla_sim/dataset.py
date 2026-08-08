from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def load_episode_metadata(path: Path | str) -> dict[str, object]:
    """Read episode metadata without decompressing image and state arrays."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"].item()))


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


def align_transition_actions(episode: Episode) -> Episode:
    """Pair each observed transition with the observation that preceded it.

    Legacy scripted recordings measured an end-effector delta after simulation
    advanced and stored it beside the resulting observation.  For behavioral
    cloning the same delta must instead be paired with the previous observation.
    """
    if len(episode.actions) < 2:
        raise ValueError("episode needs at least two samples for transition alignment")
    metadata = dict(episode.metadata)
    metadata.update(
        action_alignment="observation_t_to_observation_t_plus_1",
        alignment_source="legacy_post_transition_observation",
        alignment_dropped_samples={"leading_action": 1, "trailing_observation": 1},
    )
    timestamps = np.asarray(episode.timestamps[:-1], dtype=np.float64)
    if len(timestamps):
        timestamps = timestamps - timestamps[0]
    return Episode(
        rgb=episode.rgb[:-1].copy(),
        joint_states=episode.joint_states[:-1].copy(),
        actions=episode.actions[1:].copy(),
        timestamps=timestamps,
        metadata=metadata,
    )


def actions_to_eef_offsets(actions: np.ndarray) -> np.ndarray:
    """Convert incremental EEF actions to offsets from the episode start pose."""
    converted = np.asarray(actions, dtype=np.float32).copy()
    converted[:, :6] = np.cumsum(converted[:, :6], axis=0)
    return converted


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
