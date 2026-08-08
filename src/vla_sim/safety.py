from __future__ import annotations

import numpy as np


class ActionSafety:
    """Apply deployable delta-pose and binary-gripper constraints."""

    def __init__(
        self,
        translation_limit: float = 0.05,
        rotation_limit: float = 0.25,
        # The randomized yellow-box center can be as low as x=0.03 m.  Keep
        # the guard aligned with the scene's reachable task workspace instead
        # of clipping valid yellow-box targets at x=0.20 m.
        workspace_low: tuple[float, float, float] = (0.00, -0.45, 0.025),
        workspace_high: tuple[float, float, float] = (0.80, 0.65, 0.85),
    ):
        self.translation_limit = translation_limit
        self.rotation_limit = rotation_limit
        self.workspace_low = np.asarray(workspace_low, dtype=np.float32)
        self.workspace_high = np.asarray(workspace_high, dtype=np.float32)

    def apply(
        self, action: np.ndarray, current_position: np.ndarray | None = None
    ) -> np.ndarray:
        value = np.asarray(action, dtype=np.float32).copy()
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError(
                "Action must be a finite 7-vector: xyz, rotation-vector, gripper"
            )
        value[:3] = np.clip(value[:3], -self.translation_limit, self.translation_limit)
        if current_position is not None:
            current = np.asarray(current_position, dtype=np.float32)
            if current.shape != (3,) or not np.isfinite(current).all():
                raise ValueError("Current end-effector position must be a finite 3-vector")
            target = np.clip(
                current + value[:3], self.workspace_low, self.workspace_high
            )
            value[:3] = target - current
        value[3:6] = np.clip(value[3:6], -self.rotation_limit, self.rotation_limit)
        value[6] = 1.0 if value[6] >= 0 else -1.0
        return value

    def apply_eef_offset(
        self,
        action: np.ndarray,
        origin_position: np.ndarray,
        current_position: np.ndarray,
    ) -> np.ndarray:
        """Bound an episode-relative EEF target and its next translation."""
        value = np.asarray(action, dtype=np.float32).copy()
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError(
                "Action must be a finite 7-vector: xyz, rotation-vector, gripper"
            )
        origin = np.asarray(origin_position, dtype=np.float32)
        current = np.asarray(current_position, dtype=np.float32)
        desired = origin + value[:3]
        step_delta = np.clip(
            desired - current, -self.translation_limit, self.translation_limit
        )
        target = np.clip(current + step_delta, self.workspace_low, self.workspace_high)
        value[:3] = target - origin
        value[3:6] = np.clip(value[3:6], -np.pi, np.pi)
        value[6] = 1.0 if value[6] >= 0 else -1.0
        return value
