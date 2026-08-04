from __future__ import annotations

import numpy as np


class ActionSafety:
    """Apply deployable delta-pose and binary-gripper constraints."""

    def __init__(self, translation_limit: float = 0.05, rotation_limit: float = 0.25):
        self.translation_limit = translation_limit
        self.rotation_limit = rotation_limit

    def apply(self, action: np.ndarray) -> np.ndarray:
        value = np.asarray(action, dtype=np.float32).copy()
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError(
                "Action must be a finite 7-vector: xyz, rotation-vector, gripper"
            )
        value[:3] = np.clip(value[:3], -self.translation_limit, self.translation_limit)
        value[3:6] = np.clip(value[3:6], -self.rotation_limit, self.rotation_limit)
        value[6] = 1.0 if value[6] >= 0 else -1.0
        return value
