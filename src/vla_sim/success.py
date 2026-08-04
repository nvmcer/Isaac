from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StablePlacement:
    """Detect a cube resting inside a box for consecutive physics frames."""

    box_center: tuple[float, float]
    inner_size: tuple[float, float]
    stable_frames: int = 30
    maximum_height: float = 0.11
    maximum_speed: float = 0.03
    _count: int = 0

    def contains(self, position: tuple[float, float, float]) -> bool:
        """Return whether the object is geometrically inside the target box."""
        return (
            abs(position[0] - self.box_center[0]) <= self.inner_size[0] / 2
            and abs(position[1] - self.box_center[1]) <= self.inner_size[1] / 2
            and 0.02 <= position[2] <= self.maximum_height
        )

    def update(
        self, position: tuple[float, float, float], velocity: tuple[float, float, float]
    ) -> bool:
        inside = self.contains(position)
        stable = (
            sum(component * component for component in velocity) ** 0.5
            <= self.maximum_speed
        )
        self._count = self._count + 1 if inside and stable else 0
        return self._count >= self.stable_frames
