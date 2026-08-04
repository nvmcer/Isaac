from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneLayout:
    cube_xy: tuple[float, float]
    box_xy: tuple[float, float]
    light_intensity: float
    camera_offset: tuple[float, float, float]
    distractors: int = 0


class SceneRandomizer:
    """Generate deterministic, reachable table layouts without initial overlap."""

    def __init__(self, minimum_separation: float = 0.28):
        self.minimum_separation = minimum_separation

    def sample(self, seed: int, distractors: int = 0) -> SceneLayout:
        rng = np.random.default_rng(seed)
        for _ in range(100):
            cube = (float(rng.uniform(0.38, 0.58)), float(rng.uniform(-0.22, 0.12)))
            box = (float(rng.uniform(0.32, 0.56)), float(rng.uniform(0.24, 0.46)))
            layout = SceneLayout(
                cube,
                box,
                float(rng.uniform(700, 1300)),
                tuple(float(v) for v in rng.uniform(-0.025, 0.025, 3)),
                distractors,
            )
            if self.is_valid(layout):
                return layout
        raise RuntimeError(f"Could not sample a valid layout for seed {seed}")

    def is_valid(self, layout: SceneLayout) -> bool:
        cube = np.asarray(layout.cube_xy)
        box = np.asarray(layout.box_xy)
        return bool(np.linalg.norm(cube - box) >= self.minimum_separation)
