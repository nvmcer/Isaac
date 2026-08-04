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

    def sample(
        self, seed: int, distractors: int = 0, profile: str = "training"
    ) -> SceneLayout:
        rng = np.random.default_rng(seed)
        if profile == "unseen_position":
            cube_x, cube_y = (0.31, 0.63), (-0.28, 0.16)
            box_x, box_y = (0.27, 0.61), (0.20, 0.50)
        else:
            cube_x, cube_y = (0.38, 0.58), (-0.22, 0.12)
            box_x, box_y = (0.32, 0.56), (0.24, 0.46)
        for _ in range(100):
            cube = (float(rng.uniform(*cube_x)), float(rng.uniform(*cube_y)))
            box = (float(rng.uniform(*box_x)), float(rng.uniform(*box_y)))
            light = (
                float(rng.choice((rng.uniform(350, 600), rng.uniform(1450, 1800))))
                if profile == "lighting"
                else float(rng.uniform(700, 1300))
            )
            camera_range = 0.08 if profile == "camera_perturbation" else 0.025
            layout = SceneLayout(
                cube,
                box,
                light,
                tuple(float(v) for v in rng.uniform(-camera_range, camera_range, 3)),
                distractors,
            )
            if self.is_valid(layout):
                return layout
        raise RuntimeError(f"Could not sample a valid layout for seed {seed}")

    def is_valid(self, layout: SceneLayout) -> bool:
        cube = np.asarray(layout.cube_xy)
        box = np.asarray(layout.box_xy)
        return bool(np.linalg.norm(cube - box) >= self.minimum_separation)
