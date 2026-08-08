from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def color_centroid(rgb: np.ndarray, color: str) -> tuple[float, float]:
    image = np.asarray(rgb, dtype=np.float32)
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    if color == "red":
        mask = (red > 100) & (red > 1.35 * green) & (red > 1.35 * blue)
    elif color == "green":
        mask = (green > 90) & (green > 1.3 * red) & (green > 1.15 * blue)
    elif color == "blue":
        mask = (blue > 130) & (blue > 1.8 * red) & (blue > 1.45 * green)
    elif color == "yellow":
        mask = (red > 110) & (green > 100) & (blue < 0.7 * np.minimum(red, green))
    else:
        raise ValueError(f"unsupported calibration color: {color}")
    rows, columns = np.nonzero(mask)
    if len(rows) < 10:
        raise ValueError(f"could not locate enough {color} pixels")
    height, width = image.shape[:2]
    return float(columns.mean() / width), float(rows.mean() / height)


def polynomial_features(centroid: tuple[float, float]) -> np.ndarray:
    u, v = centroid
    return np.asarray([u, v, u * u, u * v, v * v, 1.0], dtype=np.float64)


def linear_features(centroid: tuple[float, float]) -> np.ndarray:
    u, v = centroid
    return np.asarray([u, v, 1.0], dtype=np.float64)


class RgbTaskSpaceCalibrator:
    """Demo-fitted RGB residual targets; never reads simulator object state."""

    def __init__(self, path: Path | str):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.object_color = str(payload["object_color"])
        self.target_color = str(payload["target_color"])
        self.grasp_coefficients = np.asarray(payload["grasp_coefficients"])
        self.release_coefficients = np.asarray(payload["release_coefficients"])
        self.reset()

    def reset(self) -> None:
        self.grasp_xy: np.ndarray | None = None
        self.release_xy: np.ndarray | None = None
        self.grasp_started = False

    def apply(self, action: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        value = np.asarray(action, dtype=np.float32).copy()
        if self.grasp_xy is None or self.release_xy is None:
            self.grasp_xy = polynomial_features(
                color_centroid(rgb, self.object_color)
            ) @ self.grasp_coefficients
            release_centroid = color_centroid(rgb, self.target_color)
            release_features = (
                linear_features(release_centroid)
                if self.release_coefficients.shape[0] == 3
                else polynomial_features(release_centroid)
            )
            self.release_xy = release_features @ self.release_coefficients
        if value[6] < 0:
            self.grasp_started = True
        align_to_grasp = (
            (not self.grasp_started and value[2] < -0.15)
            or (self.grasp_started and value[2] < -0.25)
        )
        if align_to_grasp:
            value[:2] = self.grasp_xy
        elif self.grasp_started:
            value[:2] = self.release_xy
        return value


class RgbCandidateTaskSpaceCalibrator:
    """Center the candidate nearest the VLA action, without parsing its language."""

    def __init__(self, payload: dict[str, object]):
        self.object_candidates = {
            color: np.asarray(coefficients)
            for color, coefficients in payload["object_candidates"].items()
        }
        self.target_candidates = {
            color: np.asarray(coefficients)
            for color, coefficients in payload["target_candidates"].items()
        }
        self.reset()

    def reset(self) -> None:
        self.object_xy: np.ndarray | None = None
        self.target_xy: np.ndarray | None = None
        self.grasp_started = False

    @staticmethod
    def _predict_candidates(
        rgb: np.ndarray, candidates: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        predictions = []
        for color, coefficients in candidates.items():
            centroid = color_centroid(rgb, color)
            features = (
                linear_features(centroid)
                if coefficients.shape[0] == 3
                else polynomial_features(centroid)
            )
            predictions.append(features @ coefficients)
        return predictions

    def apply(self, action: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        value = np.asarray(action, dtype=np.float32).copy()
        if self.object_xy is None and value[2] < -0.24:
            objects = self._predict_candidates(rgb, self.object_candidates)
            self.object_xy = min(objects, key=lambda xy: np.linalg.norm(xy - value[:2]))
        if value[6] < 0 and self.object_xy is not None:
            self.grasp_started = True
        if self.object_xy is not None and (
            (not self.grasp_started and value[2] < -0.24)
            or (self.grasp_started and value[2] < -0.25)
        ):
            value[:2] = self.object_xy
        elif self.grasp_started:
            if self.target_xy is None:
                targets = self._predict_candidates(rgb, self.target_candidates)
                self.target_xy = min(
                    targets, key=lambda xy: np.linalg.norm(xy - value[:2])
                )
            value[:2] = self.target_xy
        return value


def load_rgb_calibrator(
    path: Path | str,
) -> RgbTaskSpaceCalibrator | RgbCandidateTaskSpaceCalibrator:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("candidate_mode"):
        return RgbCandidateTaskSpaceCalibrator(payload)
    return RgbTaskSpaceCalibrator(path)
