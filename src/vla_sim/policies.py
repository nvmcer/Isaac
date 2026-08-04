from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from .safety import ActionSafety


class Policy(Protocol):
    def predict(
        self, rgb: np.ndarray, robot_state: np.ndarray, instruction: str
    ) -> np.ndarray: ...


class TorchPolicy:
    """Small deployment adapter for ACT/SmolVLA checkpoints with safety filtering."""

    def __init__(self, checkpoint: Path | str, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = device
        self.model = torch.jit.load(str(checkpoint), map_location=device).eval()
        self.safety = ActionSafety()

    def predict(
        self, rgb: np.ndarray, robot_state: np.ndarray, instruction: str = ""
    ) -> np.ndarray:
        torch = self.torch
        image = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            .div(255)
            .unsqueeze(0)
            .to(self.device)
        )
        state = torch.from_numpy(robot_state).float().unsqueeze(0).to(self.device)
        with torch.inference_mode():
            try:
                output = self.model(image, state, [instruction])
            except TypeError:
                output = self.model(image, state)
        action = output[0, 0] if output.ndim == 3 else output[0]
        return self.safety.apply(action.detach().cpu().numpy())
