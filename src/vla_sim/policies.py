from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .safety import ActionSafety


class TorchPolicy:
    """Small deployment adapter for ACT/SmolVLA checkpoints with safety filtering."""

    def __init__(self, checkpoint: Path | str, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = device
        self.model = torch.jit.load(str(checkpoint), map_location=device).eval()
        self.safety = ActionSafety()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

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

    @property
    def peak_vram_mb(self) -> float:
        if not self.torch.cuda.is_available():
            return 0.0
        return float(self.torch.cuda.max_memory_allocated() / 2**20)

    def reset(self) -> None:
        if callable(getattr(self.model, "reset", None)):
            self.model.reset()

    def close(self) -> None:
        pass


class NativeLeRobotPolicy:
    """Serve a native LeRobot checkpoint from its isolated Python environment."""

    def __init__(
        self,
        checkpoint: Path | str,
        python: Path | str,
        action_steps: int | None = None,
        temporal_ensemble_coeff: float | None = None,
        action_representation: str = "eef_delta",
    ):
        worker = Path(__file__).resolve().parents[2] / "scripts/policy_worker.py"
        worker_command = [str(python), str(worker), str(checkpoint)]
        if action_steps is not None:
            worker_command.append(str(action_steps))
        if temporal_ensemble_coeff is not None:
            if action_steps is None:
                worker_command.append("1")
            worker_command.append(str(temporal_ensemble_coeff))
        self.process = subprocess.Popen(
            worker_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
        )
        self.safety = ActionSafety()
        self.action_representation = action_representation
        self._peak_vram_mb = 0.0

    def predict(
        self, rgb: np.ndarray, robot_state: np.ndarray, instruction: str = ""
    ) -> np.ndarray:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("LeRobot policy worker has no communication channel")
        request = {
            "rgb_shape": list(rgb.shape),
            "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
            "state": robot_state.tolist(),
            "instruction": instruction,
        }
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"LeRobot policy worker exited with code {self.process.poll()}"
            )
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        self._peak_vram_mb = float(response.get("peak_vram_mb", 0.0))
        action = np.asarray(response["action"], dtype=np.float32)
        return self.safety.apply(action) if self.action_representation == "eef_delta" else action

    @property
    def peak_vram_mb(self) -> float:
        return self._peak_vram_mb

    def reset(self) -> None:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("LeRobot policy worker has no communication channel")
        self.process.stdin.write(json.dumps({"command": "reset"}) + "\n")
        self.process.stdin.flush()
        response = json.loads(self.process.stdout.readline())
        if "error" in response:
            raise RuntimeError(response["error"])

    def close(self) -> None:
        if self.process.stdin:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)


def load_policy(
    checkpoint: Path | str,
    native_python: Path | str | None = None,
    action_steps: int | None = None,
    temporal_ensemble_coeff: float | None = None,
    action_representation: str = "eef_delta",
) -> TorchPolicy | NativeLeRobotPolicy:
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        if native_python is None:
            raise ValueError("A native LeRobot checkpoint requires --policy-python")
        return NativeLeRobotPolicy(
            checkpoint,
            native_python,
            action_steps,
            temporal_ensemble_coeff,
            action_representation,
        )
    return TorchPolicy(checkpoint)
