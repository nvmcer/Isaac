"""JSON-lines inference worker for a native LeRobot 0.4.3 checkpoint."""

from __future__ import annotations

import base64
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    checkpoint = Path(sys.argv[1])
    inference_seed = 42
    torch.manual_seed(inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(inference_seed)
    with contextlib.redirect_stdout(sys.stderr):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        if len(sys.argv) > 2:
            config.n_action_steps = int(sys.argv[2])
        if len(sys.argv) > 3:
            config.temporal_ensemble_coeff = float(sys.argv[3])
            config.n_action_steps = 1
        policy_class = get_policy_class(config.type)
        policy = (
            policy_class.from_pretrained(checkpoint, config=config)
            .to(config.device)
            .eval()
        )
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(config.device)}},
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "reset":
                policy.reset()
                torch.manual_seed(inference_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(inference_seed)
                print(json.dumps({"status": "reset"}), flush=True)
                continue
            rgb = np.frombuffer(base64.b64decode(request["rgb"]), dtype=np.uint8)
            rgb = rgb.reshape(request["rgb_shape"])
            batch = {
                "observation.images.fixed": torch.from_numpy(rgb.copy())
                .permute(2, 0, 1)
                .float()
                .div(255)
                .unsqueeze(0),
                "observation.state": torch.tensor(
                    request["state"], dtype=torch.float32
                ).unsqueeze(0),
                "task": [request["instruction"]],
            }
            with torch.inference_mode():
                action = postprocessor(policy.select_action(preprocessor(batch)))
            response = {
                "action": action[0].detach().cpu().tolist(),
                "peak_vram_mb": (
                    float(torch.cuda.max_memory_allocated() / 2**20)
                    if torch.cuda.is_available()
                    else 0.0
                ),
            }
        except Exception as error:  # noqa: BLE001 - isolate worker errors per request
            response = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(response), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
