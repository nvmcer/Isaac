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
    checkpoint = Path(sys.argv[1])
    with contextlib.redirect_stdout(sys.stderr):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        policy_class = get_policy_class(config.type)
        policy = policy_class.from_pretrained(checkpoint, config=config).eval()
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
