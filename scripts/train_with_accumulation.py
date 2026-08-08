"""Run LeRobot 0.4.3 with real micro-batch gradient accumulation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch


def accumulation_update(steps: int):
    micro_step = 0

    def update_policy(
        train_metrics: Any,
        policy: Any,
        batch: Any,
        optimizer: Any,
        grad_clip_norm: float,
        accelerator: Any,
        lr_scheduler: Any = None,
        lock: Any = None,
        rabc_weights_provider: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        nonlocal micro_step
        if rabc_weights_provider is not None:
            raise RuntimeError("RABC is not supported with the accumulation adapter")
        started = time.perf_counter()
        policy.train()
        with accelerator.autocast():
            loss, output = policy.forward(batch)
        accelerator.backward(loss / steps)
        micro_step += 1
        optimizer_step = micro_step % steps == 0
        grad_norm = torch.tensor(0.0)
        if optimizer_step:
            if grad_clip_norm > 0:
                grad_norm = accelerator.clip_grad_norm_(
                    policy.parameters(), grad_clip_norm
                )
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), float("inf"), error_if_nonfinite=False
                )
            with lock if lock is not None else nullcontext():
                optimizer.step()
            optimizer.zero_grad()
            if lr_scheduler is not None:
                lr_scheduler.step()
            unwrapped = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
            if callable(getattr(unwrapped, "update", None)):
                unwrapped.update()
        train_metrics.loss = loss.item()
        train_metrics.grad_norm = grad_norm.item()
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - started
        output["optimizer_step"] = optimizer_step
        return train_metrics, output

    return update_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accumulation-steps", type=int, required=True)
    parser.add_argument("--run-report", type=Path, required=True)
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.accumulation_steps < 1:
        parser.error("--accumulation-steps must be positive")
    training_args = args.training_args
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    status = "failed"
    try:
        from lerobot.scripts import lerobot_train

        lerobot_train.update_policy = accumulation_update(args.accumulation_steps)
        sys.argv = ["lerobot-train", *training_args]
        lerobot_train.main()
        status = "complete"
    finally:
        report = {
            "status": status,
            "duration_s": time.perf_counter() - started,
            "peak_vram_mb": (
                float(torch.cuda.max_memory_allocated() / 2**20)
                if torch.cuda.is_available()
                else 0.0
            ),
            "micro_batch_accumulation_steps": args.accumulation_steps,
        }
        args.run_report.parent.mkdir(parents=True, exist_ok=True)
        args.run_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
