from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from vla_sim.benchmark import Benchmark, EpisodeMetrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert simulator results into the unified benchmark format"
    )
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--policy", default="scripted")
    parser.add_argument("--split", default="in_distribution")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False
        ).stdout.strip()
        or "uncommitted"
    )
    benchmark = Benchmark(
        args.output, {"code_version": version, "data_version": "lerobot-0.4.3"}
    )
    for path in args.results:
        for result in json.loads(path.read_text(encoding="utf-8"))["results"]:
            benchmark.add(
                EpisodeMetrics(
                    args.policy,
                    args.split,
                    result["seed"],
                    result["grasp_success"],
                    result.get("place_success", result["success"]),
                    result["success"],
                    result.get("timeout", result["steps"] >= 600),
                    result.get("duration_s", result["steps"] / 60),
                    result.get("mean_inference_latency_ms", 0.0),
                    result.get("peak_vram_mb", 0.0),
                    result.get("action_roughness", 0.0),
                )
            )
    paths = benchmark.write()
    print(paths.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
