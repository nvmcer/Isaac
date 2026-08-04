from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class EpisodeMetrics:
    policy: str
    split: str
    seed: int
    grasp_success: bool
    place_success: bool
    task_success: bool
    timeout: bool
    duration_s: float
    inference_latency_ms: float
    peak_vram_mb: float
    action_roughness: float


def _percentage(items: list[EpisodeMetrics], field: str) -> float:
    return 100 * sum(bool(getattr(item, field)) for item in items) / len(items)


def _mean(items: list[EpisodeMetrics], field: str) -> float:
    return sum(float(getattr(item, field)) for item in items) / len(items)


@dataclass(frozen=True)
class ReportPaths:
    json: Path
    markdown: Path


class Benchmark:
    """Accumulate policy-neutral episode metrics and write reproducible reports."""

    def __init__(self, output: Path | str, provenance: dict[str, str] | None = None):
        self.output = Path(output)
        self.provenance = provenance or {}
        self.episodes: list[EpisodeMetrics] = []

    def add(self, metrics: EpisodeMetrics) -> None:
        self.episodes.append(metrics)

    def write(self) -> ReportPaths:
        self.output.mkdir(parents=True, exist_ok=True)
        json_path = self.output / "results.json"
        md_path = self.output / "report.md"
        payload = {
            "provenance": self.provenance,
            "episodes": [asdict(item) for item in self.episodes],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        groups: dict[tuple[str, str], list[EpisodeMetrics]] = {}
        for item in self.episodes:
            groups.setdefault((item.policy, item.split), []).append(item)
        lines = [
            "# VLA generalization benchmark",
            "",
            "| Policy | Split | N | Grasp | Place | Task | Timeout | Duration (s) | Latency (ms) | VRAM (MB) | Roughness |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for (policy, split), items in sorted(groups.items()):
            lines.append(
                f"| {policy} | {split} | {len(items)} | {_percentage(items, 'grasp_success'):.1f}% | {_percentage(items, 'place_success'):.1f}% | {_percentage(items, 'task_success'):.1f}% | {_percentage(items, 'timeout'):.1f}% | {_mean(items, 'duration_s'):.2f} | {_mean(items, 'inference_latency_ms'):.2f} | {_mean(items, 'peak_vram_mb'):.0f} | {_mean(items, 'action_roughness'):.4f} |"
            )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ReportPaths(json_path, md_path)
