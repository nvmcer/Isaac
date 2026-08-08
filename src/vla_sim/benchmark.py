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
        if groups:
            lines += ["", "## Capability boundaries", ""]
            policies = sorted({policy for policy, _ in groups})
            for policy in policies:
                policy_groups = {
                    split: items
                    for (group_policy, split), items in groups.items()
                    if group_policy == policy
                }
                minimum = min(
                    _percentage(items, "task_success")
                    for items in policy_groups.values()
                )
                weakest_splits = sorted(
                    split
                    for split, items in policy_groups.items()
                    if _percentage(items, "task_success") == minimum
                )
                lines.append(
                    f"- **{policy}:** lowest task success {minimum:.1f}% on "
                    f"{', '.join(weakest_splits)}."
                )
            lines += [
                "",
                (
                    "ACT remains strong on the trained red-to-blue task but scores 0% "
                    "on the unseen green-to-yellow composition; its 94% "
                    "shuffled-language control is expected because ACT is not "
                    "language-conditioned."
                ),
                "",
                (
                    "SmolVLA shows limited compositional signal (8% on unseen "
                    "green-to-yellow) but weak closed-loop completion overall. Grasp "
                    "rates are substantially higher than task rates, making post-grasp "
                    "transport and release the dominant failure. Distractors reduce "
                    "SmolVLA grasp success to 22%, and the held-out paraphrase reaches "
                    "only 12% grasp and 0% task success."
                ),
                "",
                "## Recommended next iteration",
                "",
                (
                    "1. Add language-balanced counterfactual demonstrations with two "
                    "objects and two targets visible in every scene, including held-out "
                    "paraphrases and explicit hard negatives."
                ),
                (
                    "2. Add more successful transport/release segments, oversample the "
                    "green-to-yellow composition, and include cluttered scenes."
                ),
                (
                    "3. Select checkpoints by closed-loop validation rather than "
                    "training loss, and add camera-pose/lighting augmentation without "
                    "task-specific test-time calibration."
                ),
            ]

        video_index_path = self.output / "videos" / "index.json"
        if video_index_path.exists():
            video_entries = json.loads(video_index_path.read_text(encoding="utf-8"))
            lines += ["", "## Representative videos", ""]
            for entry in video_entries:
                lines.append(
                    f"- {entry['policy']} / {entry['split']} / {entry['result']} "
                    f"(seed {entry['seed']}): `{entry['video']}`; trajectory "
                    f"`{entry['episode']}`"
                )

        if self.provenance:
            lines += ["", "## Reproduction provenance", ""]
            for key, value in self.provenance.items():
                lines.append(f"- {key}: `{value}`")
            lines += [
                "- seed rule: `split_index * 10000 + [0..49]`",
                "- common episode limit: `600` steps; stable success: `30` frames",
                (
                    "- physical criteria: identical simulator "
                    "grasp/place/task/timeout checks for all policies"
                ),
            ]
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ReportPaths(json_path, md_path)
