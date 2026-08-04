# 01–07 implementation map

| Roadmap | Implementation | Automated evidence |
|---|---|---|
| 01 verified scene | `sim_examples/minimal_franka_pick_place.py`, `vla_sim.randomization`, `vla_sim.success` | Seeded layout and stable-containment tests; fixed 0–99 physical benchmark |
| 02 language skills | `vla_sim.language` and `vla-sim parse` | Every declared Chinese/English paraphrase plus invalid/ambiguous inputs |
| 03 record/replay | `vla_sim.dataset`, `--record-dir`, `--replay-episode`, `scripts/export_lerobot.py` | Round trip, integrity validation, real RGB/action capture, same-seed physical replay |
| 04 multi-task data | `scripts/generate_dataset.py`, `vla_sim.generation`, `vla_sim.splits` | Resume/duplicate-safe IDs, failed-attempt logs, quality report, seed/language leakage tests |
| 05 ACT | `configs/act.yaml`, `scripts/train_policy.py`, `vla_sim.policies`, `--policy-checkpoint` | Input exclusions and action-safety tests; common closed-loop result schema |
| 06 SmolVLA | `configs/smolvla.yaml`, shared train/deploy path | One language-conditioned checkpoint path for all four tasks; shuffled-language benchmark split |
| 07 benchmark | `configs/benchmark.yaml`, `vla_sim.benchmark`, `scripts/summarize_benchmark.py` | Machine JSON and Markdown scorecard tests with common success/timeout/performance metrics |

Generated datasets, learned checkpoints, videos, and benchmark runs live under ignored `data/`, `outputs/`, and `artifacts/` directories. This prevents large runtime artifacts from entering source control while preserving the exact commands and provenance needed to reproduce them.
