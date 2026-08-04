# 01–07 implementation map

| Roadmap | Implementation | Automated evidence |
|---|---|---|
| 01 verified scene | `sim_examples/minimal_franka_pick_place.py`, `vla_sim.randomization`, `vla_sim.success` | Seeded layout and stable-containment tests; fixed 0–99 physical benchmark |
| 02 language skills | `vla_sim.language` and `vla-sim parse` | Every declared Chinese/English paraphrase plus invalid/ambiguous inputs |
| 03 record/replay | `vla_sim.dataset`, `--record-dir`, `--replay-episode`, `scripts/export_lerobot.py` | Round trip, integrity validation, real RGB/action capture, same-seed physical replay |
| 04 multi-task data | `scripts/generate_dataset.py`, `vla_sim.generation`, `vla_sim.splits` | Resume/duplicate-safe IDs, failed-attempt logs, quality report, seed/language leakage tests |
| 05 ACT | `configs/act.yaml`, `scripts/train_policy.py`, `vla_sim.policies`, `--policy-checkpoint` | Real gradient accumulation, native-checkpoint worker, input exclusions, action safety, common result schema |
| 06 SmolVLA | `configs/smolvla.yaml`, shared train/deploy path | One language-conditioned native checkpoint path for all four tasks; isolated worker and shuffled-language control |
| 07 benchmark | `configs/benchmark.yaml`, `scripts/run_benchmark.py`, `vla_sim.benchmark` | Executable matrix plus machine JSON and Markdown scorecard with common success/timeout/performance metrics |

Generated datasets, learned checkpoints, videos, and benchmark runs live under ignored `data/`, `outputs/`, and `artifacts/` directories. This prevents large runtime artifacts from entering source control while preserving the exact commands and provenance needed to reproduce them.

Small, auditable validation records are committed under `evidence/`. They record the
100-seed physical scripted run and the official LeRobot 0.4.3 export/reload smoke test;
learned-policy pass rates are intentionally not claimed until trained checkpoints exist.
