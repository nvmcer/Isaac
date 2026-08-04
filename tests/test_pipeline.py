from pathlib import Path

import numpy as np

from vla_sim.benchmark import Benchmark, EpisodeMetrics
from vla_sim.dataset import Episode, EpisodeRecorder, validate_episode
from vla_sim.randomization import SceneRandomizer
from vla_sim.safety import ActionSafety
from vla_sim.splits import make_splits
from vla_sim.success import StablePlacement


def test_seeded_layout_is_reproducible_and_collision_free():
    randomizer = SceneRandomizer()
    first = randomizer.sample(42)
    assert first == randomizer.sample(42)
    assert randomizer.is_valid(first)
    assert first != randomizer.sample(43)


def test_episode_round_trip_and_integrity(tmp_path: Path):
    recorder = EpisodeRecorder(
        tmp_path, "ep-0001", task_id="red_cube_to_blue_box", seed=7
    )
    for index in range(3):
        recorder.append(
            rgb=np.full((8, 8, 3), index, dtype=np.uint8),
            joint_state=np.arange(9, dtype=np.float32),
            action=np.array([0, 0, 0.01, 0, 0, 0, 1], dtype=np.float32),
            timestamp=index / 20,
        )
    path = recorder.finish(success=True, instruction="place red cube in blue box")
    episode = Episode.load(path)
    report = validate_episode(episode)
    assert report.ok
    assert episode.metadata["fps"] == 20
    assert len(episode.rgb) == len(episode.actions) == 3


def test_policy_actions_are_bounded():
    safety = ActionSafety()
    action = safety.apply(np.array([1, -1, 0.5, 3, -3, 2, 4], dtype=np.float32))
    assert np.all(np.abs(action[:3]) <= 0.05)
    assert np.all(np.abs(action[3:6]) <= 0.25)
    assert action[6] in (-1.0, 1.0)


def test_benchmark_writes_machine_and_human_reports(tmp_path: Path):
    bench = Benchmark(tmp_path)
    bench.add(
        EpisodeMetrics(
            "scripted", "in_distribution", 1, True, True, True, False, 4.2, 0, 0, 0.1
        )
    )
    paths = bench.write()
    assert paths.json.exists() and paths.markdown.exists()
    assert "100.0%" in paths.markdown.read_text(encoding="utf-8")


def test_success_requires_containment_and_stability():
    detector = StablePlacement(
        box_center=(0.4, 0.3), inner_size=(0.16, 0.16), stable_frames=3
    )
    assert not detector.update((0.4, 0.3, 0.06), (0.0, 0.0, 0.0))
    assert not detector.update((0.4, 0.3, 0.06), (0.0, 0.0, 0.0))
    assert detector.update((0.4, 0.3, 0.06), (0.0, 0.0, 0.0))
    assert not detector.update((0.7, 0.3, 0.06), (0.0, 0.0, 0.0))


def test_dataset_splits_do_not_leak_seeds_or_held_out_language():
    splits = make_splits(
        range(100),
        ["train wording", "held-out wording"],
        held_out_language="held-out wording",
    )
    assert set(splits.train_seeds).isdisjoint(splits.validation_seeds)
    assert set(splits.train_seeds).isdisjoint(splits.test_seeds)
    assert splits.test_instructions == ("held-out wording",)
