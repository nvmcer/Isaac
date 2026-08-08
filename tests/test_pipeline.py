from pathlib import Path

import numpy as np

from vla_sim.benchmark import Benchmark, EpisodeMetrics
from vla_sim.dataset import (
    Episode,
    EpisodeRecorder,
    actions_to_eef_offsets,
    align_transition_actions,
    validate_episode,
)
from vla_sim.generation import DatasetManager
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


def test_generalization_profiles_leave_training_distribution():
    randomizer = SceneRandomizer()
    lighting = randomizer.sample(5, profile="lighting")
    camera = randomizer.sample(5, profile="camera_perturbation")
    assert lighting.light_intensity < 700 or lighting.light_intensity > 1300
    assert max(abs(value) for value in camera.camera_offset) > 0.025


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


def test_legacy_transition_alignment_pairs_action_with_prior_observation():
    episode = Episode(
        rgb=np.arange(4, dtype=np.uint8).reshape(4, 1, 1, 1),
        joint_states=np.arange(4, dtype=np.float32).reshape(4, 1),
        actions=np.arange(28, dtype=np.float32).reshape(4, 7),
        timestamps=np.arange(4, dtype=np.float64) / 20,
        metadata={"episode_id": "legacy"},
    )
    aligned = align_transition_actions(episode)
    assert np.array_equal(aligned.rgb[:, 0, 0, 0], [0, 1, 2])
    assert np.array_equal(aligned.actions, episode.actions[1:])
    assert aligned.timestamps[0] == 0
    assert aligned.metadata["action_alignment"] == (
        "observation_t_to_observation_t_plus_1"
    )


def test_incremental_actions_convert_to_episode_relative_offsets():
    actions = np.zeros((3, 7), dtype=np.float32)
    actions[:, 0] = [0.01, 0.02, -0.005]
    actions[:, 6] = [1, -1, -1]
    offsets = actions_to_eef_offsets(actions)
    assert np.allclose(offsets[:, 0], [0.01, 0.03, 0.025])
    assert np.array_equal(offsets[:, 6], actions[:, 6])


def test_policy_actions_are_bounded():
    safety = ActionSafety()
    action = safety.apply(np.array([1, -1, 0.5, 3, -3, 2, 4], dtype=np.float32))
    assert np.all(np.abs(action[:3]) <= 0.05)
    assert np.all(np.abs(action[3:6]) <= 0.25)
    assert action[6] in (-1.0, 1.0)


def test_default_workspace_includes_randomized_yellow_box_targets():
    safety = ActionSafety()
    origin = np.array([0.45, 0.0, 0.4], dtype=np.float32)
    current = np.array([0.05, 0.18, 0.15], dtype=np.float32)
    action = safety.apply_eef_offset(
        np.array([-0.42, 0.18, -0.25, 0, 0, 0, 1], dtype=np.float32),
        origin_position=origin,
        current_position=current,
    )
    target = origin + action[:3]
    assert np.isclose(target[0], 0.03)


def test_policy_action_respects_absolute_workspace():
    safety = ActionSafety(workspace_low=(0.2, -0.4, 0.05), workspace_high=(0.8, 0.6, 0.8))
    action = safety.apply(
        np.array([0.05, -0.05, -0.05, 0, 0, 0, 1], dtype=np.float32),
        current_position=np.array([0.79, -0.39, 0.06], dtype=np.float32),
    )
    target = np.array([0.79, -0.39, 0.06]) + action[:3]
    assert np.allclose(target, [0.8, -0.4, 0.05])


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


def test_quality_report_does_not_count_failed_episode_as_success(tmp_path: Path):
    manager = DatasetManager(tmp_path)
    recorder = EpisodeRecorder(manager.success_dir, "failed", "task", 1)
    recorder.append(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros(9), np.zeros(7), 0.0)
    recorder.finish(False, "instruction")
    report = manager.quality_report()
    assert report["successful_episodes"] == 0
    assert report["anomalies"] == 1


def test_quality_report_separates_language_holdout_and_failure_reasons(tmp_path: Path):
    manager = DatasetManager(tmp_path)
    recorder = EpisodeRecorder(
        manager.unseen_language_dir, "heldout", "red_cube_to_blue_box", 2
    )
    recorder.append(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros(9), np.zeros(7), 0.0)
    recorder.finish(True, "held-out instruction")
    manager.log_failure("red_cube_to_blue_box", 3, "unstable")
    report = manager.quality_report()
    assert report["successful_episodes"] == 0
    assert report["unseen_language_episodes"] == 1
    assert report["unseen_language_distribution"] == {"red_cube_to_blue_box": 1}
    assert report["failure_reasons"] == {"unstable": 1}
