"""Verified multi-task Franka pick-and-place scene using Isaac Sim only."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_sim.dataset import Episode, EpisodeRecorder
from vla_sim.language import LanguageError, parse_instruction
from vla_sim.policies import load_policy
from vla_sim.randomization import SceneRandomizer
from vla_sim.safety import ActionSafety
from vla_sim.success import StablePlacement
from vla_sim.vision import load_rgb_calibrator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", default="抓起红色方块，放入蓝色盒子里")
    parser.add_argument(
        "--policy-instruction",
        help="instruction presented to the learned policy; defaults to scene instruction",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", help="comma-separated seeds; overrides --seed")
    parser.add_argument(
        "--benchmark-100", action="store_true", help="run the fixed seeds 0..99"
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="keep the Isaac Sim window open after all episodes finish",
    )
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--replay-episode", type=Path)
    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        help="TorchScript ACT or SmolVLA deployment checkpoint",
    )
    parser.add_argument(
        "--policy-python",
        type=Path,
        help="env_lerobot Python, required for a native checkpoint directory",
    )
    parser.add_argument(
        "--policy-action-steps",
        type=int,
        help="override checkpoint n_action_steps for native LeRobot inference",
    )
    parser.add_argument(
        "--policy-temporal-ensemble-coeff",
        type=float,
        help="enable ACT overlapping-chunk temporal ensembling (original ACT: 0.01)",
    )
    parser.add_argument(
        "--policy-action-representation",
        choices=("eef_delta", "eef_offset"),
        default="eef_delta",
    )
    parser.add_argument(
        "--rgb-task-calibration",
        type=Path,
        help="optional demonstration-fitted RGB-only task-space residual calibration",
    )
    parser.add_argument(
        "--result-file", type=Path, default=ROOT / "artifacts" / "last-run.json"
    )
    parser.add_argument(
        "--resume-result-file",
        action="store_true",
        help="resume a multi-seed run from completed results in --result-file",
    )
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--stable-frames", type=int, default=30)
    parser.add_argument("--distractors", type=int, default=0)
    parser.add_argument(
        "--variation-profile",
        choices=("training", "unseen_position", "lighting", "camera_perturbation"),
        default="training",
    )
    return parser.parse_args()


args = parse_args()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
replay_episode = Episode.load(args.replay_episode) if args.replay_episode else None
replay_action_representation = (
    str(replay_episode.metadata.get("action_representation", "eef_delta"))
    if replay_episode is not None
    else "eef_delta"
)
if replay_episode is not None:
    args.instruction = str(replay_episode.metadata["instruction"])
    args.seed = int(replay_episode.metadata["seed"])
try:
    task = parse_instruction(args.instruction)
except LanguageError as error:
    print(json.dumps({"status": "rejected", "error": str(error)}, ensure_ascii=False))
    raise SystemExit(2)

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {"headless": args.headless, "width": 1280, "height": 720}
)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.objects import Cube, DomeLight
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.rendering_manager import ViewportManager
from pxr import Gf, UsdGeom, UsdPhysics

EXTENSION_NAME = "isaacsim.robot.experimental.manipulators.examples"
if not app_utils.enable_extension(EXTENSION_NAME):
    simulation_app.close()
    raise RuntimeError(
        f"Could not enable required Isaac Sim extension: {EXTENSION_NAME}"
    )
for _ in range(5):
    simulation_app.update()

from isaacsim.robot.experimental.manipulators.examples.franka import FrankaPickPlace

COLORS = {"red_cube": (0.85, 0.04, 0.04), "green_cube": (0.04, 0.65, 0.08)}
BOX_COLORS = {"blue_box": (0.04, 0.16, 0.85), "yellow_box": (0.95, 0.75, 0.02)}


def apply_rotation_delta(
    orientation: np.ndarray, rotation_vector: np.ndarray
) -> np.ndarray:
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-8:
        return orientation
    axis = rotation_vector / angle
    delta = np.concatenate(([np.cos(angle / 2)], axis * np.sin(angle / 2)))
    w1, x1, y1, z1 = delta
    w2, x2, y2, z2 = orientation
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quaternion_delta_to_rotation_vector(
    previous: np.ndarray, current: np.ndarray
) -> np.ndarray:
    """Encode the shortest wxyz quaternion delta as a rotation vector."""
    w1, x1, y1, z1 = current
    w2, x2, y2, z2 = previous * np.asarray([1.0, -1.0, -1.0, -1.0])
    delta = np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    delta /= np.linalg.norm(delta)
    if delta[0] < 0:
        delta *= -1
    sine = float(np.linalg.norm(delta[1:]))
    if sine < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2 * np.arctan2(sine, float(delta[0]))
    return np.asarray(delta[1:] / sine * angle, dtype=np.float32)


def apply_gripper_action(robot: object, command: float) -> None:
    if command > 0:
        robot.open_gripper()
    else:
        robot.close_gripper()


def add_static_box(
    path: str, center: tuple[float, float], color: tuple[float, float, float]
) -> None:
    stage = stage_utils.get_current_stage()
    dimensions = (
        (0.20, 0.015, 0.08),
        (0.20, 0.015, 0.08),
        (0.015, 0.17, 0.08),
        (0.015, 0.17, 0.08),
        (0.20, 0.20, 0.015),
    )
    offsets = (
        (0, -0.0925, 0.0475),
        (0, 0.0925, 0.0475),
        (-0.0925, 0, 0.0475),
        (0.0925, 0, 0.0475),
        (0, 0, 0.0075),
    )
    for index, (scale, offset) in enumerate(zip(dimensions, offsets, strict=True)):
        cube = UsdGeom.Cube.Define(stage, f"{path}/wall_{index}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(
            Gf.Vec3d(center[0] + offset[0], center[1] + offset[1], offset[2])
        )
        cube.AddScaleOp().Set(Gf.Vec3f(*scale))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def set_color(path: str, color: tuple[float, float, float]) -> None:
    prim = stage_utils.get_current_stage().GetPrimAtPath(path)
    UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])


def run_episode(seed: int, policy=None) -> dict[str, object]:
    layout = SceneRandomizer().sample(seed, args.distractors, args.variation_profile)
    stage_utils.create_new_stage()
    cube_positions = {
        "red_cube": (*layout.cube_xy, 0.026),
        "green_cube": (layout.cube_xy[0] - 0.13, layout.cube_xy[1] + 0.03, 0.026),
    }
    box_positions = {
        "blue_box": layout.box_xy,
        "yellow_box": (layout.box_xy[0] - 0.24, layout.box_xy[1] - 0.02),
    }
    selected_position = np.asarray(cube_positions[task.object_id])
    target_center = box_positions[task.target_id]
    controller = FrankaPickPlace(events_dt=[60, 40, 25, 45, 90, 25, 30])
    controller.setup_scene(
        cube_initial_position=selected_position,
        cube_size=np.array([0.0515] * 3),
        target_position=np.array([target_center[0], target_center[1], 0.15]),
        cube_path=f"/World/{task.object_id}",
    )
    DomeLight("/World/DomeLight").set_intensities(layout.light_intensity)
    set_color(f"/World/{task.object_id}", COLORS[task.object_id])
    other_id = "green_cube" if task.object_id == "red_cube" else "red_cube"
    other = Cube(
        f"/World/{other_id}",
        positions=cube_positions[other_id],
        sizes=1.0,
        scales=[0.0515] * 3,
        colors=COLORS[other_id],
    )
    GeomPrim(other.paths, apply_collision_apis=True)
    RigidPrim(other.paths)
    for box_id, center in box_positions.items():
        add_static_box(f"/World/{box_id}", center, BOX_COLORS[box_id])
    for index in range(layout.distractors):
        Cube(
            f"/World/distractor_{index}",
            positions=(0.72, -0.28 + 0.08 * index, 0.035),
            sizes=1.0,
            scales=(0.04, 0.04, 0.07),
            colors=(0.65, 0.12 + 0.08 * index, 0.7),
        )
    camera_position = tuple(
        base + offset
        for base, offset in zip((1.35, 1.25, 0.95), layout.camera_offset, strict=True)
    )
    camera = rep.create.camera(
        position=camera_position, look_at=(0.35, 0.12, 0.10), name="FixedCamera"
    )
    render_product = rep.create.render_product(camera, (320, 240))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach(render_product)
    if not args.headless:
        ViewportManager.set_camera_view(
            camera="/OmniverseKit_Persp",
            eye=[1.35, 1.25, 0.95],
            target=[0.35, 0.12, 0.10],
        )
    for _ in range(8):
        simulation_app.update()
    app_utils.play()
    for _ in range(10):
        simulation_app.update()
    controller.reset()
    detector = StablePlacement(target_center, (0.16, 0.13), args.stable_frames)
    recorder = None
    if args.record_dir:
        recorder = EpisodeRecorder(
            args.record_dir, f"{task.task_id}-seed-{seed:06d}", task.task_id, seed
        )
    success = False
    grasped = False
    placed = False
    maximum_cube_height = 0.0
    inference_latencies: list[float] = []
    policy_actions: list[np.ndarray] = []
    workspace_safety = ActionSafety()
    rgb_calibrator = (
        load_rgb_calibrator(args.rgb_task_calibration)
        if args.rgb_task_calibration
        else None
    )
    if policy is not None:
        policy.reset()
    episode_started = time.perf_counter()
    phase_names = (
        "approach",
        "descend",
        "grasp",
        "lift",
        "transport",
        "release",
        "retreat",
    )
    previous_phase = -1
    previous_eef = None
    previous_eef_orientation = None
    pending_scripted_observation = None
    replay_target_position = None
    replay_target_orientation = None
    policy_origin_position = None
    policy_origin_orientation = None
    for step in range(args.max_steps):
        executed_action = None
        if controller._event != previous_phase and controller._event < len(phase_names):
            previous_phase = controller._event
            print(
                json.dumps(
                    {"seed": seed, "phase": phase_names[previous_phase]},
                    ensure_ascii=False,
                )
            )
        if policy is not None:
            if step % 3 == 0:
                rgba = np.asarray(rgb_annotator.get_data())
                rgb = rgba[..., :3].astype(np.uint8)
                joints, eef_position, eef_orientation = (
                    controller.robot.get_current_state()
                )
                started = time.perf_counter()
                action = policy.predict(
                    rgb, joints[0], args.policy_instruction or task.instruction
                )
                if rgb_calibrator is not None:
                    action = rgb_calibrator.apply(action, rgb)
                if args.policy_action_representation == "eef_offset":
                    if policy_origin_position is None:
                        policy_origin_position = eef_position[0].copy()
                        policy_origin_orientation = eef_orientation[0].copy()
                    action = workspace_safety.apply_eef_offset(
                        action, policy_origin_position, eef_position[0]
                    )
                else:
                    action = workspace_safety.apply(action, eef_position[0])
                executed_action = action
                policy_actions.append(action)
                inference_latencies.append((time.perf_counter() - started) * 1000)
                target_orientation = apply_rotation_delta(
                    policy_origin_orientation
                    if args.policy_action_representation == "eef_offset"
                    else eef_orientation[0],
                    action[3:6],
                )
                target_position = (
                    policy_origin_position + action[:3]
                    if args.policy_action_representation == "eef_offset"
                    else eef_position[0] + action[:3]
                )
                controller.robot.set_end_effector_pose(
                    target_position, target_orientation
                )
                apply_gripper_action(controller.robot, float(action[6]))
        elif replay_episode is not None:
            action_index = step // 3
            if action_index < len(replay_episode.actions) and step % 3 == 0:
                action = replay_episode.actions[action_index]
                executed_action = action
                if replay_target_position is None:
                    _, positions, orientations = controller.robot.get_current_state()
                    replay_target_position = positions[0].copy()
                    replay_target_orientation = orientations[0].copy()
                    replay_origin_position = replay_target_position.copy()
                    replay_origin_orientation = replay_target_orientation.copy()
                if replay_action_representation == "eef_offset":
                    replay_target_position = replay_origin_position + action[:3]
                    replay_target_orientation = apply_rotation_delta(
                        replay_origin_orientation, action[3:6]
                    )
                else:
                    replay_target_position = replay_target_position + action[:3]
                    replay_target_orientation = apply_rotation_delta(
                        replay_target_orientation, action[3:6]
                    )
                controller.robot.set_end_effector_pose(
                    replay_target_position, replay_target_orientation
                )
                apply_gripper_action(controller.robot, float(action[6]))
        elif not controller.is_done():
            controller.forward()
        position = controller.cube.get_world_poses()[0].numpy()[0]
        maximum_cube_height = max(maximum_cube_height, float(position[2]))
        velocity = controller.cube.get_velocities()[0].numpy()[0]
        grasped = grasped or (position[2] > 0.09)
        placed = placed or detector.contains(tuple(position))
        success = detector.update(tuple(position), tuple(velocity))
        if recorder is not None and step % 3 == 0:
            joints = controller.robot.get_dof_positions().numpy()[0]
            _, eef_positions, eef_orientations = controller.robot.get_current_state()
            eef = eef_positions[0]
            eef_orientation = eef_orientations[0]
            delta = (
                np.zeros(3, dtype=np.float32)
                if previous_eef is None
                else np.asarray(eef - previous_eef, dtype=np.float32)
            )
            rotation_delta = (
                np.zeros(3, dtype=np.float32)
                if previous_eef_orientation is None
                else quaternion_delta_to_rotation_vector(
                    previous_eef_orientation, eef_orientation
                )
            )
            if policy is not None or replay_episode is not None:
                action = (
                    np.asarray(executed_action, dtype=np.float32)
                    if executed_action is not None
                    else np.zeros(7, dtype=np.float32)
                )
            else:
                gripper = (
                    1.0 if controller._event < 2 or controller._event >= 5 else -1.0
                )
                action = np.concatenate(
                    (
                        np.clip(delta, -0.05, 0.05),
                        np.clip(rotation_delta, -0.25, 0.25),
                        [gripper],
                    )
                ).astype(np.float32)
            rgba = np.asarray(rgb_annotator.get_data())
            rgb = (
                rgba[..., :3].astype(np.uint8)
                if rgba.size
                else np.zeros((240, 320, 3), dtype=np.uint8)
            )
            if policy is not None or replay_episode is not None:
                recorder.append(rgb, joints, action, step / 60)
            elif pending_scripted_observation is not None:
                pending_rgb, pending_joints, pending_timestamp = (
                    pending_scripted_observation
                )
                recorder.append(
                    pending_rgb, pending_joints, action, pending_timestamp
                )
            pending_scripted_observation = (rgb, joints, step / 60)
            previous_eef = eef.copy()
            previous_eef_orientation = eef_orientation.copy()
        simulation_app.update()
        if success:
            break
    if recorder is not None:
        recorder.finish(success, task.instruction, layout=layout.__dict__)
    rgb_annotator.detach()
    roughness = (
        float(np.mean(np.linalg.norm(np.diff(policy_actions, axis=0), axis=1)))
        if len(policy_actions) > 1
        else 0.0
    )
    peak_vram = policy.peak_vram_mb if policy is not None else 0.0
    return {
        "seed": int(seed),
        "task": task.task_id,
        "parsed": task.to_dict(),
        "grasp_success": bool(grasped),
        "place_success": bool(placed),
        "success": bool(success),
        "timeout": bool(not success and step + 1 >= args.max_steps),
        "steps": int(step + 1),
        "duration_s": time.perf_counter() - episode_started,
        "maximum_cube_height": maximum_cube_height,
        "final_cube_position": [float(v) for v in position],
        "mean_inference_latency_ms": float(np.mean(inference_latencies))
        if inference_latencies
        else 0.0,
        "peak_vram_mb": peak_vram,
        "action_roughness": roughness,
    }


def main() -> None:
    seeds = (
        list(range(100))
        if args.benchmark_100
        else ([int(v) for v in args.seeds.split(",")] if args.seeds else [args.seed])
    )
    results = []
    if args.resume_result_file and args.result_file.exists():
        previous = json.loads(args.result_file.read_text(encoding="utf-8"))
        results = list(previous.get("results", []))
    completed_seeds = {int(item["seed"]) for item in results}
    unexpected_seeds = completed_seeds - set(seeds)
    if unexpected_seeds:
        raise ValueError(
            f"Result file contains seeds outside this run: {sorted(unexpected_seeds)}"
        )
    if any(str(item["task"]) != task.task_id for item in results):
        raise ValueError("Result file contains a different task")

    def write_results() -> None:
        successes = sum(bool(item["success"]) for item in results)
        summary = {
            "episodes": len(results),
            "successes": successes,
            "success_rate": successes / len(results) if results else 0.0,
            "seeds": [int(item["seed"]) for item in results],
        }
        args.result_file.parent.mkdir(parents=True, exist_ok=True)
        args.result_file.write_text(
            json.dumps(
                {"summary": summary, "results": results},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    policy = (
        load_policy(
            args.policy_checkpoint,
            args.policy_python,
            args.policy_action_steps,
            args.policy_temporal_ensemble_coeff,
            args.policy_action_representation,
        )
        if args.policy_checkpoint
        else None
    )
    try:
        for seed in seeds:
            if seed in completed_seeds:
                continue
            result = run_episode(seed, policy)
            results.append(result)
            print(json.dumps(result))
            write_results()
    finally:
        if policy is not None:
            policy.close()
        app_utils.stop()
    write_results()
    summary = json.loads(args.result_file.read_text(encoding="utf-8"))["summary"]
    print(json.dumps(summary))
    if args.keep_open and not args.headless:
        print(
            json.dumps(
                {
                    "status": "waiting_for_window_close",
                    "message": "Episodes finished; close the Isaac Sim window to exit.",
                },
                ensure_ascii=False,
            )
        )
        while simulation_app.is_running():
            simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
