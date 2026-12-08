"""Capture one labelled benchmark reset with the task’s OpenGL visualizer."""

import argparse
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
from PIL import Image
from PIL.PngImagePlugin import PngInfo

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
from provenance import capture_provenance, sha256

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.io import dump_yaml

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import contact_prediction_rl.tasks  # noqa: F401

TASKS = {
    "reaching": (
        "ContactPredictionRl-Reach-Franka-HX5-D20-Right",
        (1.70, -1.45, 1.05),
        (0.25, 0.0, 0.55),
    ),
    "lifting": (
        "ContactPredictionRl-Lift-Block-Franka-HX5-D20-Right",
        (1.25, -0.80, 0.57),
        (0.40, 0.0, 0.16),
    ),
    "reorientation": (
        "ContactPredictionRl-Reorientation-Train-HX5-D20-Right",
        (1.10, -0.55, 0.85),
        (0.51, 0.0, 0.51),
    ),
}


def style_scene(visualizer):
    """Apply a neutral palette to the OpenGL viewer's copy of the scene."""
    # NewtonGLVisualizer delegates drawing to a ViewerGL instance.
    viewer = visualizer._viewer
    viewer.show_ground = False
    model = viewer.model
    ground_paths = ("/World/ground/", "/World/GroundPlane/")
    for batch in viewer._shape_instances.values():
        if all(model.shape_label[index].startswith(ground_paths) for index in batch.model_shapes):
            batch.flags = 0
    colors = model.shape_color.numpy()
    for index, label in enumerate(model.shape_label):
        if "/Robot/" in label:
            colors[index] = (0.60, 0.64, 0.68)
    model.shape_color.assign(colors)
    viewer.model_changed = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=TASKS)
    parser.add_argument("--output", type=Path, default=Path("outputs/contact_benchmarks"))
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser, sys.argv[1:])
    task, eye, lookat = TASKS[args.panel]
    cfg, _ = resolve_task_config(task, "ppo_cfg_entry_point", overrides=overrides)
    cfg.scene.num_envs = 1
    cfg.seed = 42
    cfg.sim.visualizer_cfgs = [
        NewtonGLVisualizerCfg(
            headless=True,
            eye=eye,
            lookat=lookat,
            focal_length=25.0,
            window_width=1600,
            window_height=1200,
            background_color=(1.0, 1.0, 1.0),
            enable_live_plots=False,
        )
    ]
    args.deterministic = True
    if args.device is not None:
        cfg.sim.device = args.device
    args.device = cfg.sim.device
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "raw"
    raw.mkdir(exist_ok=True)
    provenance = capture_provenance(Path(__file__), ("isaaclab", "isaacsim", "newton", "warp-lang", "torch", "Pillow", "numpy"))
    provenance.update(
        {
            "task": task,
            "state": "validated grasp reset" if args.panel == "reorientation" else "environment reset",
            "checkpoint": None,
            "seed": 42,
            "grasp_snapshot_sha256": getattr(cfg, "grasp_snapshot_sha256", None),
            "robot_usd_sha256": sha256(Path(cfg.scene.robot.spawn.usd_path)),
        }
    )
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            env.reset(seed=42)
            sim = env.unwrapped.sim
            if args.panel == "reaching":
                # Refresh the world-frame goal marker for the new reset without advancing physics.
                command = env.unwrapped.command_manager.get_term("ee_pose")
                command._compute_error()
                command._debug_vis_callback(None)
                provenance["target_pose_world_m_wxyz"] = command.pose_command_w[0].tolist()
            visualizer = next(v for v in sim.visualizers if v.cfg.visualizer_type == "newton_gl")
            sim.render()
            style_scene(visualizer)
            frame = visualizer.render_rgb_array()
            if frame.max() == frame.min():
                raise RuntimeError("The visualizer returned a blank frame")
            metadata = PngInfo()
            metadata.add_text("Description", f"{task}: {provenance['state']}, seed 42.")
            Image.fromarray(frame).save(args.output / f"contact_{args.panel}_task.png", dpi=(300, 300), pnginfo=metadata)
            env_config = raw / f"{args.panel}_env.yaml"
            dump_yaml(str(env_config), cfg)
            provenance["resolved_env_sha256"] = sha256(env_config)
            (raw / f"{args.panel}_render.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        finally:
            env.close()


if __name__ == "__main__":
    main()
