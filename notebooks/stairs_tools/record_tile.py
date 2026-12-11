"""Record ONE stairs tile with several robots at once (one per commanded speed), from a fixed camera.

Like the live viewer (watch_stairs.py), but saved as an mp4: every robot keeps its speed, starts at a
random spot and heading on the tile, and is reset (new random start) as soon as it has crossed the
stairs, so the video shows many attempts in a row. Good for a looping slide video.

Usage (from the repo root):
    .venv/bin/python notebooks/stairs_tools/record_tile.py --run logs/stairs_night/2026-12-09_23-53-53_E_speed0510+pose375+track175
    # another perspective (lower, from the side), saved with a different name:
    .venv/bin/python notebooks/stairs_tools/record_tile.py --run <run> --elevation -15 --azimuth 90 --distance 8 --tag side

Videos go to logs/videos/<run folder>/tile_<up|down>_L<level>[_<tag>].mp4 (default levels 8 and 9).
Do not run it while a training is running (GPU memory).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, TYPES, build_cfgs, enter_notebook_dir, find_run, latest_checkpoint, parse_config, parse_levels  # noqa: E402,F401


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (path or name)")
    p.add_argument("--config", help="night:<experiment> or notebook (default: guessed from the run folder)")
    p.add_argument("--types", nargs="+", default=["up", "down"], choices=list(TYPES))
    p.add_argument("--levels", nargs="+", type=int, default=[8, 9], help="one video per level (each tile is 12 m, too far apart for one close-up)")
    p.add_argument("--speeds", nargs="+", type=float, default=[0.5, 0.75, 1.0])
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--cross", type=float, default=5.0, help="reset a robot this far (m) from the tile centre")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--distance", type=float, default=6.0)
    p.add_argument("--elevation", type=float, default=-40.0)
    p.add_argument("--azimuth", type=float, default=135.0)
    p.add_argument("--lookat-dz", type=float, default=0.0, help="move the camera target up/down (m); negative = aim lower")
    p.add_argument("--facing", choices=["auto", "camera", "away", "any"], default="auto",
                   help="start heading: towards the camera, away from it, or random; auto = down towards, up away "
                        "(so the robots walk down / climb the faces the camera sees)")
    p.add_argument("--spread", type=float, default=35.0, help="random heading spread around the facing (+- degrees)")
    p.add_argument("--tag", default="", help="added to the file name, e.g. side")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = find_run(args.run)
    ckpt = latest_checkpoint(run_dir)
    source, name = parse_config(args.config, run_dir)
    out_dir = REPO / "logs" / "videos" / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import mediapy
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper, MjlabOnPolicyRunner
    from mjlab.viewer.viewer_config import ViewerConfig
    from lr_project import utils

    enter_notebook_dir()
    env_cfg, rl_cfg = build_cfgs(source, name, args.seed)
    n = len(args.speeds)
    env_cfg.scene.num_envs = n
    env_cfg.curriculum = {}
    env_cfg.commands["joystick"].rel_standing_envs = 0.0
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, 9.0 / min(args.speeds))
    env_cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.WORLD, width=args.width, height=args.height,
        distance=args.distance, elevation=args.elevation, azimuth=args.azimuth, max_extra_envs=n - 1,
    )

    env = ManagerBasedRlEnv(cfg=env_cfg, device=utils.device(), render_mode="rgb_array")
    dev = env.device

    # Fixed commanded speed per robot (same trick as watch_stairs.py).
    speed = torch.tensor(args.speeds, device=dev)
    term = env.command_manager.get_term("joystick")
    resample = term._resample_command

    def fixed_speed_resample(env_ids: torch.Tensor) -> None:
        resample(env_ids)
        term.vel_command_b[env_ids, 0] = speed[env_ids]
        term.vel_command_b[env_ids, 1:] = 0.0
        term.vel_command_w[env_ids] = term.vel_command_b[env_ids]

    term._resample_command = fixed_speed_resample

    vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec, asdict(rl_cfg), log_dir=None, device=dev)
    runner.load(str(ckpt), map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    terrain = env.scene.terrain
    cols = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    robot = env.scene["robot"]
    steps = int(round(args.seconds / env.step_dt))
    fps = round(1.0 / env.step_dt)
    t0 = time.time()

    for typ, level in [(t, l) for t in args.types for l in args.levels]:
        col = cols.index(TYPES[typ])
        origin = terrain.terrain_origins[level, col]
        terrain.terrain_levels[:] = level
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = origin
        facing = args.facing if args.facing != "auto" else ("camera" if typ == "down" else "away")
        if facing == "any":
            yaw = (-math.pi, math.pi)
        else:
            # MuJoCo camera looks along azimuth; the camera itself sits on the opposite side.
            centre = math.radians(args.azimuth) + (math.pi if facing == "camera" else 0.0)
            yaw = (centre - math.radians(args.spread), centre + math.radians(args.spread))
        env.event_manager.get_term_cfg("reset_base").params["pose_range"]["yaw"] = yaw
        env.reset()
        env._offline_renderer._cam.lookat[:] = origin.cpu().numpy() + [0.0, 0.0, args.lookat_dz]

        frames, crossed = [], 0
        with torch.no_grad():
            for _ in range(steps):
                _, _, _, _ = vec.step(policy(vec.get_observations()))
                # Crossed: force a normal time-out reset on the next step (new random start on the same tile).
                dist = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - origin[:2], dim=1)
                done = dist > args.cross
                crossed += int(done.sum())
                env.episode_length_buf[done] = env.max_episode_length
                frames.append(env.render())
        tag = f"_{args.tag}" if args.tag else ""
        path = out_dir / f"tile_{typ}_L{level}{tag}.mp4"
        mediapy.write_video(str(path), frames, fps=fps)
        print(f"[tile] {typ} L{level}: {crossed} crossings in {args.seconds:g} s -> {path}", flush=True)

    env.close()
    print(f"[tile] done in {time.time() - t0:.0f} s. Speeds {args.speeds} m/s, one robot each.")


if __name__ == "__main__":
    main()
