"""Record short videos of ONE trained robot on chosen stairs scenarios (level x up/down).

You pick the trained run and the scenarios; the script loads the policy, puts a single robot on
each scenario, runs it for a few seconds and saves one mp4 per scenario. No training happens.

Usage (from the repo root):
    # every level 0-9, up and down, 5 s each, from a run folder:
    .venv/bin/python notebooks/stairs_tools/record_stairs.py --run logs/stairs_night/2026-12-09_23-53-53_E_speed0510+pose375+track175

    # only some scenarios:
    .venv/bin/python notebooks/stairs_tools/record_stairs.py --run <run> --types up --levels 1
    .venv/bin/python notebooks/stairs_tools/record_stairs.py --run <run> --types up down --levels 0 5 9 --seconds 8

    # the run folder name alone also works (searched in logs/*/):
    .venv/bin/python notebooks/stairs_tools/record_stairs.py --run 2026-12-09_23-53-53_E_speed0510+pose375+track175 --levels 7-9

Videos go to logs/videos/<run folder>/<up|down>_L<level>_v<speed>[_seed<N>].mp4 (logs/ is not tracked by git).
The same command gives nearly the same video (GPU math is not bit-exact); use --seed N for a different run.

Which config? The policy must run with the observations it was trained with; see common.py.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering on the GPU, no window needed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, TYPES, build_cfgs, enter_notebook_dir, find_run, latest_checkpoint, parse_config, parse_levels  # noqa: E402,F401


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (path or name) or a model_*.pt file")
    p.add_argument("--checkpoint", help="specific model_*.pt (default: the latest in the run folder)")
    p.add_argument("--config", help="night:<experiment> or notebook (default: guessed from the run folder)")
    p.add_argument("--types", nargs="+", default=["up", "down"], choices=list(TYPES))
    p.add_argument("--levels", nargs="+", default=["0-9"], help="e.g. 0-9, or 1 3 5")
    p.add_argument("--seconds", type=float, default=5.0, help="length of each video")
    p.add_argument("--speed", type=float, default=0.6, help="commanded forward speed, m/s (0.3-1.0)")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--distance", type=float, default=3.0, help="camera distance to the robot (m)")
    p.add_argument("--elevation", type=float, default=-30.0, help="camera angle, degrees (negative = from above)")
    p.add_argument("--azimuth", type=float, default=90.0, help="camera direction, degrees (90 = side view)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output folder (default logs/videos/<run folder>)")
    args = p.parse_args()

    if not 0.3 <= args.speed <= 1.5:
        raise SystemExit("--speed must be between 0.3 and 1.5 m/s")

    run_dir = find_run(args.run)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        Path(args.run) if args.run.endswith(".pt") else latest_checkpoint(run_dir))
    source, name = parse_config(args.config, run_dir)
    levels = parse_levels(args.levels)
    out_dir = Path(args.out) if args.out else REPO / "logs" / "videos" / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[record] run        {run_dir}")
    print(f"[record] checkpoint {ckpt.name}")
    print(f"[record] config     {source}:{name}")
    print(f"[record] scenarios  {args.types} x levels {levels} = {len(args.types) * len(levels)} videos, "
          f"{args.seconds:g} s each, {args.speed:g} m/s")
    print(f"[record] output     {out_dir}")

    import torch
    import mediapy
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper, MjlabOnPolicyRunner
    from mjlab.viewer.viewer_config import ViewerConfig
    from lr_project import utils

    enter_notebook_dir()
    env_cfg, rl_cfg = build_cfgs(source, name, args.seed)

    # One robot, fixed scenario: no curriculum moves, fixed speed, fixed heading (+x) for a stable camera.
    env_cfg.scene.num_envs = 1
    env_cfg.curriculum = {}
    rng = env_cfg.commands["joystick"].ranges
    rng.lin_vel_x = (args.speed, args.speed)
    env_cfg.commands["joystick"].rel_standing_envs = 0.0  # always walk while recording
    env_cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
    env_cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name="robot",
        width=args.width, height=args.height, distance=args.distance,
        elevation=args.elevation, azimuth=args.azimuth, max_extra_envs=0,
    )

    env = ManagerBasedRlEnv(cfg=env_cfg, device=utils.device(), render_mode="rgb_array")
    vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec, asdict(rl_cfg), log_dir=None, device=env.device)
    runner.load(str(ckpt), map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)

    terrain = env.scene.terrain
    col_names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    steps = int(round(args.seconds / env.step_dt))
    fps = round(1.0 / env.step_dt)

    t_start = time.time()
    jobs = [(t, l) for t in args.types for l in levels]
    for k, (typ, level) in enumerate(jobs, start=1):
        col = col_names.index(TYPES[typ])
        terrain.terrain_levels[0] = level
        terrain.terrain_types[0] = col
        terrain.env_origins[0] = terrain.terrain_origins[level, col]
        env.reset()

        frames, falls = [], 0
        with torch.no_grad():
            for _ in range(steps):
                obs = vec.get_observations()
                _, _, dones, _ = vec.step(policy(obs))
                frames.append(env.render())
                if bool(dones[0]) and not bool(env.termination_manager.time_outs[0]):
                    falls += 1
        seed_tag = f"_seed{args.seed}" if args.seed != 0 else ""  # other seeds don't overwrite
        path = out_dir / f"{typ}_L{level}_v{args.speed:g}{seed_tag}.mp4"
        mediapy.write_video(str(path), frames, fps=fps)
        note = f"fell {falls}x" if falls else "no fall"
        print(f"[record] {k}/{len(jobs)} {typ:4s} level {level}: {note:9s} -> {path.name}", flush=True)

    env.close()
    print(f"[record] done in {time.time() - t_start:.0f} s. Videos in {out_dir}")


if __name__ == "__main__":
    main()
