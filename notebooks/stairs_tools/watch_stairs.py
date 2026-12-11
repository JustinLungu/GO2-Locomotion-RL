"""Watch ONE trained policy live in the browser: one robot per (direction, level, speed), all at once.

Every robot keeps its own stairs level, direction and commanded speed forever. When it finishes an
episode (crossed, fell or timed out) it respawns on the SAME tile at a random spot and heading
(the normal reset), so you see many attempts, not one video.

Usage (from the repo root):
    .venv/bin/python notebooks/stairs_tools/watch_stairs.py --run logs/stairs_night/2026-12-09_14-08-08_B_scan_clean_scale05
    .venv/bin/python notebooks/stairs_tools/watch_stairs.py --run <run> --levels 5-9 --speeds 0.5 1.0 --types up
Then open the printed URL (http://localhost:8080 or similar).

In the viewer: "Scene" folder -> pick a robot (environment index) to follow / show alone; the legend
printed in the terminal says which index is which (direction, level, speed).
Run, checkpoint and config are found the same way as in the other tools (common.py).
Do not run it while a training is running (GPU memory).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, TYPES, build_cfgs, enter_notebook_dir, find_run, latest_checkpoint, parse_config, parse_levels  # noqa: E402,F401


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (path or name) or a model_*.pt file")
    p.add_argument("--checkpoint", help="specific model_*.pt (default: the latest in the run folder)")
    p.add_argument("--config", help="night:<experiment> or notebook (default: guessed from the run folder)")
    p.add_argument("--types", nargs="+", default=["up", "down"], choices=list(TYPES))
    p.add_argument("--levels", nargs="+", default=["0-9"])
    p.add_argument("--speeds", nargs="+", type=float, default=[0.3, 0.6, 1.0], help="commanded forward speeds, m/s")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = find_run(args.run)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        Path(args.run) if args.run.endswith(".pt") else latest_checkpoint(run_dir))
    source, name = parse_config(args.config, run_dir)
    levels = parse_levels(args.levels)
    jobs = [(t, l, v) for t in args.types for l in levels for v in args.speeds]

    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper, MjlabOnPolicyRunner
    from mjlab.viewer import ViserPlayViewer
    from lr_project import utils

    enter_notebook_dir()
    env_cfg, rl_cfg = build_cfgs(source, name, args.seed)
    env_cfg.scene.num_envs = len(jobs)
    env_cfg.curriculum = {}  # every robot stays on its own level
    cmd = env_cfg.commands["joystick"]
    cmd.rel_standing_envs = 0.0  # every robot walks
    # Slow robots need longer to reach the tile edge (~5.7 m from the centre); same rule as eval_stairs.py.
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, 9.0 / min(args.speeds))

    env = ManagerBasedRlEnv(cfg=env_cfg, device=utils.device())
    dev = env.device

    # Fixed commanded speed per robot: after every (re)sample, overwrite the forward speed with this robot's own.
    speed = torch.tensor([v for _, _, v in jobs], device=dev)
    term = env.command_manager.get_term("joystick")
    resample = term._resample_command

    def fixed_speed_resample(env_ids: torch.Tensor) -> None:
        resample(env_ids)
        term.vel_command_b[env_ids, 0] = speed[env_ids]
        term.vel_command_b[env_ids, 1:] = 0.0
        term.vel_command_w[env_ids] = term.vel_command_b[env_ids]

    term._resample_command = fixed_speed_resample

    # Robot k lives on tile (level, direction) of job k.
    terrain = env.scene.terrain
    cols = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    lvl = torch.tensor([l for _, l, _ in jobs], device=dev)
    col = torch.tensor([cols.index(TYPES[t]) for t, _, _ in jobs], device=dev)
    terrain.terrain_levels[:] = lvl
    terrain.terrain_types[:] = col
    terrain.env_origins[:] = terrain.terrain_origins[lvl, col]

    vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec, asdict(rl_cfg), log_dir=None, device=dev)
    runner.load(str(ckpt), map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    vec.reset()

    print(f"\n[watch] {ckpt.parent.name}/{ckpt.name} ({source}:{name}): {len(jobs)} robots")
    print("[watch] robot index -> direction, level (step height), commanded speed")
    for k, (t, l, v) in enumerate(jobs):
        print(f"    {k:3d}: {t:4s} L{l} ({l * 20 / 9:4.1f} cm)  {v:g} m/s")
    print("[watch] Ctrl+C to stop.\n")
    ViserPlayViewer(vec, policy).run()
    env.close()


if __name__ == "__main__":
    main()
