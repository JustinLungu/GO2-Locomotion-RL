"""Success rate of ONE trained policy per stairs level and direction (no training).

Puts N robots on every chosen (level, up/down) at once, runs one episode each (20 s like training; longer at slow speeds so the edge is reachable)
and counts how each episode ended:
    crossed = reached the end of its terrain tile (terrain_edge_reached)
    fell    = any failure termination (bad_orientation, base_contact, ...)
    stuck   = neither: still on the tile when the 20 s ran out (e.g. standing at the first step)

Usage (from the repo root):
    .venv/bin/python notebooks/stairs_tools/eval_stairs.py --run logs/stairs_night/2026-12-09_23-53-53_E_speed0510+pose375+track175
    .venv/bin/python notebooks/stairs_tools/eval_stairs.py --run <run> --robots 50 --levels 5-9 --speed 0.8

Run, checkpoint and config are found the same way as in the other tools (common.py).
The table is printed and saved next to the checkpoint: <run>/eval/stairs_eval_<checkpoint>_v<speed>.md
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, TYPES, build_cfgs, enter_notebook_dir, find_run, latest_checkpoint, parse_config, parse_levels  # noqa: E402,F401


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (path or name) or a model_*.pt file")
    p.add_argument("--checkpoint", help="specific model_*.pt (default: the latest in the run folder)")
    p.add_argument("--config", help="night:<experiment> or notebook (default: guessed from the run folder)")
    p.add_argument("--types", nargs="+", default=["up", "down"], choices=list(TYPES))
    p.add_argument("--levels", nargs="+", default=["0-9"])
    p.add_argument("--robots", type=int, default=100, help="robots per (level, direction)")
    p.add_argument("--speed", type=float, default=0.6, help="commanded forward speed, m/s (0.3-1.0)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not 0.3 <= args.speed <= 1.5:
        raise SystemExit("--speed must be between 0.3 and 1.5 m/s")

    run_dir = find_run(args.run)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        Path(args.run) if args.run.endswith(".pt") else latest_checkpoint(run_dir))
    source, name = parse_config(args.config, run_dir)
    levels = parse_levels(args.levels)
    jobs = [(t, l) for t in args.types for l in levels]

    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper, MjlabOnPolicyRunner
    from lr_project import utils

    enter_notebook_dir()
    env_cfg, rl_cfg = build_cfgs(source, name, args.seed)
    n = args.robots
    env_cfg.scene.num_envs = n * len(jobs)
    env_cfg.curriculum = {}  # robots stay on the level we give them
    env_cfg.commands["joystick"].ranges.lin_vel_x = (args.speed, args.speed)
    env_cfg.commands["joystick"].rel_standing_envs = 0.0  # every robot walks (standing robots would count as stuck)
    # Evaluation only: give slow robots time to reach the edge (~5.7 m from the centre); at 0.3 m/s that
    # takes ~19 s, so a 20 s episode would count almost every slow robot as "stuck". Training is unchanged.
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, 9.0 / args.speed)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=utils.device())
    vec = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec, asdict(rl_cfg), log_dir=None, device=env.device)
    runner.load(str(ckpt), map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)

    # Place robot block k on scenario k.
    terrain = env.scene.terrain
    cols = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    dev = env.device
    lvl = torch.tensor([l for _, l in jobs], device=dev).repeat_interleave(n)
    col = torch.tensor([cols.index(TYPES[t]) for t, _ in jobs], device=dev).repeat_interleave(n)
    terrain.terrain_levels[:] = lvl
    terrain.terrain_types[:] = col
    terrain.env_origins[:] = terrain.terrain_origins[lvl, col]
    env.reset()

    # Step until every robot has finished its first episode; record how it ended.
    tm = env.termination_manager
    fail_terms = [t for t in tm.active_terms if not tm.get_term_cfg(t).time_out]
    outcome = torch.full((env.num_envs,), -1, device=dev)  # 0 crossed, 1 fell, 2 stuck
    max_steps = int(env.max_episode_length) + 5
    print(f"[eval] {ckpt.parent.name}/{ckpt.name} ({source}:{name}): {env.num_envs} robots, "
          f"{len(jobs)} scenarios x {n}, {args.speed:g} m/s, episode {env_cfg.episode_length_s:g} s")
    with torch.no_grad():
        for _ in range(max_steps):
            _, _, dones, _ = vec.step(policy(vec.get_observations()))
            new = dones.bool() & (outcome < 0)
            if new.any():
                fell = torch.zeros_like(new)
                for t in fail_terms:
                    fell |= tm.get_term(t)
                res = torch.where(tm.get_term("terrain_edge_reached"), 0, torch.where(fell, 1, 2))
                outcome[new] = res[new]
            if (outcome >= 0).all():
                break
    outcome[outcome < 0] = 2

    o = outcome.view(len(jobs), n).cpu()
    lines = ["| type | level | step cm | crossed % | fell % | stuck % |", "|---|---|---|---|---|---|"]
    for k, (t, l) in enumerate(jobs):
        c, f, s = [(o[k] == i).float().mean().item() * 100 for i in range(3)]
        lines.append(f"| {t} | {l} | {l * 20 / 9:.1f} | {c:.0f} | {f:.0f} | {s:.0f} |")
    table = "\n".join(lines)
    print(table)
    out = run_dir / "eval" / f"stairs_eval_{ckpt.stem}_v{args.speed:g}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"# {run_dir.name} ({ckpt.name}), {n} robots per row, {args.speed:g} m/s, seed {args.seed}\n\n{table}\n")
    print(f"[eval] saved {out}")
    env.close()


if __name__ == "__main__":
    main()
