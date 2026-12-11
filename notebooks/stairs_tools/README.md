# Stairs tools

Helper scripts used to develop the Task 3 (stairs) policy. The submitted configuration and training live in
`notebooks/03_stairs.ipynb`. These tools run experiments on top of it and evaluate, record and watch trained
policies. Run every command from the repo root. Don't run two of them at once while a training uses the GPU.

| File | What it does |
|---|---|
| `experiments.py` | All experiment configs (notebook + named changes), training of one run, summary table |
| `run_experiments.sh` | Queue: train every run, then record videos, then evaluate (one process per job) |
| `eval_stairs.py` | Success rate per level and direction: crossed / fell / stuck, N robots each |
| `record_stairs.py` | Short video of one robot per (direction, level) |
| `record_tile.py` | Video of one stairs tile with one robot per speed, fixed camera (slide videos) |
| `watch_stairs.py` | Live viewer: one robot per (direction, level, speed), each keeps its tile and speed |
| `common.py` | Shared helpers: find a run and its checkpoint, rebuild its training config |

## Configs

A policy must run with the exact config it was trained with. The tools rebuild it from the run folder:

- `logs/stairs_night/<date>_<name>`: `experiments.py`, which is the frozen notebook snapshot
  (`logs/stairs_night/notebook_snapshot.ipynb`) plus the changes in the name. Names combine with `+`:
  `E_speed0510+pose375+track175` is experiment `E_speed0510` plus changes `pose375` and `track175`.
- `logs/stairs/<date>_<variant>`: `notebooks/03_stairs.ipynb` as it is now (runs trained in the notebook).

Override with `--config night:<name>` or `--config notebook`.

## Common commands

```bash
# final policy
RUN=logs/stairs_night/2026-12-09_23-53-53_E_speed0510+pose375+track175

# evaluate at L9 with 500 robots per direction (table saved in $RUN/eval/)
.venv/bin/python notebooks/stairs_tools/eval_stairs.py --run $RUN --levels 9 --robots 500 --speed 0.75

# live viewer at http://localhost:8080
.venv/bin/python notebooks/stairs_tools/watch_stairs.py --run $RUN --levels 5-9 --speeds 0.5 0.75 1.0

# slide videos: 3 robots (0.5 / 0.75 / 1.0 m/s) on L8 and L9 tiles
.venv/bin/python notebooks/stairs_tools/record_tile.py --run $RUN --types up --seconds 40 --facing any
.venv/bin/python notebooks/stairs_tools/record_tile.py --run $RUN --types down --elevation -22 --distance 8 --lookat-dz -0.8 --seconds 40

# train + record + evaluate experiments (about 15 min each), then the summary table
bash notebooks/stairs_tools/run_experiments.sh E_speed0510+pose375+track175+softland
.venv/bin/python notebooks/stairs_tools/experiments.py --summary
```

Outputs: run folders and eval tables in `logs/stairs_night/`, videos in `logs/videos/<run folder>/`.
