"""Shared helpers for the stairs tools: find a trained run, its checkpoint, and rebuild its config.

Every tool needs the exact config a policy was trained with (same observations, same order), so this
module rebuilds it from where the run came from:
    logs/stairs_night/<date>_<name>  -> experiments.py: notebook snapshot + the named changes
    logs/stairs/<date>_<variant>     -> notebooks/03_stairs.ipynb as it is now (runs trained in the notebook)
Override with --config night:<name> or --config notebook.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent      # notebooks/stairs_tools
NB_DIR = HERE.parent                        # notebooks/
REPO = NB_DIR.parent                        # repo root
TYPES = {"down": "stairs_down", "up": "stairs_up"}  # terrain column names in scene.py


def enter_notebook_dir() -> None:
    """Work from notebooks/ like the notebook does (lr_project writes logs to ../logs from there)."""
    sys.path.insert(0, str(HERE))
    os.chdir(NB_DIR)


def parse_levels(items: list[str]) -> list[int]:
    """'0-9' or '1 3 5' -> sorted list of levels."""
    out: list[int] = []
    for it in items:
        if "-" in it:
            a, b = it.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(it))
    return sorted(set(out))


def find_run(run: str) -> Path:
    """A run folder given as a path (absolute, or relative to the cwd / repo) or by its folder name."""
    p = Path(run)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else (REPO / p)
    if p.is_file():  # a checkpoint was given
        return p.parent
    if p.is_dir():
        return p.resolve()
    # only real run folders (they contain a checkpoint); skips e.g. logs/videos/<run>
    hits = sorted(h for h in (REPO / "logs").glob(f"*/{run}") if any(h.glob("model_*.pt")))
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"Run not found: {run}" + (f" (several matches: {hits})" if hits else ""))


def latest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda f: int(re.findall(r"\d+", f.stem)[-1]))
    if not ckpts:
        raise SystemExit(f"No model_*.pt in {run_dir}")
    return ckpts[-1]


def guess_config(run_dir: Path) -> tuple[str, str]:
    """(source, name) of the config a run was trained with, from its folder."""
    name = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", run_dir.name)  # strip the date prefix
    if run_dir.parent.name == "stairs_night":
        return "night", name
    if run_dir.parent.name == "stairs":
        return "notebook", ""
    raise SystemExit(f"No config known for {run_dir.parent.name}/ runs; pass --config night:<name> or --config notebook")


def parse_config(arg: str | None, run_dir: Path) -> tuple[str, str]:
    """--config value ('night:<name>' or 'notebook') or the guess from the run folder."""
    if not arg:
        return guess_config(run_dir)
    source, _, name = arg.partition(":")
    return source, name


def build_cfgs(source: str, name: str, seed: int, play: bool = True):
    """(env_cfg, rl_cfg) of a run. source 'night' = experiments.py, 'notebook' = 03_stairs.ipynb now."""
    import experiments
    if source == "night":
        return experiments.experiment_cfgs(name, play=play, seed=seed)
    if source == "notebook":
        return experiments.notebook_cfgs(play=play, seed=seed)
    raise SystemExit(f"Unknown config source {source!r} (use night:<name> or notebook)")
