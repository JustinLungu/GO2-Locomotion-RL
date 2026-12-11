"""Stairs experiments: every experiment = the 03_stairs.ipynb config + named changes.

The base config is read from the notebook (all code cells except the viewer / training / play cells).
The first queue copied the notebook to logs/stairs_night/notebook_snapshot.ipynb (never overwritten); every
experiment (training AND later evaluation / videos) uses that snapshot, so editing the notebook cannot
change the experiments. notebook_cfgs() instead reads the notebook as it is now (for notebook-trained runs).

Names combine with '+': 'E_speed0510+pose375+track175' = experiment E_speed0510 + changes pose375, track175
(the final policy). The queue is driven by run_experiments.sh (train -> videos -> eval, one process per job);
this file builds configs, trains ONE run per call (--train) and makes the summary table.

Usage (from the repo root):
    bash notebooks/stairs_tools/run_experiments.sh E_speed0510+pose375+track175
    .venv/bin/python notebooks/stairs_tools/experiments.py --list
    .venv/bin/python notebooks/stairs_tools/experiments.py --check --only F_poselight   # build configs, no training
    .venv/bin/python notebooks/stairs_tools/experiments.py --summary                     # table of all eval files
    .venv/bin/python notebooks/stairs_tools/experiments.py --eval-run logs/stairs/<date>_baseline   # eval + videos
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent   # notebooks/stairs_tools
NB_DIR = HERE.parent                      # notebooks/
REPO = NB_DIR.parent
EXPERIMENT = os.environ.get("NIGHT_EXPERIMENT", "stairs_night")  # override only for the dry run
LOG_DIR = REPO / "logs" / EXPERIMENT
NOTEBOOK = NB_DIR / "03_stairs.ipynb"
SNAPSHOT = LOG_DIR / "notebook_snapshot.ipynb"
SKIP_CELL = ("play.interactive", "train.train(", "train.tensorboard(", "registry.runs(")
EVAL_SPEEDS = ("0.5", "0.75", "1.0")  # training range is now 0.5-1.0
VIDEO_ARGS = ["--levels", "3", "6", "9", "--seconds", "6", "--speed", "0.6"]


# =========================================================================================
# Base config = the notebook
# =========================================================================================
def _notebook_namespace(path: Path) -> dict:
    cells = json.loads(path.read_text())["cells"]
    code = []
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if any(k in src for k in SKIP_CELL):
            continue
        code.append("\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%")))
    ns: dict = {}
    exec(compile("\n\n".join(code), str(path), "exec"), ns)
    return ns


def base_cfgs(play: bool = False, seed: int = 42):
    """Base of every experiment: the frozen notebook snapshot (the notebook itself if there is none yet)."""
    path = SNAPSHOT if SNAPSHOT.exists() else NOTEBOOK
    ns = _notebook_namespace(path)
    return ns["make_env_cfg"](play=play, seed=seed), ns["make_rl_cfg"](seed=seed)


def notebook_cfgs(play: bool = False, seed: int = 42):
    """The notebook as it is now (for runs trained in 03_stairs.ipynb)."""
    ns = _notebook_namespace(NOTEBOOK)
    return ns["make_env_cfg"](play=play, seed=seed), ns["make_rl_cfg"](seed=seed)


# =========================================================================================
# Changes (each edits the config in place)
# =========================================================================================
def _obs(env, group):
    return env.observations[group].terms


def scan(env, rl):
    """+ height scan in the actor (and critic, which copies the actor), noise +-0.1 m (mjlab value)."""
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.utils.noise import UniformNoiseCfg
    from lr_project import mdp, scene
    for g in ("actor", "critic"):
        _obs(env, g)["height_scan"] = ObservationTermCfg(
            func=mdp.height_scan, params={"sensor_name": scene.TERRAIN_SCAN_SENSOR},
            noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1))


def stand01(env, rl):
    env.commands["joystick"].rel_standing_envs = 0.1


def stand00(env, rl):
    env.commands["joystick"].rel_standing_envs = 0.0


def speed08(env, rl):
    env.commands["joystick"].ranges.lin_vel_x = (0.3, 0.8)


def scale05(env, rl):
    env.actions["joint_targets"].scale = 0.5


def scale035(env, rl):
    env.actions["joint_targets"].scale = 0.35


def speed0510(env, rl):
    """Drop the slowest commands: speed (0.5, 1.0) (standing at 0.3 earned 70% of the tracking reward)."""
    env.commands["joystick"].ranges.lin_vel_x = (0.5, 1.0)


def pose(env, rl):
    """mjlab's built-in posture reward (variable_posture, as in its Go1 rough config): stay near the default pose,
    strict when standing, loose when walking. Weight 0.5 = same ratio to tracking as mjlab (pose 1.0 vs tracking 2.0)."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.tasks.velocity import mdp as vel_mdp
    legs = r".*_(hip|thigh)_joint"
    env.rewards["pose"] = RewardTermCfg(
        func=vel_mdp.variable_posture, weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "command_name": "joystick",
                "std_standing": {legs: 0.05, r".*_calf_joint": 0.1},
                "std_walking": {legs: 0.3, r".*_calf_joint": 0.6},
                "std_running": {legs: 0.3, r".*_calf_joint": 0.6}})


def footacc(env, rl):
    """TA's tip: penalize foot accelerations (hard, jerky foot motions). Raw ~5000 per step with E_speed0510,
    so -1e-5 -> ~0.05 per step, ~5% of the tracking reward (~0.9)."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from lr_project import mdp, scene
    env.rewards["foot_acc"] = RewardTermCfg(
        func=mdp.sensors_acc_l2, weight=-1e-5, params={"sensor_names": scene.FOOT_ACC_SENSORS})


def softland(env, rl):
    """mjlab's soft_landing: penalize the ground force when a foot lands. Raw ~31 per step with E_speed0510,
    so -1e-3 -> ~0.03 per step, ~3% of tracking (mjlab's own -1e-5 would be ~0.03%, too small here)."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.tasks.velocity import mdp as vel_mdp
    from lr_project import scene
    env.rewards["soft_landing"] = RewardTermCfg(
        func=vel_mdp.soft_landing, weight=-1e-3,
        params={"sensor_name": scene.FEET_CONTACT_SENSOR, "command_name": "joystick"})


def angvel(env, rl):
    """Anti-bound: penalize roll/pitch rates of the body (a bound rocks nose up/down). Raw ~1.9 per step with
    E_speed0510, so -0.02 -> ~0.04 per step, ~4% of tracking."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from lr_project import mdp
    env.rewards["body_ang_vel"] = RewardTermCfg(func=mdp.body_angular_velocity_penalty, weight=-0.02)


def poship(env, rl):
    """Posture on the HIPS only (they swing the legs sideways); thighs and calves free for lifting over steps."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.tasks.velocity import mdp as vel_mdp
    hips = r".*_hip_joint"
    env.rewards["pose"] = RewardTermCfg(
        func=vel_mdp.variable_posture, weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(hips,)), "command_name": "joystick",
                "std_standing": {hips: 0.05}, "std_walking": {hips: 0.3}, "std_running": {hips: 0.3}})


def poselight(env, rl):
    """The full posture reward at half the weight (0.25): a lighter pull toward the default pose."""
    pose(env, rl)
    env.rewards["pose"].weight = 0.25


def track2(env, rl):
    """Linear velocity tracking weight 1.0 -> 2.0 (mjlab's Go1 value): moving pays twice as much, so stopping on a
    high step at slow commands is no longer worth it. Angular tracking stays 1.0 (raising it would also pay standing)."""
    env.rewards["track_linear_velocity"].weight = 2.0


def track15(env, rl):
    """Linear velocity tracking weight 1.0 -> 1.5: between the walking baseline (1.0) and track2 (climbs L9 but hops)."""
    env.rewards["track_linear_velocity"].weight = 1.5


def track12(env, rl):
    """Linear velocity tracking weight 1.0 -> 1.2."""
    env.rewards["track_linear_velocity"].weight = 1.2


def track175(env, rl):
    """Linear velocity tracking weight 1.0 -> 1.75."""
    env.rewards["track_linear_velocity"].weight = 1.75


def track11(env, rl):
    """Linear velocity tracking weight 1.0 -> 1.1."""
    env.rewards["track_linear_velocity"].weight = 1.1


def _add_foot_height_sensor(env):
    """mjlab's per-foot terrain height sensor (as in its Go1 rough config): height of each foot above the
    terrain right below it. A sensor (configuration), not a custom function."""
    from mjlab.sensor import ObjRef, RingPatternCfg, TerrainHeightSensorCfg
    from lr_project import scene
    if any(getattr(x, "name", "") == "foot_height_scan" for x in env.scene.sensors):
        return
    env.scene.sensors = tuple(env.scene.sensors) + (TerrainHeightSensorCfg(
        name="foot_height_scan", frame=tuple(ObjRef(type="site", name=f, entity="robot") for f in scene.FOOT_SITES),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=4), ray_alignment="yaw",
        max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,)),)


# Weights from a measurement with the F_poselight policy (raw per step: swing ~0.17, clearance ~0.16; tracking ~0.87):
SWING_W = -0.25    # ~5% of tracking (= mjlab's value)
CLEAR_W = -0.5     # ~9% of tracking (stronger: it is meant to actively make the feet lift)


def swing(env, rl):
    """mjlab's feet_swing_height: at every landing, penalize (peak foot height above the terrain / 0.10 m - 1)^2.
    Asks for a defined step height (10 cm, mjlab's value): punishes shuffling (too low) AND big hops (too high)."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.tasks.velocity import mdp as vel_mdp
    from lr_project import scene
    _add_foot_height_sensor(env)
    env.rewards["foot_swing_height"] = RewardTermCfg(
        func=vel_mdp.feet_swing_height, weight=SWING_W,
        params={"sensor_name": scene.FEET_CONTACT_SENSOR, "height_sensor_name": "foot_height_scan",
                "target_height": 0.10, "command_name": "joystick", "command_threshold": 0.05})


def clearance(env, rl):
    """mjlab's feet_clearance: penalize |foot height above terrain - 0.10 m| x foot speed: moving feet should be
    about 10 cm above whatever is below them (so higher over a step edge)."""
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.tasks.velocity import mdp as vel_mdp
    from lr_project import scene
    _add_foot_height_sensor(env)
    env.rewards["foot_clearance"] = RewardTermCfg(
        func=vel_mdp.feet_clearance, weight=CLEAR_W,
        params={"target_height": 0.10, "height_sensor_name": "foot_height_scan", "command_name": "joystick",
                "command_threshold": 0.05, "asset_cfg": SceneEntityCfg("robot", site_names=scene.FOOT_SITES)})


def tilt80(env, rl):
    """Tilt termination 60 -> 80 deg: pitching up/down on high steps no longer ends the episode so early
    (mjlab drops the tilt termination on rough terrain altogether)."""
    import math
    env.terminations["bad_orientation"].params["limit_angle"] = math.radians(80)


def speed0515(env, rl):
    """Speed (0.5, 1.5): even higher commands, so standing still pays even less (but faster gaits tend to hop/bound)."""
    env.commands["joystick"].ranges.lin_vel_x = (0.5, 1.5)


def pose375(env, rl):
    """The full posture reward at weight 0.375: with tracking 1.5 this keeps F_poselight's posture/tracking
    ratio (0.25), the ratio at which it still walked."""
    pose(env, rl)
    env.rewards["pose"].weight = 0.375


def contactcritic(env, rl):
    """One small privileged group: the critic also sees which feet touch the ground (not the actor)."""
    from mjlab.managers.observation_manager import ObservationTermCfg
    from lr_project import mdp, scene
    _obs(env, "critic")["foot_contact"] = ObservationTermCfg(
        func=mdp.foot_contact, params={"sensor_name": scene.FEET_CONTACT_SENSOR})


def seed3(env, rl):
    """Same config, random seed 3."""
    env.seed = rl.seed = 3


def seed7(env, rl):
    """Same config, different random seed (is the result luck?)."""
    env.seed = rl.seed = 7


def std01(env, rl):
    """Tighter linear velocity tracking: std^2 0.25 -> 0.1 (standing at 0.5 m/s earns 8% instead of 37%)."""
    import math
    env.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)


def legcontact(env, rl):
    from mjlab.managers.reward_manager import RewardTermCfg
    from lr_project import mdp, scene
    env.rewards["leg_contact"] = RewardTermCfg(
        func=mdp.contacts_penalty, weight=-0.5, params={"sensor_name": scene.LEG_CONTACT_SENSOR})


def nofootslip(env, rl):
    env.rewards.pop("foot_slip")


def nolinvel(env, rl):
    """Remove the (noisy) base linear velocity from the actor; critic = actor, so from both."""
    for g in ("actor", "critic"):
        _obs(env, g).pop("base_linear_velocity")


def cleancritic(env, rl):
    env.observations["critic"].enable_corruption = False


def privcritic(env, rl):
    """Teammates' Task 1 privileged critic terms (clean base velocity, feet, torques, foot velocity)."""
    from mjlab.managers.observation_manager import ObservationTermCfg
    from lr_project import mdp, scene
    c = _obs(env, "critic")
    c["base_lin_vel_true"] = ObservationTermCfg(func=mdp.base_lin_vel_b)  # no noise term: always clean
    c["foot_contact"] = ObservationTermCfg(func=mdp.foot_contact, params={"sensor_name": scene.FEET_CONTACT_SENSOR})
    c["foot_air_time"] = ObservationTermCfg(func=mdp.foot_air_time, params={"sensor_name": scene.FEET_CONTACT_SENSOR})
    c["foot_contact_forces"] = ObservationTermCfg(
        func=mdp.foot_contact_forces, params={"sensor_name": scene.FEET_CONTACT_SENSOR})
    c["joint_torques"] = ObservationTermCfg(func=mdp.joint_torques)
    c["foot_vel"] = ObservationTermCfg(func=mdp.builtin_sensors, params={"sensor_names": scene.FOOT_VEL_SENSORS})


def nocom(env, rl):
    env.events.pop("base_com")


CHANGES = {f.__name__: f for f in (scan, stand01, stand00, speed08, scale05, legcontact, nofootslip,
                                   nolinvel, cleancritic, privcritic, nocom, scale035, speed0510, std01, pose, seed7,
                                   footacc, softland, angvel, poship, poselight, track2, track15, track12, track175,
                                   track11, swing, clearance, tilt80, speed0515,
                                   pose375, contactcritic, seed3)}

# =========================================================================================
# Experiments (in queue order: most informative first)
# =========================================================================================
B = ["speed08", "stand01"]   # Round B base: speed (0.3, 0.8) + standing 0.1
C = ["speed08", "stand00"]   # Round C base: speed (0.3, 0.8) + standing 0.0
E = ["stand01", "scan", "cleancritic", "speed0510"]   # Round F base = E_speed0510 (best run)
EXPERIMENTS: dict[str, list[str]] = {
    # Round A: single changes on the notebook baseline
    "A_scan": ["scan"],
    "A_stand01": ["stand01"],
    "A_stand00": ["stand00"],
    "A_speed08": ["speed08"],
    "A_scale05": ["scale05"],
    "A_legcontact": ["legcontact"],
    "A_nofootslip": ["nofootslip"],
    "A_nolinvel": ["nolinvel"],
    "A_cleancritic": ["cleancritic"],
    "A_privcritic": ["privcritic"],
    "A_nocom": ["nocom"],
    # Round B: on top of speed (0.3, 0.8) + standing 0.1
    "B_base": B,
    "B_scan": B + ["scan"],
    "B_scale05": B + ["scale05"],
    "B_legcontact": B + ["legcontact"],
    "B_nofootslip": B + ["nofootslip"],
    "B_nolinvel": B + ["nolinvel"],
    "B_cleancritic": B + ["cleancritic"],
    "B_privcritic": B + ["privcritic"],
    "B_nocom": B + ["nocom"],
    "B_scan_priv": B + ["scan", "privcritic"],            # S3-like (smooth terms already in baseline)
    "B_scan_priv_scale05": B + ["scan", "privcritic", "scale05"],
    # Round C: on top of speed (0.3, 0.8) + standing 0.0
    "C_base": C,
    "C_scan": C + ["scan"],
    "C_scan_priv": C + ["scan", "privcritic"],
    # Round D: notebook speed (0.3, 1.0) + bigger actions + fewer standing robots
    "D_stand01_scale05": ["stand01", "scale05"],
    "D_stand00_scale05": ["stand00", "scale05"],
    # Clean critic instead of the privileged package (one understandable change)
    "B_scan_clean": B + ["scan", "cleancritic"],
    "B_scan_clean_scale05": B + ["scan", "cleancritic", "scale05"],
    "C_scan_clean": C + ["scan", "cleancritic"],
    # Round E: on the best runs (B_scan_clean, B_scan_clean_scale05), one change each
    "E_scale035": B + ["scan", "cleancritic", "scale035"],                   # between B_scan_clean and ..._scale05
    "E_speed0510": ["stand01", "scan", "cleancritic", "speed0510"],  # B_scan_clean, speed (0.5, 1.0)
    "E_std01": B + ["scan", "cleancritic", "std01"],              # B_scan_clean, tighter tracking
    # Round F: on the best run E_speed0510 (stand 0.1, scan, clean critic, speed 0.5-1.0), one change each
    "F_seed7": E + ["seed7"],
    "F_scale035": E + ["scale035"],
    "F_scale05": E + ["scale05"],
    "F_pose": E + ["pose"],
    "F_repeat42": E,                          # E_speed0510 again, same seed 42: is a run even reproducible?
    "F_poship": E + ["poship"],               # posture on hips only: keep legs in, free to lift
    "F_poselight": E + ["poselight"],         # posture at half weight
    # Round G: gait terms on E_speed0510, one each (or on a new baseline: e.g. F_pose+footacc)
    "G_footacc": E + ["footacc"],
    "G_softland": E + ["softland"],
    "G_angvel": E + ["angvel"],
}
QUEUE = list(EXPERIMENTS)
EXPERIMENTS["baseline"] = []  # the notebook as is (for evaluating notebook-trained runs)


def changes_of(name: str) -> list[str]:
    """'F_pose' -> its changes; 'F_pose+footacc+angvel' -> F_pose's changes + footacc + angvel."""
    base, *extra = name.split("+")
    return EXPERIMENTS[base] + extra


def get_change(name: str):
    """A named change, plus two generic families:
    seed<N>: same config, random seed N;  rep<N>: no change at all, only a label (repeat a run under a new name)."""
    if name in CHANGES:
        return CHANGES[name]
    if m := re.fullmatch(r"seed(\d+)", name):
        def set_seed(env, rl, n=int(m[1])):
            env.seed = rl.seed = n
        return set_seed
    if re.fullmatch(r"rep\d+", name):
        return lambda env, rl: None
    return None


def is_valid(name: str) -> bool:
    base, *extra = name.split("+")
    return base in EXPERIMENTS and all(get_change(c) for c in extra)


def experiment_cfgs(name: str, play: bool = False, seed: int = 42):
    env, rl = base_cfgs(play=play, seed=seed)
    for ch in changes_of(name):
        get_change(ch)(env, rl)
    return env, rl


# =========================================================================================
# Machinery
# =========================================================================================
def _post(run_dir: Path, config: str, log) -> None:
    """Evaluation at 3 speeds + videos, each in its own process (frees GPU memory)."""
    py = sys.executable
    for v in EVAL_SPEEDS:
        subprocess.run([py, str(HERE / "eval_stairs.py"), "--run", str(run_dir), "--config", config,
                        "--speed", v], cwd=REPO, stdout=log, stderr=log)
    subprocess.run([py, str(HERE / "record_stairs.py"), "--run", str(run_dir), "--config", config,
                    *VIDEO_ARGS], cwd=REPO, stdout=log, stderr=log)


PRINT_EVERY = 10  # training iterations between two screen lines


def _fmt(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    return f"{h}:{rem // 60:02d}:{rem % 60:02d}" if h else f"{rem // 60}:{rem % 60:02d}"


class _Progress:
    """Full training output to a log file; one compact line every PRINT_EVERY iterations to the screen."""

    _ANSI = re.compile(r"\x1b\[[0-9;]*m")
    _ITER = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
    _VALUES = {
        "mean": re.compile(r"terrain_levels/mean:\s*([-\d.]+)"),
        "max": re.compile(r"terrain_levels/max:\s*([-\d.]+)"),
        "up": re.compile(r"terrain_levels/stairs_up:\s*([-\d.]+)"),
        "down": re.compile(r"terrain_levels/stairs_down:\s*([-\d.]+)"),
        "reward": re.compile(r"Mean reward:\s*([-\d.]+)"),
    }

    def __init__(self, full_log, screen, label: str, runs_left_after: int):
        self.full_log, self.screen, self.label = full_log, screen, label
        self.runs_left_after = runs_left_after
        self.buf, self.it, self.total, self.vals = "", None, None, {}
        self.t0 = time.time()

    def write(self, s: str) -> int:
        self.full_log.write(s)
        self.buf += s
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            self._parse(self._ANSI.sub("", line))
        return len(s)

    def flush(self):
        self.full_log.flush()

    def isatty(self) -> bool:
        return False

    def _parse(self, line: str):
        if m := self._ITER.search(line):
            self.it, self.total = int(m[1]), int(m[2])
        for key, rx in self._VALUES.items():
            if m := rx.search(line):
                self.vals[key] = float(m[1])
        if "ETA:" in line and self.it is not None:
            done = self.it + 1
            if done % PRINT_EVERY == 0 or done == self.total:
                self._print(done)

    def _print(self, done: int):
        per_it = (time.time() - self.t0) / done
        run_eta = per_it * (self.total - done)
        queue_eta = run_eta + per_it * self.total * self.runs_left_after
        v = self.vals
        print(
            f"{self.label} it {done:>4}/{self.total} | level {v.get('mean', 0):.1f} "
            f"(up {v.get('up', 0):.1f}, down {v.get('down', 0):.1f}, max {v.get('max', 0):.0f}) | "
            f"reward {v.get('reward', 0):6.2f} | run ETA {_fmt(run_eta)} | queue ETA {_fmt(queue_eta)}",
            file=self.screen, flush=True,
        )


def run_train(name: str, full_log_path: Path, k: int, total: int) -> None:
    """Train ONE experiment (run_experiments.sh calls this once per run, each in a fresh process)."""
    from lr_project import train

    label = f"[{k}/{total} {name}]"
    print(f"\n{label} started {datetime.now():%H:%M}  (changes: {changes_of(name) or 'none'})", flush=True)
    t0 = time.time()
    env_cfg, rl_cfg = experiment_cfgs(name)
    if os.environ.get("NIGHT_ITERS"):  # dry run only
        rl_cfg.max_iterations = rl_cfg.save_interval = int(os.environ["NIGHT_ITERS"])
    with open(full_log_path, "a", buffering=1) as full_log:
        progress = _Progress(full_log, sys.stdout, label, runs_left_after=total - k)
        with contextlib.redirect_stdout(progress), contextlib.redirect_stderr(full_log):
            run_dir = train.train(env_cfg=env_cfg, rl_cfg=rl_cfg, experiment=EXPERIMENT, variant=name)
    print(f"{label} trained in {_fmt(time.time() - t0)} -> {Path(run_dir).name}", flush=True)


def _crossed(md: Path) -> dict:
    rows = {}
    for line in md.read_text().splitlines():
        m = re.match(r"\| (up|down) \| (\d) \| [\d.]+ \| (\d+) \| (\d+) \| (\d+) \|", line)
        if m:
            rows[(m[1], int(m[2]))] = int(m[3])
    return rows


def summary() -> None:
    """One table: crossed % at levels 5/7/9, up and down, per speed, for every evaluated run."""
    runs = sorted(p for p in (REPO / "logs").glob("stairs*/*") if (p / "eval").is_dir())
    lines = ["| run | speed | up L5/L7/L9 | down L5/L7/L9 |", "|---|---|---|---|"]
    for r in runs:
        for v in ("0.3", "0.5", "0.75", "1"):
            md = r / "eval" / f"stairs_eval_model_499_v{v}.md"
            if not md.exists():
                continue
            c = _crossed(md)
            f = lambda t: "/".join(str(c.get((t, l), "-")) for l in (5, 7, 9))
            lines.append(f"| {r.parent.name}/{r.name[20:]} | {v} | {f('up')} | {f('down')} |")
    text = "\n".join(lines)
    out = LOG_DIR / f"night_summary_{datetime.now():%Y-%m-%d_%H-%M}.md"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text("# Crossed % per level (eval_stairs.py, 100 robots each)\n\n" + text + "\n")
    print(text)
    print(f"\nSaved: {out}")


def check(names: list[str]) -> bool:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from lr_project import utils
    ok = True
    for name in names:
        try:
            env_cfg, _ = experiment_cfgs(name)
            env_cfg.scene.num_envs = 16
            env = ManagerBasedRlEnv(cfg=env_cfg, device=utils.device())
            env.reset()
            z = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
            for _ in range(5):
                env.step(z)
            dims = {g: env.observation_manager.group_obs_dim[g] for g in ("actor", "critic")}
            print(f"[check] OK    {name:22s} obs={dims} rewards={len(env_cfg.rewards)} events={list(env_cfg.events)}")
            env.close()
            del env
            torch.cuda.empty_cache()
        except Exception:
            ok = False
            print(f"[check] FAIL  {name}")
            traceback.print_exc()
    return ok


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    os.chdir(NB_DIR)  # lr_project saves logs to ../logs relative to the working directory
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--eval-run", help="evaluate + record one run (night run: its experiment; else the notebook)")
    p.add_argument("--train", nargs=3, metavar=("LOG", "K", "TOTAL"), help="train the single run given by --only (used by run_experiments.sh)")
    p.add_argument("--names", action="store_true", help="print the queue, one name per line (used by run_experiments.sh)")
    args = p.parse_args()
    names = args.only or QUEUE
    bad = [n for n in names if not is_valid(n)]
    if bad:
        raise SystemExit(f"Unknown: {bad}. Defined: {list(EXPERIMENTS)}; extra changes with '+': {list(CHANGES)} + seed<N>, rep<N>")
    if args.list:
        for n in QUEUE:
            print(f"  {n:22s} {', '.join(EXPERIMENTS[n]) or '(notebook as is)'}")
        print(f"{len(QUEUE)} runs, ~{len(QUEUE) * 13.5 / 60:.1f} h (11 min training + ~2.5 min eval/videos each)")
    elif args.check:
        raise SystemExit(0 if check(names) else 1)
    elif args.summary:
        summary()
    elif args.eval_run:
        run_dir = Path(args.eval_run)
        run_dir = run_dir if run_dir.is_absolute() else REPO / run_dir
        exp = run_dir.name[20:]  # "<date>_<time>_<name>" -> name
        night = run_dir.parent.name == "stairs_night" and is_valid(exp)
        _post(run_dir, f"night:{exp}" if night else "notebook", sys.stdout)
    elif args.names:
        print("\n".join(QUEUE))
    elif args.train:
        run_train(names[0], Path(args.train[0]), int(args.train[1]), int(args.train[2]))
    else:
        p.print_help()
