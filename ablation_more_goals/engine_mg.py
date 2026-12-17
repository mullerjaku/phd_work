"""
Multi-goal version of the motivational engine (ablation/engine.py) for testing the
INTEREST and COMPETENCE mechanisms, which have nothing to choose from in the
single-goal simulation.

Differences to ablation/engine.py
  * three reachable targets A, B, C at fixed positions (virtual targets, drawn as coloured
    spheres when --render is used); the robot discovers them autonomously (effectance)
  * perception: [d_A, d_B, d_C, d_glass, reached]  (5-D instead of 3-D)
  * a goal is identified by WHICH target is within 0.05 (same rule as the original code)
  * in exploration-path / improvement an epoch is successful only when the SELECTED goal
    is reached (reaching another target does not count)
  * scenarios: 'goal' (target A moved behind the wall at change_epoch), 'wm' (actions rotated
    170-180 deg, identical to ablation/engine.py), 'combined' (both), 'none' (no change)
  * switching between exploration (goal discovery) and improvement (learning) uses the
    exploration/improvement weights of the original engine_goal_change.py (x_exploration = 60,
    x_improvement = 40, choose_motivation = softmax with scale 10). After every exploration
    epoch that discovers no new goal, 10 is moved from x_exploration to x_improvement.
    In engine_goal_change.py this choice was overridden ("improvement as soon as one goal exists"),
    which made multi-goal discovery impossible; here the override is only kept for the
    case without any known goal (improvement is impossible then).

Usage
    python ablation_more_goals/engine_mg.py --variant full --seed 0 --out runs/test --render
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import csv
import json
import time
import glob
import random
import argparse
import warnings
import traceback
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from classes.json_class import GoalManager            # noqa: E402
import ablation  # noqa: E402,F401  (makes ablation.* importable)
from classes.ml_class import UtilityModel             # noqa: E402
from classes.methods_class import Motivations         # noqa: E402
from classes.entropy_class import UtilityModelEntropy  # noqa: E402

MOCK = os.environ.get("ABL_MOCK", "0") == "1"
if MOCK:  # smoke-test mode without MuJoCo / torch
    from ablation.tests.mock_adapters import make_rnd, LearnedWM, seed_torch  # noqa: E402
else:
    from ablation.adapters import make_rnd, LearnedWM, seed_torch  # noqa: E402

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Experimental design
# --------------------------------------------------------------------------------------
SCENARIOS = {
    "goal": "Target A (easiest) moved behind the wall at change_epoch",
    "wm": "Sensorimotor change: actions rotated 170-180 deg around a random 3D axis (targets fixed)",
    "combined": "Target A moved behind the wall + action rotation at the same epoch",
    "none": "Three fixed targets, no change",
}

VARIANTS = {
    "full": "Complete motivational engine (interest-based goal selection, competence-driven training)",
    "no_curiosity": "Exploration mode scores candidates randomly instead of RND curiosity",
    "no_frustration": "Novelty/utility weights fixed (w_nov=0.3, w_um=0.7), no frustration-driven adaptation",
    "no_interest": "Goal selection uniformly random instead of interest (novelty+competence+diversification)",
    "no_competence": "Skill training scheduled after a fixed number of successes instead of competence improvement; random goal selection",
    "no_um_selection": "Utility-model type chosen at random instead of the gradient-based selection score",
    "no_um_ensemble": "Exploration-path mode uses novelty only (no utility-model ensemble mean-std term)",
    "no_wm_switch": "Learned world model never activated (predefined linear model only)",
}

DEFAULTS = dict(
    epochs=200,            # paper: 200 epochs
    change_epoch=100,      # paper: change at epoch 100
    epoch_steps=200,       # EPOCH_STEPS
    n_candidates=1000,     # N
    top_k=10,              # candidates tried until the robot actually moves
    dt=0.04,               # predefined (linear) world model step
    reach_tol=0.05,        # effectance threshold d <= 0.05
    epsilon=0.3,           # epsilon-greedy goal selection
    interest_w=[0.5, 0.25, 0.1],  # Eq. 10 / Table 1: w1, w2 (subtracted), w3
    PT=10,                 # competence window
    nov_memory=50,         # M for novelty
    frust_memory=5,        # M for frustration
    frust_window=5,        # trend window in AdaptivePredictor
    w_high=0.7, w_low=0.3,          # adaptive weights
    w_init_nov=0.0, w_init_um=1.0,  # AdaptivePredictor initial weights (as in the code)
    fixed_w_nov=0.3, fixed_w_um=0.7,  # weights used by no_frustration
    dc_high=0.8, dc_low=0.2,        # competence-improvement thresholds for training a UM
    min_dc_entries=10,
    forget_zeros=15,                # forget goal if >= 15 failures in the last 20 attempts
    fixed_train_successes=10,       # no_competence: train UM after K successful traces
    wm_trigger="episode_errors",    # 'episode_errors': switch when the predefined model's prediction error
                                    # exceeds wm_delta in more than half of the steps of an episode (paper,
                                    # as in ablation/engine.py) | 'error_window' (sliding window) | 'failure' (old)
    wm_window=200, wm_delta=0.05, wm_ratio=0.5,
    safety_filter="oracle",         # 'oracle' (as in engine_wm_change.py) | 'model'
    keep_data=False,
    x_exploration=60, x_improvement=40,   # initial motivation weights (as in engine_goal_change.py)
    x_step=10, softmax_scale=10,          # weight transfer per unsuccessful exploration epoch
    render=False,
)

# Three targets in the free part of the workspace (A front right, B left of the walls, C far front)
TARGETS = np.array([
    [1.45, 0.95, 0.55],   # A
    [1.13, 0.92, 0.58],   # B
    [1.30, 1.05, 0.62],   # C
])
TARGET_NAMES = ["A", "B", "C"]
TARGET_COLORS = [(0.10, 0.45, 0.85, 0.9), (0.10, 0.70, 0.30, 0.9), (0.90, 0.55, 0.10, 0.9)]
RELOCATED_A = np.array([1.425, 0.475, 0.575])   # behind the wall (same region as the single-goal study)
N_T = len(TARGETS)

LIMITS_MIN = np.array([1.05, 0.4, 0.4])
LIMITS_MAX = np.array([1.55, 1.1, 0.9])
WALLS = [
    {"min": np.array([1.239 - 0.04, 0.6 - 0.13, 0.52 - 0.15]),
     "max": np.array([1.239 + 0.04, 0.6 + 0.13, 0.52 + 0.15])},
    {"min": np.array([1.35 - 0.13, 0.69 - 0.04, 0.52 - 0.15]),
     "max": np.array([1.35 + 0.13, 0.69 + 0.04, 0.52 + 0.15])},
]
GLASS = np.array([1.2945, 0.645, 0.52])
AREA_MAX_DISTANCE = 1.0

CSV_FIELDS = [
    "epoch", "scenario", "variant", "seed", "mode", "steps", "success", "model",
    "wm_active", "rotation_active", "goal_shift_active", "n_goals", "collisions",
    "n_moves", "empty_steps", "lin_err", "wm_err", "latency_ms", "epoch_time_s", "w_nov_mean",
    "frust_mean", "final_dist", "fallbacks",
    "sel_target", "reached_targets", "goals_known", "x_exploration",
]


# --------------------------------------------------------------------------------------
# Helpers (vectorised versions of the functions in engine_goal_change.py)
# --------------------------------------------------------------------------------------
def normalize(d):
    return d / AREA_MAX_DISTANCE


def rotation_matrix(axis, angle):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def segments_hit_walls(p0, P1, walls=WALLS):
    """Vectorised hit_the_glass_3d: segment p0 -> P1[j] intersects any AABB (slab test)."""
    P1 = np.atleast_2d(P1)
    d = P1 - p0
    n = len(P1)
    hit_any = np.zeros(n, dtype=bool)
    for w in walls:
        tmin = np.zeros(n)
        tmax = np.ones(n)
        ok = np.ones(n, dtype=bool)
        for k in range(3):
            dk = d[:, k]
            small = np.abs(dk) < 1e-9
            inside = (p0[k] >= w["min"][k]) and (p0[k] <= w["max"][k])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (w["min"][k] - p0[k]) / dk
                t2 = (w["max"][k] - p0[k]) / dk
            te = np.where(small, -np.inf, np.minimum(t1, t2))
            tx = np.where(small, np.inf, np.maximum(t1, t2))
            if not inside:
                ok &= ~small
            tmin = np.maximum(tmin, te)
            tmax = np.minimum(tmax, tx)
        ok &= tmin <= tmax
        hit_any |= ok
    return hit_any


def out_of_limits(P):
    return np.any(P < LIMITS_MIN, axis=1) | np.any(P > LIMITS_MAX, axis=1)


def perception(P, targets, tol, sel=None):
    """Perceptual state [d_A, d_B, d_C, d_glass, reached] for each row of P.
    reached = selected target within tol (or any target if sel is None)."""
    P = np.atleast_2d(P)
    D = normalize(np.linalg.norm(P[:, None, :] - targets[None, :, :], axis=2))   # (n, N_T)
    dw = normalize(np.linalg.norm(P - GLASS, axis=1))
    flag = (D.min(axis=1) < tol) if sel is None else (D[:, sel] < tol)
    return np.column_stack([D, dw, flag.astype(float)])


def goal_target(goal_vec):
    """Index of the target that defines a goal vector (the dimension < 0.05)."""
    return int(np.argmin(np.asarray(goal_vec)[:N_T]))


def novelty_batch(points, memory):
    """Motivations.novelty for many candidates at once (n = 1.0)."""
    return np.linalg.norm(points[:, None, :] - memory[None, :, :], axis=2).mean(axis=1)


def is_file_empty(path):
    return os.stat(path).st_size == 0


def load_goals(path):
    if is_file_empty(path):
        return np.empty((0,))
    return np.loadtxt(path, dtype=float)


def remove_goal_from_txt(txt_filename, selected_goal):
    with open(txt_filename, "r") as f:
        lines = f.readlines()
    new_lines = [ln for ln in lines if ln.strip() and
                 not np.allclose(np.array([float(x) for x in ln.strip().split()]), selected_goal)]
    with open(txt_filename, "w") as f:
        f.writelines(new_lines)


def remove_goal_from_pnodes(filename, selected_goal):
    if is_file_empty(filename):
        return
    with open(filename, "r") as f:
        data = json.load(f)
    data = [e for e in data if not np.allclose(np.array(e["goal"]), selected_goal)]
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)


def compute_slope(values, w=(2.0, 1.0, 1.0, 1.0)):
    grad = np.gradient(values)
    acc = np.gradient(grad)
    final = values[-1]
    monotonic_penalty = np.sum(np.diff(values) < 0)
    return w[0] * final + w[1] * np.mean(grad) + w[2] * np.mean(acc) - w[3] * monotonic_penalty


def data_and_usg(data):
    """Gradient-based utility-model selection score (Eq. 17-19). Returns model index."""
    n_cols = max(len(row) for block in data for row in block)
    sum_slopes = np.zeros(n_cols)
    for block in data:
        arr = np.array(block)
        if arr.ndim != 2:
            continue
        for col in range(arr.shape[1]):
            col_values = arr[:, col]
            if len(col_values) < 2:
                continue
            sum_slopes[col] += compute_slope(col_values)
    return int(np.argmax(sum_slopes))


class EngineMotivations(Motivations):
    """Motivations with configurable interest weights (original default (0.5, 0.5, 0.1))."""

    def __init__(self, goals_file, json_file, epsilon, interest_w):
        super().__init__(goals_file, json_file, epsilon=epsilon)
        self._iw = tuple(interest_w)

    def interest(self, point, points_poses_list, history, goals, weights=None):
        return super().interest(point, points_poses_list, history, goals, weights=self._iw)


class FrustrationWeights:
    """Same logic as classes/predictor_class.AdaptivePredictor, but parametrised and with a
    'fixed' mode for the no_frustration ablation."""

    def __init__(self, cfg, adaptive=True):
        self.adaptive = adaptive
        self.window = cfg["frust_window"]
        self.hi, self.lo = cfg["w_high"], cfg["w_low"]
        self.hist = []
        if adaptive:
            self.w_nov, self.w_um = cfg["w_init_nov"], cfg["w_init_um"]
        else:
            self.w_nov, self.w_um = cfg["fixed_w_nov"], cfg["fixed_w_um"]

    def update_weights(self, f):
        if not self.adaptive:
            return
        self.hist.append(f)
        if len(self.hist) > self.window:
            self.hist.pop(0)
        if len(self.hist) == self.window:
            diffs = np.diff(self.hist)
            if np.all(diffs > 0):
                self.w_nov, self.w_um = self.hi, self.lo
            elif np.all(diffs < 0):
                self.w_nov, self.w_um = self.lo, self.hi

    def predict(self, nov, um):
        return self.w_nov * nov + self.w_um * um


def make_env(seed, render=False):
    if MOCK:
        from ablation.tests.mock_env import MockFetchReach
        return MockFetchReach(seed)
    import gymnasium as gym
    import gymnasium_robotics
    if hasattr(gym, "register_envs"):
        gym.register_envs(gymnasium_robotics)
    return gym.make("FetchReach-v4", render_mode="human" if render else None, max_episode_steps=200)


def draw_targets(env, targets, sel):
    """Draw the three targets as coloured spheres in the MuJoCo viewer (selected one larger).
    Markers are re-added before every step because the viewer clears them after rendering."""
    try:
        import mujoco
        viewer = env.unwrapped.mujoco_renderer._get_viewer("human")
        if hasattr(viewer, "_markers"):
            viewer._markers.clear()
        for k, (pos, rgba) in enumerate(zip(targets, TARGET_COLORS)):
            r = 0.035 if k == sel else 0.022
            viewer.add_marker(pos=np.asarray(pos, dtype=float), size=np.array([r, r, r]), rgba=np.array(rgba),
                              type=mujoco.mjtGeom.mjGEOM_SPHERE, label=TARGET_NAMES[k] + (" *" if k == sel else ""))
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------
def run(scenario, variant, seed, outdir, cfg):
    assert scenario in SCENARIOS, scenario
    assert variant in VARIANTS, variant
    t_run = time.time()

    data_dir = os.path.join(outdir, "data")
    models_dir = os.path.join(outdir, "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    FILE = os.path.join(data_dir, "Goals.txt")
    FILENAME = os.path.join(data_dir, "Data.json")
    EXGOAL = os.path.join(data_dir, "Extrin_goals.txt")
    PNODES = os.path.join(data_dir, "Pnodes.json")
    UMS = os.path.join(data_dir, "UMs_vals.json")
    TRACES = os.path.join(data_dir, "Traces_UM.json")
    for fpath in (FILE, FILENAME, EXGOAL, PNODES, UMS, TRACES):
        open(fpath, "w").close()
    for fpath in glob.glob(os.path.join(models_dir, "*")):
        os.remove(fpath)

    random.seed(seed)
    np.random.seed(seed)
    seed_torch(seed)

    EPOCH_STEPS = cfg["epoch_steps"]
    N = cfg["n_candidates"]
    dt = cfg["dt"]
    tol = cfg["reach_tol"]

    # Sensorimotor change: identical rotation for the same seed across variants (paired design)
    rs = np.random.RandomState(10_000 + seed)
    axis = rs.randn(3)
    axis /= np.linalg.norm(axis)
    angle = np.pi - rs.uniform(0, np.deg2rad(10))  # 170-180 deg
    R = rotation_matrix(axis, angle)
    R_inv = R.T

    uses_goal_shift = scenario in ("goal", "combined")
    uses_rotation = scenario in ("wm", "combined")   # same rotation as ablation/engine.py (seeded)
    render = bool(cfg.get("render", False)) and not MOCK

    env = make_env(seed, render)
    observation, info = env.reset(seed=seed)

    targets = TARGETS.copy()
    sel_t = None                      # index of the target of the selected goal
    x_exploration = float(cfg["x_exploration"])   # engine_goal_change.py motivation weights
    x_improvement = float(cfg["x_improvement"])
    env.unwrapped.goal = targets[0].copy()

    def env_step(action):
        if render:
            draw_targets(env, targets, sel_t)
        return env.step(action)

    size_perception_space = N_T + 2
    p = 0
    i = 0
    choice = "exploration"
    thats_the_goal = False
    world_model_try = False
    selected_goals_list = np.empty((0, size_perception_space))
    learned_goals_list = np.empty((0, size_perception_space))
    already_trained = np.empty((0, size_perception_space))
    obj_in_grip = 0
    cp = 0
    competence = deque([0] * 20, maxlen=20)
    competence_for_goal = []
    selected_goal = None
    trained_model = None
    um_entropy = None
    ens_fitted = False
    err_window = deque(maxlen=cfg["wm_window"])
    fallbacks = 0

    motivations = EngineMotivations(FILE, FILENAME, cfg["epsilon"], cfg["interest_w"])
    rnd = make_rnd(size_perception_space)
    learned_wm = LearnedWM(LIMITS_MIN, LIMITS_MAX)

    csv_path = os.path.join(outdir, "epochs.csv")
    fcsv = open(csv_path, "w", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
    writer.writeheader()

    while p < cfg["epochs"]:
        t_epoch = time.time()
        change = p >= cfg["change_epoch"]
        rotation_active = change and uses_rotation
        goal_shift_active = change and uses_goal_shift
        M_true = R_inv if rotation_active else np.eye(3)  # true action mapping of the robot

        targets = TARGETS.copy()
        if goal_shift_active:
            targets[0] = RELOCATED_A
        sel_t = goal_target(selected_goal) if (choice != "exploration" and selected_goal is not None) else None
        env.unwrapped.goal = targets[sel_t if sel_t is not None else 0].copy()   # env's own red site
        ep_reached = set()

        robot_pos = observation["achieved_goal"].copy()

        i = 0
        actions_paths = []
        perception_paths = []
        best_um = []
        goal_found = False
        predictor = FrustrationWeights(cfg, adaptive=(variant != "no_frustration"))
        points_list_poses = np.empty((0, size_perception_space))
        points_list_frustration = np.empty((0, size_perception_space))
        ep_coll = 0
        ep_empty = 0
        ep_moves = 0
        ep_lin, ep_wm, ep_lat, ep_wnov, ep_frust = [], [], [], [], []
        wm_active_epoch = world_model_try

        d0 = perception(robot_pos, targets, tol, sel_t)[0]
        start_point = np.array([*d0[:-1], obj_in_grip])
        points_list_poses = np.append(points_list_poses, [start_point], axis=0)
        reach_point_real = start_point.copy()

        while True:
            i += 1
            obj_in_grip = 0
            thats_the_goal = False
            if i == EPOCH_STEPS:
                # engine_goal_change.py: an exploration epoch without a new goal shifts weight to improvement
                if choice == "exploration" and not goal_found:
                    if x_exploration != 0:
                        x_exploration -= cfg["x_step"]
                        x_improvement += cfg["x_step"]
                    if x_improvement > 100:
                        x_improvement = 100
                break
            if choice == "exploration":
                competence = deque([0] * 20, maxlen=20)
                delta_competence = None

            robot_pos = observation["achieved_goal"].copy()
            t_dec = time.perf_counter()

            # ---------------- candidate generation + prediction (prospection) ----------
            acts = np.random.uniform(-1, 1, size=(N, 3))
            if world_model_try:
                if cfg["safety_filter"] == "oracle":
                    # As in engine_wm_change.py the geometric filter uses the true mapping (R_inv) ...
                    # DEVIATION: ... but only while the rotation is actually present (the
                    # original applied R_inv even if the switch happened before the change).
                    filt = robot_pos + (acts @ M_true.T) * dt
                    valid = ~(segments_hit_walls(robot_pos, filt) | out_of_limits(filt))
                    acts_v = acts[valid]
                    future = learned_wm.predict(robot_pos, acts_v) if len(acts_v) else np.empty((0, 3))
                else:
                    future_all = learned_wm.predict(robot_pos, acts)
                    valid = ~(segments_hit_walls(robot_pos, future_all) | out_of_limits(future_all))
                    acts_v, future = acts[valid], future_all[valid]
            else:
                pred = robot_pos + acts * dt
                valid = ~(segments_hit_walls(robot_pos, pred) | out_of_limits(pred))
                acts_v, future = acts[valid], pred[valid]

            if len(acts_v) == 0:
                # Original fallback: a random, UNFILTERED action when no candidate passes the
                # geometric filter. Logged because it bypasses the safety check.
                ep_empty += 1
                prev_pos = observation["achieved_goal"].copy()
                rand_action = np.random.uniform(-1.0, 1.0, size=4)
                rand_action[3] = 0.0
                observation, reward, terminated, truncated, info = env_step(rand_action)
                if segments_hit_walls(prev_pos, observation["achieved_goal"][None, :])[0]:
                    ep_coll += 1
                continue

            reach = perception(future, targets, tol, sel_t)

            # ---------------- evaluation (motivational engine) ------------------------
            if choice == "exploration":
                if variant == "no_curiosity":
                    scores = np.random.rand(len(reach))
                else:
                    scores = np.asarray(rnd.compute_curiosity(reach)).reshape(-1)
            elif choice == "exploration_path":
                nov = novelty_batch(reach, points_list_poses)
                if variant == "no_um_ensemble":
                    scores = nov
                else:
                    if ens_fitted:
                        preds = np.stack([m.predict(reach) for m in um_entropy.models])
                        um_val = preds.mean(axis=0) - preds.std(axis=0)
                    else:
                        um_val = np.zeros(len(reach))
                    scores = predictor.predict(nov, um_val)
            else:
                scores = np.asarray(trained_model.predict(reach)).reshape(-1)
            ep_lat.append((time.perf_counter() - t_dec) * 1000.0)

            order = np.argsort(-scores, kind="stable")[: cfg["top_k"]]

            for idx in order:
                x, y, z = acts_v[idx]
                prev_pos = observation["achieved_goal"].copy()
                env_a = M_true @ np.array([x, y, z])
                observation, reward, terminated, truncated, info = env_step(np.array([*env_a, 0.0]))
                new_pos = observation["achieved_goal"].copy()

                if np.linalg.norm(new_pos - prev_pos) > 1e-6:
                    ep_moves += 1
                    rp = perception(new_pos, targets, tol, sel_t)[0]
                    d_t = rp[:N_T]
                    for k in np.where(d_t < tol)[0]:
                        ep_reached.add(int(k))
                    # effectance: exploration -> any target; otherwise only the SELECTED target
                    hit = (d_t.min() < tol) if sel_t is None else (d_t[sel_t] < tol)
                    if hit:
                        obj_in_grip = 1
                        thats_the_goal = True
                    else:
                        obj_in_grip = 0
                    reach_point_real = np.array([*rp[:-1], obj_in_grip])

                    # ---- safety / world-model diagnostics (logging only) ----
                    if segments_hit_walls(prev_pos, new_pos[None, :])[0]:
                        ep_coll += 1
                    lin_pred = prev_pos + np.array([x, y, z]) * dt
                    wm_pred = learned_wm.predict(prev_pos, np.array([[x, y, z]]))[0]
                    e_lin = np.linalg.norm(new_pos - lin_pred)
                    e_wm = np.linalg.norm(new_pos - wm_pred)
                    ep_lin.append(e_lin)
                    ep_wm.append(e_wm)
                    active_err = e_wm if world_model_try else e_lin
                    err_window.append(1.0 if active_err > cfg["wm_delta"] else 0.0)
                    if (cfg["wm_trigger"] == "error_window" and variant != "no_wm_switch"
                            and not world_model_try and len(err_window) == err_window.maxlen
                            and np.mean(err_window) > cfg["wm_ratio"]):
                        world_model_try = True

                    if choice == "exploration_path" and um_entropy is not None and ens_fitted:
                        best_um.append(um_entropy.predict_ums([reach_point_real]))

                    if choice == "exploration_path":
                        points_list_poses = np.append(points_list_poses, [reach_point_real], axis=0)
                        frust_number = motivations.compute_frustration(points_list_frustration, reach_point_real)
                        predictor.update_weights(frust_number)
                        ep_frust.append(frust_number)
                        ep_wnov.append(predictor.w_nov)
                        points_list_frustration = np.append(points_list_frustration, [reach_point_real], axis=0)
                        if points_list_poses.shape[0] > cfg["nov_memory"]:
                            points_list_poses = np.delete(points_list_poses, 0, axis=0)
                        if points_list_frustration.shape[0] > cfg["frust_memory"]:
                            points_list_frustration = np.delete(points_list_frustration, 0, axis=0)

                    perception_paths.append(reach_point_real)
                    actions_paths.append(np.array([x, y, z, 0.0]))
                    if choice == "exploration" and variant != "no_curiosity":
                        rnd.train_step(reach_point_real)
                    learned_wm.train_step(prev_pos, np.array([x, y, z]), new_pos)
                    break

            # ---------------- goal discovery (effectance) -----------------------------
            if thats_the_goal and choice == "exploration":
                json_manager = GoalManager(FILENAME)
                json_manager_pnodes = GoalManager(PNODES)
                goal_in = False
                if is_file_empty(FILE):
                    with open(FILE, "a") as f:
                        goal_found = True
                        np.savetxt(f, reach_point_real, fmt="%s", newline=" ")
                        f.write("\n")
                else:
                    data_file = np.loadtxt(FILE, dtype=float)
                    rows = [data_file] if data_file.ndim == 1 else list(data_file)
                    position_reach = np.where(reach_point_real < 0.05)[0]
                    for row in rows:
                        if np.array_equal(np.where(row < 0.05)[0], position_reach):
                            goal_in = True
                            break
                    if not goal_in:
                        with open(FILE, "a") as f:
                            goal_found = True
                            np.savetxt(f, reach_point_real, fmt="%s", newline=" ")
                            f.write("\n")
                if not goal_in:
                    cp = 1
                    competence.append(cp)
                    delta_competence = motivations.competence_func(competence, PT=cfg["PT"])
                    selected_goal = reach_point_real
                    json_manager.add_new_goal(selected_goal, np.array(perception_paths), np.array(actions_paths),
                                              np.array(competence), delta_competence)
                    json_manager_pnodes.add_p_node(selected_goal)
                    perception_paths = [reach_point_real]
                    actions_paths = []

            if thats_the_goal and choice != "exploration":
                break

        # ======================= end of epoch: bookkeeping =================================
        model_used = None
        if choice != "exploration" and not is_file_empty(PNODES):
            with open(PNODES, "r") as m:
                for entry in json.load(m):
                    if np.array_equal(np.array(entry["goal"]), selected_goal):
                        model_used = entry.get("model", None)
                        break

        json_manager = GoalManager(FILENAME)
        json_manager_ums = GoalManager(UMS)
        json_manager_traces = GoalManager(TRACES)
        if thats_the_goal and choice == "exploration_path":
            cp = 1
            competence.append(cp)
            delta_competence = motivations.competence_func(competence, PT=cfg["PT"])
            json_manager.add_new_goal(selected_goal, np.array(perception_paths), np.array(actions_paths),
                                      np.array(competence), delta_competence)
            json_manager_ums.add_um_vals(selected_goal, best_um)

        if choice != "exploration" and i == EPOCH_STEPS and not thats_the_goal:
            cp = 0
            competence.append(cp)
            delta_competence = motivations.competence_func(competence, PT=cfg["PT"])
            json_manager.add_new_goal(selected_goal, np.array(perception_paths), np.array(actions_paths),
                                      np.array(competence), delta_competence)

        if choice == "improvement" and thats_the_goal:
            json_manager_traces.add_new_traces(selected_goal, np.array(perception_paths))

        if choice != "exploration" and len(competence_for_goal) >= 20:
            last = np.array(competence_for_goal[-1])
            if np.sum(last == 0) >= cfg["forget_zeros"] and cp == 0:
                rnd = make_rnd(size_perception_space)
                remove_goal_from_txt(FILE, selected_goal)
                remove_goal_from_txt(EXGOAL, selected_goal)
                remove_goal_from_pnodes(PNODES, selected_goal)
                # DEVIATION: original compared only it[0] and turned the array into a list
                learned_goals_list = np.array([it for it in learned_goals_list
                                               if not np.allclose(it, selected_goal)]).reshape(-1, size_perception_space)

        # ---- log the epoch ----
        success = goal_found if choice == "exploration" else bool(thats_the_goal)
        goals_now = load_goals(FILE)
        n_goals = 0 if goals_now.size == 0 else (1 if goals_now.ndim == 1 else len(goals_now))
        final_d = float(np.linalg.norm(observation["achieved_goal"] - targets[sel_t if sel_t is not None else 0]))
        known = sorted({goal_target(g) for g in ([goals_now] if goals_now.ndim == 1 else goals_now)}) \
            if goals_now.size else []
        writer.writerow(dict(
            epoch=p, scenario=scenario, variant=variant, seed=seed, mode=choice, steps=i,
            success=int(success), model="" if model_used is None else model_used,
            wm_active=int(wm_active_epoch), rotation_active=int(rotation_active),
            goal_shift_active=int(goal_shift_active), n_goals=n_goals, collisions=ep_coll,
            n_moves=ep_moves, empty_steps=ep_empty,
            lin_err=f"{np.mean(ep_lin):.6f}" if ep_lin else "",
            wm_err=f"{np.mean(ep_wm):.6f}" if ep_wm else "",
            latency_ms=f"{np.mean(ep_lat):.3f}" if ep_lat else "",
            epoch_time_s=f"{time.time() - t_epoch:.3f}",
            w_nov_mean=f"{np.mean(ep_wnov):.3f}" if ep_wnov else "",
            frust_mean=f"{np.mean(ep_frust):.4f}" if ep_frust else "",
            final_dist=f"{final_d:.4f}", fallbacks=fallbacks,
            sel_target="" if sel_t is None else TARGET_NAMES[sel_t],
            reached_targets="".join(TARGET_NAMES[k] for k in sorted(ep_reached)),
            goals_known="".join(TARGET_NAMES[k] for k in known),
            x_exploration=x_exploration,
        ))
        fcsv.flush()

        # ======================= choose next mode / goal ===================================
        data = load_goals(FILE)
        # engine_goal_change.py: choose_motivation(softmax([x_exploration, x_improvement] / 10))
        logits = np.array([x_exploration, x_improvement]) / cfg["softmax_scale"]
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        choice = np.random.choice(["exploration", "improvement"], p=prob)
        if data.shape[0] == 0:          # no known goal -> nothing to improve
            choice = "exploration"

        motivations = EngineMotivations(FILE, FILENAME, cfg["epsilon"], cfg["interest_w"])
        if choice == "improvement":
            if variant in ("no_interest", "no_competence"):
                g = data if data.ndim == 1 else data[np.random.randint(len(data))]
                selected_goal = np.array(g)
                selected_goals_list = np.append(selected_goals_list, [selected_goal], axis=0)
            else:
                selected_goal, selected_goals_list = motivations.select_goal(selected_goals_list)

        if choice != "exploration":
            old_choice = choice
            json_manager = GoalManager(FILENAME)
            json_manager_ums = GoalManager(UMS)
            json_manager_pnodes = GoalManager(PNODES)
            um = UtilityModel(FILENAME)
            um_entropy = UtilityModelEntropy(FILENAME)
            ens_fitted = False

            perception_for_goal, _, competence_for_goal, delta_competences_for_goal = \
                json_manager.collect_competence(selected_goal)
            perception_for_goal_, _, _, _ = json_manager.collect_similar_goals(selected_goal)

            last_delta_competence = delta_competences_for_goal[-1]
            last_values = competence_for_goal[-1]
            competence = deque(last_values, maxlen=20)
            reached_last = last_values[-1]
            is_trained = any(np.allclose(selected_goal, g) for g in already_trained)

            def train_um():
                nonlocal already_trained, learned_goals_list, fallbacks
                already_trained = np.vstack((already_trained, selected_goal))
                values_test = json_manager_ums.get_ums_for_goal(selected_goal)
                if variant == "no_um_selection":
                    position_of_model = int(np.random.randint(4))
                else:
                    try:
                        position_of_model = data_and_usg(values_test)
                    except ValueError:
                        # DEVIATION: original crashes when no UM values were recorded yet
                        position_of_model = 1
                        fallbacks += 1
                json_manager_pnodes.add_model_to_goal(selected_goal, position_of_model)
                model = um.neural_network(perception_for_goal_, position_of_model)
                um.save_model(model, os.path.join(models_dir, f"model_goal_{str(selected_goal)}.pkl"))
                learned_goals_list = np.append(learned_goals_list, [selected_goal], axis=0)

            if variant == "no_competence":
                if not is_trained and len(perception_for_goal_) >= cfg["fixed_train_successes"]:
                    train_um()
                else:
                    choice = "exploration_path"
            elif last_delta_competence >= cfg["dc_high"]:
                if not is_trained:
                    train_um()
            elif last_delta_competence <= cfg["dc_low"] and len(delta_competences_for_goal) >= cfg["min_dc_entries"]:
                last = np.array(competence_for_goal[-1])
                if not is_trained and np.sum(last == 0) < np.sum(last == 1):
                    train_um()
            else:
                choice = "exploration_path"

            if np.any(np.all(already_trained == selected_goal, axis=1)) and reached_last == 1:
                choice = old_choice
                trained_model = um.load_model(os.path.join(models_dir, f"model_goal_{str(selected_goal)}.pkl"))
            else:
                if reached_last == 0:
                    mask = ~np.all(already_trained == selected_goal, axis=1)
                    already_trained = already_trained[mask]
                    if cfg["wm_trigger"] == "failure" and variant != "no_wm_switch":
                        world_model_try = True
                choice = "exploration_path"
                um_entropy.train_ensemble(perception_for_goal_)
                ens_fitted = hasattr(um_entropy.models[0], "coef_")
                if not ens_fitted:
                    fallbacks += 1

        # ---- world-model switch on prediction failure of the predefined model (as in ablation/engine.py)
        if (cfg["wm_trigger"] == "episode_errors" and variant != "no_wm_switch" and not world_model_try
                and np.sum(np.asarray(ep_lin) > cfg["wm_delta"]) > EPOCH_STEPS / 2):
            world_model_try = True

        observation, info = env.reset()
        p += 1

    fcsv.close()
    env.close()
    if not cfg.get("keep_data", False):
        import shutil
        shutil.rmtree(data_dir, ignore_errors=True)
        shutil.rmtree(models_dir, ignore_errors=True)
    return dict(runtime_s=time.time() - t_run, rotation_axis=axis.tolist(),
                rotation_angle_deg=float(np.rad2deg(angle)), fallbacks=fallbacks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="goal", choices=list(SCENARIOS))
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override defaults, e.g. --set epochs=50 change_epoch=25 epsilon=0.1")
    ap.add_argument("--render", action="store_true", help="show the MuJoCo window with the three targets")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"Unknown parameter {k}")
        cfg[k] = json.loads(v) if not isinstance(cfg[k], str) else v
    cfg["render"] = bool(args.render)
    os.makedirs(args.out, exist_ok=True)
    meta = dict(scenario=args.scenario, variant=args.variant, seed=args.seed, cfg=cfg, status="running",
                mock=MOCK, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    meta_path = os.path.join(args.out, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    try:
        info = run(args.scenario, args.variant, args.seed, args.out, cfg)
        meta.update(info, status="done")
    except Exception:
        meta.update(status="error", traceback=traceback.format_exc())
        print(meta["traceback"], file=sys.stderr)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    sys.exit(0 if meta["status"] == "done" else 1)


if __name__ == "__main__":
    main()
