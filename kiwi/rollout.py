"""One episode of each kind. Every function takes one job tuple so it can run in a process pool.

Policies: "pick" and "spot" keep the base still, "combined" moves everything. "pick" learns from
starts up to 20 cm off, "spot" only from near the parking spot.
"""
import mujoco
import numpy as np

from .env import MIN_DISTANCE, SIDE_TOLERANCE, VMAX, Env, wrap
from .expert import HELD, Expert
from .learn import load

START_ERROR = {"pick": 0.2, "spot": 0.05, "combined": 0.35}  # largest starting error seen in training, m
STUCK_STEPS = 30  # 3 s
KNOCK = np.cos(np.deg2rad(3))  # the expert saves about half of the mugs tilted this far, far fewer later
_w = {}


def world():
    if not _w:
        _w["env"] = Env()
        _w["expert"] = Expert(_w["env"])
    return _w["env"], _w["expert"]


def policy_action(net, obs, kind):
    a = np.clip(net(obs), -1, 1)
    if kind != "combined":
        a[:3] = 0
    return a


def training_start(env, kind, room, seed):
    error = np.random.default_rng([3, seed]).uniform(0, START_ERROR[kind])
    return env.reset(seed, room=room, error=error)


def demo(job):
    """The expert does the task. Returns (observations, actions), or None if it failed."""
    kind, room, seed = job
    env, expert = world()
    obs = training_start(env, kind, room, seed)
    expert.reset()
    return _finish_with_expert(env, expert, obs, kind)


def _finish_with_expert(env, expert, obs, kind):
    act = expert.act if kind == "combined" else expert.act_parked
    xs, ys, done = [], [], False
    while not done:
        a = np.clip(act(), -1, 1)
        xs.append(obs)
        ys.append(a)
        obs, done, ok = env.step(a)
    return (np.array(xs, np.float32), np.array(ys, np.float32)) if ok else None


def chunks(y, horizon):
    """For every step, the next `horizon` actions in one row. The last action repeats past the end."""
    i = np.minimum(np.arange(len(y))[:, None] + np.arange(horizon), len(y) - 1)
    return y[i].reshape(len(y), -1)


def player(net, kind):
    """A policy as a function of the observation. A network that predicts several actions
    plays them all before it looks again."""
    queue = []

    def act(obs):
        if not queue:
            queue.extend(net(obs).reshape(-1, 9))
        return policy_action(lambda _: queue.pop(0), obs, kind)

    return act


def expert_plan(env, expert, horizon):
    """The expert's next `horizon` actions from here. The simulator is left as it was."""
    if horizon == 1:
        return np.clip(expert.act(), -1, 1)
    saved = mujoco.MjData(env.m)
    mujoco.mj_copyData(saved, env.m, env.d)
    other = {k: getattr(env, k) for k in ("q_target", "t", "collided", "side_ok", "tipped")}
    plan, done = [], False
    while len(plan) < horizon and not done:
        plan.append(np.clip(expert.act(), -1, 1))
        _, done, _ = env.step(plan[-1])
    mujoco.mj_copyData(env.d, env.m, saved)
    vars(env).update(other)
    return chunks(np.array(plan), horizon)[0]


def dagger(job):
    """The combined policy acts for the whole episode while the expert says, at every step, what it
    would have done. Returns (observations, the expert's actions)."""
    path, horizon, room, seed = job
    env, expert = world()
    act = player(load(path), "combined")
    obs = training_start(env, "combined", room, seed)
    expert.reset()
    xs, ys, done = [], [], False
    while not done:
        xs.append(obs)
        ys.append(expert_plan(env, expert, horizon))
        obs, done, _ = env.step(act(obs))
    return np.array(xs, np.float32), np.array(ys, np.float32)


class Watcher:
    """Automatic takeover rule: about to collide, no progress for 3 s, closed on nothing, or
    the open gripper has knocked the mug."""

    def __init__(self, env):
        self.e, self.best, self.since = env, np.inf, 0
        self.clear = env.clearance(env.base[:2])

    def reason(self):
        e = self.e
        clear, before = e.clearance(e.base[:2]), self.clear
        self.clear = clear
        if clear < 0.02 and clear < before - 1e-4:
            return "collision"
        if e.d.ctrl[e.act_grip] < 0 and e.d.qpos[e.grip_q] < HELD[0]:
            return "empty grasp"
        if e.d.ctrl[e.act_grip] > 0 and e.d.xmat[e.mug_body][8] < KNOCK:
            return "knock"
        gap = np.linalg.norm(e.tip - e.mug)
        if gap < self.best - 0.01 or e.mug[2] > 0.06:
            self.best, self.since = gap, 0
        self.since += 1
        return "stuck" if self.since >= STUCK_STEPS else None


def correction(job):
    """The policy acts until the watcher steps in, then the expert finishes.
    Returns (reason, data): data holds only the expert's part, None if there was none or it failed."""
    kind, path, room, seed = job
    env, expert = world()
    net = load(path)
    obs = training_start(env, kind, room, seed)
    watcher, done = Watcher(env), False
    while not done:
        reason = watcher.reason()
        if reason:
            expert.reset()
            return reason, _finish_with_expert(env, expert, obs, kind)
        obs, done, ok = env.step(policy_action(net, obs, kind))
    return "succeeded" if ok else "lost", None


# --- method B: choose a spot, drive straight there, pick ---------------------------
def spots(obs, distance, angle):
    """Poses facing the mug, in the robot's current frame: at `distance` from the mug and `angle`
    away from the requested side. Uses only the observation."""
    side = np.arctan2(obs[9], obs[10]) + angle
    xy = obs[:2] + np.asarray(distance)[..., None] * np.stack([np.cos(side), np.sin(side)], -1)
    return np.concatenate([xy, wrap(side + np.pi)[..., None]], -1)


def spot_features(obs, pose):
    """Scorer input: what the robot sees now, plus the candidate spot (also seen from the mug)."""
    pose = np.atleast_2d(pose)
    d = pose[:, :2] - obs[:2]
    off = np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(obs[9], obs[10])
    extra = np.stack([pose[:, 0], pose[:, 1], np.sin(pose[:, 2]), np.cos(pose[:, 2]),
                      np.hypot(d[:, 0], d[:, 1]), np.sin(off), np.cos(off)], 1)
    return np.concatenate([np.repeat(obs[None], len(pose), 0), extra], 1).astype(np.float32)


def random_spots(obs, rng, n):
    tolerance = 0.9 * SIDE_TOLERANCE
    out = spots(obs, rng.uniform(MIN_DISTANCE + 0.01, 0.48, n), rng.uniform(-tolerance, tolerance, n))
    out[: max(1, n // 8)] = 0  # staying put is always an option
    return out


def drive_then_pick(env, net, obs, pose):
    """`pose` is in the starting robot frame. No map: it goes in a straight line."""
    x, y, yaw = env.base
    c, s = np.cos(yaw), np.sin(yaw)
    goal = np.array([x + c * pose[0] - s * pose[1], y + s * pose[0] + c * pose[1], yaw + pose[2]])
    done, ok, driving = False, False, True
    while not done:
        if driving:
            bx, by, byaw = env.base
            ex, ey, turn = goal[0] - bx, goal[1] - by, wrap(goal[2] - byaw)
            driving = np.hypot(ex, ey) > 0.01 or abs(turn) > 0.04
        if driving:
            c, s = np.cos(byaw), np.sin(byaw)
            v = 2.5 * np.array([c * ex + s * ey, -s * ex + c * ey])
            v *= min(1, VMAX[0] / (np.linalg.norm(v) + 1e-9))
            a = np.array([*(v / VMAX[:2]), 2.5 * turn / VMAX[2], 0, 0, 0, 0, 0, 1.0])
        else:
            a = policy_action(net, obs, "spot")
        obs, done, ok = env.step(a)
    return ok


def practice(job):
    """Try one random spot and record whether the pick worked."""
    path, room, seed = job
    env, _ = world()
    obs = training_start(env, "combined", room, seed)
    pose = random_spots(obs, np.random.default_rng([4, seed]), 8)[seed % 8]
    x = spot_features(obs, pose)[0]
    return x, float(drive_then_pick(env, load(path), obs, pose))


def evaluate(job):
    """Methods: A and S pick from where they are, B moves to the best-scoring spot first, C moves everything."""
    method, path, scorer, n_obstacles, error, seed = job
    env, expert = world()
    obs = env.reset(seed, n_obstacles, error=error)
    if method == "B":
        poses = random_spots(obs, np.random.default_rng([5, seed]), 256)
        best = load(scorer)(spot_features(obs, poses))[:, 0].argmax()
        ok = drive_then_pick(env, load(path), obs, poses[best])
    else:
        act, done = player(load(path), "combined" if method == "C" else "pick"), False
        while not done:
            obs, done, ok = env.step(act(obs))
    return [ok, env.collided, env.tipped, env.t]
