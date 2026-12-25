"""Checks to pass before training anything.

Gate 1: the scripted expert succeeds at least 90% of the time, open and cluttered.
Gate 2: parking 20 cm off clearly lowers picking success (otherwise the parking methods would tie).
"""
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
import kiwi  # noqa: F401  (sets the thread limits before numpy loads)
import numpy as np

from kiwi.env import Env
from kiwi.expert import PARK, Expert

SEED0 = 100_000  # never used while tuning the expert
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
_w = {}


def episode(job):
    kind, value, seed = job
    if not _w:
        _w["env"] = Env()
        _w["expert"] = Expert(_w["env"])
    env, expert = _w["env"], _w["expert"]
    if kind == "drive":
        env.reset(seed, value)
        expert.reset()
        act = expert.act
    else:
        env.reset(seed)  # fixes the mug and side, which define the parking pose
        a = np.random.default_rng(seed).uniform(-np.pi, np.pi)
        env.reset(seed, start=env.parking_pose(PARK + value * np.cos(a), value * np.sin(a)))
        act = expert.act_parked
    done = False
    while not done:
        _, done, ok = env.step(act())
    return [ok, env.collided, env.tipped]


if __name__ == "__main__":
    conditions = [("drive", 0), ("drive", 5)] + [("park", e) for e in (0.0, 0.05, 0.1, 0.15, 0.2)]
    jobs = [(k, v, SEED0 + i) for k, v in conditions for i in range(N)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
        r = np.array(pool.map(episode, jobs, chunksize=10), float).reshape(len(conditions), N, 3)
    out = {}
    for (kind, value), x in zip(conditions, r):
        name = f"{kind}, {value} obstacles" if kind == "drive" else f"park {value * 100:.0f} cm off"
        p = x[:, 0].mean()
        out[name] = dict(success=p, collided=x[:, 1].mean(), tipped=x[:, 2].mean(), n=N)
        print(f"{name:22s} success {p:.3f} ± {1.96 * np.sqrt(p * (1 - p) / N):.3f}  collided {x[:, 1].mean():.3f}  tipped {x[:, 2].mean():.3f}")
    gate1 = all(out[f"drive, {k} obstacles"]["success"] >= 0.9 for k in (0, 5))
    gate2 = out["park 0 cm off"]["success"] - out["park 20 cm off"]["success"] >= 0.15
    print("Gate 1 (expert >= 90%):", "PASS" if gate1 else "FAIL")
    print("Gate 2 (20 cm costs >= 15 points):", "PASS" if gate2 else "FAIL")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/gates.json").write_text(json.dumps(out, indent=2))
    sys.exit(not (gate1 and gate2))
