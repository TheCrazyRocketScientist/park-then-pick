"""Checks to pass before training anything: python -m scripts.check_gates OUT.json N

Gate 1: the scripted expert succeeds at least 90% of the time from 30 cm off, open and cluttered.
Gate 2: standing 20 cm off clearly lowers fixed-base picking (otherwise the methods would tie).
"""
import json
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
import kiwi  # noqa: F401  (sets the thread limits before numpy loads)
import numpy as np

from kiwi.rollout import world

SEED0 = 100_000  # never used while tuning the expert
CONDITIONS = [("combined", 0, 0.3), ("combined", 5, 0.3), ("pick", 0, 0.0), ("pick", 0, 0.1), ("pick", 0, 0.2)]


def episode(job):
    (kind, n_obstacles, error), seed = job
    env, expert = world()
    env.reset(seed, n_obstacles, error=error)
    expert.reset()
    act = expert.act if kind == "combined" else expert.act_parked
    done = False
    while not done:
        _, done, ok = env.step(act())
    return [ok, env.collided, env.tipped]


if __name__ == "__main__":
    path, n = Path(sys.argv[1]), int(sys.argv[2])
    jobs = [(c, SEED0 + i) for c in CONDITIONS for i in range(n)]
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as pool:
        r = np.array(pool.map(episode, jobs, chunksize=5), float).reshape(len(CONDITIONS), n, 3)
    out = {}
    for (kind, k, error), x in zip(CONDITIONS, r):
        name = f"{kind}, {k} obstacles, {error * 100:.0f} cm off"
        ok, collided, tipped = x.mean(0)
        out[name] = dict(success=ok, collided=collided, tipped=tipped, n=n)
        print(f"{name:36s} success {ok:.3f}  collided {collided:.3f}  tipped {tipped:.3f}")
    s = r[:, :, 0].mean(1)
    gates = {"Gate 1 (expert >= 90%)": s[:2].min() >= 0.9, "Gate 2 (20 cm costs >= 15 points)": s[2] - s[4] >= 0.15}
    for name, ok in gates.items():
        print(name, "PASS" if ok else "FAIL")
    if not all(gates.values()):
        sys.exit(1)
    path.write_text(json.dumps(out, indent=2))
