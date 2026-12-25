"""The whole study: python -m scripts.experiment OUT_DIR [--tiny | --seeds N] [--dagger].

Every finished piece is a file in OUT_DIR, so running it again carries on where it stopped.
With --dagger it runs the follow-up instead: does the combined policy tip fewer mugs when the expert labels
the states the policy itself reaches, when it predicts four actions at a time, or both?
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
import kiwi  # noqa: F401  (sets the thread limits before numpy loads)
import numpy as np

from kiwi import learn, rollout

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--tiny", action="store_true", help="exercise every stage with very little data")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--dagger", action="store_true")
args = parser.parse_args()
OUT = args.out
SEEDS = range(1 if args.tiny else args.seeds)
DEMO_STEPS = 1_500 if args.tiny else 20_000  # 2,000 s of demonstrations, about 500 combined demos
TRAIN_STEPS = 500 if args.tiny else 30_000
TUNE_STEPS = 200 if args.tiny else 10_000
PRACTICE = 64 if args.tiny else 3_000
ROUNDS, PER_ROUND = (2, 3) if args.tiny else (4, 25)
TESTS = 8 if args.tiny else 100  # per training seed and condition
KINDS = ["pick", "spot", "combined"]
KIND = {"A": "pick", "B": "spot", "C": "combined", "S": "spot"}  # S: the spot policy without re-parking
ROOMS = [5, 500]
SETUPS = ["5 rooms", "500 rooms", "+demos", "+corrections"]
CONDITIONS = [(n, e) for n in (0, 5) for e in (0.05, 0.15, 0.30)]
SWEEP = [(0, e) for e in (0.0, 0.03, 0.05, 0.10, 0.15, 0.20)]  # Mobi-pi's test: parked this far off
TEST_SEED = 70_000_000 if args.dagger else 60_000_000  # never used in training; the pilot's started at 50,000,000
HORIZONS = [1, 4]  # actions predicted at a time, in the follow-up


def save(path, **arrays):
    tmp = path.with_name("tmp_" + path.name)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def data(name):
    f = np.load(OUT / f"{name}.npz")
    return f["x"], f["y"]


def model(setup, kind, s):
    return str(OUT / f"policy_{setup.replace(' ', '_')}_{kind}_{s}.npz")


def scorer(setup, s):
    return str(OUT / f"scorer_{setup.replace(' ', '_')}_{s}.npz")


def first_seed(s, use, kind="pick"):
    """Separate blocks of scene seeds for every training seed and use."""
    return 1_000_000 * (1 + 10 * s + use) + 300_000 * KINDS.index(kind)


def rooms(s, n, i):
    return 40_000_000 + 1_000 * s + i % n


def gather(pool, fn, make_job, enough, limit=200_000):
    """Run jobs in order until `enough(results)`. Same answer whatever the number of processes."""
    out, i, chunk = [], 0, 4 * pool._processes
    while not enough(out):
        if i >= limit:
            raise RuntimeError(f"{fn.__name__}: only {len(out)} usable results in {i} attempts")
        out += pool.map(fn, [make_job(j) for j in range(i, i + chunk)])
        i += chunk
    return out


def record_demos(pool, name, kind, n_rooms, s, use, steps=None, count=None, horizon=1):
    if (OUT / f"{name}.npz").exists():
        return
    good = lambda rs: [r for r in rs if r is not None]
    enough = lambda rs: len(good(rs)) >= count if count else sum(len(r[0]) for r in good(rs)) >= steps
    seed0 = first_seed(s, use, kind)
    d = good(gather(pool, rollout.demo, lambda i: (kind, rooms(s, n_rooms, i), seed0 + i), enough))[:count]
    x, y = (np.concatenate(a)[:steps] for a in zip(*[(a, rollout.chunks(b, horizon)) for a, b in d]))
    save(OUT / f"{name}.npz", x=x, y=y)
    log(f"{name}: {len(d)} demos, {len(x) / 10:.0f} s")


def fit(job):
    out, x_names, new_names, init, steps, seed, binary = job
    if Path(out).exists():
        return
    join = lambda names: tuple(np.concatenate(a) for a in zip(*[data(n) for n in names]))
    tmp = str(Path(out).with_name("tmp_" + Path(out).name))
    loss = learn.train(*join(x_names), tmp, steps, seed, new=join(new_names) if new_names else None, init=init, binary=binary)
    os.replace(tmp, out)
    print(f"  trained {Path(out).stem}: loss {loss:.4f}", flush=True)


def log(message):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {message}", flush=True)


def test(pool, name, setup, methods, conditions, s):
    path = OUT / f"{name}.json"
    if path.exists():
        return
    jobs = [(m, model(setup, KIND[m], s), scorer(setup, s), n, e, TEST_SEED + i)
            for m in methods for n, e in conditions for i in range(TESTS)]
    r = pool.map(rollout.evaluate, jobs, chunksize=8)
    rows = [dict(method=j[0], setup=setup, train_seed=s, obstacles=j[3], error=j[4], scene=j[5],
                 success=bool(a), collided=bool(b), tipped=bool(c), steps=int(t)) for j, (a, b, c, t) in zip(jobs, r)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    os.replace(tmp, path)
    log(f"{name}: " + ", ".join(f"{m} {np.mean([q['success'] for q in rows if q['method'] == m]):.0%}" for m in methods))


def main(pool):
    log("1. demonstrations")
    for s in SEEDS:
        for kind in KINDS:
            for n in ROOMS:
                record_demos(pool, f"demos_{n}_{kind}_{s}", kind, n, s, 0, steps=DEMO_STEPS)
            record_demos(pool, f"extra_{kind}_{s}", kind, 500, s, 1, count=ROUNDS * PER_ROUND)
    log("2. policies")
    pool.map(fit, [(model(f"{n} rooms", k, s), [f"demos_{n}_{k}_{s}"], None, None, TRAIN_STEPS, s, False)
                   for s in SEEDS for k in KINDS for n in ROOMS], chunksize=1)

    log("3. corrections, and the same number of extra demos")
    each = [(k, s) for k in KINDS for s in SEEDS]
    for r in range(ROUNDS):
        for k, s in each:
            name = f"fix_{k}_{s}_{r}"
            if (OUT / f"{name}.npz").exists():
                continue
            current = str(OUT / f"round_{k}_{s}_{r - 1}.npz") if r else model("500 rooms", k, s)
            seed0 = first_seed(s, 2 + r, k)
            got = gather(pool, rollout.correction, lambda i: (k, current, rooms(s, 500, i), seed0 + i),
                         lambda rs: sum(d is not None for _, d in rs) >= PER_ROUND)
            reasons = {a: sum(b == a for b, _ in got) for a in sorted({b for b, _ in got})}
            fixes = [d for _, d in got if d is not None][:PER_ROUND]
            save(OUT / f"{name}.npz", x=np.concatenate([d[0] for d in fixes]), y=np.concatenate([d[1] for d in fixes]))
            log(f"{name}: {sum(len(d[0]) for d in fixes) / 10:.0f} s of corrections; attempts: {reasons}")
        pool.map(fit, [(str(OUT / f"round_{k}_{s}_{r}.npz"), [f"demos_500_{k}_{s}"], [f"fix_{k}_{s}_{q}" for q in range(r + 1)],
                        str(OUT / f"round_{k}_{s}_{r - 1}.npz") if r else model("500 rooms", k, s), TUNE_STEPS, s, False)
                       for k, s in each], chunksize=1)
    for k, s in each:
        if not Path(model("+corrections", k, s)).exists():
            os.link(OUT / f"round_{k}_{s}_{ROUNDS - 1}.npz", model("+corrections", k, s))
    # The same number of training steps as all correction rounds together.
    pool.map(fit, [(model("+demos", k, s), [f"demos_500_{k}_{s}"], [f"extra_{k}_{s}"], model("500 rooms", k, s),
                    ROUNDS * TUNE_STEPS, s, False) for k, s in each], chunksize=1)

    log("4. parking practice")
    for s in SEEDS:
        for setup in SETUPS:
            name = f"practice_{setup.replace(' ', '_')}_{s}"
            if not (OUT / f"{name}.npz").exists():
                n, seed0 = 5 if setup == "5 rooms" else 500, first_seed(s, 7)
                r = pool.map(rollout.practice, [(model(setup, "spot", s), rooms(s, n, i), seed0 + i) for i in range(PRACTICE)], chunksize=8)
                y = np.array([b for _, b in r], np.float32)[:, None]
                save(OUT / f"{name}.npz", x=np.array([a for a, _ in r]), y=y)
                log(f"{name}: {y.mean():.0%} of random spots worked")
    pool.map(fit, [(scorer(setup, s), [f"practice_{setup.replace(' ', '_')}_{s}"], None, None, TUNE_STEPS // 5, s, True)
                   for s in SEEDS for setup in SETUPS], chunksize=1)

    log("5. tests")
    for s in SEEDS:
        for setup in SETUPS:
            test(pool, f"test_{setup.replace(' ', '_')}_{s}", setup, "ABC", CONDITIONS, s)
        test(pool, f"sweep_{s}", "500 rooms", "S", SWEEP, s)
    log("done")


def follow_up(pool):
    """Two ways to spend the same number of extra expert labels and training steps, for each horizon."""
    each = [(h, s) for s in SEEDS for h in HORIZONS]
    name = lambda setup, h: f"{setup}, {h} at a time"
    out = lambda setup, h, s: model(name(setup, h), "combined", s)
    log("1. demonstrations")
    for h, s in each:
        record_demos(pool, f"demos_{h}_{s}", "combined", 500, s, 0, steps=DEMO_STEPS, horizon=h)
        record_demos(pool, f"extra_{h}_{s}", "combined", 500, s, 1, steps=DEMO_STEPS, horizon=h)
    log("2. policies")
    pool.map(fit, [(out("base", h, s), [f"demos_{h}_{s}"], None, None, TRAIN_STEPS, s, False) for h, s in each], chunksize=1)
    pool.map(fit, [(out("more demos", h, s), [f"demos_{h}_{s}"], [f"extra_{h}_{s}"], out("base", h, s),
                    ROUNDS * TUNE_STEPS, s, False) for h, s in each], chunksize=1)
    log("3. DAgger")
    for r in range(ROUNDS):
        last = lambda h, s: str(OUT / f"round_{h}_{s}_{r - 1}.npz") if r else out("base", h, s)
        for h, s in each:
            if not (OUT / f"dagger_{h}_{s}_{r}.npz").exists():
                n = DEMO_STEPS // ROUNDS
                got = gather(pool, rollout.dagger, lambda i: (last(h, s), h, rooms(s, 500, i), first_seed(s, 2 + r, "combined") + i),
                             lambda rs: sum(len(x) for x, _ in rs) >= n)
                x, y = (np.concatenate(a)[:n] for a in zip(*got))
                save(OUT / f"dagger_{h}_{s}_{r}.npz", x=x, y=y)
                log(f"dagger_{h}_{s}_{r}: {len(x)} labels")
        pool.map(fit, [(str(OUT / f"round_{h}_{s}_{r}.npz"), [f"demos_{h}_{s}"], [f"dagger_{h}_{s}_{q}" for q in range(r + 1)],
                        last(h, s), TUNE_STEPS, s, False) for h, s in each], chunksize=1)
    log("4. tests")
    for h, s in each:
        if not Path(out("DAgger", h, s)).exists():
            os.link(OUT / f"round_{h}_{s}_{ROUNDS - 1}.npz", out("DAgger", h, s))
        for setup in ("base", "more demos", "DAgger"):
            test(pool, f"test_{setup.replace(' ', '_')}_{h}_{s}", name(setup, h), "C", CONDITIONS, s)
    log("done")


if __name__ == "__main__":
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as pool:
        (follow_up if args.dagger else main)(pool)
