"""Tables and the main figure from the test results: python -m scripts.report OUT_DIR"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = {"A": ("A  pick from there", "#257de0"), "B": ("B  re-park, then pick", "#f47230"), "C": ("C  combined", "#00b894")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
out = Path(sys.argv[1])
rows = [r for f in sorted(out.glob("test_*.json")) for r in json.loads(f.read_text())]
setups = [s for s in ["5 rooms", "500 rooms", "+demos", "+corrections"] if any(r["setup"] == s for r in rows)]
errors = sorted({r["error"] for r in rows})
clutter = sorted({r["obstacles"] for r in rows})
seeds, scenes = sorted({r["train_seed"] for r in rows}), sorted({r["scene"] for r in rows})
# success[method][setup, obstacles, error, train seed, scene]
success = {m: np.zeros((len(setups), len(clutter), len(errors), len(seeds), len(scenes))) for m in METHODS}
for r in rows:
    success[r["method"]][setups.index(r["setup"]), clutter.index(r["obstacles"]), errors.index(r["error"]),
                         seeds.index(r["train_seed"]), scenes.index(r["scene"])] = r["success"]


def interval(x, n=2000):
    """Mean and 95% bootstrap interval of x[train seed, scene], resampling both."""
    rng = np.random.default_rng(0)
    i, j = rng.integers(x.shape[0], size=(n, x.shape[0])), rng.integers(x.shape[1], size=(n, x.shape[1]))
    means = x[i[:, :, None], j[:, None, :]].mean((1, 2))
    return x.mean(), *np.percentile(means, [2.5, 97.5])


pct = lambda v: f"{100 * v[0]:.0f} ({100 * v[1]:.0f} to {100 * v[2]:.0f})"
lines = ["# Results", "", f"Success in %, with 95% bootstrap intervals over {len(seeds)} training seed(s) and {len(scenes)} unseen test scenes.", "",
         "| Training data | Obstacles | Off by | " + " | ".join(METHODS) + " | C minus B |", "|---|---|---|---|---|---|---|"]
for i, s in enumerate(setups):
    for j, n in enumerate(clutter):
        for k, e in enumerate(errors):
            x = {m: success[m][i, j, k] for m in METHODS}
            lines.append(f"| {s} | {n} | {100 * e:.0f} cm | " + " | ".join(pct(interval(x[m])) for m in METHODS) + f" | {pct(interval(x['C'] - x['B']))} |")
lines += ["", "## Averaged over all test conditions", "", "| Training data | " + " | ".join(METHODS) + " | C minus B |", "|---|---|---|---|---|"]
for i, s in enumerate(setups):
    x = {m: success[m][i].mean((0, 1)) for m in METHODS}
    lines.append(f"| {s} | " + " | ".join(pct(interval(x[m])) for m in METHODS) + f" | {pct(interval(x['C'] - x['B']))} |")
lines += ["", "## Failures", "", "| Method | Training data | Collided | Tipped the mug | Other |", "|---|---|---|---|---|"]
for m in METHODS:
    for s in setups:
        q = [r for r in rows if r["method"] == m and r["setup"] == s]
        c, t, ok = (np.mean([r[k] for r in q]) for k in ("collided", "tipped", "success"))
        lines.append(f"| {m} | {s} | {c:.0%} | {t:.0%} | {max(0, 1 - ok - c - t):.0%} |")
# --- the two papers' claims, measured here ------------------------------------------
sweep = [r for f in sorted(out.glob("sweep_*.json")) for r in json.loads(f.read_text())]
offs = sorted({r["error"] for r in sweep})
S = np.zeros((len(offs), len(seeds), len(scenes)))
for r in sweep:
    S[offs.index(r["error"]), seeds.index(r["train_seed"]), scenes.index(r["scene"])] = r["success"]
curve = S.mean((1, 2))
below = np.flatnonzero(curve < curve[0] / 2)
if len(below):  # first crossing, by straight-line interpolation
    k = below[0]
    halved = f"{100 * np.interp(curve[0] / 2, [curve[k], curve[k - 1]], [offs[k], offs[k - 1]]):.0f} cm"
else:
    halved = f"not reached by {100 * offs[-1]:.0f} cm"
lines += ["", "## Do two papers' claims hold here?", "", "### Mobi-pi (arXiv 2505.23692): parking error", "",
          "The policy trained near the parking spot, run without re-parking, 500 rooms, no obstacles.", "",
          "| Off by | " + " | ".join(f"{100 * e:.0f} cm" for e in offs) + " |", "|---" * (len(offs) + 1) + "|",
          "| Success | " + " | ".join(pct(interval(x)) for x in S) + " |", "",
          f"- Success halves at: **{halved}** (paper: 3 to 21 cm, depending on the task)"]
i, k5, k30 = setups.index("500 rooms"), offs.index(0.05), errors.index(0.3)
lines.append(f"- Re-parking from 30 cm off (B) minus not moving from 5 cm off: **{pct(interval(success['B'][i, 0, k30] - S[k5]))}** points (paper: about equal in four of five tasks)")
lines += ["", "### I3L (arXiv 2610.17748): 100 corrections against 100 extra demonstrations", "",
          "| Policy | Corrections minus demos, points | Expert seconds: corrections | demos |", "|---|---|---|---|"]
length = lambda pattern: sum(len(np.load(f)["x"]) for f in out.glob(pattern)) / 10 / len(seeds)
for m, kind in zip(METHODS, ("pick", "spot", "combined")):
    d = (success[m][setups.index("+corrections")] - success[m][setups.index("+demos")]).mean((0, 1))
    lines.append(f"| {m} | {pct(interval(d))} | {length(f'fix_{kind}_*.npz'):.0f} | {length(f'extra_{kind}_*.npz'):.0f} |")
lines.append("\nPaper: +35.6 points on average.")
(out / "results.md").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(len(clutter), len(setups), figsize=(2.7 * len(setups) + 0.6, 2.7 * len(clutter) + 0.9), sharex=True, sharey=True, squeeze=False)
for j, n in enumerate(clutter):
    for i, s in enumerate(setups):
        ax = axes[j, i]
        for m, (label, color) in METHODS.items():
            v = np.array([interval(success[m][i, j, k]) for k in range(len(errors))]) * 100
            x = 100 * np.array(errors)
            ax.fill_between(x, v[:, 1], v[:, 2], color=color, alpha=0.1, lw=0)
            ax.plot(x, v[:, 0], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label, clip_on=False, zorder=3)
        ax.set_ylim(0, 100)
        ax.set_xticks(100 * np.array(errors))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        if j == 0:
            ax.set_title(s, color=INK, fontsize=11)
        if i == 0:
            ax.set_ylabel(("Open room" if n == 0 else f"{n} obstacles") + "\nsuccess, %", color=MUTED)
        if j == len(clutter) - 1:
            ax.set_xlabel("starting error, cm", color=MUTED)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out / "results.png", dpi=160)
print("\n".join(lines))
