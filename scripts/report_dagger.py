"""Tables and figure for the follow-up on tipped mugs: python -m scripts.report_dagger OUT_DIR"""
import json
import sys
from pathlib import Path

import kiwi  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kiwi.learn import load

out = Path(sys.argv[1])
rows = [r for f in sorted(out.glob("test_*.json")) for r in json.loads(f.read_text())]
DATA, HORIZONS = ["base", "more demos", "DAgger"], [1, 4]
seeds, scenes = sorted({r["train_seed"] for r in rows}), sorted({r["scene"] for r in rows})


def table(key):
    """{(data, horizon): mean over conditions, as [train seed, scene]}"""
    t = {(d, h): np.zeros((len(seeds), len(scenes))) for d in DATA for h in HORIZONS}
    conditions = len({(r["obstacles"], r["error"]) for r in rows})
    for r in rows:
        d, h = r["setup"].removesuffix(" at a time").rsplit(", ", 1)
        t[d, int(h)][seeds.index(r["train_seed"]), scenes.index(r["scene"])] += r[key] / conditions
    return t


def interval(x, n=2000):
    """Mean and 95% bootstrap interval of x[train seed, scene], resampling both, in %."""
    rng = np.random.default_rng(0)
    i, j = rng.integers(x.shape[0], size=(n, x.shape[0])), rng.integers(x.shape[1], size=(n, x.shape[1]))
    return 100 * np.array([x.mean(), *np.percentile(x[i[:, :, None], j[:, None, :]].mean((1, 2)), [2.5, 97.5])])


text = lambda v: f"{v[0]:.0f} ({v[1]:.0f} to {v[2]:.0f})"
won, tipped, hit = table("success"), table("tipped"), table("collided")
lines = ["# Follow-up: why does the combined policy tip the mug?", "",
         f"In %, averaged over six test conditions, with 95% bootstrap intervals over {len(seeds)} training seed(s) and {len(scenes)} unseen scenes.", "",
         "| Training data | Actions at a time | Success | Tipped the mug | Collided |", "|---|---|---|---|---|"]
lines += [f"| {d} | {h} | {text(interval(won[d, h]))} | {text(interval(tipped[d, h]))} | {hit[d, h].mean():.1%} |" for d in DATA for h in HORIZONS]
lines += ["", "## Differences, in points", "", "| Comparison | Success | Tipped the mug |", "|---|---|---|"]
for label, a, b in [("DAgger minus more demos, 1 at a time", ("DAgger", 1), ("more demos", 1)),
                    ("DAgger minus more demos, 4 at a time", ("DAgger", 4), ("more demos", 4)),
                    ("4 minus 1 at a time, more demos", ("more demos", 4), ("more demos", 1)),
                    ("4 minus 1 at a time, DAgger", ("DAgger", 4), ("DAgger", 1))]:
    lines.append(f"| {label} | {text(interval(won[a] - won[b]))} | {text(interval(tipped[a] - tipped[b]))} |")
lines += ["", "## Does the policy drift into states the demonstrations never showed?", "",
          "Error of the base policy against the expert (root mean square, actions run from -1 to 1), on states it was not trained on.", "",
          "| Actions at a time | Seed | States the expert reaches | States the policy reaches |", "|---|---|---|---|"]
for h in HORIZONS:
    for s in seeds:
        net, errors = load(str(out / f"policy_base,_{h}_at_a_time_combined_{s}.npz")), []
        for name in (f"extra_{h}_{s}", f"dagger_{h}_{s}_0"):
            f = np.load(out / f"{name}.npz")
            errors.append(np.sqrt(np.mean((np.clip(net(f["x"]), -1, 1) - f["y"]) ** 2)))
        lines.append(f"| {h} | {s} | {errors[0]:.3f} | {errors[1]:.3f} |")
(out / "results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, t, title in zip(axes, (won, tipped), ("Success, %", "Tipped the mug, %")):
    for h, colour, shift in zip(HORIZONS, ("#257de0", "#f47230"), (-0.08, 0.08)):
        v = np.array([interval(t[d, h]) for d in DATA])
        ax.errorbar(np.arange(3) + shift, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=8, lw=2, color=colour,
                    label=f"{h} action{'s' * (h > 1)} at a time")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(3), DATA)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
axes[0].legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(out / "results.png", dpi=160)
