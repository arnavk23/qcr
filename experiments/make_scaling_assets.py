# This code is part of qcr.
#
# (C) Copyright Arnav Kapoor 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


"""Run-time scaling: database build time against database size, and optimiser time against circuit size, next to the
gate-count savings. Uses only recorded runs (no new timing):

  results/gdb_build.log, results/gdb_build_paper.log   per-depth cumulative build times of every database
  results/general/bench_v2.jsonl                       60-circuit hardware suite (Heron, ion)
  results/general/large_v1.jsonl                       large suite (14-100 qubits)

Product-formula circuits (nam/pf*) are left out, as everywhere in the paper.

Outputs: paper/figs/fig_scaling.{pdf,png}, paper/scaling_numbers.tex.
"""

import json
import re

import matplotlib.pyplot as plt
import numpy as np
from figstyle import INK, MUTED, PAPER_FIGS, W, legend_above, panel, save
from matplotlib.lines import Line2D

from common import RESULTS

EXT = PAPER_FIGS.parent
M = {}


def cmd(name, val):
    M[name] = val


# ------------------------------------------------------------------ databases
def db_curves():
    """{(device, window, notion): [(total classes, cumulative seconds, depth)]} from the build logs."""
    out = {}
    for log, tag in (("gdb_build.log", None), ("gdb_build_paper.log", "paper")):
        cur, seen = [], []
        for line in open(RESULTS / log):
            m = re.match(r"\s*DB\[(\w+),(\w+)\] depth (\d+): \+[\d,]+ \(total ([\d,]+)\) (\d+)s", line)
            if m:
                if int(m[3]) == 1:
                    cur = []  # a new build starts (gdb_build_paper.log has one aborted build without a summary line)
                cur.append((int(m[4].replace(",", "")), int(m[5]), int(m[3])))
                continue
            m = re.match(r"\('(\w+)', '(\w+)', '(\w+)'\) (\{.*\})", line)
            if m and cur:
                info = json.loads(m[4].replace("'", '"'))
                assert cur[-1][0] == info["size"], (line, cur[-1])
                cur[-1] = (cur[-1][0], info["seconds"], cur[-1][2])  # final line has the exact time
                seen.append(((m[1], m[2], m[3]), cur))
                cur = []
        for k, v in seen:
            out[k] = v
    return out


DB_STYLE = {  # key -> (colour, marker, label)
    ("heron", "line", "phase"): ("#2a78d6", "o", "Heron, exact"),
    ("heron", "line", "state"): ("#2a78d6", "s", "Heron, state-aware"),
    ("ion", "tri", "phase"): ("#eb6834", "o", "ion, exact"),
    ("ion", "tri", "state"): ("#eb6834", "s", "ion, state-aware"),
    ("ion_paper", "tri", "phase"): ("#1baf7a", "^", r"$\Gamma_{\rm ion}$, discrete bench."),
    ("ibm_paper", "tri", "phase"): ("#6250d6", "v", r"$\Gamma_{\rm ibm}$, discrete bench."),
}


# ------------------------------------------------------------------ optimiser
def opt_points():
    """Rows (suite, device, pipeline, input gates, output gates, seconds) for our optimiser."""
    pts = []
    for suite, f in (("hw", "bench_v2.jsonl"), ("large", "large_v1.jsonl")):
        for r in map(json.loads, open(RESULTS / "general" / f)):
            if "/pf" in r["name"]:  # product formulas (~1e-7 rad rotations) are excluded throughout the paper
                continue
            for pipe, src in (("ours_exact_cal", "qiskit_L1"), ("ours_exact_cal_fromL3", "qiskit_L3")):
                o, i = r.get(pipe), r.get(src)
                if not o or not i or "seconds" not in o or o.get("legal") is False:
                    continue
                pts.append((suite, r["device"], pipe, i["total"], o["total"], o["seconds"], int(r["n"])))
    return pts


def fit(x, y):
    """Least-squares power law y = a x^b on log-log axes; returns (a, b, r2)."""
    lx, ly = np.log(x), np.log(y)
    b, la = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (la + b * lx)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return float(np.exp(la)), float(b), float(r2)


def main():
    curves = db_curves()
    pts = opt_points()
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95), gridspec_kw=dict(wspace=0.42))

    # (a) database build time against size
    ax = axs[0]
    for k, (c, m, lbl) in DB_STYLE.items():
        if k not in curves:
            continue
        v = [(s, t) for s, t, d in curves[k] if t > 0]
        ax.plot(*zip(*v), color=c, marker=m, ms=2.8, lw=0.9, label=lbl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("database size (classes)")
    ax.set_ylabel("build time (s)")
    ax.grid(True, which="major")
    panel(ax, "a")
    # per-class build cost at the largest depth of each database
    big = {k: v[-1] for k, v in curves.items()}
    for k, (s, t, d) in big.items():
        nm = {"heron": "Heron", "ion": "Ion", "ion_paper": "IonPaper", "ibm_paper": "IbmPaper"}[k[0]]
        cmd(f"ScDb{nm}{k[2].capitalize()}Size", f"{s / 1e6:.1f}")
        cmd(f"ScDb{nm}{k[2].capitalize()}Min", f"{t / 60:.0f}")
        cmd(f"ScDb{nm}{k[2].capitalize()}Depth", d)
        cmd(f"ScDb{nm}{k[2].capitalize()}UsPerClass", f"{1e6 * t / s:.0f}")
    # growth of the build cost with depth: ratio of the last two depths, time and size
    for k in (("heron", "line", "phase"), ("ion", "tri", "phase")):
        (s1, t1, _), (s2, t2, _) = curves[k][-2], curves[k][-1]
        nm = "Heron" if k[0] == "heron" else "Ion"
        cmd(f"ScDb{nm}SizeGrowth", f"{s2 / s1:.1f}")
        cmd(f"ScDb{nm}TimeGrowth", f"{t2 / t1:.1f}")
    allfit = [(s, t) for k in DB_STYLE if k in curves for s, t, d in curves[k] if t >= 5]
    _, b, r2 = fit(*map(np.array, zip(*allfit)))
    cmd("ScDbSlope", f"{b:.2f}")
    cmd("ScDbSlopeRsq", f"{r2:.2f}")
    leg = legend_above(ax, ncol=1, pad=0.03)
    leg.set_visible(False)  # legend drawn once for the figure, below

    # (b) optimiser time against input size
    ax = axs[1]
    dev_style = {"heron": ("#2a78d6", "Heron"), "ion": ("#eb6834", "ion")}
    for dev, (c, lbl) in dev_style.items():
        for suite, mk_, fill in (("hw", "o", "none"), ("large", "D", c)):
            P = [p for p in pts if p[1] == dev and p[0] == suite and p[2] == "ours_exact_cal"]
            x, y = np.array([p[3] for p in P]), np.array([p[5] for p in P])
            ax.scatter(x, y, s=7, marker=mk_, facecolors=fill, edgecolors=c, linewidths=0.6)
        P = [p for p in pts if p[1] == dev and p[2] == "ours_exact_cal" and p[5] > 0]
        x, y = np.array([p[3] for p in P], float), np.array([p[5] for p in P], float)
        a, b, r2 = fit(x, y)
        xs = np.geomspace(x.min(), x.max(), 20)
        ax.plot(xs, a * xs**b, color=c, lw=0.9, ls="--")
        nm = "Heron" if dev == "heron" else "Ion"
        cmd(f"ScOpt{nm}Slope", f"{b:.2f}")
        cmd(f"ScOpt{nm}Rsq", f"{r2:.2f}")
        cmd(f"ScOpt{nm}N", len(P))
        cmd(f"ScOpt{nm}MaxGates", f"{int(x.max()):,}".replace(",", "{,}"))
        cmd(f"ScOpt{nm}MaxMin", f"{y.max() / 60:.0f}")
        cmd(f"ScOpt{nm}MsPerGate", f"{1e3 * np.median(y / x):.0f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("input gates (Qiskit L1)")
    ax.set_ylabel("optimiser time (s)")
    ax.grid(True, which="major")
    panel(ax, "b")

    # (c) gates removed against input size
    ax = axs[2]
    for dev, (c, lbl) in dev_style.items():
        for suite, mk_, fill in (("hw", "o", "none"), ("large", "D", c)):
            P = [p for p in pts if p[1] == dev and p[0] == suite and p[2] == "ours_exact_cal"]
            x = np.array([p[3] for p in P])
            y = np.array([100 * (1 - p[4] / p[3]) for p in P])
            ax.scatter(x, y, s=7, marker=mk_, facecolors=fill, edgecolors=c, linewidths=0.6)
        P = [p for p in pts if p[1] == dev and p[2] == "ours_exact_cal"]
        nm = "Heron" if dev == "heron" else "Ion"
        for suite in ("hw", "large"):
            Q = [p for p in P if p[0] == suite]
            cmd(f"ScSaved{nm}{suite.capitalize()}", f"{100 * (1 - sum(p[4] for p in Q) / sum(p[3] for p in Q)):.0f}\\%")
    ax.set_xscale("log")
    ax.set_xlabel("input gates (Qiskit L1)")
    ax.set_ylabel("gates removed (%)")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="major")
    panel(ax, "c")

    h_db = [Line2D([], [], color=c, marker=m, ms=2.8, lw=0.9, label=l) for k, (c, m, l) in DB_STYLE.items() if k in curves]
    h_opt = [
        Line2D([], [], color="#2a78d6", lw=0, marker="s", ms=4, label="Heron"),
        Line2D([], [], color="#eb6834", lw=0, marker="s", ms=4, label="ion"),
        Line2D([], [], color=MUTED, lw=0, marker="o", mfc="none", ms=3.5, label="60-circuit suite"),
        Line2D([], [], color=MUTED, lw=0, marker="D", ms=3, label="large suite"),
        Line2D([], [], color=INK, lw=0.9, ls="--", label="power-law fit"),
    ]
    fig.legend(handles=h_db, loc="upper left", bbox_to_anchor=(0.0, -0.07), ncol=2, title="(a) databases",
               title_fontsize=6.5, alignment="left")  # fmt: skip
    fig.legend(handles=h_opt, loc="upper left", bbox_to_anchor=(0.56, -0.07), ncol=2, title="(b), (c) optimiser",
               title_fontsize=6.5, alignment="left")  # fmt: skip
    save(fig, "fig_scaling", talk=True)

    hw = [p for p in pts if p[0] == "hw" and p[2] == "ours_exact_cal"]
    lg = [p for p in pts if p[0] == "large" and p[2] == "ours_exact_cal"]
    cmd("ScHwMaxGates", max(p[3] for p in hw))
    cmd("ScLargeMaxGates", f"{max(p[3] for p in lg):,}".replace(",", "{,}"))
    with open(EXT / "scaling_numbers.tex", "w") as fh:
        fh.write("% generated by experiments/make_scaling_assets.py -- do not edit\n")
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {EXT / 'scaling_numbers.tex'} ({len(M)} macros)")
    for k, v in M.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
