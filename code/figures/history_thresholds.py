"""Figure 5: budget thresholds of Theorem 12.7 as the persistence of private losses varies.

Two households, high-loss probability p = 1/2 at every date, discount factor beta = 1/4, persistence r in [0, 1].
With l = 1 - p + p r, m = (1 - p)(1 - r), a = l^2 and d = l m, Theorem 12.7 gives the lowest budget above two
low costs at which each layer can pass:
    b1(r) = (1 - beta a) / (1 - beta (a - d)),    b2(r) = 2p + 2(1 - p)(1 - beta)/(1 - beta r) = 1 + 3/(4 - r).
Below b1 only two low costs can pass; from b1 to b2 one high cost can pass and two high costs force closure;
from b2 on every profile can pass forever. Checked in exact rational arithmetic on the grid r = j/56:
b1(0) = 15/16, b1(1) = 1, b2(0) = 7/4, b2(1) = 2, b1 < b2, b2 increasing in r, b2(r) = 1 + 3/(4 - r),
and b2(4/7) = 15/8 (the dashed line meets b2 exactly at r = 4/7).

Run from the repository root:  python3 -I -B code/figures/history_thresholds.py
Writes paper/history_thresholds.pdf and prints the checked values.
"""
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3
matplotlib.rcParams["font.family"] = "DejaVu Sans"  # fixed font shipped with matplotlib
# The PDF is written without time stamps (CreationDate and Creator set to None), so reruns give the same bytes.
import matplotlib.pyplot as plt

P, BETA = Fr(1, 2), Fr(1, 4)


def b1(r, p=P, beta=BETA):
    l = 1 - p + p * r
    m = (1 - p) * (1 - r)
    a, d = l * l, l * m
    return (1 - beta * a) / (1 - beta * (a - d))


def b2(r, p=P, beta=BETA):
    return 2 * p + 2 * (1 - p) * (1 - beta) / (1 - beta * r)


def main(outdir):
    checks = []
    grid = [Fr(j, 56) for j in range(57)]
    v1 = [b1(r) for r in grid]
    v2 = [b2(r) for r in grid]
    checks.append(v1[0] == Fr(15, 16) and v1[-1] == 1 and v2[0] == Fr(7, 4) and v2[-1] == 2)
    checks.append(all(x < y for x, y in zip(v1, v2)))
    checks.append(all(v2[i] < v2[i + 1] for i in range(56)))
    jmin = min(range(57), key=lambda j: v1[j])
    print("b1 on the grid: smallest value %.6f at r = %s (b1 is not monotone near r = 0)" % (float(v1[jmin]), grid[jmin]))
    checks.append(all(b2(r) == 1 + 3 / (4 - r) for r in grid))
    checks.append(b2(Fr(4, 7)) == Fr(15, 8))
    print("b1(0) = %s, b1(1) = %s, b2(0) = %s, b2(1) = %s, b2(4/7) = %s"
          % (v1[0], v1[-1], v2[0], v2[-1], b2(Fr(4, 7))))
    for r in (Fr(0), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1)):
        print("r = %-4s b1 = %.6f  b2 = %.6f" % (r, float(b1(r)), float(b2(r))))

    rs = np.linspace(0, 1, 401)
    y1 = np.array([float(b1(Fr(x).limit_denominator(10 ** 9))) for x in rs])
    y2 = np.array([float(b2(Fr(x).limit_denominator(10 ** 9))) for x in rs])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ylo, yhi = 0.6, 2.2
    ax.fill_between(rs, ylo, y1, color="0.92", lw=0)
    ax.fill_between(rs, y2, yhi, color="0.80", lw=0)
    ax.plot(rs, y1, "-", color="0.0", lw=1.6)
    ax.plot(rs, y2, "-", color="0.0", lw=1.6)
    ax.axhline(15 / 8, color="0.3", lw=1.0, ls="--")
    ax.plot([4 / 7], [15 / 8], "o", ms=5, color="0.0")
    ax.annotate("$r = 4/7$", xy=(4 / 7, 15 / 8), xytext=(0.62, 1.66), fontsize=9,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.7))
    ax.text(0.03, 2.03, "All profiles can pass forever", fontsize=9.5, fontweight="bold")
    ax.text(0.03, 1.36, "One high cost can pass", fontsize=9.5, fontweight="bold")
    ax.text(0.03, 1.24, "Two high costs force closure", fontsize=9)
    ax.text(0.03, 0.72, "Only two low costs can pass", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.set_xlabel("Persistence of private losses ($r$)")
    ax.set_ylabel("Budget above two low costs ($b$)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "history_thresholds.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "Creator": None})
    print("wrote", path.replace(os.sep, "/"))
    print("checks (end values, order, b2 increasing, closed form of b2, crossing at 4/7):", all(checks), "(%d)" % len(checks))
    print("RESULT: PASS" if all(checks) else "RESULT: FAIL")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
