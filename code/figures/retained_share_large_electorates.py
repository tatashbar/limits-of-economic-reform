"""Figure 1: share of gains retained, from equation (9), as the electorate grows.

Growing economy of Section 8: n private veto
voters with low loss 1 and increment d = 1, one beneficiary gaining 3 per
district (G = 3n), no public chamber (C0 = 0), credible capacity
K = (1 + beta) n, so b = (K - C0 - n)/d = beta * n and g_k = 2n - k.
Retained share = sum_k B_k g_k X_k / sum_k B_k g_k with the recursion of
Theorem 5 and B_k = Binomial(n, p).
Floating point (numpy), log-space binomial weights. p = 1/4, beta = 1/2.

Run from the repository root:  python3 -I -B code/figures/retained_share_large_electorates.py
Writes paper/retained_share.pdf (the figure of Appendix C) and prints the values at the marked points.
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3
matplotlib.rcParams["font.family"] = "DejaVu Sans"  # fixed font shipped with matplotlib
# The PDF is written without time stamps (CreationDate and Creator set to None), so reruns give the same bytes.
import matplotlib.pyplot as plt

P, BETA = 0.25, 0.5
A_VALUES = [(1 / 5, "$a = 1/5$"), (1 / 3, "$a = 1/3$"), (2 / 5, "$a = 2/5$"), (1.0, "$a = 1$")]
MARKED = [20, 100, 500, 2000, 10000, 50000]


def retained_share(n, a, p=P, beta=BETA):
    b = beta * n
    k = np.arange(n + 1)
    logB = (np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in k])
            + k * math.log(p) + (n - k) * math.log(1 - p))
    g = 2.0 * n - k
    logX = np.full(n + 1, -np.inf)
    if b >= 0:
        logX[0] = 0.0
    for j in range(n):  # X_{j+1} from X_j
        if j + 1 > b or logX[j] == -np.inf:
            logX[j + 1] = -np.inf
        elif a == 0:
            logX[j + 1] = 0.0
        else:
            logX[j + 1] = logX[j] + min(0.0, math.log((b - j) / (a * (n - j))))
    m = logB.max()
    w = np.exp(logB - m) * g
    return float((w * np.exp(logX)).sum() / w.sum())


def limit_at_critical(p=P, beta=BETA):
    return 0.5 * (1 + math.sqrt((beta - p) / (beta * (1 - p))))


def main(outdir):
    grid = sorted(set(int(round(v)) for v in np.logspace(math.log10(20), math.log10(50000), 70)) | set(MARKED))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = [("-", "o", "0.0"), ("--", "s", "0.0"), ("-.", "D", "0.45"), (":", "^", "0.45")]
    marked = {}
    for (a, label), (ls, mk, col) in zip(A_VALUES, styles):
        ys = [retained_share(n, a) for n in grid]
        ax.plot(grid, ys, ls, color=col, lw=1.3)
        ym = [retained_share(n, a) for n in MARKED]
        ax.plot(MARKED, ym, mk, color=col, ms=4.5, ls=ls, lw=0, label=label)
        ax.plot([], [], ls=ls, marker=mk, color=col)  # keep legend consistent
        marked[a] = ym
        print("a = %.4f:" % a, ", ".join("n=%d %.4f" % (n, y) for n, y in zip(MARKED, ym)))
    lim = limit_at_critical()
    ax.axhline(lim, color="0.6", lw=0.8, ls=(0, (1, 2)))
    print("limit at a = 1/3 from (13): %.6f" % lim)
    ax.set_xscale("log")
    ax.set_xticks(MARKED)
    ax.set_xticklabels(["20", "100", "500", "2,000", "10,000", "50,000"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Private voters (log scale)")
    ax.set_ylabel("Gains retained")
    handles = [plt.Line2D([], [], ls=s[0], marker=s[1], color=s[2], ms=4.5) for s in styles]
    ax.legend(handles, [lab for _, lab in A_VALUES], loc="upper center", bbox_to_anchor=(0.5, 1.16),
              ncol=4, frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "retained_share.pdf"), metadata={"CreationDate": None, "Creator": None})
    print("wrote", os.path.join(outdir, "retained_share.pdf").replace(os.sep, "/"))
    m13 = marked[1 / 3]
    checks = [
        all(m13[i] > m13[i + 1] > lim for i in range(len(m13) - 1)),   # a = a_*: decreasing towards the limit (13)
        marked[1 / 5][-1] > 0.9999,                                     # a < a_*: tends to one
        marked[2 / 5][-1] < 1e-3 and marked[1.0][-1] < 1e-3,            # a > a_*: tends to zero
    ]
    print("checks (a=1/3 decreasing to the limit; a=1/5 near one; a=2/5 and a=1 near zero):", checks)
    print("RESULT: PASS" if all(checks) else "RESULT: FAIL")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
