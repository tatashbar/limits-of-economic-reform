"""Figure 3: the exact worst-case share of gains with continuous private losses (Theorem 4.3).

Four voters (n = 4), one unit of credible capacity (K = 1), one common checking precision tau.
For a bound T on total loss with 0 < T < K put D = K - T and
    F(r) = n (1 - exp(-tau (r - D))) / tau - r      (n (r - D) - r at tau = 0)
on [D, K]. If F is positive somewhere on [D, K], let r0 be its first root there, R = min{K, (n - 1)/tau}
(R = K at tau = 0) and z(K) = (R/r0)^(n-1) exp(-tau (R - r0)); the worst-case share is 1/z(K).
Otherwise the share is one. Equivalently, the share is one exactly when K >= K*(T, tau), the threshold
of Section 4; for a common precision K* = T + n(1 - e^{-tau u})/tau - u with u = min{T, log(n)/tau}
(K* = nT without checks).
Floating point (bisection for r0). Checks: the share is one up to the kink where K*(T, tau) = K and
below one after it; the kinks are T = 1/4, log(2)/2, 1/2 + log(4)/6 and 3/4 + log(4)/12 for
tau = 0, 2, 6, 12; the no-check value at T = 0.85 is 1/125; the share falls in T, rises in tau and
tends to zero as T tends to K.

Run from the repository root:  python3 -I -B code/figures/minimax_share.py
Writes paper/minimax_share.pdf (the markers sit at the kinks) and prints the kinks and some plotted values.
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

N, K = 4, 1.0
TAUS = [0.0, 2.0, 6.0, 12.0]


def F(r, D, tau, n=N):
    if tau == 0:
        return n * (r - D) - r
    return n * (1 - math.exp(-tau * (r - D))) / tau - r


def share(T, tau, n=N, K=K):
    """Worst-case share 1/z(K) of Theorem 4.3 under a common precision tau, 0 < T < K."""
    D = K - T
    # F is concave with F(D) = -D < 0; its maximum on [D, K] is at r* = D + log(n)/tau (or K).
    rstar = K if tau == 0 else min(K, D + math.log(n) / tau)
    if F(rstar, D, tau, n) <= 0:
        return 1.0
    lo, hi = D, rstar
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid, D, tau, n) > 0:
            hi = mid
        else:
            lo = mid
    r0 = hi
    R = K if tau == 0 else min(K, (n - 1) / tau)
    R = max(R, r0)
    logz = (n - 1) * math.log(R / r0) - tau * (R - r0)
    return math.exp(-logz)


def kstar(T, tau, n=N):
    """Threshold K*(T, tau) of Section 4 for a common precision."""
    if tau == 0:
        return n * T
    u = min(T, math.log(n) / tau)
    return T + n * (1 - math.exp(-tau * u)) / tau - u


def kink(tau, n=N, K=K):
    """The T at which K*(T, tau) = K (bisection; K* is increasing in T)."""
    lo, hi = 0.0, K
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if kstar(mid, tau, n) < K:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main(outdir):
    checks = []
    kinks = {tau: kink(tau) for tau in TAUS}
    closed = {0.0: 0.25, 2.0: math.log(2) / 2, 6.0: 0.5 + math.log(4) / 6,
              12.0: 0.75 + math.log(4) / 12}
    for tau in TAUS:
        print("tau = %4.1f: kink at T = %.4f (closed form %.4f)" % (tau, kinks[tau], closed[tau]))
        checks.append(abs(kinks[tau] - closed[tau]) < 1e-9)
        checks.append(share(kinks[tau] - 1e-6, tau) == 1.0 and share(kinks[tau] + 1e-4, tau) < 1.0)
    v = share(0.85, 0.0)
    print("no checks, T = 0.85: share %.10f (1/125 = %.10f)" % (v, 1 / 125))
    checks.append(abs(v - 1 / 125) < 1e-12)
    grid = np.concatenate([np.linspace(0.0005, 0.999, 1200), [kinks[t] for t in TAUS]])
    grid = np.unique(grid)
    curves = {tau: np.array([share(T, tau) for T in grid]) for tau in TAUS}
    for tau in TAUS:
        y = curves[tau]
        checks.append(bool(np.all(np.diff(y) <= 1e-12)))   # falls in T
        checks.append(y[-1] < 0.01)                          # tends to zero as T -> K
    for a, b in zip(TAUS, TAUS[1:]):
        checks.append(bool(np.all(curves[b] >= curves[a] - 1e-12)))  # more precision never hurts
    for T in (0.3, 0.5, 0.7, 0.9):
        print("T = %.1f: " % T + ", ".join("tau=%g %.4f" % (tau, share(T, tau)) for tau in TAUS))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    styles = [("--", "o", "0.0", r"$\tau = 0$"), ("-", "s", "0.0", r"$\tau = 2$"),
              ("-.", "D", "0.45", r"$\tau = 6$"), (":", "^", "0.45", r"$\tau = 12$")]
    for tau, (ls, mk, col, lab) in zip(TAUS, styles):
        ax.plot(grid, curves[tau], ls=ls, color=col, lw=1.4)
        ax.plot([kinks[tau]], [1.0], mk, color=col, ms=4.5)   # the kink K*(T, tau) = K
    handles = [plt.Line2D([], [], ls=s[0], marker=s[1], color=s[2], ms=4.5, lw=1.4) for s in styles]
    ax.legend(handles, [s[3] for s in styles], loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4,
              frameon=False, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Maximum total loss in the prior support ($T$)")
    ax.set_ylabel("Gains retained")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "minimax_share.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "Creator": None})
    print("wrote", path.replace(os.sep, "/"))
    print("checks (kinks, 1/125, monotone in T and tau, limit zero):", all(checks), "(%d)" % len(checks))
    print("RESULT: PASS" if all(checks) else "RESULT: FAIL")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
