"""Figure 4: share of first-best gains in the two-voter economy as the budget per voter varies (Section 7).

Two voters, losses independent and uniform on [0, 1] before conditioning on S = c1 + c2 <= T = 1.3,
gain G = 3 (g = 1.5), budget per voter t, so K = 2t, for 0.65 <= t <= 1. With V(a) = Pr(S <= a) and
M(a) = E[S 1{S <= a}] for two independent uniforms:
  - optimal claims rule (Bayesian truth, Theorem 7.2): pass exactly when S <= z, where z is the largest
    z <= T with 2 M(z)/V(z) <= K; share (G V(z) - M(z)) / (G V(T) - M(T));
  - equal fixed offers (pay t to each voter on approval): gain before conditioning
    3 t^2 V(T/t) - t^3 M(T/t), divided by G V(T) - M(T);
  - binding grand coalition (Theorem 10.3): share zero for t below M(T)/V(T) = 1873/2265 and one from there on.
The values at t = 0.8 are checked exactly or to high precision: the fixed offers retain 2004/2461; the cutoff
is the root 1.240701519262... of 5z^3 - 21z^2 + 24z - 7 in (1, 1.3) and the claims rule retains
0.954375700242...; full adoption needs t >= 1873/2265 = 0.82693...
Floating point for the curves; fractions for 2004/2461 and 1873/2265.

Run from the repository root:  python3 -I -B code/figures/financing_frontier.py
Writes paper/financing_frontier.pdf and prints the marked values.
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

T, G = Fr(13, 10), Fr(3)


def V(a):
    """Pr(U1 + U2 <= a) for independent uniforms on [0, 1], 0 <= a <= 2 (exact for fractions)."""
    return a * a / 2 if a <= 1 else 1 - (2 - a) ** 2 / 2


def M(a):
    """E[(U1 + U2) 1{U1 + U2 <= a}], 0 <= a <= 2."""
    third = Fr(1, 3) if isinstance(a, Fr) else 1 / 3
    return a ** 3 * third if a <= 1 else a * a - a ** 3 * third - third


def total_gain():
    return G * V(T) - M(T)


def cutoff(t):
    """Largest z <= T with 2 M(z)/V(z) <= 2t (floating point bisection; mu = M/V is increasing)."""
    K = 2 * t
    Tf = float(T)
    if 2 * M(Tf) / V(Tf) <= K:
        return Tf
    lo, hi = 1e-9, Tf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 2 * M(mid) / V(mid) <= K:
            lo = mid
        else:
            hi = mid
    return lo


def claims_share(t):
    z = cutoff(t)
    return (float(G) * V(z) - M(z)) / float(total_gain())


def fixed_share(t):
    a = float(T) / t
    return (3 * t * t * V(a) - t ** 3 * M(a)) / float(total_gain())


def main(outdir):
    checks = []
    tstar = M(T) / V(T)
    print("full-adoption budget per voter M(T)/V(T) =", tstar, "= %.6f" % float(tstar))
    checks.append(tstar == Fr(1873, 2265))
    t8 = Fr(4, 5)
    fx = (3 * t8 ** 2 * V(T / t8) - t8 ** 3 * M(T / t8)) / total_gain()
    print("equal fixed offers at t = 0.8:", fx, "= %.6f" % float(fx))
    checks.append(fx == Fr(2004, 2461))
    checks.append(total_gain() == Fr(2461, 1500))
    z8 = cutoff(0.8)
    cub = 5 * z8 ** 3 - 21 * z8 ** 2 + 24 * z8 - 7
    print("cutoff at t = 0.8: z = %.12f (cubic residual %.1e)" % (z8, cub))
    checks.append(abs(z8 - 1.240701519262) < 1e-11 and abs(cub) < 1e-12)
    r8 = claims_share(0.8)
    print("claims rule at t = 0.8: share %.12f" % r8)
    checks.append(abs(r8 - 0.954375700242) < 1e-11)
    print("passage probability at t = 0.8: %.12f" % (V(z8) / float(V(T))))
    checks.append(abs(V(z8) / float(V(T)) - 0.942692594138) < 1e-11)
    print("claims rule at t = 0.65: share %.6f (cutoff %.6f); fixed offers %.6f"
          % (claims_share(0.65), cutoff(0.65), fixed_share(0.65)))
    ts = np.linspace(0.65, 1.0, 701)
    yc = np.array([claims_share(t) for t in ts])
    yf = np.array([fixed_share(t) for t in ts])
    checks.append(bool(np.all(np.diff(yc) >= -1e-12) and np.all(np.diff(yf) >= -1e-12)))
    checks.append(bool(np.all(yc >= yf - 1e-12)))                    # the claims rule does at least as well
    checks.append(bool(np.all(yc[ts >= float(tstar)] > 1 - 1e-12)))  # full adoption from t*
    checks.append(abs(yf[-1] - 1) < 1e-12)                            # fixed offers adopt fully at t = 1

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(ts, yc, "-", color="0.0", lw=1.8)
    ax.plot(ts, yf, "-.", color="0.45", lw=1.4)
    lo = ts[ts < float(tstar)]
    hi = ts[ts >= float(tstar)]
    ax.plot(lo, np.zeros_like(lo), "--", color="0.0", lw=1.2)
    ax.plot([float(tstar)] * 2, [0, 1], "--", color="0.0", lw=1.0)
    ax.plot(np.concatenate([[float(tstar)], hi]), np.ones(len(hi) + 1), "--", color="0.0", lw=1.2)
    ax.plot([float(tstar)], [0], "o", ms=5, mfc="white", mec="0.0")
    ax.plot([float(tstar)], [1], "o", ms=5, color="0.0")
    ax.plot([0.8], [r8], "o", ms=5, color="0.0")
    ax.annotate("%.2f%%" % (100 * r8), xy=(0.8, r8), xytext=(0.725, 0.97), fontsize=9,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.7))
    ax.text(float(tstar) + 0.008, 0.45, "Full agreement threshold\n%.5f per voter" % float(tstar), fontsize=9)
    ax.set_xlim(0.65, 1.0)
    ax.set_ylim(-0.04, 1.07)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Budget per voter ($t$)")
    ax.set_ylabel("Share of first-best gains")
    handles = [plt.Line2D([], [], ls="-", color="0.0", lw=1.8), plt.Line2D([], [], ls="-.", color="0.45", lw=1.4),
               plt.Line2D([], [], ls="--", color="0.0", lw=1.2)]
    ax.legend(handles, ["Optimal claims rule", "Equal fixed offers", "Binding grand coalition"],
              loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "financing_frontier.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "Creator": None})
    print("wrote", path.replace(os.sep, "/"))
    print("checks (1873/2265, 2004/2461, 2461/1500, cutoff, 0.954375700242, passage, monotone, order, full adoption):",
          all(checks), "(%d)" % len(checks))
    print("RESULT: PASS" if all(checks) else "RESULT: FAIL")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
