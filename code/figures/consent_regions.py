"""Figure 1: which loss pairs pass in the two-voter economy under the two optimal rules.

Two voters, losses independent and uniform on [0, 1] before conditioning on c1 + c2 <= T = 1.3, gain G = 3,
budget K = 1.6 (0.8 per voter). Left: the rule that is truthful at every profile offers 0.8 to each voter, so a
pair passes when both losses are at most 0.8 (and the pair is in the support). Right: the optimal rule under
Bayesian truth (Theorem 7.2) passes exactly when c1 + c2 <= z, where z = 1.240701519262... is the root of
5z^3 - 21z^2 + 24z - 7 in (1, 1.3). Points A = (0.10, 0.90) and B = (0.63, 0.64).
Checks (exact rational arithmetic except where stated): the support has area 0.755; the fixed rule passes on
area 0.595, a share 0.595/0.755 = 78.81%; weighting each point by 3 - c1 - c2, the support has weight
2461/1500 and the fixed rule retains (0.8^2 (3 - 0.8) - 0.045 (3 - 1.4)) / (2461/1500) = 2004/2461 = 81.43%;
the cutoff z lies in the stated bracket (bisection in fractions); under the Bayesian rule 94.27% of the pairs pass
and 95.44% of the gains are retained (floating point from the bracket); A fails the fixed rule and passes the
Bayesian rule; B passes the fixed rule and fails the Bayesian rule.

Run from the repository root:  python3 -I -B code/figures/consent_regions.py
Writes paper/consent_regions.pdf and prints the checked values.
"""
import os
import sys
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3
matplotlib.rcParams["font.family"] = "DejaVu Sans"  # fixed font shipped with matplotlib
matplotlib.rcParams["hatch.linewidth"] = 0.5
# The PDF is written without time stamps (CreationDate and Creator set to None), so reruns give the same bytes.
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

T, G, OFFER = Fr(13, 10), Fr(3), Fr(4, 5)
A_PT, B_PT = (Fr(1, 10), Fr(9, 10)), (Fr(63, 100), Fr(64, 100))


def V(a):
    return a * a / 2 if a <= 1 else 1 - (2 - a) ** 2 / 2


def M(a):
    return a ** 3 / 3 if a <= 1 else a * a - a ** 3 / 3 - Fr(1, 3)


def cubic(z):
    return 5 * z ** 3 - 21 * z ** 2 + 24 * z - 7


def main(outdir):
    checks = []
    area = V(T)
    checks.append(area == Fr(755, 1000))
    # fixed offers: square [0, 0.8]^2 minus the triangle above c1 + c2 = 1.3 (legs 0.3)
    fixed_area = OFFER ** 2 - (2 * OFFER - T) ** 2 / 2
    checks.append(fixed_area == Fr(595, 1000))
    pas = fixed_area / area
    print("support area %s, fixed rule area %s, passage %s = %.4f" % (area, fixed_area, pas, float(pas)))
    checks.append(round(100 * float(pas), 2) == 78.81)
    support_weight = G * V(T) - M(T)
    checks.append(support_weight == Fr(2461, 1500))
    tri = (2 * OFFER - T) ** 2 / 2                   # the excluded triangle, area 0.045
    # weight 3 - c1 - c2 over the triangle: its centroid has c1 + c2 = 1.3 + (1.6 - 1.3)/3 = 1.4
    fixed_weight = OFFER ** 2 * (G - OFFER) - tri * (G - Fr(14, 10))
    checks.append(tri == Fr(45, 1000))
    share = fixed_weight / support_weight
    print("fixed rule retains %s = %.4f" % (share, float(share)))
    checks.append(share == Fr(2004, 2461) and round(100 * float(share), 2) == 81.43)
    # cutoff of the Bayesian rule by exact bisection on the cubic (sign change on [1, 13/10])
    lo, hi = Fr(1), T
    checks.append(cubic(lo) > 0 > cubic(hi))
    for _ in range(45):
        mid = (lo + hi) / 2
        if cubic(mid) > 0:
            lo = mid
        else:
            hi = mid
    print("cutoff z in [%.13f, %.13f]" % (float(lo), float(hi)))
    checks.append(lo <= Fr(1240701519262, 10 ** 12) + Fr(1, 10 ** 12) and hi >= Fr(1240701519262, 10 ** 12) - Fr(1, 10 ** 12))
    # budget binds at the cutoff: 2 E[S | S <= z] = K = 1.6, which is the cubic (checked symbolically by expansion)
    z = float(lo)
    bayes_pass = V(z) / float(area)
    bayes_share = (3 * V(z) - (z * z - z ** 3 / 3 - 1 / 3)) / float(support_weight)
    print("Bayesian rule: passage %.6f, share %.6f" % (bayes_pass, bayes_share))
    checks.append(round(100 * bayes_pass, 2) == 94.27 and round(100 * bayes_share, 2) == 95.44)
    for name, (c1, c2) in (("A", A_PT), ("B", B_PT)):
        fixed_ok = c1 <= OFFER and c2 <= OFFER and c1 + c2 <= T
        bayes_ok = c1 + c2 < lo
        print("%s = (%s, %s): fixed rule %s, Bayesian rule %s" % (name, float(c1), float(c2),
              "passes" if fixed_ok else "rejects", "passes" if bayes_ok else "rejects"))
        checks.append(fixed_ok == (name == "B") and bayes_ok == (name == "A"))

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.5))
    t, o, zf = float(T), float(OFFER), z
    passed_col, rejected_col = "0.68", "0.93"
    for ax, title, fixed in ((axes[0], "Truth at every profile", True), (axes[1], "Bayesian truth", False)):
        ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, facecolor="white",
                             edgecolor="0.55", hatch="////", lw=0))
        ax.add_patch(Polygon([(0, 0), (1, 0), (1, t - 1), (t - 1, 1), (0, 1)], closed=True,
                             facecolor=rejected_col, lw=0))
        if fixed:
            region = [(0, 0), (o, 0), (o, t - o), (t - o, o), (0, o)]
            ax.add_patch(Polygon(region, closed=True, facecolor=passed_col, lw=0))
            ax.plot([o, o, t - o, 0], [0, t - o, o, o], "-", color="0.0", lw=1.5)
            ax.text(o, -0.025, "0.8", ha="center", va="top", fontsize=8)
            ax.text(-0.025, o, "0.8", ha="right", va="center", fontsize=8)
        else:
            region = [(0, 0), (1, 0), (1, zf - 1), (zf - 1, 1), (0, 1)]
            ax.add_patch(Polygon(region, closed=True, facecolor=passed_col, lw=0))
            ax.plot([zf - 1, 1], [1, zf - 1], "-", color="0.0", lw=1.5)
        ax.plot([t - 1, 1], [1, t - 1], "--", color="0.2", lw=1.0)
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], "-", color="0.0", lw=0.8)
        for name, (c1, c2), dx, dy in (("A", A_PT, 0.03, 0.0), ("B", B_PT, 0.03, 0.05)):
            ax.plot([float(c1)], [float(c2)], "o", ms=4, color="0.0")
            ax.text(float(c1) + dx, float(c2) + dy, name, fontsize=8.5, fontweight="bold", va="center")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("Voter 1's loss", fontsize=9)
        ax.set_ylabel("Voter 2's loss", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [Polygon([(0, 0)], facecolor=passed_col, edgecolor="none"),
               Polygon([(0, 0)], facecolor=rejected_col, edgecolor="none"),
               Polygon([(0, 0)], facecolor="white", edgecolor="0.55", hatch="////", lw=0)]
    fig.legend(handles, ["Passed", "Rejected", "Outside the support"], loc="lower center", ncol=3,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "consent_regions.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "Creator": None})
    print("wrote", path.replace(os.sep, "/"))
    print("checks (areas, 78.81%, 2461/1500, 0.045, 2004/2461, cutoff bracket, 94.27% and 95.44%, points A and B):",
          all(checks), "(%d)" % len(checks))
    print("RESULT: PASS" if all(checks) else "RESULT: FAIL")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
