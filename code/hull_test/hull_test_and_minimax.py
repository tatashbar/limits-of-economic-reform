"""Section 2: the hull test of Theorem 2.4 and the minimax formula of Theorem 2.5, on random finite instances.

Theorem 2.4 (exact rational arithmetic): three voters with two types each, random upward-closed winning families,
random outcome menus with utilities of either sign and random test probabilities. For arbitrary mechanisms the
best deviation payoff is at least a * D (necessity); for canonical mechanisms built from labelled generators it is
at most a * D (sufficiency), so the hull inequality implies ex post truth.
Theorem 2.5: the minimax equality on random polytopes (two linear programs, floating point, scipy HiGHS) and the
mixing rule behind the convexity of the set of normalized priors (exact).
Needs numpy, scipy. About 15 seconds.

Runs from the repository root with python3 -I -B code/hull_test/hull_test_and_minimax.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
import itertools, random
import numpy as np
from scipy.optimize import linprog


def part_hull_test():
    """Theorems 2.4 and 2.5 on random finite instances.

    Theorem 2.4.  Three voters, two types each, a random upward-closed winning family
    (the grand coalition wins, the empty set loses), random finite outcome menus with
    random rational utilities u_i(t, o) of either sign, random pass probabilities
    a_i(t, s) with a_i(t, t) = 1.  Exact rational arithmetic.
     (N) Necessity: for an ARBITRARY mechanism (a lottery over outcomes at each report
         profile, some of them rejected under sincere voting), record at each profile
         the point of H_theta built from the ACTUAL yes set.  Check that the best
         deviation payoff (test, then the best ballot against sincere truthful others)
         is >= a * D (so any truthful mechanism satisfies the hull inequality).
     (S) Sufficiency: for a CANONICAL mechanism (a lottery over labelled generators
         (A, o) with A winning and u_j(theta_j, o) >= 0 for j in A, or cancellation)
         check that the best deviation payoff is <= a * D.  Hence the hull inequality implies ex post
         truthfulness.  We also count how often the hull inequality holds and how often the gap is
         strict (extra yes votes removing a block).
    Theorem 2.5.  Random polytopes V (containing 0, below h) and random polytopes of
    priors: min_d max_v d.v equals max_v min_d d.v (two LPs, floating point), and the
    mixing rule used for convexity of D is checked exactly.
    """

    random.seed(11)
    ok = True
    N = 3
    voters = range(N)
    subsets = [frozenset(s) for k in range(N + 1) for s in itertools.combinations(voters, k)]


    def random_family():
        while True:
            gens = [frozenset(random.sample(range(N), random.randint(1, N))) for _ in range(random.randint(1, 3))]
            fam = {s for s in subsets if any(g <= s for g in gens)}
            if frozenset() not in fam and frozenset(voters) in fam:
                return fam


    def instance():
        fam = random_family()
        nO = random.randint(2, 4)
        u = {(i, t, o): Fr(random.randint(-6, 8), 4) for i in voters for t in (0, 1) for o in range(nO)}
        a = {(i, t, s): (Fr(1) if t == s else Fr(random.randint(0, 4), 4)) for i in voters for t in (0, 1) for s in (0, 1)}
        return fam, nO, u, a


    def best_deviation(fam, u, a, mech, theta, i, s):
        """Deviation payoff of voter i with true type theta[i] reporting s; others truthful and sincere."""
        rep = list(theta); rep[i] = s; rep = tuple(rep)
        tot = Fr(0)
        for prob, o in mech[rep]:
            if o is None:
                continue
            others = {j for j in voters if j != i and u[(j, theta[j], o)] >= 0}
            val_no = u[(i, theta[i], o)] if frozenset(others) in fam else Fr(0)
            val_yes = u[(i, theta[i], o)] if frozenset(others | {i}) in fam else Fr(0)
            tot += prob * max(val_no, val_yes)
        return a[(i, theta[i], s)] * tot


    def point(fam, u, lottery, prof, labels):
        """(U_i, D_{i t}) at report profile prof; labels: list of (prob, o, A)."""
        U = {i: Fr(0) for i in voters}
        Dd = {(i, t): Fr(0) for i in voters for t in (0, 1)}
        for prob, o, A in labels:
            for i in voters:
                U[i] += prob * u[(i, prof[i], o)]
                dec = frozenset(A - {i}) not in fam
                for t in (0, 1):
                    val = u[(i, t, o)]
                    Dd[(i, t)] += prob * (max(val, Fr(0)) if dec else val)
        return U, Dd


    profiles = list(itertools.product((0, 1), repeat=N))
    nN = nS = n6 = nstrict = 0
    for trial in range(300):
        fam, nO, u, a = instance()
        # (N) arbitrary mechanism
        mech = {}
        for prof in profiles:
            ws = [random.randint(0, 3) for _ in range(nO + 1)]
            if sum(ws) == 0:
                ws[0] = 1
            tot = sum(ws)
            mech[prof] = [(Fr(ws[k], tot), (None if k == nO else k)) for k in range(nO + 1)]
        pts = {}
        for prof in profiles:
            labels = []
            for prob, o in mech[prof]:
                if o is None or prob == 0:
                    continue
                Y = frozenset(j for j in voters if u[(j, prof[j], o)] >= 0)
                if Y in fam:
                    labels.append((prob, o, Y))
            pts[prof] = point(fam, u, mech, prof, labels)
        for theta in profiles:
            for i in voters:
                s = 1 - theta[i]
                rep = list(theta); rep[i] = s; rep = tuple(rep)
                dev = best_deviation(fam, u, a, mech, theta, i, s)
                aD = a[(i, theta[i], s)] * pts[rep][1][(i, theta[i])]
                ok &= dev >= aD
                nN += 1
        # (S) canonical mechanism
        canon = {}
        cpts = {}
        for prof in profiles:
            gens = [(o, A) for o in range(nO) for A in fam if all(u[(j, prof[j], o)] >= 0 for j in A)]
            labels = []
            if gens:
                ws = [random.randint(0, 3) for _ in gens] + [random.randint(0, 2)]
                if sum(ws) == 0:
                    ws[-1] = 1
                tot = sum(ws)
                labels = [(Fr(ws[k], tot), gens[k][0], gens[k][1]) for k in range(len(gens)) if ws[k] > 0]
            canon[prof] = [(p, o) for p, o, A in labels]
            cpts[prof] = point(fam, u, None, prof, labels)
            # truthful payoff equals U (labelled supporters approve, so the outcome passes)
            for i in voters:
                tp = sum(p * u[(i, prof[i], o)] for p, o, A in labels)
                ok &= tp == cpts[prof][0][i]
                for p, o, A in labels:
                    Y = frozenset(j for j in voters if u[(j, prof[j], o)] >= 0)
                    ok &= A <= Y and Y in fam
        all6 = True
        for theta in profiles:
            for i in voters:
                s = 1 - theta[i]
                rep = list(theta); rep[i] = s; rep = tuple(rep)
                dev = best_deviation(fam, u, a, canon, theta, i, s)
                aD = a[(i, theta[i], s)] * cpts[rep][1][(i, theta[i])]
                ok &= dev <= aD
                nstrict += dev < aD
                nS += 1
                all6 &= cpts[theta][0][i] >= aD
        n6 += all6
    print(f"Theorem 2.4 (N): {nN} deviation comparisons, deviation >= a*D in all")
    print(f"Theorem 2.4 (S): {nS} deviation comparisons, deviation <= a*D in all ({nstrict} strict);"
          f" the hull inequality held for {n6} of 300 canonical mechanisms, each therefore truthful")

    # Theorem 2.5
    for trial in range(200):
        k = random.randint(2, 5)
        h = np.array([random.uniform(0, 3) for _ in range(k)])
        Vpts = [np.zeros(k)] + [np.minimum(h, np.array([random.uniform(-3, 3) for _ in range(k)])) for _ in range(random.randint(1, 6))]
        Ppts = []
        for _ in range(random.randint(1, 4)):
            p = np.array([random.random() for _ in range(k)]); p /= p.sum()
            Ppts.append(p)
        if min(p @ h for p in Ppts) < 0.05:
            continue
        Dpts = [p / (p @ h) for p in Ppts]
        m, q = len(Vpts), len(Dpts)
        # max_v min_d : variables alpha (m), s ; maximize s ; s <= d_k . sum alpha_j V_j
        M = np.array([[d @ V for V in Vpts] for d in Dpts])   # q x m
        c = np.zeros(m + 1); c[-1] = -1
        A = np.hstack([-M, np.ones((q, 1))])
        r1 = linprog(c, A_ub=A, b_ub=np.zeros(q), A_eq=np.hstack([np.ones((1, m)), np.zeros((1, 1))]), b_eq=[1],
                     bounds=[(0, None)] * m + [(None, None)], method='highs')
        # min_d max_v : variables beta (q), t ; minimize t ; t >= sum beta_k d_k . V_j
        c2 = np.zeros(q + 1); c2[-1] = 1
        A2 = np.hstack([M.T, -np.ones((m, 1))])
        r2 = linprog(c2, A_ub=A2, b_ub=np.zeros(m), A_eq=np.hstack([np.ones((1, q)), np.zeros((1, 1))]), b_eq=[1],
                     bounds=[(0, None)] * q + [(None, None)], method='highs')
        ok &= abs(-r1.fun - r2.fun) < 1e-9 and -1e-9 <= r2.fun <= 1 + 1e-9
    print("Theorem 2.5: min-max equals max-min and lies in [0, 1] on random instances")
    # exact mixing rule: lambda P1/a1 + (1-lambda) P2/a2 = P/(P.h) with P = mu P1 + (1-mu) P2
    for _ in range(500):
        k = random.randint(2, 5)
        h = [Fr(random.randint(0, 9), 3) for _ in range(k)]
        P1 = [Fr(random.randint(0, 9)) for _ in range(k)]; P2 = [Fr(random.randint(0, 9)) for _ in range(k)]
        if sum(P1) == 0 or sum(P2) == 0:
            continue
        P1 = [x / sum(P1) for x in P1]; P2 = [x / sum(P2) for x in P2]
        a1 = sum(x * y for x, y in zip(P1, h)); a2 = sum(x * y for x, y in zip(P2, h))
        if a1 == 0 or a2 == 0:
            continue
        lam = Fr(random.randint(0, 10), 10)
        mu = (lam / a1) / (lam / a1 + (1 - lam) / a2)
        P = [mu * x + (1 - mu) * y for x, y in zip(P1, P2)]
        Ph = sum(x * y for x, y in zip(P, h))
        ok &= all(lam * x / a1 + (1 - lam) * y / a2 == z / Ph for x, y, z in zip(P1, P2, P))
    print("Theorem 2.5: mixing rule for convexity of D verified exactly")
    return bool(ok)


PARTS = [
    ('Theorems 2.4 and 2.5', part_hull_test),
]


def main():
    results = []
    for title, part in PARTS:
        print()
        print("=== " + title)
        good = bool(part())
        print("part %s: %s" % ("PASS" if good else "FAIL", title))
        results.append(good)
    print()
    print("RESULT: PASS" if all(results) else "RESULT: FAIL")


if __name__ == "__main__":
    main()
