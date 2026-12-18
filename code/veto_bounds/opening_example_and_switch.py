"""Exact checks of three statements of the material of version 1.0 whose wording changed in version 2.0: the fourth row of the
three-voter table of the introduction (the layer inequalities 3 x1 <= 2 x0 and 2 x2 <= x1 and the recursion of
Theorem 3.2), the overstatement 13/8 in the conclusion, and the quota switch example of Section 8 (vertex
enumeration: no feasible rule maximizes x1 and x2 at once). Standard library, exact fractions. About 1 second.

Runs from the repository root with python3 -I -B code/veto_bounds/opening_example_and_switch.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb


def part_old_part():
    """Exact checks of the claims of the material of version 1.0 whose wording changed in version 2.0.

    1. Introduction: the fourth table row (budget 5, no checks) from the
       layer inequalities 3 x1 <= 2 x0 and 2 x2 <= x1, and the recursion of Theorem 3.2.
    2. Conclusion: reimbursing losses whenever possible overstates welfare
       by 13/8 (33/8 against 5/2), and the all-high state is one of eight states.
    3. Section 8: in the switch example (n=4, q=2, l=2, d=1, K=9/2) no
       feasible rule maximizes x1 and x2 at the same time (vertex enumeration of the
       feasible set of the reduced program of Theorem 8.1, with x0 free in [0, 1]).
    Standard library, exact fractions.
    """

    ok = True


    def report(name, cond):
        nonlocal ok
        ok = ok and cond
        print(("PASS " if cond else "FAIL ") + name)


    # 1. Three-voter example: n=3, low 1, high 2, G=9, K=5, a=1, p=1/2.
    n, G, K, a, p = 3, F(9), F(5), F(1), F(1, 2)
    b = K - n  # C0 = 0, sum of low losses = 3, d = 1
    X = [F(int(b >= 0))]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        else:
            X.append(X[-1] * min(F(1), (b - k) / (a * (n - k))))
    report("recursion gives (1, 2/3, 1/3, 0)", X == [1, F(2, 3), F(1, 3), 0])
    report("3 x1 = 2 x0 and 2 x2 = x1 hold with equality",
           3 * X[1] == 2 * X[0] and 2 * X[2] == X[1])
    B = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
    g = [G - n - k for k in range(n + 1)]
    WG = sum(Bk * gk for Bk, gk in zip(B, g))
    WP = sum(Bk * gk * Xk for Bk, gk, Xk in zip(B, g, X))
    Wpub = sum(Bk * gk for k, (Bk, gk) in enumerate(zip(B, g)) if k <= b)
    report("full information 9/2, private 5/2, loss share 4/9",
           (WG, WP, 1 - WP / WG) == (F(9, 2), F(5, 2), F(4, 9)))
    report("all-high state costs 3/8, reporting costs 13/8",
           WG - Wpub == F(3, 8) and Wpub - WP == F(13, 8))
    report("public-loss value 33/8 overstates private value by 13/8",
           Wpub == F(33, 8) and Wpub - WP == F(13, 8))
    report("all-high state is 1 of 8 equally likely states", B[3] == F(1, 8))

    # 3. Switch example: constraints of the reduced program written as linear inequalities c.x <= 0
    #    in x = (x0, x1, x2) plus 0 <= x_k <= 1.
    n, q, l, d = 4, 2, F(2), F(1)
    h, m, r = l + d, n - q, F(9, 2) - q * l
    al = [F(m - k, n - k) for k in range(m)]


    def lin(coeffs):
        return [F(c) for c in coeffs]


    rows = []
    for k in range(3):
        e = [0, 0, 0]
        e[k] = 1
        rows.append((lin(e), F(1)))
        e = [0, 0, 0]
        e[k] = -1
        rows.append((lin(e), F(0)))
    D0 = lin([-al[0], 1, 0])  # Delta_0
    D1 = lin([0, -al[1], 1])  # Delta_1
    add = lambda *vs: [sum(t) for t in zip(*vs)]
    sc = lambda s, v: [s * t for t in v]
    # k = 0: (n-0) v0 <= r x0, v0 = max(d D0, -l D0)
    for c in (d, -l):
        rows.append((add(sc(n * c, D0), lin([-r, 0, 0])), F(0)))
    # k = 1: u1 + 3 v1 <= r x1, u1 = h max(D0, 0), v1 = max(d D1, -l D1)
    for cu in (h, 0):
        for cv in (d, -l):
            rows.append((add(sc(cu, D0), sc((n - 1) * cv, D1), lin([0, -r, 0])), F(0)))
    # k = 2: 2 u2 <= r x2, u2 = h max(D1, 0)
    for cu in (h, 0):
        rows.append((add(sc(2 * cu, D1), lin([0, 0, -r])), F(0)))


    def solve3(A, bb):
        def det(M):
            (a1, b1, c1), (d1, e1, f1), (g1, h1, i1) = M
            return a1 * (e1 * i1 - f1 * h1) - b1 * (d1 * i1 - f1 * g1) + c1 * (d1 * h1 - e1 * g1)
        dd = det(A)
        if dd == 0:
            return None
        return tuple(det([[bb[i] if j == c else A[i][j] for j in range(3)] for i in range(3)]) / dd
                     for c in range(3))


    verts = set()
    for sel in combinations(rows, 3):
        x = solve3([s[0] for s in sel], [s[1] for s in sel])
        if x is not None and all(sum(ci * xi for ci, xi in zip(c, x)) <= t for c, t in rows):
            verts.add(x)
    max1 = max(v[1] for v in verts)
    max2 = max(v[2] for v in verts)
    best1 = [v for v in verts if v[1] == max1]
    print("vertices:", sorted(verts))
    print("max x1 =", max1, "at", best1, "; max x2 =", max2)
    report("no feasible rule attains max x1 and max x2 together",
           all(v[2] < max2 for v in best1))
    for pp, target in ((F(1, 2), (1, F(3, 5), F(1, 5))), (F(3, 4), (1, F(11, 19), F(4, 19)))):
        w = lambda v: sum(comb(4, k) * pp**k * (1 - pp)**(4 - k) * (6 - k) * v[k] for k in range(3))
        top = max(w(v) for v in verts)
        report(f"optimum at p={pp} is {target}", [v for v in verts if w(v) == top] == [target])

    return bool(ok)


PARTS = [
    ('Opening example, conclusion and switch example', part_old_part),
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
