"""Section 12, the certified bracket 0.651648 < rho* < 0.651655 for the example after Theorem 12.10, and the stationary
share 3873/6023.

The promise tree of Theorem 12.10 is written with explicit payments: a lower tree of depth 6 whose leaves follow the
stationary rule of Theorem 12.8, and an upper tree of depth 8 whose leaves are bounded by the planner value of
Theorem 12.7. Floating-point linear programs (scipy HiGHS) only find candidates. The lower bound is an exact rational
vertex of the lower program (its active constraints solved over the rationals; every constraint then checked
exactly). The upper bound is exact weak duality with rounded rational multipliers and the box 0 <= x <= 1,
0 <= M <= L, 0 <= U <= 8. No stored data are used: the program computes both certificates itself.
Needs numpy, scipy. About 2.6 minutes (measured one program at a time).

Runs from the repository root with python3 -I -B code/successive_votes/history_bracket.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
from itertools import product


def part_bracket():
    """Check of the bracket 0.651648 < rho* < 0.651655 (example after Theorem 12.10) and of the
    stationary share 3873/6023.

    Example: p = r = 1/2, beta = 1/4, office A (levies 1/2 each in present units),
    bill limit 4, b = 321/229, gross pair capacity L = 3 + b.

    Own formulation of the promise tree (Theorem 12.10 with explicit payments):
    at a node with scale s (product of earlier passage probabilities) and for each claimed
    profile c with at most one high cost: scaled passage x_c <= s, scaled gross payments
    M_ci >= 0 with M_c0 + M_c1 <= L x_c, scaled household values U_ci >= 0 at every true
    profile, the value equation
        U_ci = M_ci - (1 + c_i + 1/2) x_c + beta sum_d P_cd U^c_di,
    and for every true profile t and one-coordinate lie c = (c_i, t_-i) with c != t,
        U_ti >= M_ci - (1 + t_i + 1/2) x_c + beta sum_d P_td U^c_di   (U = 0 at two highs).
    Two highs never pass (Theorem 12.7, b < b2).
      lower tree: depth 6, leaves fixed at the stationary plan of Theorem 12.8 (exact values);
      upper tree: depth 8, leaves only constrained by U >= 0 and U_0 + U_1 <= s M_k
                  (planner bound of Theorem 12.7); leaf welfare = always pass layers 0 and 1.
    Exact parts: (a) upper bound by weak duality with rounded rational multipliers and the
    box 0 <= x <= 1, 0 <= M <= L, 0 <= U <= 8; (b) an exact lower witness: the floating vertex of this program's LP is turned
    into an exact rational vertex by solving its active constraints over the rationals,
    and every constraint is then checked exactly.
    Floating point (scipy HiGHS) is used only to find candidates.
    """

    BETA = F(1, 4)
    PROFILES = tuple(product((0, 1), repeat=2))
    N = ((0, 0), (0, 1), (1, 0))
    TAU = F(1, 2)
    FAIL = []


    def check(cond, text):
        if not cond:
            FAIL.append(text)
            print("FAIL:", text)


    def kernel(p, r):
        def hi(h):
            return p * (1 - r) + r * h
        return {c: {d: (hi(c[0]) if d[0] else 1 - hi(c[0])) * (hi(c[1]) if d[1] else 1 - hi(c[1]))
                    for d in PROFILES} for c in PROFILES}


    def solve(A, y):
        n = len(A)
        M = [list(map(F, row)) + [F(v)] for row, v in zip(A, y)]
        for col in range(n):
            piv = next(i for i in range(col, n) if M[i][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [v / pv for v in M[col]]
            for i in range(n):
                if i != col and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[col])]
        return [M[i][n] for i in range(n)]


    class Example:
        def __init__(self, p, r, w):
            self.p, self.r = p, r
            self.P = kernel(p, r)
            l, m = 1 - p + p * r, (1 - p) * (1 - r)
            self.l, self.m = l, m
            u = (1 + w) / (2 - BETA * r * (2 * l + (1 - l) * w * (1 + w)))
            self.b = 2 * u * (1 - BETA * l * (l + (1 - l) * w))
            self.q = (1 + w) / (2 - BETA * r * l * (1 - w))
            self.u, self.v = u, w * u
            self.L = 3 + self.b
            self.pi = {c: (p if c[0] else 1 - p) * (p if c[1] else 1 - p) for c in PROFILES}
            self.WG = (5 - 2 * p) / (1 - BETA)
            # stationary values (Theorem 12.8): low u at two lows, v at a singleton, high 0
            self.stat_U = {c: [F(0) if c[i] else (u if sum(c) == 0 else self.v) for i in (0, 1)] for c in PROFILES}
            self.stat_W = self.welfare_rule(self.q)
            self.always_W = self.welfare_rule(F(1))
            self.planner = self.planner_bound()
            assert self.planner[2] == 0

        def welfare_rule(self, q):
            """welfare from each true profile when two lows pass, a singleton passes w.p. q,
            two highs close; failure closes."""
            P = self.P
            xs = {c: (F(1) if sum(c) == 0 else q if sum(c) == 1 else F(0)) for c in PROFILES}
            idx = {c: k for k, c in enumerate(PROFILES)}
            A = [[(1 if c == d else 0) - xs[c] * BETA * P[c][d] for d in PROFILES] for c in PROFILES]
            sol = solve(A, [xs[c] * (5 - sum(c)) for c in PROFILES])
            return {c: sol[idx[c]] for c in PROFILES}

        def planner_bound(self):
            """combined household value bound M_k = max(0, b - k + beta (P M)_k) by layer."""
            P, b = self.P, self.b
            rep = {0: (0, 0), 1: (1, 0), 2: (1, 1)}
            Q = {k: {j: sum(P[rep[k]][d] for d in PROFILES if sum(d) == j) for j in range(3)} for k in range(3)}
            for S in product((0, 1), repeat=3):
                A = [[(1 if k == j else 0) - S[k] * BETA * Q[k][j] for j in range(3)] for k in range(3)]
                M = solve(A, [S[k] * (b - k) for k in range(3)])
                E = [b - k + BETA * sum(Q[k][j] * M[j] for j in range(3)) for k in range(3)]
                if all(M[k] == max(F(0), E[k]) for k in range(3)):
                    return M
            raise AssertionError


    def build(ex, depth, upper):
        """Returns sparse LP: maximize obj.x subject to rows (<=) and eqs (=), x >= 0.
        Variable 0 is the constant 1 (fixed by an equality). Node structure is kept for
        later exact reconstruction. All coefficients are exact rationals."""
        P, L, b = ex.P, ex.L, ex.b
        nv = [1]
        rows, eqs, obj = [], [], {}
        nodes = []

        def new():
            nv[0] += 1
            return nv[0] - 1

        def node(h, s, wt):
            rec = {"h": h, "s": s, "U": {(c, i): new() for c in N for i in (0, 1)}, "wt": wt}
            nodes.append(rec)
            U = rec["U"]
            if h == 0:
                for c in N:
                    k = sum(c)
                    if upper:
                        rows.append(({U[c, 0]: 1, U[c, 1]: 1, s: -ex.planner[k]}, 0))
                        obj[s] = obj.get(s, 0) + wt[c] * ex.always_W[c]
                    else:
                        for i in (0, 1):
                            eqs.append(({U[c, i]: 1, s: -ex.stat_U[c][i]} if ex.stat_U[c][i] else {U[c, i]: 1}, 0))
                        obj[s] = obj.get(s, 0) + wt[c] * ex.stat_W[c]
                return rec
            rec["x"], rec["M"], rec["child"] = {}, {}, {}
            for c in N:
                x = new()
                rec["x"][c] = x
                rec["M"][c] = [new(), new()]
                obj[x] = obj.get(x, 0) + wt[c] * (5 - sum(c))
                rows.append(({x: 1, s: -1}, 0))
                rows.append(({rec["M"][c][0]: 1, rec["M"][c][1]: 1, x: -L}, 0))
                rec["child"][c] = node(h - 1, x, {d: BETA * wt[c] * P[c][d] for d in PROFILES})
            for c in N:
                x, ch = rec["x"][c], rec["child"][c]
                for i in (0, 1):
                    line = {U[c, i]: 1, rec["M"][c][i]: -1, x: 1 + c[i] + TAU}
                    for d in N:
                        line[ch["U"][d, i]] = line.get(ch["U"][d, i], 0) - BETA * P[c][d]
                    eqs.append((line, 0))
            for t in PROFILES:
                for i in (0, 1):
                    c = list(t); c[i] = 1 - c[i]; c = tuple(c)
                    if c not in N:
                        continue
                    x, ch = rec["x"][c], rec["child"][c]
                    line = {rec["M"][c][i]: 1, x: -(1 + t[i] + TAU)}
                    for d in N:
                        line[ch["U"][d, i]] = line.get(ch["U"][d, i], 0) + BETA * P[t][d]
                    if t in N:
                        line[U[t, i]] = line.get(U[t, i], 0) - 1
                    rows.append((line, 0))
            return rec

        node(depth, 0, dict(ex.pi))
        return nv[0], rows, eqs, obj, nodes


    def lp(nvar, rows, eqs, obj):
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        def mat(lines):
            r_, c_, v_ = [], [], []
            rhs = []
            for k, (line, d) in enumerate(lines):
                for j, a in line.items():
                    r_.append(k); c_.append(j); v_.append(float(a))
                rhs.append(float(d))
            return coo_matrix((v_, (r_, c_)), shape=(len(lines), nvar)).tocsr(), np.array(rhs)
        Aub, bub = mat(rows)
        Aeq, beq = mat(eqs + [({0: 1}, 1)])
        cvec = np.zeros(nvar)
        for j, a in obj.items():
            cvec[j] = -float(a)
        res = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs-ds',
                      options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
        assert res.status == 0, res.message
        return res


    def exact_upper(ex, nvar, rows, eqs, obj, res, nodes):
        den = 10**12
        lam = [F(max(0, round(-v * den)), den) for v in res.ineqlin.marginals]
        mu = [F(round(-v * den), den) for v in res.eqlin.marginals]
        red = {j: F(a) for j, a in obj.items()}
        bound = F(0)
        for (line, d), l_ in zip(rows, lam):
            if l_:
                bound += l_ * d
                for j, a in line.items():
                    red[j] = red.get(j, 0) - l_ * a
        for (line, d), m_ in zip(eqs + [({0: 1}, 1)], mu):
            if m_:
                bound += m_ * d
                for j, a in line.items():
                    red[j] = red.get(j, 0) - m_ * a
        # box: x and U-type variables; constant variable 0 is fixed at 1
        ub = {}
        for rec in nodes:
            for k in rec["U"].values():
                ub[k] = F(8)
            if rec["h"]:
                for c in N:
                    ub[rec["x"][c]] = F(1)
                    for k in rec["M"][c]:
                        ub[k] = ex.L
        bound += red.pop(0, 0)
        for j, v in red.items():
            if v > 0:
                bound += ub[j] * v
        return bound / ex.WG


    def exact_vertex(nvar, rows, eqs, xf, tol=1e-9):
        """Exact rational vertex from a floating basic solution: collect the equalities, the
        inequalities that are tight at xf and the variables at zero; eliminate them one by
        one over the rationals (pivot on the highest free index, so every stored expression
        uses lower indices only); finally back-substitute in increasing index order."""
        base = {}

        def add(line, rhs):
            a = {j: F(v) for j, v in line.items() if v}
            rhs = F(rhs)
            while a:
                j = max(a)
                cj = a.pop(j)
                if j not in base:
                    base[j] = ({k: v / cj for k, v in a.items()}, rhs / cj)
                    return
                expr, val = base[j]
                rhs -= cj * val
                for k, v in expr.items():
                    nvk = a.get(k, 0) - cj * v
                    if nvk:
                        a[k] = nvk
                    else:
                        a.pop(k, None)
            if rhs != 0:
                raise ValueError("inconsistent active set")

        add({0: 1}, 1)
        for line, d in eqs:
            add(line, d)
        for j in range(1, nvar):
            if abs(xf[j]) < tol:
                add({j: 1}, 0)
        for line, d in rows:
            if abs(sum(float(v) * xf[j] for j, v in line.items()) - float(d)) < tol:
                add(line, d)
        if len(base) != nvar:
            raise ValueError("active set does not determine a vertex: %d of %d" % (len(base), nvar))
        x = [F(0)] * nvar
        for j in range(nvar):
            expr, val = base[j]
            x[j] = val - sum(v * x[k] for k, v in expr.items())
        return x


    def exact_feasible(x, rows, eqs):
        bad = sum(1 for v in x if v < 0)
        bad += sum(1 for line, d in rows if sum(v * x[j] for j, v in line.items()) > d)
        bad += sum(1 for line, d in eqs if sum(v * x[j] for j, v in line.items()) != d)
        return bad + (x[0] != 1)


    def main():
        ex = Example(F(1, 2), F(1, 2), F(1, 2))
        check(ex.b == F(321, 229) and ex.q == F(96, 125), "b and q of the example")
        l, m = ex.l, ex.m
        b2 = 2 * ex.p + 2 * (1 - ex.p) * (1 - BETA) / (1 - BETA * ex.r)
        check(ex.b < b2, "middle region")
        stat = sum(ex.pi[c] * ex.stat_W[c] for c in PROFILES) / ex.WG
        print("stationary share", stat, float(stat))
        check(stat == F(3873, 6023), "3873/6023")
        # lower tree, depth 6
        nvar, rows, eqs, obj, nodes = build(ex, 6, upper=False)
        res = lp(nvar, rows, eqs, obj)
        lo_float = -res.fun / float(ex.WG)
        print("lower LP depth 6: variables %d, inequalities %d, equalities %d, share %.11f"
              % (nvar - 1, len(rows), len(eqs), lo_float))
        # exact lower witness: exact vertex of this program's LP
        xv = exact_vertex(nvar, rows, eqs, res.x)
        bad = exact_feasible(xv, rows, eqs)
        own = sum(F(a) * xv[j] for j, a in obj.items()) / ex.WG
        print("exact lower witness: violations %d, share %.11f" % (bad, float(own)))
        check(bad == 0, "exact lower witness feasible")
        check(own > F(651648, 10**6), "lower bound exceeds 0.651648")
        # upper tree, depth 8
        nvar, rows, eqs, obj, nodes = build(ex, 8, upper=True)
        res = lp(nvar, rows, eqs, obj)
        up_float = -res.fun / float(ex.WG)
        print("upper LP depth 8: variables %d, inequalities %d, equalities %d, share %.11f"
              % (nvar - 1, len(rows), len(eqs), up_float))
        up = exact_upper(ex, nvar, rows, eqs, obj, res, nodes)
        print("exact upper bound by weak duality: %.11f" % float(up))
        check(up < F(651655, 10**6), "upper bound below 0.651655")
        check(own <= up, "lower <= upper")
        print("bracket (certificates of this program): %.9f <= rho* <= %.9f" % (float(own), float(up)))
        print("difference from stationary share in percentage points: %.4f" % (100 * float(own - stat)))
        return bool(not FAIL)


    return main()


PARTS = [
    ('Bracket of the history example', part_bracket),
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
