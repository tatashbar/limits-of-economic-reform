"""Section 4, continuous private losses without checks: the grid bounds of Theorem 4.5, the constructive refinement,
the exact finite grid under a common precision, the strict gap of finite priors, and Theorems 4.6 and 4.7.

1. Grid sandwich of Theorem 4.5 used to test Theorems 4.6 and 4.7: U_m decreases and L_m increases along dyadic
   meshes, L_m <= claimed optimum <= U_m, and U_m - L_m is within the stated rate (exact with z3 for small grids,
   floating point with scipy HiGHS for finer grids).
2. The constructive refinement: 1/f(0) equals the closed form of Theorem 4.3 and the steps obey the factorial bound
   (floating point, trapezoid rule on 50,001 points).
3. The exact finite grid under a common precision: the linear program of Theorem 4.1 on the grid, solved exactly
   (z3), equals 1/Z_m from the recursion in 15 cases (n = 2 with meshes up to 1/8, n = 3 with meshes up to 1/5;
   finer meshes are left out because each takes minutes);
   the explicit rule is checked exactly.
4. No finite prior attains the continuum worst case: grid values lie strictly above rho and decrease to it (exact).
5. The algebra of Theorems 4.6 and 4.7 (sympy for n = 3 to 6; the positivity test of the sufficient range sampled at
   5,000 random exact points, to keep the run time short).
Needs numpy, scipy, sympy, z3-solver. About 2 minutes (measured one program at a time).

Runs from the repository root with python3 -I -B code/continuous_losses/grid_bounds_and_fixed_offers.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
from itertools import product
import numpy as np
import z3
from scipy.optimize import linprog, minimize
from scipy.sparse import lil_matrix
from math import factorial
from math import comb
import itertools
import random
import sympy as sp


def part_grid_sandwich():
    """Grid sandwich of Theorem 4.5 used to test Theorems 4.6 and 4.7 (Section 4).

    No verification, ex post truth on the full box [0,1]^n, hard cap K for the private
    voters, gain g(c) = G - sum c with G > n.  At mesh 1/m a grid rule x satisfies
        x decreasing in each coordinate, 0 <= x <= 1,
        (1/m) sum_i sum_{j > k_i} x(j, k_-i) <= (K - |k|/m) x(k)
    U_m = max E[g x(floor(mc)/m)] / E g  (upper bound),
    L_m = max E[g x(ceil(mc)/m)]  / E g  (value of a feasible continuum rule).
    Checks:
      * exact (z3, rational) for small grids: U_m decreases and L_m increases along
        m = 1, 2, 4 (dyadic), L_m <= V <= U_m, U_m - L_m <= A G n / (m E g);
      * floating point (HiGHS) for finer grids, tolerance 1e-8;
      where V is the claimed optimum: Theorem 4.6 (iid, fixed offer K/n) or
      Theorem 4.7 (independent, best fixed offers), for welfare and for passage.
    """

    # ---------- densities: polynomial f(c) = a + b c on [0,1], positive, nonincreasing ----------


    class Lin:
        def __init__(self, a, b):
            self.a, self.b = Fr(a), Fr(b)
            assert self.a + self.b / 2 == 1 and self.b <= 0 and self.a + self.b > 0

        def F(self, x):
            return self.a * x + self.b * x * x / 2

        def M1(self, x):  # int_0^x c f(c) dc
            return self.a * x * x / 2 + self.b * x ** 3 / 3

        def sup(self):
            return max(self.a, self.a + self.b) if self.b > 0 else self.a


    def cell_weights(dens, m, G, mode, objective):
        """weights per grid point k for E[g 1{round(mc)=k}] (or P for passage), exact."""
        n = len(dens)
        w = {}
        for k in product(range(m + 1), repeat=n):
            lo = []
            ok = True
            for i in range(n):
                if mode == "floor":
                    if k[i] == m:
                        ok = False
                    lo.append(Fr(k[i], m))
                else:
                    if k[i] == 0:
                        ok = False
                    lo.append(Fr(k[i] - 1, m))
            if not ok:
                w[k] = Fr(0)
                continue
            P = [dens[i].F(lo[i] + Fr(1, m)) - dens[i].F(lo[i]) for i in range(n)]
            Mi = [dens[i].M1(lo[i] + Fr(1, m)) - dens[i].M1(lo[i]) for i in range(n)]
            prodP = Fr(1)
            for p in P:
                prodP *= p
            if objective == "passage":
                w[k] = prodP
            else:
                val = G * prodP
                for i in range(n):
                    rest = Fr(1)
                    for j in range(n):
                        if j != i:
                            rest *= P[j]
                    val -= Mi[i] * rest
                w[k] = val
        return w


    def constraints(n, m, K):
        pts = list(product(range(m + 1), repeat=n))
        idx = {k: t for t, k in enumerate(pts)}
        rows = []  # each row: dict var->coef, meaning sum coef*x <= 0
        for k in pts:
            for i in range(n):
                if k[i] < m:
                    kp = k[:i] + (k[i] + 1,) + k[i + 1:]
                    rows.append({idx[kp]: Fr(1), idx[k]: Fr(-1)})  # x(k+e_i) <= x(k)
            r = {}
            for i in range(n):
                for j in range(k[i] + 1, m + 1):
                    kp = k[:i] + (j,) + k[i + 1:]
                    r[idx[kp]] = r.get(idx[kp], Fr(0)) + Fr(1, m)
            r[idx[k]] = r.get(idx[k], Fr(0)) - (Fr(K) - Fr(sum(k), m))
            rows.append(r)
        return pts, idx, rows


    def solve_exact(n, m, K, w):
        pts, idx, rows = constraints(n, m, K)
        X = [z3.Real("x%d" % t) for t in range(len(pts))]
        opt = z3.Optimize()
        for v in X:
            opt.add(v >= 0, v <= 1)
        for r in rows:
            opt.add(z3.Sum([z3.RealVal(c) * X[t] for t, c in r.items()]) <= 0)
        obj = z3.Sum([z3.RealVal(w[k]) * X[idx[k]] for k in pts if w[k] != 0])
        h = opt.maximize(obj)
        assert opt.check() == z3.sat
        val = opt.model().eval(obj)
        return Fr(val.numerator_as_long(), val.denominator_as_long())


    def solve_float(n, m, K, w):
        pts, idx, rows = constraints(n, m, K)
        A = lil_matrix((len(rows), len(pts)))
        for t, r in enumerate(rows):
            for j, c in r.items():
                A[t, j] = float(c)
        cvec = -np.array([float(w[k]) for k in pts])
        res = linprog(cvec, A_ub=A.tocsr(), b_ub=np.zeros(len(rows)), bounds=(0, 1), method="highs")
        assert res.status == 0
        return -res.fun


    def expected_gain(dens, G):
        n = len(dens)
        return Fr(G) - sum(d.M1(Fr(1)) for d in dens)


    def fixed_offer_value(dens, G, K, objective):
        """best fixed offers t (sum t = K, 0<=t_i<=1); float optimisation."""
        n = len(dens)

        def val(t):
            p = [float(dens[i].F(Fr(0))) for i in range(n)]
            P = 1.0
            mean = 0.0
            for i in range(n):
                a, b = float(dens[i].a), float(dens[i].b)
                Fi = a * t[i] + b * t[i] ** 2 / 2
                Mi = a * t[i] ** 2 / 2 + b * t[i] ** 3 / 3
                P *= Fi
                mean += Mi / Fi if Fi > 0 else 0.0
            return P if objective == "passage" else P * (G - mean)

        best = None
        cons = [{"type": "eq", "fun": lambda t: sum(t) - K}]
        for start in [np.full(n, K / n)] + [np.random.default_rng(s).dirichlet(np.ones(n)) * K for s in range(5)]:
            start = np.clip(start, 1e-3, 1)
            r = minimize(lambda t: -val(t), start, bounds=[(1e-9, 1)] * n, constraints=cons, method="SLSQP",
                         options={"ftol": 1e-15, "maxiter": 500})
            if best is None or -r.fun > best[0]:
                best = (-r.fun, r.x)
        return best


    def main():
        ok = True
        U = Lin(1, 0)
        D1 = Lin(Fr(3, 2), -1)
        D2 = Lin(Fr(5, 4), Fr(-1, 2))
        tests = [
            # name, densities, G, K, objective
            ("4.6 uniform n=2", [U, U], Fr(5, 2), Fr(1), "gain"),
            ("4.6 f=3/2-c n=2", [D1, D1], Fr(3), Fr(6, 5), "gain"),
            ("4.7 hetero n=2 gain", [U, D1], Fr(5, 2), Fr(1), "gain"),
            ("4.7 hetero n=2 passage", [U, D1], Fr(5, 2), Fr(1), "passage"),
            ("4.6 uniform n=3", [U, U, U], Fr(7, 2), Fr(3, 2), "gain"),
            ("4.7 hetero n=3 gain", [U, D1, D2], Fr(7, 2), Fr(3, 2), "gain"),
            ("4.7 hetero n=3 passage", [U, D1, D2], Fr(16, 5), Fr(6, 5), "passage"),
        ]
        for name, dens, G, K, objective in tests:
            n = len(dens)
            Eg = expected_gain(dens, G)
            norm = Eg if objective == "gain" else Fr(1)
            V, tstar = fixed_offer_value(dens, float(G), float(K), objective)
            if n == len(set(id(d) for d in dens)) and False:
                pass
            V = V / float(norm)
            Amax = 1
            for d in dens:
                Amax *= d.sup()
            Gfac = G if objective == "gain" else 1
            print("%s: claimed optimum V = %.10f at offers %s" % (name, V, np.round(tstar, 6)))
            # exact small grids
            mex = [1, 2, 4] if n == 2 else [1, 2]
            Us, Ls = [], []
            for m in mex:
                wu = {k: v / norm for k, v in cell_weights(dens, m, G, "floor", objective).items()}
                wl = {k: v / norm for k, v in cell_weights(dens, m, G, "ceil", objective).items()}
                Um, Lm = solve_exact(n, m, K, wu), solve_exact(n, m, K, wl)
                bound = Amax * Gfac * n / (m * norm)
                good = (float(Lm) <= V + 1e-12) and (V <= float(Um) + 1e-12) and (Um - Lm <= bound)
                print("   exact m=%d: L=%s (%.8f)  U=%s (%.8f)  gap<=%s: %s" % (m, Lm, float(Lm), Um, float(Um), bound, good))
                ok = ok and good
                Us.append(Um)
                Ls.append(Lm)
            mono = all(Us[i] >= Us[i + 1] for i in range(len(Us) - 1)) and all(Ls[i] <= Ls[i + 1] for i in range(len(Ls) - 1))
            print("   exact dyadic monotonicity (U down, L up): %s" % mono)
            ok = ok and mono
            mfl = [8, 16, 32] if n == 2 else [4, 8, 12]
            prevU, prevL = None, None
            for m in mfl:
                wu = {k: v / norm for k, v in cell_weights(dens, m, G, "floor", objective).items()}
                wl = {k: v / norm for k, v in cell_weights(dens, m, G, "ceil", objective).items()}
                Um, Lm = solve_float(n, m, K, wu), solve_float(n, m, K, wl)
                bound = float(Amax * Gfac * n / (m * norm))
                good = (Lm <= V + 1e-8) and (V <= Um + 1e-8) and (Um - Lm <= bound + 1e-8)
                print("   float m=%d: L=%.8f  U=%.8f  V-L=%.2e  U-V=%.2e  bound=%.3f: %s" % (m, Lm, Um, V - Lm, Um - V, bound, good))
                ok = ok and good
        return bool(ok)


    return main()


def part_refinement():
    """Numerical check of the constructive refinement of Section 4 (no checks):
        f_0 = 1_A,  f_{j+1} = max{1_A, L H f_j},  worst share = 1/f(0),
        0 <= f_{j+1} - f_j <= (n s / D)^(j+1) / (j+1)!,  s = K - sum c - D.
    Test region A = S_T = {c in [0,1]^n : sum c <= T}, 0 < T < K, D = K - T, T <= 1.
    By symmetry f depends on the slack r = K - sum c only, and on A
        H f(r) = (n / r) int_D^r f(y) dy,   L g(r) = max_{D <= y <= r} g(y).
    The limit must give 1/f(K) = (n (K-T) / ((n-1) K))^(n-1) when this is < 1
    (Theorem 4.3 with no checks).
    Floating point on a fine grid (trapezoid rule); tolerance 1e-4 relative.
    """


    def run(n, K, T, steps=150, N=50001):
        D = K - T
        r = np.linspace(D, K, N)
        dr = r[1] - r[0]
        f = np.ones_like(r)
        max_excess = 0.0
        for j in range(steps):
            cum = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * dr)])
            Hf = n * cum / r
            LHf = np.maximum.accumulate(Hf)
            fn = np.maximum(1.0, LHf)
            diff = fn - f
            bound = (n * (r - D) / D) ** (j + 1) / factorial(j + 1)
            max_excess = max(max_excess, float(np.max(diff - bound)))
            f = fn
        claim = min(1.0, (n * (K - T) / ((n - 1) * K)) ** (n - 1))
        return 1 / f[-1], claim, max_excess


    def main():
        ok = True
        for (n, K, T) in [(2, 1.0, 0.85), (3, 1.0, 0.6), (4, 1.0, 0.85), (4, 1.0, 0.5), (3, 1.5, 1.0), (5, 2.0, 1.0), (4, 1.0, 0.2)]:
            val, claim, ex = run(n, K, T)
            good = abs(val - claim) <= 1e-4 * max(claim, 1e-3) and ex <= 1e-9
            ok &= good
            print("n=%d K=%.2f T=%.2f: 1/f(0) = %.8f, closed form = %.8f, max(f_{j+1}-f_j - bound) = %.2e: %s"
                  % (n, K, T, val, claim, ex, good))
        return bool(ok)


    return main()


def part_finite_grid():
    """Exact check of the finite-grid recursion (Section 4, "The exact finite grid under
    common precision").

    Model: K = 1, step h = 1/m, every voter's cost on the grid {0, h, ..., 1}.
    Overstating by k steps passes the test with probability q**k (q = exp(-tau*h) in the
    text; any rational q in (0, 1] gives the same algebra). Understating always passes.
    Ex post truth at every grid profile (Theorem 4.1 on a finite grid):
        u_i(c) >= 0,  u_i(c) >= a(c_i, r) * (u_i(r, c_-i) + (r - c_i) x(r, c_-i)),
        sum_i u_i(c) <= (1 - sum c) x(c),  0 <= x <= 1.
    Target: grid profiles with sum c <= T = 1 - D, D = d*h.
    Claim: max over rules of min over target of x equals 1/Z_m from the recursion
        U_d = 0, Z_d = 1, U_{j+1} = q (U_j + h Z_j),
        Z_{j+1} = max(Z_j, n U_{j+1} / ((j+1) h)),
    and for d = 0, Z_m = max_{j<=m} q**j * binom(j+n-1, n-1).
    The LP is solved exactly (rational arithmetic) with z3; the text's explicit rule
    x = Z_j/Z_m, u_i = U_j/Z_m is also checked exactly.
    """


    def recursion(n, m, d, q):
        h = Fr(1, m)
        U, Z = {d: Fr(0)}, {d: Fr(1)}
        for j in range(d, m):
            U[j + 1] = q * (U[j] + h * Z[j])
            Z[j + 1] = max(Z[j], n * U[j + 1] / ((j + 1) * h))
        return U, Z


    def to_frac(v):
        v = v.as_fraction() if hasattr(v, "as_fraction") else None
        return v


    def lp_value(n, m, d, q):
        h = Fr(1, m)
        prof = list(product(range(m + 1), repeat=n))
        X = {c: z3.Real("x_" + "_".join(map(str, c))) for c in prof}
        Uv = {(i, c): z3.Real("u%d_" % i + "_".join(map(str, c))) for c in prof for i in range(n)}
        g = z3.Real("gamma")
        opt = z3.Optimize()
        for c in prof:
            opt.add(X[c] >= 0, X[c] <= 1)
            for i in range(n):
                opt.add(Uv[(i, c)] >= 0)
            opt.add(z3.Sum([Uv[(i, c)] for i in range(n)]) <= z3.RealVal(1 - h * sum(c)) * X[c])
            if sum(c) <= m - d:
                opt.add(X[c] >= g)
            for i in range(n):
                for r in range(m + 1):
                    if r == c[i]:
                        continue
                    cp = c[:i] + (r,) + c[i + 1:]
                    a = q ** max(r - c[i], 0)
                    opt.add(Uv[(i, c)] >= z3.RealVal(a) * (Uv[(i, cp)] + z3.RealVal(h * (r - c[i])) * X[cp]))
        opt.maximize(g)
        assert opt.check() == z3.sat
        val = opt.model()[g]
        return Fr(val.numerator_as_long(), val.denominator_as_long())


    def explicit_rule_ok(n, m, d, q):
        """Check the text's rule x = Z_j/Z_m, u_i = U_j/Z_m (target), 0 outside, exactly."""
        h = Fr(1, m)
        U, Z = recursion(n, m, d, q)
        Zm = Z[m]

        def slack(c):
            return m - sum(c)

        def xv(c):
            j = slack(c)
            return Z[j] / Zm if j >= d else Fr(0)

        def uv(c):
            j = slack(c)
            return U[j] / Zm if j >= d else Fr(0)

        for c in product(range(m + 1), repeat=n):
            if n * uv(c) > h * slack(c) * xv(c):
                return False
            for i in range(n):
                for r in range(m + 1):
                    if r == c[i]:
                        continue
                    cp = c[:i] + (r,) + c[i + 1:]
                    a = q ** max(r - c[i], 0)
                    if uv(c) < a * (uv(cp) + h * (r - c[i]) * xv(cp)):
                        return False
        return True


    def main():
        ok = True
        cases = [(2, 4, 1, Fr(1)), (2, 5, 1, Fr(9, 10)), (2, 6, 2, Fr(4, 5)), (2, 6, 0, Fr(1, 2)),
                 (2, 6, 0, Fr(9, 10)), (3, 3, 1, Fr(1)), (3, 4, 1, Fr(9, 10)), (3, 4, 0, Fr(7, 10)),
                 (2, 6, 1, Fr(1, 3)), (3, 4, 2, Fr(1)),
                 (2, 8, 1, Fr(4, 5)), (2, 8, 2, Fr(9, 10)), (3, 5, 1, Fr(3, 5)),
                 (3, 5, 1, Fr(2, 3)), (3, 5, 0, Fr(3, 5))]
        for (n, m, d, q) in cases:
            U, Z = recursion(n, m, d, q)
            claim = 1 / Z[m]
            lp = lp_value(n, m, d, q)
            rule = explicit_rule_ok(n, m, d, q)
            line = "n=%d m=%d d=%d q=%s: LP=%s  1/Z_m=%s  rule feasible=%s" % (n, m, d, q, lp, claim, rule)
            good = (lp == claim) and rule
            if d == 0:
                zb = max(q ** j * comb(j + n - 1, n - 1) for j in range(m + 1))
                line += "  binomial formula Z_m=%s (%s)" % (zb, zb == Z[m])
                good = good and (zb == Z[m])
            print(line, "OK" if good else "MISMATCH")
            ok = ok and good
        return bool(ok)


    return main()


def part_finite_prior_strict():
    """Section 4, "no finite prior attains" the continuum worst case in the active region.
    Consistency check with the exact grid recursion (no checks, q = 1, K = 1):
    the worst share over priors on the grid target {sum c <= T}, T = 1 - D, mesh 1/m, is
    1/Z_m (verified by exact LP in the part on the exact finite grid).  A grid target is a finite
    support, so 1/Z_m must exceed the continuum value rho = (n D/(n-1))^(n-1) (Theorem 4.3,
    no checks, K = 1) whenever rho < 1, and it should approach rho as m grows.
    Exact rational arithmetic.
    """


    def Zm(n, m, d, q=Fr(1)):
        h = Fr(1, m)
        U, Z = Fr(0), Fr(1)
        for j in range(d, m):
            U = q * (U + h * Z)
            Z = max(Z, n * U / ((j + 1) * h))
        return Z


    def main():
        ok = True
        for n in (2, 3, 4):
            for D in (Fr(1, 4), Fr(3, 20), Fr(1, 10)):
                rho = min(Fr(1), (n * D / (n - 1)) ** (n - 1))
                vals = []
                for m in (20, 40, 80, 160, 320):
                    d = D * m
                    assert d.denominator == 1
                    vals.append(1 / Zm(n, m, int(d)))
                strict = all(v > rho for v in vals) if rho < 1 else all(v == 1 for v in vals)
                dec = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
                ok &= strict and dec
                print("n=%d D=%s rho=%.6f  grid values %s  strictly above rho: %s, nonincreasing: %s" %
                      (n, D, float(rho), ["%.6f" % float(v) for v in vals], strict, dec))
        return bool(ok)


    return main()


def part_algebra_46_47():
    """Symbolic and sampled checks of the algebra in Theorems 4.6 and 4.7.

    1. Theorem 4.6: (G-K)F^n + n F^(n-1) E(t-c)_+ = F^n (G - n E[c | c <= t]) with K = n t.
    2. Theorem 4.7: with C = G-K, V = C + sum a, B = (n-1)V + C, w_i = (V-a_i)/B,
       q_i = (C+(n-1)a_i)/B:  sum w = sum q = 1,  q_i = 1-(n-1)w_i,  C w_i + a_i = V q_i.
    3. Face combination, general symbols q_1..q_n with sum 1, w_i = (1-q_i)/(n-1):
       sum_{j not in T+i} e_{Tij} = w_i d_{k-1}(T+i), and for |S| = k
       sum_{i in S} w_i d_{k-1}(S-i) + 2 sum_{pairs in S} e_{S-ij,i,j} = d_k(S);
       final step sum_j w_j^2 + 2 sum_{i<j} w_i w_j = 1.
    4. Sufficient range: (q_l - q_i q_j) B^2/(n-1) equals
       C^2 + C sum_{r != i,j} a_r + B a_l - (n-1) a_i a_j  (identity), and the sampled
       test q_i q_j <= q_l whenever G >= n+1, t_i/2 <= a_i <= t_i <= 1, sum t = K < n.
    5. n = 3 combination: coefficients q_k on M_{ij} and 1 on M_empty.
    6. Derivative of fixed-offer welfare: dW/dt_i = (prod p)(V - a_i)/(p_i psi_i'(p_i)) on the
       budget line, for an explicit density.
    """


    def check1():
        F, G, t, n, Ec = sp.symbols("F G t n Ec", positive=True)
        # E(t-c)_+ = F (t - E[c|c<=t])
        lhs = (G - n * t) * F ** n + n * F ** (n - 1) * F * (t - Ec)
        rhs = F ** n * (G - n * Ec)
        return sp.simplify(lhs - rhs) == 0


    def check2(n):
        G, K = sp.symbols("G K")
        a = sp.symbols("a1:%d" % (n + 1))
        C = G - K
        V = C + sum(a)
        B = (n - 1) * V + C
        w = [(V - ai) / B for ai in a]
        q = [(C + (n - 1) * ai) / B for ai in a]
        ok = sp.simplify(sum(w) - 1) == 0 and sp.simplify(sum(q) - 1) == 0
        for i in range(n):
            ok = ok and sp.simplify(q[i] - (1 - (n - 1) * w[i])) == 0
            ok = ok and sp.simplify(C * w[i] + a[i] - V * q[i]) == 0
        # identity of item 4
        for (i, j, l) in itertools.permutations(range(n), 3):
            expr = (q[l] - q[i] * q[j]) * B ** 2 / (n - 1)
            rhs = C ** 2 + C * sum(a[r] for r in range(n) if r not in (i, j)) + B * a[l] - (n - 1) * a[i] * a[j]
            ok = ok and sp.simplify(expr - rhs) == 0
            break
        return ok


    def check3(n):
        q = list(sp.symbols("q1:%d" % (n + 1)))
        q[-1] = 1 - sum(q[:-1])
        N = set(range(n))
        w = [(1 - qi) / (n - 1) for qi in q]

        def qs(A):
            return sum(q[i] for i in A)

        def d(k, S):
            return qs(N - set(S)) / sp.binomial(n - 1, k)

        ok = True
        for k in range(2, n):
            def e(T, i, j):
                return (qs(N - set(T) - {i, j}) / (n - k) - q[i] * q[j]) / ((n - 1) * sp.binomial(n - 1, k - 1))
            for T in itertools.combinations(range(n), k - 2):
                for i in N - set(T):
                    s = sum(e(T, i, j) for j in N - set(T) - {i})
                    ok = ok and sp.simplify(s - w[i] * d(k - 1, set(T) | {i})) == 0
            for S in itertools.combinations(range(n), k):
                coef = sum(w[i] * d(k - 1, set(S) - {i}) for i in S)
                coef += 2 * sum(e(set(S) - {i, j}, i, j) for i, j in itertools.combinations(S, 2))
                ok = ok and sp.simplify(coef - d(k, S)) == 0
        ok = ok and sp.simplify(sum(wi ** 2 for wi in w) + 2 * sum(w[i] * w[j] for i, j in itertools.combinations(range(n), 2)) - 1) == 0
        ok = ok and sp.simplify(d(1, {0}) - w[0]) == 0
        return ok


    def check4(trials=5000, seed=1):
        rng = random.Random(seed)
        worst = None
        for _ in range(trials):
            n = rng.randint(3, 9)
            t = [Fr(rng.randint(1, 1000), 1000) for _ in range(n)]
            K = sum(t)
            if K >= n:
                continue
            G = Fr(n + 1) + Fr(rng.randint(0, 3000), 1000)
            a = [ti / 2 + (ti / 2) * Fr(rng.randint(0, 1000), 1000) for ti in t]
            C = G - K
            V = C + sum(a)
            B = (n - 1) * V + C
            q = [(C + (n - 1) * ai) / B for ai in a]
            for i, j, l in itertools.permutations(range(n), 3):
                slack = q[l] - q[i] * q[j]
                if worst is None or slack < worst:
                    worst = slack
        return worst


    def check4_below():
        """G in (n, n+1): the (q_i) inequality is not automatic in the abstract parameter
        space.  Example n = 4, t = (1, 1, 1/100, 1), a = (99/100, 99/100, 1/200, 1/2),
        G = 4 + 1/100 (a_i in [t_i/2, t_i]).  Whether such numbers arise at a welfare
        optimum was not examined (the text asserts no necessity)."""
        n = 4
        t = [Fr(1), Fr(1), Fr(1, 100), Fr(1)]
        a = [Fr(99, 100), Fr(99, 100), Fr(1, 200), Fr(1, 2)]
        G = Fr(401, 100)
        K = sum(t)
        C = G - K
        V = C + sum(a)
        B = (n - 1) * V + C
        q = [(C + (n - 1) * ai) / B for ai in a]
        return q[2] - q[0] * q[1]


    def check5():
        q1, q2 = sp.symbols("q1 q2")
        q = [q1, q2, 1 - q1 - q2]
        w = [(1 - qi) / 2 for qi in q]
        ok = True
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
            # coefficient of M_{ij}: from (*_i): q_j q_k/(2 w_j w_k) * w_j ; from (*_j): q_i q_k/(2 w_i w_k) * w_i
            coef = q[j] * q[k] / (2 * w[j] * w[k]) * w[j] + q[i] * q[k] / (2 * w[i] * w[k]) * w[i]
            ok = ok and sp.simplify(coef - q[k]) == 0
        c0 = sum(q[(i + 1) % 3] * q[(i + 2) % 3] / (2 * w[(i + 1) % 3] * w[(i + 2) % 3]) * w[i] for i in range(3))
        c0 += q[0] * q[1] * q[2] / (2 * w[0] * w[1] * w[2])
        ok = ok and sp.simplify(c0 - 1) == 0
        # singleton cancellation: coefficient of M_i on the two sides
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            lhs = q[j] * q[k] / (2 * w[j] * w[k]) * q[i]
            rhs = q[0] * q[1] * q[2] / (2 * w[0] * w[1] * w[2]) * w[i]
            ok = ok and sp.simplify(lhs - rhs) == 0
        return ok


    def check6():
        # densities f_i(c) = a_i + b_i c, quantile psi_i = F_i^{-1}; work in p and use dt = psi' dp
        G, p1, p2, p3 = sp.symbols("G p1 p2 p3", positive=True)
        ps = [p1, p2, p3]
        coeffs = [(sp.Rational(1), 0), (sp.Rational(3, 2), -1), (sp.Rational(5, 4), sp.Rational(-1, 2))]
        c = sp.symbols("c", positive=True)
        ok = True
        psi, m = [], []
        for (a, b), p in zip(coeffs, ps):
            if b == 0:
                ps_ = p
            else:
                ps_ = (-a + sp.sqrt(a ** 2 + 2 * b * p)) / b
            psi.append(ps_)
            y = sp.symbols("y", positive=True)
            m.append(sp.integrate(ps_.subs(p, p * y), (y, 0, 1)))
        W = p1 * p2 * p3 * (G - sum(m))
        K = sum(psi)
        C = G - K
        a_ = [psi[i] - m[i] for i in range(3)]
        V = C + sum(a_)
        pt = {p1: sp.Rational(3, 5), p2: sp.Rational(1, 2), p3: sp.Rational(7, 10), G: sp.Rational(7, 2)}
        for i in range(3):
            dWdt = sp.diff(W, ps[i]) / sp.diff(psi[i], ps[i])
            claim = p1 * p2 * p3 * (V - a_[i]) / (ps[i] * sp.diff(psi[i], ps[i]))
            # on the budget line K = sum psi this is an identity in G (C = G - K)
            val = sp.N((dWdt - claim).subs(pt), 30)
            ok = ok and abs(val) < 1e-25
        return ok


    def main():
        ok = True
        r = check1()
        print("1. Theorem 4.6 closing identity:", r)
        ok &= r
        for n in (3, 4, 5):
            r = check2(n)
            print("2/4. weights identities and range identity, n=%d:" % n, r)
            ok &= r
        for n in (3, 4, 5, 6):
            r = check3(n)
            print("3. face-combination coefficients, n=%d:" % n, r)
            ok &= r
        worst = check4()
        print("4. sampled min of q_l - q_i q_j with G >= n+1: %s (must be > 0)" % float(worst))
        ok &= worst > 0
        ex = check4_below()
        print("   exploratory, G = n + 1/100: q_3 - q_1 q_2 = %.5f (negative: the test is not vacuous below n+1)" % float(ex))
        r = check5()
        print("5. n=3 combination coefficients:", r)
        ok &= r
        r = check6()
        print("6. welfare derivative formula:", r)
        ok &= r
        return bool(ok)


    return main()


PARTS = [
    ('Theorem 4.5 grid sandwich, Theorems 4.6 and 4.7', part_grid_sandwich),
    ('Constructive refinement', part_refinement),
    ('Exact finite grid under common precision', part_finite_grid),
    ('No finite prior attains the worst case', part_finite_prior_strict),
    ('Algebra of Theorems 4.6 and 4.7', part_algebra_46_47),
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
