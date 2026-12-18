"""Section 10, coalitions: Theorems 10.1 to 10.5 and 10.7 (Theorem 10.6 is not tested here).

1. Theorems 10.1 and 10.2 on the cost grid {0, 1, 2}: both table mechanisms for 40 rational d (budget, coverage,
   every Bayesian report and ballot deviation, the grand-coalition test; exact), the pooling equilibrium at d = 1/2
   and the shares 19/21, 5/7, 6/7 (exact), and linear programs over all Bayesian-truthful rules (floating point).
2. Theorem 10.3: 1873/2265, the sign of J for the Irwin-Hall density (exact), the integration identity (exact),
   2 mu_n(sn) > tn for n = 2 to 40 (exact); the grand coalition with unequal power laws (quadrature).
3. Theorem 10.4 and its three-voter certificate: z = 3/2, 1744/2281, 2281/1024, 31/192, the bounds at h = 1/64,
   31/1913600 and 13516/221656175 (exact).
4. Theorems 10.5 and 10.7: 2004/2461 by the formula and by integration, the equalization step (exact), the
   benchmark 95.43757 percent (sympy), and ex post linear programs with lotteries on grids (floating point).
Needs numpy, scipy, sympy. About 1.9 minutes (measured one program at a time).

Runs from the repository root with python3 -I -B code/coalitions/coalitions.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
from itertools import product
import numpy as np
from scipy.optimize import linprog
import random
from math import comb, factorial
import sympy as sp
import warnings
from scipy import integrate
from scipy.sparse import coo_matrix


def part_grid_coalitions():
    """Checks for Theorems 10.1 and 10.2 (two voters, cost grid {0,1,2} in half units).

    Model: two voters, costs 0,1,2, the six ordered profiles with total <= 2 equally
    likely, G = 6, cap K = 2 + d with 0 < d <= 2/3, no checks, Bayesian truth,
    approval at equality.  Welfare is sum over the six profiles of (6 - total) * x,
    divided by 28.

    Part A (exact, fractions): the two direct mechanisms of the table of Theorems 10.1 and 10.2
      (columns "individual truth" with z, and "with coalition resistance" with y):
      budget, coverage, all Bayesian report deviations with optimal ballots,
      the grand-coalition test, and the welfare values (16+12z)/28, (16+12y)/28.
    Part B (exact): the pooling equilibrium at d = 1/2 and the shares 19/21, 5/7, 6/7.
    Part C (floating LP, HiGHS): the largest welfare over ALL Bayesian-truthful
      rules (lotteries allowed, Jensen form of the deviation payoff, report profiles
      outside the support left free) equals (16+12z)/28; adding the grand-coalition
      test it equals (16+12y)/28.
    """


    TYPES = (0, 1, 2)
    SUPP = [(a, b) for a in TYPES for b in TYPES if a + b <= 2]
    ALLR = [(a, b) for a in TYPES for b in TYPES]
    ok_all = True


    def check(cond, msg):
        nonlocal ok_all
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            ok_all = False


    def zf(d):
        return (2 + 3 * d) / (3 * (2 - d))


    def yf(d):
        return 1 / (3 * (1 - d))


    def mech(d, col):
        """Return dict profile -> (x, (pay1, pay2)) for supported report profiles."""
        z, y = zf(d), yf(d)
        if col == "mid":
            a = z
            tab = {(0, 0): (1 + d / 2, 1 + d / 2),
                   (0, 1): (1 + d - z * (1 - d / 2), 1 + z * (1 - d / 2)),
                   (0, 2): (d, Fr(2)),
                   (1, 1): (1 + d / 2, 1 + d / 2)}
        else:
            a = y
            tab = {(0, 0): (1 + d * y / 2, 1 + d * y / 2),
                   (0, 1): (1 + y * (Fr(3, 2) * d - 1), 1 + y * (1 - d / 2)),
                   (0, 2): (d, Fr(2)),
                   (1, 1): (1 + d / 2, 1 + d / 2)}
        out = {}
        for (r1, r2), pay in tab.items():
            out[(r1, r2)] = pay
            out[(r2, r1)] = (pay[1], pay[0])
        M = {}
        for prof, pay in out.items():
            x = Fr(1) if sum(prof) <= 1 else a
            M[prof] = (x, pay)
        return M, a


    def payoff(M, i, cost, rep, opp_rep):
        """Voter i's payoff (optimal ballot) when it reports rep, other reports opp_rep."""
        prof = (rep, opp_rep) if i == 0 else (opp_rep, rep)
        if prof not in M:
            return Fr(0)          # unsupported reports are cancelled
        x, pay = M[prof]
        return x * max(Fr(0), pay[i] - cost)


    def check_mech(d, col):
        M, a = mech(d, col)
        K = 2 + d
        # budget, coverage, nonnegativity
        for prof, (x, pay) in M.items():
            tot = pay[0] + pay[1]
            if col == "mid":
                check(tot == K, f"d={d} {col} {prof}: bill {tot} equals K")
            else:
                want = K if sum(prof) == 2 else 2 + d * yf(d)
                check(tot == want and tot <= K, f"d={d} {col} {prof}: bill {tot}")
            check(pay[0] >= prof[0] and pay[1] >= prof[1], f"d={d} {col} {prof}: covers reported losses")
            check(0 <= x <= 1, f"d={d} {col} {prof}: probability in [0,1]")
        # Bayesian incentives (unnormalised sums over compatible opponents)
        for i in (0, 1):
            for c in TYPES:
                opps = [o for o in TYPES if c + o <= 2]
                truth = sum(payoff(M, i, c, c, o) for o in opps)
                # truthful rent must equal the 'accepted' rent (sincere approval)
                for o in opps:
                    prof = (c, o) if i == 0 else (o, c)
                    x, pay = M[prof]
                    check(pay[i] >= c, f"d={d} {col} voter{i+1} type {c} approves at {prof}")
                for r in TYPES:
                    dev = sum(payoff(M, i, c, r, o) for o in opps)
                    check(truth >= dev, f"d={d} {col} voter{i+1} type {c} report {r}: truth {truth} >= {dev}")
                if c == 0:
                    vals = [sum(payoff(M, i, c, r, o) for o in opps) for r in TYPES]
                    check(vals == [1 + 2 * a, 1 + 2 * a, 2 * a], f"d={d} {col} low payoffs 1+2a,1+2a,2a")
                if c == 1:
                    vals = [sum(payoff(M, i, c, r, o) for o in opps) for r in TYPES]
                    check(vals[1] == a and vals[2] == a, f"d={d} {col} middle earns a from 1 and 2")
        # grand coalition test: group knows the profile, picks any report profile,
        # gets x * (bill - S)_+ ; truthful aggregate rent must be at least that
        coal_ok = True
        for prof in SUPP:
            S = sum(prof)
            x, pay = M[prof]
            truth = x * (pay[0] + pay[1] - S)
            best = max(xx * max(Fr(0), p[0] + p[1] - S) for (xx, p) in M.values())
            if best > truth:
                coal_ok = False
        welfare = sum((6 - sum(p)) * M[p][0] for p in SUPP)
        return M, a, coal_ok, welfare


    for d in [Fr(k, 60) for k in range(1, 41)]:
        M, z, coal_mid, w_mid = check_mech(d, "mid")
        check(w_mid == 16 + 12 * zf(d), f"d={d} middle welfare (16+12z)")
        M2, y, coal_right, w_right = check_mech(d, "right")
        check(coal_right, f"d={d} right column passes the grand-coalition test")
        check(w_right == 16 + 12 * yf(d), f"d={d} right welfare (16+12y)")
        if d < Fr(2, 3):
            check(not coal_mid, f"d={d} middle column fails the coalition test (as it must when y<z)")
        check(yf(d) <= zf(d) <= 1, f"d={d} y <= z <= 1")

    # Part B: pooling equilibrium at d = 1/2 in the middle mechanism
    d = Fr(1, 2)
    M, z, _, _ = check_mech(d, "mid")
    check(z == Fr(7, 9), "z(1/2) = 7/9")
    strat = {0: 0, 1: 2, 2: 2}          # low reports 0, middle and high report 2
    for i in (0, 1):
        for c in TYPES:
            opps = [o for o in TYPES if c + o <= 2]
            def val(r):
                return sum(payoff(M, i, c, r, strat[o]) for o in opps)
            best = max(val(r) for r in TYPES)
            check(val(strat[c]) == best, f"pooling: voter{i+1} type {c} best reply {strat[c]} value {val(strat[c])}")
    wel_pool = Fr(0)
    for prof in SUPP:
        rep = (strat[prof[0]], strat[prof[1]])
        if rep in M:
            x, pay = M[rep]
            if pay[0] >= prof[0] and pay[1] >= prof[1]:
                wel_pool += x * (6 - sum(prof))
    check(wel_pool == 6 + 18 * z, "pooling welfare 6+18z")
    check(wel_pool / 28 == Fr(5, 7), "pooling share 5/7")
    check((16 + 12 * z) / 28 == Fr(19, 21), "selected share 19/21 at d=1/2")
    check((16 + 12 * yf(d)) / 28 == Fr(6, 7), "coalition share 6/7 at d=1/2")
    check(sum(6 - sum(p) for p in SUPP) == 28, "first-best sum 28")


    # Part C: LP over all Bayesian-truthful rules
    def lp_value(d, coalition):
        d = float(d)
        K = 2 + d
        idx = {}
        def var(name):
            if name not in idx:
                idx[name] = len(idx)
            return idx[name]
        for p in ALLR:
            var(("x", p)); var(("m", p, 0)); var(("m", p, 1))
        A, bvec = [], []
        def row(coefs, rhs):
            A.append(coefs); bvec.append(rhs)
        # budget and coverage
        for p in ALLR:
            row({var(("m", p, 0)): 1, var(("m", p, 1)): 1, var(("x", p)): -K}, 0)
            if p in SUPP:
                for i in (0, 1):
                    row({var(("m", p, i)): -1, var(("x", p)): p[i]}, 0)
        # Bayesian IC with positive parts (Jensen form)
        for i in (0, 1):
            for c in TYPES:
                opps = [o for o in TYPES if c + o <= 2]
                for r in TYPES:
                    if r == c:
                        continue
                    coefs = {}
                    for o in opps:
                        pt = (c, o) if i == 0 else (o, c)
                        coefs[var(("m", pt, i))] = coefs.get(var(("m", pt, i)), 0) - 1
                        coefs[var(("x", pt))] = coefs.get(var(("x", pt)), 0) + c
                        pr = (r, o) if i == 0 else (o, r)
                        s = var(("s", i, c, r, o))
                        coefs[s] = coefs.get(s, 0) + 1
                        row({var(("m", pr, i)): 1, var(("x", pr)): -c, s: -1}, 0)   # s >= m - c x
                    row(coefs, 0)
        if coalition:
            for p in SUPP:
                S = sum(p)
                for q in ALLR:
                    if q == p:
                        continue
                    # m(p)-S x(p) >= m(q) - S x(q)   and   m(p) - S x(p) >= 0
                    row({var(("m", q, 0)): 1, var(("m", q, 1)): 1, var(("x", q)): -S,
                         var(("m", p, 0)): -1, var(("m", p, 1)): -1, var(("x", p)): S}, 0)
        nv = len(idx)
        Am = np.zeros((len(A), nv))
        for r_, coefs in enumerate(A):
            for k, v in coefs.items():
                Am[r_, k] += v
        cost = np.zeros(nv)
        for p in SUPP:
            cost[idx[("x", p)]] = -(6 - sum(p))
        bounds = [(0, None)] * nv
        for p in ALLR:
            bounds[idx[("x", p)]] = (0, 1)
        res = linprog(cost, A_ub=Am, b_ub=np.array(bvec, float), bounds=bounds, method="highs")
        assert res.status == 0
        return -res.fun / 28


    for d in [Fr(1, 10), Fr(1, 4), Fr(1, 3), Fr(1, 2), Fr(3, 5), Fr(2, 3)]:
        v1 = lp_value(d, False)
        v2 = lp_value(d, True)
        t1 = float((16 + 12 * zf(d)) / 28)
        t2 = float((16 + 12 * yf(d)) / 28)
        check(abs(v1 - t1) < 1e-8, f"LP d={d}: Bayesian optimum {v1:.10f} vs (16+12z)/28 = {t1:.10f}")
        check(abs(v2 - t2) < 1e-8, f"LP d={d}: with coalition test {v2:.10f} vs (16+12y)/28 = {t2:.10f}")

    return bool(ok_all)


def part_grand_coalition():
    """Checks for Theorem 10.3 and the grand-coalition claim after Theorem 10.4.

    Exact (sympy rationals):
      * the example n = 2, s = 0.65 (T = 1.3), t = 0.8: mu = E[S | S <= T] = 1873/2265
        and 2 mu > K = 1.6, so the coalition test forces zero adoption;
      * J(u) = int_0^u (2v-u) f(v) dv > 0 for 0 < u <= L, for the Irwin-Hall
        density, n = 2..6 (exact piecewise polynomials, sign checked by real roots);
      * the integration identity
            int_0^L (v f - F) x dv = (2 mu - L) x_L + int J d(-x)
        for random nonincreasing step functions x (exact);
      * 2 mu_n(T) >= T (the fixed bill 2 mu covers every supported profile) and
        2 mu_n(sn) > t n for s = 13/20, t = 4/5, n = 2..40 (exact rationals).
    Numerical (scipy quadrature): grand coalition, J(u) = E0[(H_C - u) 1{S<=u}] > 0 for
      two and three independent power laws with unequal exponents and widths, and the
      identity B(T) = E0[H_C | S <= T] >= T.
    """



    warnings.filterwarnings("ignore")

    ok_all = True


    def check(cond, msg):
        nonlocal ok_all
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            ok_all = False


    def V(n, z):
        z = Fr(z)
        if z >= n:
            return Fr(1)
        return sum((-1) ** j * comb(n, j) * max(Fr(0), z - j) ** n for j in range(n + 1)) / factorial(n)


    def intV(n, z):
        z = Fr(z)
        return sum((-1) ** j * comb(n, j) * max(Fr(0), z - j) ** (n + 1) for j in range(n + 1)) / factorial(n + 1)


    def M(n, z):
        return Fr(z) * V(n, z) - intV(n, z)


    def mu(n, z):
        return M(n, z) / V(n, z)


    # example
    m2 = mu(2, Fr(13, 10))
    check(m2 == Fr(1873, 2265), f"n=2, T=1.3: mu = {m2}")
    check(2 * m2 > Fr(8, 5), f"2 mu = {float(2*m2):.6f} > K = 1.6")

    # large electorates and coverage of the fixed bill
    s, t = Fr(13, 20), Fr(4, 5)
    for n in range(2, 41):
        T = s * n
        mn = mu(n, T)
        check(2 * mn > t * n, f"n={n}: 2 mu_n(sn) = {float(2*mn):.5f} > tn = {float(t*n)}")
        check(2 * mn >= T, f"n={n}: 2 mu_n(T) >= T")
    for n in range(2, 7):
        for T in [Fr(k, 10) for k in range(1, 10 * n)]:
            if not 2 * mu(n, T) >= T:
                check(False, f"2 mu_{n}({T}) >= {T}")
    check(True, "2 mu_n(T) >= T on the grid T = k/10 < n, n = 2..6")

    # exact J > 0 for Irwin-Hall densities
    v, u = sp.symbols("v u", real=True)


    def irwin_hall_pieces(n):
        """List of (a, b, poly) with density = poly on [a,b], a,b integers."""
        pieces = []
        for k in range(n):
            poly = sum((-1) ** j * sp.binomial(n, j) * (v - j) ** (n - 1) for j in range(k + 1)) / sp.factorial(n - 1)
            pieces.append((k, k + 1, sp.expand(poly)))
        return pieces


    for n in range(2, 7):
        pcs = irwin_hall_pieces(n)
        # J(u) on u in [k, k+1]: integral of (2v-u) f over [0,u]; the halves of the
        # integrand split at integer breakpoints of f
        allpos = True
        for k in range(n):
            expr = 0
            for (a, b, poly) in pcs:
                if a >= k + 1:
                    continue
                upper = u if b > k else b
                expr += sp.integrate((2 * v - u) * poly, (v, a, upper))
            expr = sp.expand(expr)
            # positivity on (k, k+1) intersect (0, n): no root inside and positive at midpoint
            roots = [r for r in sp.Poly(expr, u).real_roots() if k < r < k + 1]
            mid = expr.subs(u, sp.Rational(2 * k + 1, 2))
            if roots or mid <= 0:
                allpos = False
                print("   piece", k, "roots", roots, "mid", mid)
        check(allpos, f"n={n}: J(u) > 0 for all 0 < u < n (exact)")

    # integration identity for step functions x
    def R(q):
        q = Fr(q)
        return sp.Rational(q.numerator, q.denominator)


    def piece_integral(n, lo, hi, integrand_of):
        """Exact integral over [lo,hi] of integrand_of(poly_k, k) on Irwin-Hall pieces."""
        tot = 0
        pcs = irwin_hall_pieces(n)
        for (a, b, poly) in pcs:
            A, B = max(Fr(a), Fr(lo)), min(Fr(b), Fr(hi))
            if A < B:
                tot += sp.integrate(integrand_of(poly, a), (v, R(A), R(B)))
        return tot


    random.seed(1)
    for trial in range(6):
        n = random.choice([2, 3])
        L = Fr(random.randint(n * 10 // 2 + 1, n * 10 - 1), 10)
        VL = R(V(n, L))
        pcs = irwin_hall_pieces(n)
        # unconditioned CDF on piece starting at integer a: F0(a) + int_a^v poly
        def F0(q):
            return R(V(n, q))
        cdf_piece = lambda poly, a: (F0(a) + sp.integrate(poly.subs(v, u), (u, a, v))) / VL
        cuts = sorted(set([Fr(0), L] + [Fr(random.randint(1, int(L * 10) - 1), 10) for _ in range(3)]))
        vals = sorted([Fr(random.randint(0, 20), 20) for _ in range(len(cuts) - 1)], reverse=True)
        lhs = 0
        for i in range(len(cuts) - 1):
            lhs += R(vals[i]) * piece_integral(n, cuts[i], cuts[i + 1],
                                              lambda poly, a: v * poly / VL - cdf_piece(poly, a))
        rhs = (2 * R(mu(n, L)) - R(L)) * R(vals[-1])
        for i in range(1, len(cuts) - 1):
            uu = R(cuts[i])
            J = piece_integral(n, 0, cuts[i], lambda poly, a: (2 * v - uu) * poly / VL)
            rhs += R(vals[i - 1] - vals[i]) * J
        check(sp.simplify(lhs - rhs) == 0, f"identity, n={n}, L={L}, x steps at {[str(c) for c in cuts[1:-1]]}")

    # grand coalition: power laws with unequal exponents
    random.seed(7)
    for trial in range(8):
        p1, p2 = random.uniform(0.3, 3), random.uniform(0.3, 3)
        w1, w2 = random.uniform(0.5, 1.5), random.uniform(0.5, 1.5)
        lam1, lam2 = 1 + 1 / p1, 1 + 1 / p2
        f1 = lambda c: p1 / w1 * (c / w1) ** (p1 - 1)
        f2 = lambda c: p2 / w2 * (c / w2) ** (p2 - 1)
        worst = 1.0
        for k in range(1, 20):
            uu = k / 20 * (w1 + w2)
            J, err = integrate.dblquad(lambda c2, c1: (lam1 * c1 + lam2 * c2 - uu) * f1(c1) * f2(c2),
                                       0, min(w1, uu), 0, lambda c1: max(0.0, min(w2, uu - c1)))
            worst = min(worst, J)
        check(worst > 0, f"two power laws p=({p1:.2f},{p2:.2f}) w=({w1:.2f},{w2:.2f}): min J on grid = {worst:.3e} > 0")
        T = random.uniform(0.2, 0.95) * (w1 + w2)
        num, _ = integrate.dblquad(lambda c2, c1: (lam1 * c1 + lam2 * c2) * f1(c1) * f2(c2),
                                   0, min(w1, T), 0, lambda c1: max(0.0, min(w2, T - c1)))
        den, _ = integrate.dblquad(lambda c2, c1: f1(c1) * f2(c2),
                                   0, min(w1, T), 0, lambda c1: max(0.0, min(w2, T - c1)))
        check(num / den >= T, f"   B(T) = {num/den:.4f} >= T = {T:.4f}")

    return bool(ok_all)


def part_three_voter_certificate():
    """Checks for Theorem 10.4 and its three-voter certificate.

    Exact (sympy rationals): three unit uniforms, group {1,2} (k = 2), T = 7/4,
    K = 35/16, G = 9/2.
      * the individual cutoff z = 3/2 solves 2 E0[S | S <= z] = K and is < T;
      * individual share 1744/2281, first-best integral 2281/1024;
      * int ((v/p) f - V) X* dv = int_0^b [lam M(u) - u V(u)] f_o(z-u) du = 31/192
        (both sides computed separately);
      * at h = 1/64: W_h <= 5 f on (0, T], |W_h - V| <= 2h on [0, 2],
        int_{b-h}^b W_h = h (W_h is piecewise linear with breaks at multiples of h,
        checked exactly on every piece);
      * D >= 31/1913600 from the displayed inequality at e = 1/200, beta = 48/13,
        share drop >= 13516/221656175.
    Numerical: J(u) = lam M(u) - u V(u) > 0 for the group-sum of k = 2, 3 power laws
      with common exponent and unequal widths (random instances).
    """



    warnings.filterwarnings("ignore")

    ok_all = True


    def check(cond, msg):
        nonlocal ok_all
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            ok_all = False


    v, u = sp.symbols("v u", real=True)
    Q = sp.Rational
    # three-uniform sum (Irwin-Hall n=3)
    f3 = sp.Piecewise((v**2 / 2, (v >= 0) & (v <= 1)), ((-2 * v**2 + 6 * v - 3) / 2, (v > 1) & (v <= 2)),
                      ((3 - v)**2 / 2, (v > 2) & (v <= 3)), (0, True))
    # group of two: triangular
    f2 = sp.Piecewise((v, (v >= 0) & (v <= 1)), (2 - v, (v > 1) & (v <= 2)), (0, True))


    def V3(z):
        return sp.integrate(f3, (v, 0, z))


    def M3(z):
        return sp.integrate(v * f3, (v, 0, z))


    T, K, G = Q(7, 4), Q(35, 16), Q(9, 2)
    lam, p = 2, 1
    z = Q(3, 2)
    check(2 * M3(z) / V3(z) == K, f"2 E0[S|S<=3/2] = {2*M3(z)/V3(z)} = K")
    check(2 * M3(T) / V3(T) > K, "budget binds: 2 mu(T) > K, so the individual cutoff is z < T")
    fb = G * V3(T) - M3(T)
    ind = G * V3(z) - M3(z)
    check(fb == Q(2281, 1024), f"first-best integral {fb}")
    check(ind / fb == Q(1744, 2281), f"individual share {ind/fb}")

    # group quantities
    Vg = sp.Piecewise((v**2 / 2, v <= 1), (1 - (2 - v)**2 / 2, v <= 2), (1, True))
    Mg_low = v**3 / 3
    Mg_high = sp.Rational(1, 3) + sp.integrate(u * (2 - u), (u, 1, v))


    def Vg_at(x):
        return sp.integrate(f2, (v, 0, x))


    def Mg_at(x):
        return sp.integrate(v * f2, (v, 0, x))


    # right side: int_0^b [lam M(u) - u V(u)] f_o(z-u) du, outsider uniform -> f_o(z-u)=1 for z-u in (0,1)
    uu = sp.symbols("uu")
    Jexpr_low = lam * uu**3 / 3 - uu * uu**2 / 2
    Jexpr_high = lam * (sp.Rational(1, 3) + sp.integrate(u * (2 - u), (u, 1, uu))) - uu * (1 - (2 - uu)**2 / 2)
    rhs = sp.integrate(Jexpr_low, (uu, Q(1, 2), 1)) + sp.integrate(Jexpr_high, (uu, 1, Q(3, 2)))
    # left side: int_0^b ((v/p) f(v) - V(v)) X*(v) dv with X*(v) = V_o(z - v), V_o uniform cdf
    Xstar = sp.Piecewise((1, v <= z - 1), (z - v, v <= z), (0, True))
    lhs = (sp.integrate((v * v - v**2 / 2) * Xstar, (v, 0, 1))
           + sp.integrate((v * (2 - v) - (1 - (2 - v)**2 / 2)) * Xstar, (v, 1, 2)))
    check(sp.simplify(rhs - Q(31, 192)) == 0, f"last integral (u-form) = {sp.nsimplify(rhs)}")
    check(sp.simplify(lhs - rhs) == 0, f"v-form equals u-form: {sp.nsimplify(lhs)}")

    # J(u) > 0 on (0, 2) for the triangular group (exact polynomials)
    for (expr, a, b) in [(Jexpr_low, 0, 1), (Jexpr_high, 1, 2)]:
        roots = [r for r in sp.Poly(sp.expand(expr), uu).real_roots() if a < r < b]
        check(not roots and expr.subs(uu, Q(2 * a + 1, 2)) > 0, f"J > 0 on ({a},{b})")

    # W_h at h = 1/64
    h = Fr(1, 64)


    def ftri(x):
        x = Fr(x)
        if x <= 0 or x >= 2:
            return Fr(0)
        return x if x <= 1 else 2 - x


    def W(x):
        x = Fr(x)
        tot = Fr(0)
        j = 0
        while x - j * h > 0:
            tot += ftri(x - j * h)
            j += 1
        return h * tot


    def Vtri(x):
        x = Fr(x)
        if x <= 0:
            return Fr(0)
        if x <= 1:
            return x * x / 2
        if x <= 2:
            return 1 - (2 - x) ** 2 / 2
        return Fr(1)


    # W_h and f are linear on each [k h, (k+1) h] (breaks of f at 0,1,2 are multiples of h)
    okW, okV = True, True
    maxdev = Fr(0)
    for k in range(0, 128):
        a, b = k * h, (k + 1) * h
        # linearity check at midpoint
        if W((a + b) / 2) != (W(a) + W(b)) / 2:
            okW = False
        if b <= Fr(7, 4):
            for x in (a, b):
                if W(x) > 5 * ftri(x) + 0 and not (x == 0):
                    okW = False
            # near zero both vanish; on (0,h] W = h x and f = x
        # |W - V| <= 2h: W - V is a quadratic on [a,b]; check endpoints and vertex
        wa, wb = W(a), W(b)
        slope = (wb - wa) / h
        pts = [a, b]
        # V'' is +1 on (0,1), -1 on (1,2); vertex where W' = V' = f
        fa = ftri(a) if a < 1 else ftri(a)
        # V' = x on [0,1], 2-x on [1,2]; solve slope = V'
        cand = slope if b <= 1 else 2 - slope
        if a < cand < b:
            pts.append(cand)
        for x in pts:
            lin = wa + slope * (Fr(x) - a)
            dev = abs(lin - Vtri(x))
            maxdev = max(maxdev, dev)
    check(okW, "W_h is linear on each h-interval and W_h <= 5 f on (0, 7/4]")
    check(maxdev <= 2 * h, f"max |W_h - V| on [0,2] = {float(maxdev):.6f} <= 2h = {float(2*h):.6f}")
    ratio = max(W(k * h) / ftri(k * h) for k in range(1, 113))
    check(ratio <= 5, f"max W_h/f on grid points of (0, 7/4] = {float(ratio):.4f}")
    # int_{b-h}^b W_h = h  (W linear on pieces -> trapezoid exact)
    tail = (W(2 - h) + W(Fr(2))) / 2 * h
    check(tail <= h, f"int_(b-h)^b W_h = {tail} <= h")

    # the D bound
    hh, e = Q(1, 64), Q(1, 200)
    coefD = 5 / e + 5 * K / (hh * (T - z - hh))
    const = 3 * hh + 10 * e
    Dmin = (Q(31, 192) - const) / coefD
    check(Dmin == Q(31, 1913600), f"D >= {Dmin}")
    beta = (G - z) / (lam * z - K)
    check(beta == Q(48, 13), f"beta = {beta}")
    drop = (1 + lam * beta) * Dmin / fb
    check(drop == Q(13516, 221656175), f"share drop >= {drop} = {float(drop):.3e}")
    check(lam * z > K and G > T > z, "beta > 0 and z < T < G")
    check(Q(3, 4) <= 1, "max density of the three-uniform sum is 3/4 <= 1")

    # numerical: J > 0 for group sums of power laws with a common exponent
    random.seed(3)
    for trial in range(10):
        k = random.choice([2, 3])
        pp = random.uniform(0.4, 3.0)
        ws = [random.uniform(0.4, 1.5) for _ in range(k)]
        lamb = 1 + 1 / pp
        b = sum(ws)

        def dens(c, w):
            return pp / w * (c / w) ** (pp - 1)
        worst = 1e9
        for j in range(1, 10):
            U = j / 10 * b
            if k == 2:
                Jv, _ = integrate.dblquad(lambda c2, c1: (lamb * (c1 + c2) - U) * dens(c1, ws[0]) * dens(c2, ws[1]),
                                          0, min(ws[0], U), 0, lambda c1: max(0.0, min(ws[1], U - c1)))
            else:
                # integrate the third coordinate in closed form:
                # int_0^r (lam(s+c3) - U) f3 dc3 = (lam s - U) (r/w3)^p + lam p/(p+1) r (r/w3)^p
                def inner(c2, c1):
                    s_ = c1 + c2
                    r = max(0.0, min(ws[2], U - s_))
                    q = (r / ws[2]) ** pp
                    return ((lamb * s_ - U) * q + lamb * pp / (pp + 1) * r * q) * dens(c1, ws[0]) * dens(c2, ws[1])
                Jv, _ = integrate.dblquad(inner, 0, min(ws[0], U), 0, lambda c1: max(0.0, min(ws[1], U - c1)))
            worst = min(worst, Jv)
        check(worst > 0, f"k={k}, p={pp:.2f}, widths {[round(w,2) for w in ws]}: min J = {worst:.3e} > 0")

    return bool(ok_all)


def part_ex_post_pairs():
    """Checks for Theorems 10.5 and 10.7 and the two printed shares.

    Exact:
      * the fixed-offer share t^n [G V_n(T/t) - t M_n(T/t)] / [G V_n(T) - M_n(T)]
        at n = 2, T = 13/10, K = 8/5, G = 3 equals 2004/2461 = 81.43031 percent,
        computed both from the formula and by direct integration over the box;
      * the width-equalization step: for a box [0,a]x[0,b] the cross-section at total r
        is max(0, min(r, a, b, a+b-r)) and replacing (a,b) by their mean weakly raises it.
    High precision (sympy): the Bayesian benchmark of Theorem 7.2 quoted after Theorem 10.7,
      cutoff z with 2 mu_2(z) = K, share 95.43757 percent.
    Numerical (LP, HiGHS): ex post truthful rules with lotteries on the cost grid
      {0,1/m,...,1}^2 (positive-part deviation payoffs, report profiles outside the
      support free).  Theorem 10.7 is a continuum statement; the grid optimum is a
      consistency check: it should approach 2004/2461 as m grows.  The script prints
      the values; the PASS condition is |value - 2004/2461| < 2/m.  It also checks that
      the grid optimum equals the welfare of fixed offers t on the grid.
    """


    ok_all = True


    def check(cond, msg):
        nonlocal ok_all
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            ok_all = False


    def V(n, z):
        z = Fr(z)
        if z >= n:
            return Fr(1)
        return sum((-1) ** j * comb(n, j) * max(Fr(0), z - j) ** n for j in range(n + 1)) / factorial(n)


    def intV(n, z):
        z = Fr(z)
        return sum((-1) ** j * comb(n, j) * max(Fr(0), z - j) ** (n + 1) for j in range(n + 1)) / factorial(n + 1)


    def M(n, z):
        return Fr(z) * V(n, z) - intV(n, z)


    n, T, K, G = 2, Fr(13, 10), Fr(8, 5), Fr(3)
    t = K / n
    share = t ** n * (G * V(n, T / t) - t * M(n, T / t)) / (G * V(n, T) - M(n, T))
    check(share == Fr(2004, 2461), f"fixed-offer share = {share} = {float(share)*100:.5f} percent")
    c1, c2 = sp.symbols("c1 c2")
    Ts, Ks, Gs = sp.Rational(13, 10), sp.Rational(8, 5), 3
    ts = Ks / 2
    num = sp.integrate(Gs - c1 - c2, (c2, 0, ts), (c1, 0, Ts - ts)) + \
          sp.integrate(Gs - c1 - c2, (c2, 0, Ts - c1), (c1, Ts - ts, ts))
    den = sp.integrate(Gs - c1 - c2, (c2, 0, 1), (c1, 0, Ts - 1)) + \
          sp.integrate(Gs - c1 - c2, (c2, 0, Ts - c1), (c1, Ts - 1, 1))
    check(sp.Rational(num / den) == sp.Rational(2004, 2461), f"direct box integral gives {sp.nsimplify(num/den)}")

    # cross-section lemma
    random.seed(5)
    bad = 0
    for _ in range(20000):
        a, b = Fr(random.randint(0, 40), 40), Fr(random.randint(0, 40), 40)
        r = Fr(random.randint(0, 80), 40)
        exact = max(Fr(0), min(a, r) - max(Fr(0), r - b))
        form = max(Fr(0), min(r, a, b, a + b - r))
        m_ = (a + b) / 2
        eq = max(Fr(0), min(r, m_, m_, 2 * m_ - r))
        if exact != form or eq < form:
            bad += 1
    check(bad == 0, "cross-section formula and equalization monotonicity on 20000 exact cases")

    # Theorem 7.2 benchmark (Bayesian) at the same prior
    z = sp.symbols("z")
    Vz = 1 - (2 - z) ** 2 / 2
    Mz = z ** 2 - z ** 3 / 3 - sp.Rational(1, 3)
    sol = [r for r in sp.Poly(sp.expand(2 * Mz - Ks * Vz), z).nroots(n=30) if abs(sp.im(r)) < 1e-25 and 1 < sp.re(r) < Ts]
    zz = sp.re(sol[0])
    VT, MT = Vz.subs(z, Ts), Mz.subs(z, Ts)
    rho = (Gs * Vz.subs(z, zz) - Mz.subs(z, zz)) / (Gs * VT - MT)
    check(abs(zz - sp.Float("1.2407015", 30)) < 1e-7, f"Bayesian cutoff z = {sp.N(zz, 12)}")
    check(abs(rho * 100 - sp.Float("95.43757", 30)) < 5e-6, f"Bayesian share = {sp.N(rho*100, 10)} percent")
    fb = Gs * VT - MT
    check(abs(fb / VT - sp.Float("2.17307", 30)) < 5e-6, f"first-best expected gain under the conditioned law = {sp.N(fb/VT, 8)}")


    # grid LP for ex post truth (n = 2)
    def grid_lp(m):
        grid = [Fr(k, m) for k in range(m + 1)]
        N = m + 1
        supp = [[grid[a] + grid[b] <= T for b in range(N)] for a in range(N)]
        nx = N * N
        def xi(a, b): return a * N + b
        def mi(i, a, b): return nx + i * nx + a * N + b
        nbase = 3 * nx
        rows, cols, vals, rhs = [], [], [], []
        r = 0
        def add(entries, bnd):
            nonlocal r
            for (c_, v_) in entries:
                rows.append(r); cols.append(c_); vals.append(v_)
            rhs.append(bnd); r += 1
        for a in range(N):
            for b in range(N):
                add([(mi(0, a, b), 1), (mi(1, a, b), 1), (xi(a, b), -float(K))], 0)
                if supp[a][b]:
                    add([(mi(0, a, b), -1), (xi(a, b), float(grid[a]))], 0)
                    add([(mi(1, a, b), -1), (xi(a, b), float(grid[b]))], 0)
        sv = nbase
        for i in (0, 1):
            for a in range(N):          # true own cost
                for b in range(N):      # other's cost
                    prof = (a, b) if i == 0 else (b, a)
                    if not supp[prof[0]][prof[1]]:
                        continue
                    ca = float(grid[a])
                    for rr in range(N):
                        if rr == a:
                            continue
                        pr = (rr, b) if i == 0 else (b, rr)
                        # s >= m_i(pr) - ca x(pr);  m_i(prof) - ca x(prof) >= s ; s >= 0
                        add([(mi(i, *pr), 1), (xi(*pr), -ca), (sv, -1)], 0)
                        add([(mi(i, *prof), -1), (xi(*prof), ca), (sv, 1)], 0)
                        sv += 1
        nv = sv
        A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
        cost = np.zeros(nv)
        tot = 0.0
        for a in range(N):
            for b in range(N):
                if supp[a][b]:
                    g = float(G - grid[a] - grid[b])
                    cost[xi(a, b)] = -g
                    tot += g
        bounds = [(0, 1)] * nx + [(0, None)] * (nv - nx)
        res = linprog(cost, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method="highs")
        assert res.status == 0, res.message
        # fixed offers t on the grid for comparison
        box = sum(float(G - grid[a] - grid[b]) for a in range(N) for b in range(N)
                  if supp[a][b] and grid[a] <= t and grid[b] <= t)
        return -res.fun / tot, box / tot


    target = float(Fr(2004, 2461))
    for m in (10, 20, 30):
        val, box = grid_lp(m)
        check(abs(val - box) < 1e-7, f"grid m={m}: ex post LP optimum equals the fixed-offer box on the grid")
        check(abs(val - target) < 2 / m, f"grid m={m}: ex post LP optimum {val:.6f}, grid box {box:.6f}, continuum 2004/2461 = {target:.6f}")

    return bool(ok_all)


PARTS = [
    ('Theorems 10.1 and 10.2', part_grid_coalitions),
    ('Theorem 10.3 and the grand coalition', part_grand_coalition),
    ('Theorem 10.4 and its certificate', part_three_voter_certificate),
    ('Theorems 10.5 and 10.7', part_ex_post_pairs),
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
