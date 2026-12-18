"""Section 7, financing a cutoff with uniform losses: Theorems 7.1, 7.2 and 7.4, Lemma 7.3, Corollary 7.5, the
two-voter example and the table of finite electorates.

1. The two-voter example: the cubic 5z^3 - 21z^2 + 24z - 7, exact rational brackets for the cutoff, the passage
   probability, the two gains and rho_2 = 0.954375700242; the identities of the proof of Theorem 7.4 (sympy); the
   payment rule at five cutoffs in 30-digit arithmetic (coverage, cap, balance, row totals, deviations);
   2004/2461 and 1873/2265 (exact).
2. Theorem 7.2 in exact rational arithmetic for n = 2 to 128, the table of Section 7, twelve other budgets, the
   constants of Corollary 7.5 (40 digits) and the exact/asymptotic comparison up to n = 256 (n = 512 is left out
   because it alone takes about a minute).
3. The construction of Lemma 7.3 for three voters at four cutoffs (floating-point discretization, not a proof):
   invariants, coverage, bill, convex order and interim truth.
Needs numpy, sympy, mpmath. About 90 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/financing/cutoff_financing.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
import sympy as sp
import mpmath as mp
from math import comb, factorial
import numpy as np


def part_two_voter_example():
    """Two-voter financing example (Theorem 7.4 and the boxed example, Section 7).

    Checks, from the definitions of the text:
      1. A(u) and M(u) are the volume and total-cost moment of {c1+c2 <= u} on [0,1]^2.
      2. The cutoff equation 2M(z) = K A(z) on (1, 2) reduces to 5z^3 - 21z^2 + 24z - 7 = 0
         at s = 0.65, t = 0.8 (L = 1.3, K = 1.6, G = 3).
      3. Exact rational brackets for the cutoff, the passage probability, the two expected
         gains and the retained share rho_2 (printed: 0.954375700241634 < rho_2 < ...635).
      4. The closed-form identities used in the proof of Theorem 7.4, symbolically:
         D = (2-z)(z^2+2z-2)/(6A(z)), H(a) = aD, H(v)+H(z-v) = v(z-v)D,
         k h'(v) = 2h(v) + h(k) - 1, and the linear case z <= 1.
      5. Numerically (50-digit arithmetic) on grids, for the example cutoff and for
         other cutoffs in (1,2): coverage p(v,y) >= v, p <= 1, budget balance, equal row
         totals, and the deviation bound (true type u claiming v), including clipped sections.
      6. The equal-price share 2004/2461 at t = 0.8 and 1873/2265 = mu_2(1.3).
    """

    ok = True


    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and bool(cond)


    u, z, v, w, x = sp.symbols('u z v w x', positive=True)

    # 1. A and M from the triangular density of c1 + c2
    f_lo = x            # density of the sum on [0,1]
    f_hi = 2 - x        # density on [1,2]
    A_lo = sp.integrate(f_lo, (x, 0, u))
    A_hi = sp.integrate(f_lo, (x, 0, 1)) + sp.integrate(f_hi, (x, 1, u))
    M_lo = sp.integrate(x * f_lo, (x, 0, u))
    M_hi = sp.integrate(x * f_lo, (x, 0, 1)) + sp.integrate(x * f_hi, (x, 1, u))
    check("A(u) = u^2/2 for u<=1", sp.simplify(A_lo - u**2 / 2) == 0)
    check("A(u) = 1-(2-u)^2/2 for u>1", sp.simplify(A_hi - (1 - (2 - u)**2 / 2)) == 0)
    check("M(u) = u^3/3 for u<=1", sp.simplify(M_lo - u**3 / 3) == 0)
    check("M(u) = 1-(2-u)^2+(2-u)^3/3 for u>1",
          sp.simplify(M_hi - (1 - (2 - u)**2 + (2 - u)**3 / 3)) == 0)

    A_hi_z = A_hi.subs(u, z)
    M_hi_z = M_hi.subs(u, z)

    # 2. cutoff equation
    S_, T_, G_ = sp.Rational(13, 20), sp.Rational(4, 5), sp.Rational(3, 2)
    L, K, G = 2 * S_, 2 * T_, 2 * G_
    cub = sp.expand(15 * (2 * M_hi_z - K * A_hi_z))
    check("15(2M - K A) = -2(5z^3-21z^2+24z-7)",
          sp.expand(cub + 2 * (5 * z**3 - 21 * z**2 + 24 * z - 7)) == 0)
    # the budget is not enough for full adoption: 2 mu(L) > K
    mu_L = M_hi_z.subs(z, L) / A_hi_z.subs(z, L)
    check("2 mu_2(1.3) = %s > K = 1.6 (full adoption infeasible)" % sp.N(2 * mu_L, 15),
          2 * mu_L > K)
    print("      full budget per voter 2mu_2(L)/2 = %s (table: 0.826932)" % sp.N(mu_L, 15))
    check("full budget per voter rounds to 0.826932", abs(float(mu_L) - 0.826932) < 5e-7)

    # 3. exact root bracket; mu_2 is strictly increasing, so the largest u <= L with
    #    2M <= K A is the unique root of the cubic in (1, 1.3)
    P = sp.Poly(5 * z**3 - 21 * z**2 + 24 * z - 7, z)
    roots_in = [r for r in sp.real_roots(P) if 1 < r < sp.Rational(13, 10)]
    check("exactly one root of the cubic in (1, 1.3)", len(roots_in) == 1)
    # also: below the root 2M < K A (cutoff condition holds), above it fails up to L
    g_expr = sp.lambdify(z, 2 * M_hi_z - K * A_hi_z, 'mpmath')
    mp.mp.dps = 50
    zr = mp.findroot(lambda q: 5 * q**3 - 21 * q**2 + 24 * q - 7, 1.24)
    check("2M-KA < 0 just below root and > 0 on (root, 1.3]",
          g_expr(zr - mp.mpf('1e-6')) < 0 and all(g_expr(zr + (mp.mpf('1.3') - zr) * k / 50) > 0 for k in range(1, 51)))
    # rational bisection
    poly = lambda q: 5 * q**3 - 21 * q**2 + 24 * q - 7
    lo, hi = Fr(1), Fr(13, 10)
    assert poly(lo) * poly(hi) < 0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (poly(mid) > 0) == (poly(lo) > 0):
            lo = mid
        else:
            hi = mid
    print("      cutoff in [%.15f, %.15f]" % (float(lo), float(hi)))
    check("cutoff = 1.240701519262 to 12 places",
          Fr(1240701519262, 10**12) - Fr(1, 2 * 10**12) < lo and hi < Fr(1240701519262, 10**12) + Fr(1, 2 * 10**12))

    def A_f(q):
        return Fr(1) - (2 - q)**2 / 2 if q > 1 else q * q / 2

    def M_f(q):
        return Fr(1) - (2 - q)**2 + (2 - q)**3 / 3 if q > 1 else q**3 / 3

    Lf, Kf, Gf = Fr(13, 10), Fr(8, 5), Fr(3)
    den = Gf * A_f(Lf) - M_f(Lf)
    # G A - M is increasing in z (derivative (G - z) f(z) > 0), A increasing
    pass_lo, pass_hi = A_f(lo) / A_f(Lf), A_f(hi) / A_f(Lf)
    gain_lo, gain_hi = (Gf * A_f(lo) - M_f(lo)) / A_f(Lf), (Gf * A_f(hi) - M_f(hi)) / A_f(Lf)
    fullgain = den / A_f(Lf)
    rho_lo, rho_hi = (Gf * A_f(lo) - M_f(lo)) / den, (Gf * A_f(hi) - M_f(hi)) / den
    print("      passage probability in [%.15f, %.15f]" % (float(pass_lo), float(pass_hi)))
    print("      expected gain in [%.15f, %.15f], full gain %.15f" % (float(gain_lo), float(gain_hi), float(fullgain)))
    print("      rho_2 in [%.18f, %.18f]" % (float(rho_lo), float(rho_hi)))
    def rounds_to(lo_, hi_, s, d):
        c = Fr(s)
        return c - Fr(1, 2 * 10**d) <= lo_ and hi_ <= c + Fr(1, 2 * 10**d)
    check("passage 0.942692594138", rounds_to(pass_lo, pass_hi, '0.942692594138', 12))
    check("expected gain 2.073923707103", rounds_to(gain_lo, gain_hi, '2.073923707103', 12))
    check("full gain 2.173068432671", rounds_to(fullgain, fullgain, '2.173068432671', 12))
    check("rho_2 = 0.954375700242", rounds_to(rho_lo, rho_hi, '0.954375700242', 12))
    check("0.954375700241634 < rho_2 < 0.954375700241635",
          Fr('0.954375700241634') < rho_lo and rho_hi < Fr('0.954375700241635'))
    check("table entry 95.43757%", rounds_to(100 * rho_lo, 100 * rho_hi, '95.43757', 5))
    Bv = 2 * M_f(lo) / A_f(lo)
    print("      bill B = 2M(z)/A(z) at lower bracket = %.15f (binding: = K = 1.6)" % float(Bv))
    check("binding budget B = K at the cutoff (|B-1.6| < 1e-20)", abs(Bv - Kf) < Fr(1, 10**20))

    # 4. symbolic identities of the proof (1 < z < 2)
    a = z - 1
    B = 2 * M_hi_z / A_hi_z
    D = sp.simplify(B - z)
    check("D = (2-z)(z^2+2z-2)/(6A(z))",
          sp.simplify(D - (2 - z) * (z**2 + 2 * z - 2) / (6 * A_hi_z)) == 0)
    H = sp.integrate((z - w) * (w - D), (w, v, 1))
    check("H(a) = a D", sp.simplify(H.subs(v, a) - a * D) == 0)
    k = z - v
    check("H(v) + H(z-v) = v (z-v) D", sp.simplify(H + H.subs(v, z - v) - v * k * D) == 0)
    h = H / (v * k**2)
    hk = h.subs(v, z - v)
    check("k h(v) + v h(k) = D", sp.simplify(k * h + v * hk - D) == 0)
    check("k h'(v) = 2h(v) + h(k) - 1", sp.simplify(k * sp.diff(h, v) - (2 * h + hk - 1)) == 0)
    # D in (0, a]?  needed for H >= 0 on [a,1]: H(a)=aD>0 and H(1)=0 with H' = (z-v)(D-v)
    zz = sp.symbols('zz')
    Dn = sp.lambdify(z, D, 'mpmath')
    grid_z = [1 + mp.mpf(j) / 1000 for j in range(1, 1000)]
    check("0 < D(z) < 1 for z in (1,2) (grid of 999 points)", all(0 < Dn(q) < 1 for q in grid_z))
    check("z^2+2z-2 > 0 on (1,2)", sp.solve(sp.Lt(zz**2 + 2 * zz - 2, 0), zz).as_set().intersect(sp.Interval.open(1, 2)) == sp.S.EmptySet)
    # linear case z <= 1
    y = sp.symbols('y', nonnegative=True)
    p_lin = 2 * z / 3 + (v - y) / 3
    check("z<=1: B = 4z/3", sp.simplify(2 * (z**3 / 3) / (z**2 / 2) - 4 * z / 3) == 0)
    check("z<=1: equal row totals", sp.simplify(sp.integrate(p_lin, (y, 0, z - v)) - sp.integrate(z - y, (y, 0, z - v))) == 0)
    check("z<=1: p(v, z-v) = v + (z-v)/3", sp.simplify(p_lin.subs(y, z - v) - (v + (z - v) / 3)) == 0)

    # 5. numerical tests of the payment rule (mpmath, 30 digits)
    mp.mp.dps = 30


    def make_rule(zq):
        """zq: exact rational cutoff (sympy Rational). Returns B and p(v, y) as mpmath functions."""
        zv = mp.mpf(zq.p) / zq.q
        if zq <= 1:
            Bz = 4 * zv / 3
            return Bz, (lambda vv, yy: 2 * zv / 3 + (vv - yy) / 3)
        Az = 1 - (2 - zq)**2 / 2
        Mz = 1 - (2 - zq)**2 + (2 - zq)**3 / 3
        Bz = 2 * Mz / Az
        Dz = Bz - zq
        az = zq - 1
        Hs = sp.integrate((zq - w) * (w - Dz), (w, v, 1))            # exact polynomial in v
        hs = sp.apart(sp.together(Hs / (v * (zq - v)**2)), v)
        Phi = sp.integrate(hs, v)                                     # closed-form antiderivative
        Phi_f = sp.lambdify(v, Phi, 'mpmath')
        a_m = mp.mpf(az.p) / az.q
        Phi_a = mp.re(Phi_f(a_m))
        def phi(vv):
            return mp.re(Phi_f(vv)) - Phi_a if vv > a_m else mp.mpf(0)
        B_m = mp.mpf(Bz.p) / Bz.q
        return B_m, (lambda vv, yy: B_m / 2 + phi(vv) - phi(yy))


    def test_rule(zq, Lq, N=24):
        zv, Lv = mp.mpf(zq.numerator) / zq.denominator, mp.mpf(Lq.numerator) / Lq.denominator
        Bz, p = make_rule(sp.Rational(zq.numerator, zq.denominator))
        X = lambda vv: min(mp.mpf(1), max(mp.mpf(0), zv - vv))
        b = lambda yy: min(mp.mpf(1), max(mp.mpf(0), zv - yy))
        worst_cov, worst_top, worst_bal, worst_row, worst_dev = 1, 1, 0, 0, 1
        a_k = zv - 1  # kink of p(v, .) at y = a when z > 1

        def pts(lo_, hi_):
            return [lo_, a_k, hi_] if lo_ < a_k < hi_ else [lo_, hi_]
        vs = [min(mp.mpf(1), zv) * j / N for j in range(N + 1)]
        for vv in vs:
            Xv = X(vv)
            if Xv <= 0:
                continue
            for jj in range(N + 1):
                yy = Xv * jj / N
                pv = p(vv, yy)
                worst_cov = min(worst_cov, pv - vv)
                worst_top = min(worst_top, 1 - pv)
                worst_bal = max(worst_bal, abs(pv + p(yy, vv) - Bz))
            row_p = mp.quad(lambda yy: p(vv, yy), pts(0, Xv))
            row_b = mp.quad(b, [0, min(Xv, max(zv - 1, 0)), Xv]) if zv > 1 else mp.quad(b, [0, Xv])
            worst_row = max(worst_row, abs(row_p - row_b))
        # deviation test: true type uu claims vv; numerator of deviation <= truthful numerator
        for uu in vs[::2] + [mp.mpf('0.999')]:
            if X(uu) <= 0:
                continue
            truth = mp.quad(lambda yy: p(uu, yy) - uu, pts(0, X(uu)))
            for vv in vs[::2]:
                if X(vv) <= 0:
                    continue
                top = min(X(vv), Lv - uu)
                if top <= 0:
                    continue
                # p(vv, .) is weakly decreasing: integrate p - uu up to the crossing point
                if p(vv, mp.mpf(0)) <= uu:
                    dev = mp.mpf(0)
                else:
                    if p(vv, top) >= uu:
                        ystar = top
                    else:
                        lo_, hi_ = mp.mpf(0), top
                        for _ in range(110):
                            mid_ = (lo_ + hi_) / 2
                            if p(vv, mid_) >= uu:
                                lo_ = mid_
                            else:
                                hi_ = mid_
                        ystar = lo_
                    dev = mp.quad(lambda yy: p(vv, yy) - uu, pts(0, ystar)) if ystar > 0 else mp.mpf(0)
                worst_dev = min(worst_dev, truth - dev)
        return Bz, worst_cov, worst_top, worst_bal, worst_row, worst_dev


    tol = mp.mpf('1e-20')
    for zv, Lv in [(Fr(1240701519262, 10**12), Fr(13, 10)), (Fr(3, 4), Fr(13, 10)), (Fr(11, 10), Fr(6, 5)),
                   (Fr(3, 2), Fr(17, 10)), (Fr(19, 10), Fr(19, 10))]:
        zf, Lf_ = mp.mpf(zv.numerator) / zv.denominator, mp.mpf(Lv.numerator) / Lv.denominator
        Bz, c1, c2, c3, c4, c5 = test_rule(zv, Lv)
        print("      z=%s L=%s: B=%s min(p-v)=%s min(1-p)=%s max|bal|=%s max|row diff|=%s min(truth-dev)=%s"
              % (mp.nstr(zf, 8), mp.nstr(Lf_, 4), mp.nstr(Bz, 10), mp.nstr(c1, 5), mp.nstr(c2, 5),
                 mp.nstr(c3, 3), mp.nstr(c4, 3), mp.nstr(c5, 5)))
        check("payment rule at z=%s: coverage, cap 1, balance, rows, deviations" % mp.nstr(zf, 8),
              c1 >= -tol and c2 >= -tol and c3 < tol and c4 < mp.mpf('1e-15') and c5 >= -mp.mpf('1e-15'))

    # 6. equal-price share: pay t to each voter, approve iff both costs <= t, on S <= L
    tq = Fr(4, 5)
    q = Lf / tq
    gain_eq = Gf * tq**2 * A_f(q) - tq**3 * M_f(q)
    share_eq = gain_eq / den
    print("      equal-price share =", share_eq, "=", float(share_eq))
    check("equal-price share = 2004/2461", share_eq == Fr(2004, 2461))
    check("2004/2461 = 81.43%", rounds_to(100 * share_eq, 100 * share_eq, '81.43', 2))

    # Figure 4 caption: the "coalition threshold" 1873/2265 equals the full-adoption budget per
    # voter mu_2(1.3) = 0.826931567... (only this identity is checked; Theorem 10.3 is not)
    check("1873/2265 = mu_2(1.3) = full-adoption budget per voter", M_f(Lf) / A_f(Lf) == Fr(1873, 2265))

    return bool(ok)


def part_finite_electorates():
    """Finite-electorate table of Section 7 and Corollary 7.5.

    Model: n independent uniform costs on [0,1], conditioned on S <= T = s n; budget K = t n,
    benefit G = g n.  Theorem 7.2: the optimal cutoff z is the largest z <= T with
    2 mu_n(z) <= K, mu_n(z) = E_0[S | S <= z]; the retained share is
        rho_n = (G V_n(z) - M_n(z)) / (G V_n(T) - M_n(T)).
    Everything below is exact rational arithmetic:
        V_n(z) = (1/n!) sum_j (-1)^j C(n,j) (z-j)_+^n,
        M_n(z) = z V_n(z) - (1/(n+1)!) sum_j (-1)^j C(n,j) (z-j)_+^(n+1).
    The cutoff is bracketed by bisection on dyadic rationals (mu_n is strictly increasing),
    and the share is bracketed using that G V_n - M_n is increasing in z.
    Also checks the asymptotic constants of Corollary 7.5 and compares them with the exact values.
    """

    ok = True


    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and bool(cond)


    def VI(n, z):
        """returns V_n(z), int_0^z V_n (exact)"""
        sv, si = Fr(0), Fr(0)
        j = 0
        while j <= n and z - j > 0:
            term = comb(n, j) * (z - j) ** n
            sv += term if j % 2 == 0 else -term
            si += term * (z - j) if j % 2 == 0 else -term * (z - j)
            j += 1
        return sv / factorial(n), si / factorial(n + 1)


    def VM(n, z):
        if z >= n:
            return Fr(1), Fr(n, 2)
        V, I = VI(n, z)
        return V, z * V - I


    def solve(n, s, t, g, iters=70):
        T, K, G = s * n, t * n, g * n
        VT, MT = VM(n, T)
        if 2 * MT <= K * VT:
            return T, T, Fr(1), Fr(1), 2 * MT / VT / n
        lo, hi = Fr(0), T
        # F(z) = 2 M - K V has the sign of 2 mu - K (V > 0 for z > 0)
        for _ in range(iters):
            mid = (lo + hi) / 2
            V, M = VM(n, mid)
            if 2 * M <= K * V:
                lo = mid
            else:
                hi = mid
        den = G * VT - MT
        Vl, Ml = VM(n, lo)
        Vh, Mh = VM(n, hi)
        return lo, hi, (G * Vl - Ml) / den, (G * Vh - Mh) / den, 2 * MT / VT / n


    s, t, g = Fr(13, 20), Fr(4, 5), Fr(3, 2)
    printed = {2: ('95.43757', '0.826932'), 4: ('71.76247', '0.918291'), 8: ('46.18015', '0.970063'),
               16: ('22.96932', '0.993432'), 32: ('6.94721', '0.999506'), 64: ('0.77367', '0.999996'),
               128: ('0.01194', '1.000000')}


    def rounds(lo, hi, txt):
        d = len(txt.split('.')[1])
        c = Fr(txt)
        return c - Fr(1, 2 * 10 ** d) <= lo and hi <= c + Fr(1, 2 * 10 ** d)


    res = {}
    print("   n   cutoff z (lower)        share %% (lo .. hi)                 full budget/voter")
    for n in [2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        lo, hi, rl, rh, fb = solve(n, s, t, g)
        res[n] = (lo, hi, rl, rh, fb)
        print("%4d   %.15f   %.12e .. %.12e   %.9f" % (n, float(lo), float(100 * rl), float(100 * rh), float(fb)))
        if n in printed:
            sh, fbt = printed[n]
            check("n=%d: share %s%%" % (n, sh), rounds(100 * rl, 100 * rh, sh))
            check("n=%d: full budget per voter %s" % (n, fbt), rounds(fb, fb, fbt))
            check("n=%d: full budget per voter < 1 (not full adoption: %s)" % (n, fb * n > t * n), fb < 1)
    check("share brackets narrower than 1e-15 for all n", all(r[3] - r[2] < Fr(1, 10 ** 15) for r in res.values()))

    # twelve other budgets (n, t), same s and g
    print("other budgets (s=0.65, g=1.5):")
    for n, tt in [(2, Fr(7, 10)), (2, Fr(3, 4)), (2, Fr(17, 20)), (2, Fr(19, 20)), (4, Fr(7, 10)), (4, Fr(3, 4)),
                  (4, Fr(17, 20)), (4, Fr(19, 20)), (8, Fr(7, 10)), (8, Fr(3, 4)), (8, Fr(17, 20)), (8, Fr(19, 20))]:
        lo, hi, rl, rh, fb = solve(n, s, tt, g)
        print("  n=%d t=%s: share in [%.15f, %.15f]" % (n, tt, float(rl), float(rh)))

    # Corollary 7.5 constants
    mp.mp.dps = 40
    u = mp.mpf(2) / 5
    beta = mp.findroot(lambda b: 1 / b - 1 / (mp.e ** b - 1) - u, 1.2)
    Z = (1 - mp.e ** (-beta)) / beta
    var = 1 / beta ** 2 - mp.e ** beta / (mp.e ** beta - 1) ** 2
    sig = mp.sqrt(var)
    I = -beta * u - mp.log(Z)
    coef = (mp.mpf(3) / 2 - u) / (mp.mpf(3) / 2 - mp.mpf(1) / 2) * mp.e / (beta * sig * mp.sqrt(2 * mp.pi))
    print("beta = %s, sigma = %s, I = %s, coefficient = %s, 1/beta = %s"
          % (mp.nstr(beta, 10), mp.nstr(sig, 10), mp.nstr(I, 10), mp.nstr(coef, 10), mp.nstr(1 / beta, 10)))
    # check variance by direct integration
    var_q = mp.quad(lambda x: x * x * mp.e ** (-beta * x), [0, 1]) / Z - u ** 2
    check("variance formula agrees with quadrature", abs(var_q - var) < mp.mpf('1e-30'))
    check("beta = 1.22993", abs(beta - mp.mpf('1.22993')) < 5e-6)
    check("sigma = 0.27819", abs(sig - mp.mpf('0.27819')) < 5e-6)
    check("I = 0.06074", abs(I - mp.mpf('0.06074')) < 5e-6)
    check("coefficient 3.4864", abs(coef - mp.mpf('3.4864')) < 5e-5)
    check("ex post exponent -log 0.8 = 0.22314", abs(-mp.log(mp.mpf('0.8')) - mp.mpf('0.22314')) < 5e-6)
    pred128 = coef / mp.sqrt(128) * mp.e ** (-I * 128)
    print("asymptotic prediction at n=128: %s %%" % mp.nstr(100 * pred128, 8))
    check("prediction at n=128 = 0.01295%", abs(100 * pred128 - mp.mpf('0.01295')) < 5e-6)
    print("  n    z_n - n u    (1/beta = %s)    exact/asymptotic share" % mp.nstr(1 / beta, 8))
    ratios = []
    for n in [8, 16, 32, 64, 128, 256]:
        lo, hi, rl, rh, fb = res[n] if n in res else solve(n, s, t, g, iters=60)
        zn = mp.mpf(lo.numerator) / lo.denominator - u * n
        asym = coef / mp.sqrt(n) * mp.e ** (-I * n)
        r = (mp.mpf(rl.numerator) / rl.denominator) / asym
        ratios.append(r)
        print("%4d   %s   %s" % (n, mp.nstr(zn, 10), mp.nstr(r, 10)))
    check("exact/asymptotic ratio moves toward 1 as n doubles (n >= 64)",
          all(abs(ratios[i + 1] - 1) < abs(ratios[i] - 1) for i in range(3, len(ratios) - 1)))
    return bool(ok)


def part_lemma_7_3_three_voters():
    """Numerical test of the financing construction (Lemma 7.3) for n = 3 voters.

    This is a floating-point discretization (trapezoid / midpoint rules), not a proof.
    For several cutoffs z it builds the construction exactly as the text describes:
      * voter 1 (cost v), the others (y2, y3) with sum r;  d(r) = min(1, z-r),
        b(v) = 2 mu_2(z-v),  B = 2 mu_3(z);
      * the fixed point u = A(d+w), w = C(b+u-B), w(0) = 0, by iterating the averaging equations;
      * first payment P(v,r) = u(v) - w(r);
      * the two other voters: inductive two-voter payments a_j(v', y) at cutoff z - v'
        (the closed form of Theorem 7.4, which is the n = 2 case of the construction),
        averaged with the symmetric kernel of the proof of Lemma 7.3.
    It checks: the iteration invariants (monotonicity, Lipschitz bounds), v <= P <= 1,
    kernel row sums <= 1, coverage and cap 1 for all three voters, the exact bill B,
    equal section means and the convex-order inequality of Lemma 7.3 for voters 1 and 2
    (test functions (x-k)_+), and the interim incentive inequality of Theorem 7.1 for voters 1 and 2
    against false claims, with the true type's section clipped by a ceiling T >= z.
    """

    ok = True


    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and bool(cond)


    def trap_cum(f, x):
        out = np.zeros_like(f)
        out[1:] = np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(x))
        return out


    def VM(n, z):
        """V_n(z), M_n(z) for the sum of n uniforms (inclusion-exclusion)."""
        from math import comb, factorial
        if z >= n:
            return 1.0, n / 2
        sv = si = 0.0
        for j in range(n + 1):
            if z - j <= 0:
                break
            sv += (-1) ** j * comb(n, j) * (z - j) ** n
            si += (-1) ** j * comb(n, j) * (z - j) ** (n + 1)
        V = sv / factorial(n)
        return V, z * V - si / factorial(n + 1)


    def mu(n, z):
        if z <= 0:
            return 0.0
        V, M = VM(n, z)
        return M / V


    def two_voter_pay(zp, own, other):
        """Theorem 7.4 payment to a voter with claim `own` when the other claims `other`, cutoff zp."""
        if zp <= 1:
            return 2 * zp / 3 + (own - other) / 3
        if zp >= 2:
            return 1.0
        A = 1 - (2 - zp) ** 2 / 2
        M = 1 - (2 - zp) ** 2 + (2 - zp) ** 3 / 3
        B = 2 * M / A
        D = B - zp
        a = zp - 1
        c3 = -(zp - 1) ** 2 * (zp + 2 - 3 * D) / (6 * zp)
        c2 = (zp - 1) ** 2 * (zp + 2 - 3 * D) / (6 * zp ** 2)
        c1 = -(6 * D * zp - 3 * D - 3 * zp + 2) / (6 * zp ** 2)

        def Phi(x):
            return x / 3 - c3 / (x - zp) + c2 * np.log(zp - x) + c1 * np.log(x)

        def phi(x):
            x = np.maximum(a, x)
            return Phi(x) - Phi(a)
        return B / 2 + phi(own) - phi(other)


    def run(z, T, N=1601, M=240, K=41):
        print("---- n = 3, cutoff z = %.4f, true-type ceiling T = %.4f" % (z, T))
        vmax, rmax = min(1.0, z), min(2.0, z)
        vg = np.linspace(0, vmax, N)
        rg = np.linspace(0, rmax, N)
        f2 = np.where(rg <= 1, rg, 2 - rg)                    # density of y2 + y3
        V2 = lambda a: np.where(a <= 0, 0.0, np.where(a <= 1, a ** 2 / 2, np.where(a < 2, 1 - (2 - a) ** 2 / 2, 1.0)))
        d = np.minimum(1.0, z - rg)
        b = np.array([2 * mu(2, z - v) for v in vg])
        B = 2 * mu(3, z)
        print("   B = 2 mu_3(z) = %.10f" % B)

        def Aop(fr):                                          # average over r given v
            cum = trap_cum(fr * f2, rg)
            top = np.minimum(z - vg, rmax)
            num = np.interp(top, rg, cum)
            den = V2(top)
            return np.where(den > 1e-14, num / np.maximum(den, 1e-300), fr[0])

        def Cop(gv):                                          # average over v given r
            cum = trap_cum(gv, vg)
            return np.where(d > 1e-14, np.interp(d, vg, cum) / np.maximum(d, 1e-300), gv[0])

        w = np.zeros(N)
        for it in range(400):
            u = Aop(d + w)
            wn = Cop(b + u - B)
            wn -= wn[0]
            diff = np.ptp(wn - w)
            w = wn
            if diff < 1e-14:
                break
        u = Aop(d + w)
        resid = Cop(b + u - B) - w
        print("   iterations %d, final change %.2e, residual constant of the averaging equations %.2e" % (it + 1, diff, np.ptp(resid) + abs(resid[0])))
        tol = 2e-5
        dw, dd, du, db = np.diff(w), np.diff(d), np.diff(u), np.diff(b)
        check("0 <= dw <= -dd (w increasing, d+w decreasing)", (dw >= -tol).all() and (dw <= -dd + tol).all())
        check("0 <= du <= -db/2 (u increasing, b+u decreasing)", (du >= -tol).all() and (du <= -db / 2 + tol).all())
        check("constant of the averaging equations vanishes (|kappa| < 1e-5)", abs(resid.mean()) < 1e-5)

        # first payment on the accepted region
        Pm = u[:, None] - w[None, :]
        feas = vg[:, None] + rg[None, :] <= z + 1e-12
        lowP = np.where(feas, Pm - vg[:, None], np.inf).min()
        topP = np.where(feas, 1 - Pm, np.inf).min()
        print("   min(P - v) = %.2e, min(1 - P) = %.2e" % (lowP, topP))
        check("v <= P <= 1 on D_z", lowP > -tol and topP > -tol)

        # section means and convex order for voter 1: integrate over r with weight f2 up to z - v
        ks = np.linspace(0, 1, K)
        worst_mean = worst_cx = 0.0
        for i in range(0, N, 40):
            top = min(z - vg[i], rmax)
            if top <= 1e-9:
                continue
            rr = np.linspace(0, top, 4001)
            ff = np.where(rr <= 1, rr, 2 - rr)
            P_i = u[i] - np.interp(rr, rg, w)
            d_i = np.minimum(1.0, z - rr)
            mP, md = np.trapezoid(P_i * ff, rr), np.trapezoid(d_i * ff, rr)
            worst_mean = max(worst_mean, abs(mP - md))
            for k in ks:
                worst_cx = max(worst_cx, np.trapezoid((np.maximum(P_i - k, 0) - np.maximum(d_i - k, 0)) * ff, rr))
        print("   voter 1: max |section mean difference| %.2e, max convex-order excess %.2e" % (worst_mean, worst_cx))
        check("voter 1: equal section means and convex order", worst_mean < 1e-5 and worst_cx < 1e-5)

        # voter 1 incentives (Theorem 7.1): true u1 claims v1, others in Y_u1 = {r <= T - u1}
        def P_at(vv, rr):
            return np.interp(vv, vg, u) - np.interp(rr, rg, w)
        worst_dev = np.inf
        for u1 in np.linspace(0, vmax, 21):
            top_t = min(z - u1, rmax)
            rr = np.linspace(0, top_t, 801)
            ff = np.where(rr <= 1, rr, 2 - rr)
            truth = np.trapezoid((P_at(u1, rr) - u1) * ff, rr)
            for v1 in np.linspace(0, vmax, 21):
                top = min(z - v1, T - u1, 2.0)
                if top <= 0:
                    continue
                rr2 = np.linspace(0, top, 801)
                ff2 = np.where(rr2 <= 1, rr2, 2 - rr2)
                dev = np.trapezoid(np.maximum(P_at(v1, rr2) - u1, 0) * ff2, rr2)
                worst_dev = min(worst_dev, truth - dev)
        print("   voter 1: min(truthful - deviation) numerator %.2e" % worst_dev)
        check("voter 1: interim truth (Theorem 7.1) holds (tolerance 1e-5)", worst_dev > -1e-5)

        # the other two voters: kernel averaging at fixed (y2, y3)
        def pay23(y2, y3):
            """returns midpoints v_i, payments p2, p3 (arrays over v_i), row-sum max, R mean shift"""
            r = y2 + y3
            dr = min(1.0, z - r)
            vm = dr * (np.arange(M) + 0.5) / M
            bv = np.array([2 * mu(2, z - q) for q in vm])
            uv = np.interp(vm, vg, u)
            R = bv - B + uv - np.interp(r, rg, w)
            shift = R.mean()
            R = R - shift                                     # discrete mean zero (discretization error only)
            Rp, Rm = np.maximum(R, 0), np.maximum(-R, 0)
            H = Rp.mean()
            a2 = np.array([two_voter_pay(z - q, y2, y3) for q in vm])
            a3 = np.array([two_voter_pay(z - q, y3, y2) for q in vm])
            if H < 1e-15:
                return vm, a2, a3, 0.0, shift, bv, R
            diffb = bv[:, None] - bv[None, :]
            kmat = np.zeros((M, M))
            pos = (Rp[:, None] > 0) & (Rm[None, :] > 0)
            kmat[pos] = (Rp[:, None] * Rm[None, :])[pos] / (H * diffb[pos])
            kmat = kmat + kmat.T
            rows = kmat.mean(axis=1)
            L = kmat / M + np.diag(1 - rows)
            return vm, L @ a2, L @ a3, rows.max(), shift, bv, R

        worst = dict(row=0, cov=np.inf, cap=np.inf, bill=0, shift=0, mean=0, cx=0, Qmono=0)
        y2s = np.linspace(0, min(1.0, z), 9)
        sec = {}
        for y2 in y2s:
            y3s = np.linspace(0, max(0.0, min(1.0, z - y2)), 61)
            data = []
            for y3 in y3s:
                vm, p2, p3, rowmax, shift, bv, R = pay23(y2, y3)
                P1 = np.interp(vm, vg, u) - np.interp(y2 + y3, rg, w)
                Q = B - P1
                worst['Qmono'] = max(worst['Qmono'], np.max(np.diff(Q)))
                worst['row'] = max(worst['row'], rowmax)
                worst['shift'] = max(worst['shift'], abs(shift))
                worst['cov'] = min(worst['cov'], (p2 - y2).min(), (p3 - y3).min())
                worst['cap'] = min(worst['cap'], (1 - p2).min(), (1 - p3).min())
                worst['bill'] = max(worst['bill'], np.abs(P1 + p2 + p3 - B - shift).max())
                data.append((y3, vm, p2))
            sec[y2] = data
            # section of voter 2 at own cost y2: (v, y3) with v + y3 <= z - y2; h2 = min(1, z - v - y3)
            tot_p = tot_h = 0.0
            cx = np.zeros(K)
            wts = np.gradient(y3s) if len(y3s) > 1 else np.ones(1)
            wts = wts.copy()
            if len(y3s) > 1:
                wts[0] /= 2
                wts[-1] /= 2
                # a section of length zero has weight zero (avoids 0/0 on degenerate sections)
                wts = wts * (y3s[-1] - y3s[0]) / wts.sum() if wts.sum() > 0 else np.zeros_like(wts)
            for (y3, vm, p2), wt in zip(data, wts):
                dr = vm[-1] + vm[0]                           # = d(r)
                h2 = np.minimum(1.0, z - vm - y3)
                tot_p += wt * dr * p2.mean()
                tot_h += wt * dr * h2.mean()
                cx += wt * dr * np.array([np.maximum(p2 - k, 0).mean() - np.maximum(h2 - k, 0).mean() for k in ks])
            worst['mean'] = max(worst['mean'], abs(tot_p - tot_h))
            worst['cx'] = max(worst['cx'], cx.max())
        print("   voters 2,3: max kernel row sum %.6f, max |mean of R before shift| %.2e, max increase of Q %.2e"
              % (worst['row'], worst['shift'], worst['Qmono']))
        print("   voters 2,3: min coverage margin %.2e, min cap margin %.2e, max bill error %.2e"
              % (worst['cov'], worst['cap'], worst['bill']))
        print("   voter 2: max |section mean difference| %.2e, max convex-order excess %.2e" % (worst['mean'], worst['cx']))
        check("kernel row sums <= 1", worst['row'] <= 1 + 1e-9)
        check("Q = B - P weakly decreasing in v", worst['Qmono'] < tol)
        check("coverage p_j >= y_j and p_j <= 1 for voters 2,3", worst['cov'] > -1e-9 and worst['cap'] > -1e-9)
        check("exact bill P + p2 + p3 = B (up to the discretization shift of mean R, < 5e-4)", worst['bill'] < 1e-9 and worst['shift'] < 5e-4)
        check("voter 2: equal section means and convex order (tolerance 1e-4)", worst['mean'] < 1e-4 and worst['cx'] < 1e-4)

        # voter 2 incentives: true u2 claims w2 (w2 on the y2 grid); others (v, y3) on Y_u2 = {v + y3 <= T - u2}
        worst_dev = np.inf
        for u2 in y2s:
            truth = 0.0
            data_t = sec[u2]
            y3s = np.array([q[0] for q in data_t])
            wts_t = np.full(len(y3s), (y3s[-1] - y3s[0]) / max(1, len(y3s) - 1))
            wts_t[0] /= 2
            wts_t[-1] /= 2
            for (y3, vm, p2), wt in zip(data_t, wts_t):
                dr = vm[-1] + vm[0]
                truth += wt * dr * (p2 - u2).mean()
            for w2 in y2s:
                data = sec[w2]
                y3s = np.array([q[0] for q in data])
                wts_d = np.full(len(y3s), (y3s[-1] - y3s[0]) / max(1, len(y3s) - 1))
                wts_d[0] /= 2
                wts_d[-1] /= 2
                dev = 0.0
                for (y3, vm, p2), wt in zip(data, wts_d):
                    dr = vm[-1] + vm[0]
                    keep = vm + y3 <= T - u2                  # true type's section clips the claim's row
                    dev += wt * dr * (np.maximum(p2 - u2, 0) * keep).mean()
                worst_dev = min(worst_dev, truth - dev)
        print("   voter 2: min(truthful - deviation) numerator %.2e" % worst_dev)
        check("voter 2: interim truth (Theorem 7.1) holds (tolerance 2e-3, coarse grid)", worst_dev > -2e-3)


    for z, T in [(0.8, 0.95), (1.6, 1.75), (1.95, 1.95), (2.3, 2.45)]:
        run(z, T)
    return bool(ok)


PARTS = [
    ('Theorem 7.4 and the two-voter example', part_two_voter_example),
    ('Theorem 7.2 table and Corollary 7.5', part_finite_electorates),
    ('Lemma 7.3 for three voters', part_lemma_7_3_three_voters),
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
