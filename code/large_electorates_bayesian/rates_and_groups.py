"""Corollary 4.9 and Section 5: large electorates under Bayesian truth (Theorems 5.1, 5.2 and 5.3).

Uniform losses on [0, 1], n voters, G = g n, K = t n, conditioned on S <= s n, with exact Irwin-Hall formulas.
Corollary 4.9: the fixed offer t and its ratio to n (g - t/2) t^n (exact values up to n = 160).
Theorem 5.1: the exponential bound against exact tails and the shape of the cutoff criterion (exact).
Theorem 5.2: the histogram rule (bill, section sizes, adjacent lines, envelope; exact) and the rate I(t/2)
(floating point). Theorem 5.3: the virtual-cost identities (sympy), the bill identity, two groups with
0 < I_B < I_E (floating point), and a positive continuous density whose virtual cost decreases somewhere (so a
nondecreasing virtual cost is a hypothesis). A table of rates of the author's revised text, which version 2.0 does not print:
the ex post column -log t and the Bayesian column I(t/2) at t = 0.60, 0.75, 0.90 (mpmath, 30 digits).
Needs numpy, scipy, sympy, mpmath. About 10 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/large_electorates_bayesian/rates_and_groups.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
from math import comb, factorial, exp, log
from itertools import product
import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar, minimize
import mpmath as mp


def part_rates():
    """Checks for Corollary 4.9 and Theorems 5.1-5.3.

    Uniform costs on [0,1], n voters, G = g n, K = t n, conditioning event
    A_n = {S <= s n}, 1/2 < s < t < 1.  Exact Irwin-Hall formulas (rational arithmetic):
      P(S <= x) = (1/n!) sum_k (-1)^k C(n,k) (x-k)_+^n,
      int_0^x P(S <= y) dy = (1/(n+1)!) sum_k (-1)^k C(n,k) (x-k)_+^(n+1).
    1. Corollary 4.9: the fixed offer t has conditioned gain
       E0[(G-S) 1{all c_i <= t} 1_{A_n}] / P0(A_n); its ratio to n (g - t/2) t^n tends to 1,
       and the upper bound n (g - t/2) t^n / P0(A_n) holds (exact values).
    2. Theorem 5.1: P0(S <= n u) <= exp(-2 n (1/2-u)^2) (exact left side), u = (1+t)/4;
       the threshold criterion phi(z) = E0[(2S-K) 1{S<=z}] is negative near 0 and
       increasing on (K/2, s n), unique root or z = s n.
    3. Theorem 5.2: histogram rule, exact: bill = 2 sum N_j v_j <= t n, sum N_j b_j < s n,
       section sizes X_j (counted from the multinomial) proportional to N_j, truthful
       numerator X_j (p_j - v) = int_v^1 X, adjacent lines meet at b_j, truthful line is the
       upper envelope on its bin (rational grid of v); 0 < I(t/2) < -log t; the
       relative entropy of the binned tilted law approaches I(u).
    4. Theorem 5.3: E phi_a = 1, phi(psi(y)) = d/dy [y psi(y)] (symbolic), bill identity,
       envelope check with non-uniform bin endpoints, 0 < I_B < I_E for two groups, and
       I_B = I(t/2) in the uniform case; an example showing that a nondecreasing virtual
       cost is a hypothesis (not automatic for a positive continuous density).
    """


    def ih_cdf(n, x):
        x = Fr(x)
        return sum((-1) ** k * comb(n, k) * (x - k) ** n for k in range(n + 1) if x > k) / factorial(n)


    def ih_cdf_int(n, x):
        x = Fr(x)
        return sum((-1) ** k * comb(n, k) * (x - k) ** (n + 1) for k in range(n + 1) if x > k) / factorial(n + 1)


    def ih_partial_mean(n, x):  # E[S 1{S<=x}]
        return Fr(x) * ih_cdf(n, x) - ih_cdf_int(n, x)


    def check_cor49():
        ok = True
        g, s, t = Fr(2), Fr(3, 5), Fr(4, 5)
        print("1. Corollary 4.9 (g=2, s=3/5, t=4/5):")
        for n in (5, 10, 20, 40, 80, 160):
            P0A = ih_cdf(n, s * n)
            # conditional on acceptance, S = t * (sum of n uniforms); event S <= s n
            x = s * n / t
            accept = t ** n
            gain_acc = accept * (g * n * ih_cdf(n, x) - t * ih_partial_mean(n, x))
            lower = gain_acc / P0A
            upper = n * (g - t / 2) * t ** n / P0A
            ref = n * (g - t / 2) * t ** n
            WG = (g * n * P0A - ih_partial_mean(n, s * n)) / P0A
            good = lower <= upper
            ok &= good
            print("   n=%3d  P0(A)=%.6f  lower/ref=%.6f  upper/ref=%.6f  W^G/(n(g-1/2))=%.6f" %
                  (n, float(P0A), float(lower / ref), float(upper / ref), float(WG / (n * (g - Fr(1, 2))))))
        return ok


    def check_51():
        ok = True
        print("2. Theorem 5.1:")
        for t in (Fr(3, 5), Fr(4, 5), Fr(9, 10)):
            u = (1 + t) / 4
            worst = 0.0
            for n in range(1, 61):
                lhs = ih_cdf(n, n * u)
                rhs = exp(-2 * n * float(Fr(1, 2) - u) ** 2)
                if float(lhs) > rhs:
                    ok = False
                worst = max(worst, float(lhs) / rhs)
            print("   t=%s: max over n<=60 of P0(S<=nu)/exp(-2n(1/2-u)^2) = %.4f (<= 1)" % (t, worst))
        # MGF bound for a centred uniform: sinh(x)/x <= cosh(x) <= exp(x^2/2)
        xs = np.linspace(1e-6, 20, 20001)
        r = np.all(np.sinh(xs) / xs <= np.cosh(xs) * (1 + 1e-12)) and np.all(np.log(np.cosh(xs)) <= xs ** 2 / 2 + 1e-12)
        print("   sinh(x)/x <= cosh(x) <= exp(x^2/2) on a grid:", bool(r))
        ok &= bool(r)
        # threshold criterion
        for (n, s, t) in [(4, Fr(3, 5), Fr(7, 10)), (10, Fr(3, 5), Fr(7, 10)), (10, Fr(11, 20), Fr(3, 5)), (30, Fr(3, 5), Fr(9, 10))]:
            K = t * n

            def phi(z):
                z = Fr(z)
                return 2 * ih_partial_mean(n, z) - K * ih_cdf(n, z)
            zs = [Fr(k, 200) * s * n for k in range(1, 201)]
            vals = [phi(z) for z in zs]
            neg_start = vals[0] < 0
            inc = all(vals[k + 1] > vals[k] for k in range(len(zs) - 1) if zs[k] > K / 2)
            dec = all(vals[k + 1] < vals[k] for k in range(len(zs) - 1) if zs[k + 1] < K / 2)
            if vals[-1] <= 0:
                z = s * n
                desc = "z = s n"
            else:
                zf = brentq(lambda y: float(phi(Fr(y))), float(K / 2), float(s * n))
                z = zf
                desc = "unique root z = %.6f in (K/2, sn) = (%.3f, %.3f)" % (zf, float(K / 2), float(s * n))
            good = neg_start and inc and dec
            ok &= good
            print("   n=%d s=%s t=%s: phi<0 near 0: %s, decreasing below K/2: %s, increasing above: %s; %s" %
                  (n, s, t, neg_start, dec, inc, desc))
        return ok


    def Zf(b):
        return 1.0 if b == 0 else (1 - exp(-b)) / b


    def I_of(u):
        res = minimize_scalar(lambda b: -(-b * u - log(Zf(b))), bounds=(0, 500), method="bounded",
                              options={"xatol": 1e-12})
        return -res.fun, res.x


    def histogram_rule(n, m, N, s, t):
        D = Fr(1, m)
        b = [D * j for j in range(m + 1)]
        v = [b[j] - D / 2 for j in range(1, m + 1)]
        p = [b[j] + D / N[j - 1] * sum(N[l - 1] for l in range(j + 1, m + 1)) for j in range(1, m + 1)]
        ok = sum(N) == n and all(N[j] >= N[j + 1] for j in range(m - 1)) and all(x > 0 for x in N)
        bill = sum(N[j] * p[j] for j in range(m))
        ok &= bill == 2 * sum(N[j] * v[j] for j in range(m))
        ok &= bill <= t * n
        ok &= sum(N[j] * b[j + 1] for j in range(m)) < s * n
        # section sizes from the multinomial: others' counts N - e_j
        X = []
        for j in range(m):
            Nm = list(N)
            Nm[j] -= 1
            denom = 1
            for c in Nm:
                denom *= factorial(c)
            X.append(Fr(factorial(n - 1), denom) * D ** (n - 1))
        kappa = Fr(factorial(n - 1), 1) * D ** (n - 1)
        for c in N:
            kappa /= factorial(c)
        ok &= all(X[j] == kappa * N[j] for j in range(m))
        # envelope
        for j in range(m):
            for kk in range(0, 41):
                vv = b[j] + D * Fr(kk, 40)
                truth = X[j] * (p[j] - vv)
                integ = (b[j + 1] - vv) * X[j] + D * sum(X[l] for l in range(j + 1, m))
                ok &= truth == integ and truth >= 0
                for k in range(m):
                    ok &= truth >= max(X[k] * (p[k] - vv), 0)
            if j < m - 1:
                ok &= X[j] * (p[j] - b[j + 1]) == X[j + 1] * (p[j + 1] - b[j + 1])
        return ok


    def check_52():
        ok = True
        print("3. Theorem 5.2:")
        for t in (0.3, 0.5, 0.7, 0.9, 0.99):
            I, beta = I_of(t / 2)
            f_mean = 1 / beta - exp(-beta) / (1 - exp(-beta))
            good = 0 < I < -log(t) and abs(f_mean - t / 2) < 1e-6
            ok &= good
            print("   t=%.2f: I(t/2)=%.6f, -log t=%.6f, beta=%.5f, tilted mean - u = %.1e: %s" %
                  (t, I, -log(t), beta, f_mean - t / 2, good))
        cases = [(10, 3, (5, 3, 2), Fr(7, 10), Fr(9, 10)), (12, 4, (5, 3, 2, 2), Fr(7, 10), Fr(19, 20)),
                 (20, 2, (16, 4), Fr(13, 20), Fr(7, 10)), (6, 2, (4, 2), Fr(3, 4), Fr(9, 10))]
        for (n, m, N, s, t) in cases:
            assert Fr(1, m) < 2 * s - t
            r = histogram_rule(n, m, N, s, t)
            print("   histogram rule n=%d m=%d N=%s s=%s t=%s: identities and envelope %s" % (n, m, N, s, t, r))
            ok &= r
        # entropy of binned tilted law -> I(u)
        t = 0.7
        u = t / 2
        I, beta = I_of(u)
        for bp in (beta * 1.05, beta * 1.01, beta * 1.001):
            Z = Zf(bp)
            for m in (10, 100, 1000):
                edges = np.linspace(0, 1, m + 1)
                a = (np.exp(-bp * edges[:-1]) - np.exp(-bp * edges[1:])) / bp / Z
                mids = edges[1:] - 0.5 / m
                rate = float(np.sum(a * np.log(a * m)))
                meanok = float(np.sum(a * mids)) < u
            print("   beta'=%.5f: binned entropy (m=1000) = %.6f >= I(u) = %.6f, binned mean < u: %s" % (bp, rate, I, meanok))
            ok &= rate >= I - 1e-9 and meanok
        return ok


    def check_53():
        ok = True
        print("4. Theorem 5.3:")
        c, y = sp.symbols("c y", positive=True)
        f2 = sp.Rational(3, 2) - c
        F2 = sp.integrate(f2, (c, 0, c))
        phi2 = c + F2 / f2
        Ephi = sp.integrate(phi2 * f2, (c, 0, 1))
        psi2 = sp.Rational(3, 2) - sp.sqrt(sp.Rational(9, 4) - 2 * y)
        ok1 = sp.simplify(F2.subs(c, psi2) - y) == 0
        ident = sp.simplify(phi2.subs(c, psi2) - sp.diff(y * psi2, y)) == 0
        print("   f=3/2-c: E phi = %s, psi correct %s, phi(psi(y)) = d/dy[y psi(y)]: %s" % (Ephi, ok1, ident))
        ok &= (Ephi == 1) and ok1 and ident
        # bill identity with general endpoints
        m = 4
        bs = sp.symbols("b1:%d" % (m + 1))
        Ns = sp.symbols("N1:%d" % (m + 1))
        b = (0,) + bs
        bill = sum(Ns[j - 1] * (b[j] + sum((b[l] - b[l - 1]) * Ns[l - 1] for l in range(j + 1, m + 1)) / Ns[j - 1]) for j in range(1, m + 1))
        bill2 = sum(Ns[j - 1] * (j * b[j] - (j - 1) * b[j - 1]) for j in range(1, m + 1))
        r = sp.simplify(bill - bill2) == 0
        print("   bill identity sum N_j p_j = sum N_j (j b_j - (j-1) b_{j-1}):", r)
        ok &= r
        # regularity is a hypothesis, not automatic: f = 1 + (9/10) cos(6 pi c) is a positive
        # continuous density whose virtual cost c + F/f decreases somewhere
        fr = 1 + sp.Rational(9, 10) * sp.cos(6 * sp.pi * c)
        Fr_ = sp.integrate(fr, (c, 0, c))
        vr = sp.lambdify(c, c + Fr_ / fr, "numpy")
        grid = np.linspace(0, 1, 2001)
        nonmono = bool(np.any(np.diff(vr(grid)) < -1e-6))
        print("   example f = 1 + 0.9 cos(6 pi c): integral %s, virtual cost not monotone: %s" %
              (sp.integrate(fr, (c, 0, 1)), nonmono))
        ok &= nonmono
        # envelope with nonuniform endpoints: lines X_k (p_k - v), X_k proportional to N_k
        N = [6, 4, 3, 1]
        bb = [Fr(0), Fr(1, 5), Fr(9, 20), Fr(7, 10), Fr(1)]
        p = [bb[j] + sum(((bb[l] - bb[l - 1]) * N[l - 1] for l in range(j + 1, 5)), Fr(0)) / N[j - 1] for j in range(1, 5)]
        env = True
        for j in range(4):
            for kk in range(41):
                vv = bb[j] + (bb[j + 1] - bb[j]) * Fr(kk, 40)
                tr = N[j] * (p[j] - vv)
                env &= tr >= 0 and all(tr >= N[k] * (p[k] - vv) for k in range(4))
        print("   envelope with nonuniform bins:", env)
        ok &= env

        # rates for two groups: uniform (phi=2c) and f=3/2-c, pi = 1/2 each
        def Z_unif(gm):
            return Zf(2 * gm)
        fl = sp.lambdify(c, f2, "math")
        phil = sp.lambdify(c, phi2, "math")
        xs = np.linspace(0, 1, 20001)
        w = np.array([fl(x) for x in xs])
        ph = np.array([phil(x) for x in xs])

        def Z_two(gm):
            return np.trapezoid(np.exp(-gm * ph) * w, xs)

        for t in (0.6, 0.75, 0.9):
            res = minimize_scalar(lambda gm: -(-gm * t - 0.5 * log(Z_unif(gm)) - 0.5 * log(Z_two(gm))),
                                  bounds=(0, 200), method="bounded", options={"xatol": 1e-10})
            IB = -res.fun

            def F2f(r):
                return 1.5 * r - r * r / 2

            def obj(r1):
                r2 = 2 * t - r1
                if r2 > 1 or r2 <= 0 or r1 <= 0 or r1 > 1:
                    return 1e9
                return 0.5 * (-log(r1)) + 0.5 * (-log(F2f(r2)))
            lo = max(1e-9, 2 * t - 1)
            hi = min(1.0, 2 * t)
            rr = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
            IE = rr.fun
            Iu, _ = I_of(t / 2)
            resu = minimize_scalar(lambda gm: -(-gm * t - log(Z_unif(gm))), bounds=(0, 200), method="bounded",
                                   options={"xatol": 1e-12})
            good = 0 < IB < IE and abs(-resu.fun - Iu) < 1e-7
            ok &= good
            print("   t=%.2f: I_B=%.6f < I_E=%.6f; uniform-only I_B=%.8f vs I(t/2)=%.8f: %s" %
                  (t, IB, IE, -resu.fun, Iu, good))
        return ok


    def main():
        ok = check_cor49()
        ok &= check_51()
        ok &= check_52()
        ok &= check_53()
        return bool(ok)


    return main()


def part_rate_table():
    """A table of rates of the author's revised text (not printed in version 2.0), first two columns.

    Uniform losses, budget t per voter. Ex post rate -log t (fixed offers, Corollary 4.9); Bayesian rate I(t/2)
    of Theorem 5.2, with I(u) = sup over b of [-b u - log((1 - e^(-b))/b)], the rate function of the mean of
    uniform draws. Computed with mpmath at 30 digits and compared with the six-digit values of that table.
    The third column (one explicit histogram with n = 10^7 and 64 bins) is not recomputed here.
    """

    ok = True
    mp.mp.dps = 30
    printed = {"0.60": ("0.510826", "0.252846"), "0.75": ("0.287682", "0.095580"), "0.90": ("0.105361", "0.015045")}
    for ts, (ep, bay) in printed.items():
        t = mp.mpf(ts)
        u = t / 2
        f = lambda b: -b * u - mp.log((1 - mp.e ** (-b)) / b)
        b = mp.findroot(lambda b: mp.diff(f, b), 2)
        rate_ep, rate_b = -mp.log(t), f(b)
        good = abs(rate_ep - mp.mpf(ep)) <= mp.mpf("5e-7") and abs(rate_b - mp.mpf(bay)) <= mp.mpf("5e-7")
        good = good and 0 < rate_b < rate_ep
        print("t = %s: ex post %s (printed %s), Bayesian I(t/2) = %s (printed %s): %s"
              % (ts, mp.nstr(rate_ep, 8), ep, mp.nstr(rate_b, 8), bay, good))
        ok = ok and good
    return bool(ok)


PARTS = [
    ('Corollary 4.9 and Theorems 5.1 to 5.3', part_rates),
    ('Table of rates (ex post and Bayesian columns)', part_rate_table),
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
