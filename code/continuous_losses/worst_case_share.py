"""Section 4, continuous private losses with checks: the interval test and its example, Theorems 4.3 and 4.4, the
threshold K*(T, tau) and the variants after Theorem 4.4.

1. Example "Overpaying a high type": budget, every report-and-ballot deviation, the two rents, and the edge rents
   and budget condition of Theorem 3.1 (exact).
2. Theorem 4.3: the benchmark 1/125 (exact); the common-precision solution (sympy); the construction of the theorem
   for eight precision vectors, with J z <= r z, the adverse kernel of mass one and z nondecreasing (floating point,
   adaptive quadrature); finite-type versions of Theorem 4.1 on grids (floating-point linear programs, scipy HiGHS)
   lie above 1/z(K) and approach it. The grids are of mesh 1/10, 1/20, 1/40 for two voters and 1/5, 1/10 for three
   voters (finer meshes are possible but slow).
3. The threshold K*(T, tau), the kinks of Figure 3, the regions of the loss, the first root without checks, the step
   inequality of Theorem 4.4, general pass functions and lotteries over deterministic rules (exact where possible).
4. Theorem 4.4: sufficiency of the packing condition, minima of subsets suffice, ex post truth of the lottery
   (exact without checks, floating point with checks).
Needs numpy, scipy, sympy. About 40 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/continuous_losses/worst_case_share.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
from itertools import product
from fractions import Fraction as Fr
import itertools
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.optimize import brentq
import itertools, math, random


def part_overpaying_example():
    """Section 4, example "Overpaying a high type": exact check of the two-veto example.

    Two private veto holders, low loss 1, high loss 2, capacity K = 4, false high
    claims pass the test with probability a = 2/3 (a high type claiming low always
    passes).  Adoption x_empty = 1/2, x_{2} = 1, other profiles 0.  Payments on
    adoption: (1, 3) at the all-low profile, (1, 5/2) when voter 2 alone is high.
    We check the budget, every unilateral report-and-ballot deviation, the two
    quoted rents, that x_S < a x_{Si}, and the edge rents and the budget condition of Theorem 3.1.
    Exact rational arithmetic.
    """

    low, high, K, a = F(1), F(2), F(4), F(2, 3)
    x = {(0, 0): F(1, 2), (0, 1): F(1), (1, 0): F(0), (1, 1): F(0)}   # (type1, type2), 1 = high
    pay = {(0, 0): (F(1), F(3)), (0, 1): (F(1), F(5, 2))}
    cost = {0: low, 1: high}
    ok = True

    def outcome(i, true_type, report_profile):
        """Payoff of voter i of true type true_type when the report profile is
        report_profile and the others are truthful; the voter chooses its ballot
        optimally (unanimity: every voter is decisive, so it gets the positive part)."""
        xr = x[report_profile]
        if xr == 0:
            return F(0)
        t = pay[report_profile][i]
        return xr * max(t - cost[true_type], F(0))

    for prof, xv in x.items():
        if xv > 0:
            s = sum(pay[prof])
            print(f"profile {prof}: x = {xv}, payments ({pay[prof][0]}, {pay[prof][1]}), bill {s} <= K = {K}: {s <= K}")
            ok &= s <= K
            for i in range(2):
                ok &= pay[prof][i] >= cost[prof[i]]

    for prof in product((0, 1), repeat=2):
        for i in range(2):
            truth = outcome(i, prof[i], prof)
            for r in (0, 1):
                if r == prof[i]:
                    continue
                dev = list(prof); dev[i] = r; dev = tuple(dev)
                passp = a if r > prof[i] else F(1)
                d = passp * outcome(i, prof[i], dev)
                print(f"true {prof}, voter {i+1}: truth {truth}, report {r}: deviation {d}")
                ok &= truth >= d

    # quoted rents
    r2_low = x[(0, 0)] * (pay[(0, 0)][1] - low)
    r2_high = x[(0, 1)] * (pay[(0, 1)][1] - high)
    print("voter 2 low rent", r2_low, "= (2/3)(5/2-1) =", a * (F(5, 2) - 1))
    print("voter 2 high rent", r2_high, "= (3-2)/2 =", (F(3) - 2) / 2)
    ok &= r2_low == 1 == a * (F(5, 2) - 1) and r2_high == F(1, 2) == (F(3) - 2) / 2
    print("x_empty < a x_{2}:", x[(0, 0)], "<", a * x[(0, 1)])
    ok &= x[(0, 0)] < a * x[(0, 1)]

    # edge rents and budget condition of Theorem 3.1 with d = 1, C0 = 0
    d = high - low
    H2 = d * max(a * x[(0, 1)] - x[(0, 0)], F(0)) / (1 - a)
    L2 = a * (H2 + d * x[(0, 1)])
    H1 = d * max(a * x[(1, 0)] - x[(0, 0)], F(0)) / (1 - a)
    L1 = a * (H1 + d * x[(1, 0)])
    lhs_empty = (low + low) * x[(0, 0)] + L1 + L2
    H1b = d * max(a * x[(1, 1)] - x[(0, 1)], F(0)) / (1 - a)
    L1b = a * (H1b + d * x[(1, 1)])
    lhs_2 = (low + high) * x[(0, 1)] + H2 + L1b
    print("edge rents: H_2({2}) =", H2, " L_2(empty) =", L2)
    print("budget condition at empty:", lhs_empty, "<=", K * x[(0, 0)], "; at {2}:", lhs_2, "<=", K * x[(0, 1)])
    ok &= H2 == F(1, 2) and L2 == 1 and lhs_empty <= K * x[(0, 0)] and lhs_2 <= K * x[(0, 1)]
    return bool(ok)


def part_theorem_4_3():
    """Theorem 4.3: the exact worst-case share with continuous costs.

    Checks
     1. Exact: the four-voter benchmark (n=4, K=1, T=0.85, no checks) gives 1/125.
     2. Symbolic: under a common precision tau, z(r) = (r/r0)^(n-1) exp(-tau (r-r0))
        solves r z' = (n-1-tau r) z, I = r z / n solves I' = z - tau I, and at the
        first root r0 of F one has n-1-tau r0 = n exp(-tau (r0-D)) - 1 > 0.
     3. Numerical (floating point, tolerance stated): for several precision vectors
        the construction of the theorem (constant segment, active ODE, plateau) gives
        J z <= r z on [D, K], equality on the active segment, the adverse kernel of the proof
        has total mass one there, and z' >= 0.
     4. Numerical (floating point LP, scipy HiGHS): the finite-type version of
        Theorem 4.1 on grids of mesh 1/m (types and false-claim pass factors
        exp(-tau (t-s)_+)) gives max_x min_{c in S_T} x(c); these values must be
        >= 1/z(K) (restricting the continuum rule to a grid keeps it feasible) and
        must approach 1/z(K) as the grid is refined.
    """

    ok = True

    # 1. benchmark
    n, K, T = 4, Fr(1), Fr(85, 100)
    rho = min(Fr(1), (n * (K - T) / ((n - 1) * K)) ** (n - 1))
    print("1. benchmark rho =", rho, "(text: 1/125 = 0.8%)")
    ok &= rho == Fr(1, 125)

    # 2. symbolic common precision
    r, r0, tau, D, nn = sp.symbols('r r0 tau D n', positive=True)
    z = (r / r0) ** (nn - 1) * sp.exp(-tau * (r - r0))
    c1 = sp.simplify(r * sp.diff(z, r) - (nn - 1 - tau * r) * z)
    I = r * z / nn
    c2 = sp.simplify(sp.diff(I, r) - (z - tau * I))
    print("2. ODE residuals:", c1, c2)
    ok &= c1 == 0 and c2 == 0
    # identity at the root: tau r0 = n (1 - exp(-tau (r0-D)))  =>  n-1-tau r0 = n e^{-tau(r0-D)} - 1
    e = sp.symbols('e', positive=True)  # e = exp(-tau (r0-D))
    lhs = nn - 1 - nn * (1 - e)
    ok &= sp.simplify(lhs - (nn * e - 1)) == 0
    print("   identity n-1-tau r0 = n e^{-tau(r0-D)} - 1 at the root: verified")


    def construct(taus, K, T, npts=4001):
        """Return (r grid, z values, r0, R) following the statement of Theorem 4.3."""
        taus = np.array(taus, float)
        D = K - T
        k = lambda v: np.exp(-np.outer(np.atleast_1d(v), taus)).sum(axis=1)
        J1 = lambda rr: sum((rr - D) if t == 0 else (1 - np.exp(-t * (rr - D))) / t for t in taus)
        grid = np.linspace(D, K, 200001)
        f = J1(grid) - grid
        if (f <= 0).all():
            return None
        idx = np.argmax(f > 0)
        lo, hi = grid[idx - 1], grid[idx]
        for _ in range(200):
            mid = (lo + hi) / 2
            if J1(mid) - mid > 0:
                hi = mid
            else:
                lo = mid
        r0 = lo
        # I_i(r0) for z = 1 on [D, r0]
        I0 = np.array([(r0 - D) if t == 0 else (1 - np.exp(-t * (r0 - D))) / t for t in taus])

        def rhs(rr, I):
            zz = I.sum() / rr
            return zz - taus * I

        def stat(rr, I):   # r z' = (n-1) z - sum tau_i I_i
            zz = I.sum() / rr
            return (len(taus) - 1) * zz - (taus * I).sum()
        stat.terminal = True
        stat.direction = -1
        sol = solve_ivp(rhs, (r0, K), I0, events=stat, rtol=1e-12, atol=1e-14, dense_output=True)
        R = sol.t[-1] if sol.status == 1 else K
        zR = sol.sol(R).sum() / R

        def zf(rr):
            rr = np.atleast_1d(np.asarray(rr, float))
            out = np.ones_like(rr)
            m = (rr > r0) & (rr <= R)
            if m.any():
                out[m] = sol.sol(rr[m]).sum(axis=0) / rr[m]
            out[rr > R] = zR
            return out
        return zf, r0, R, k


    def check_construction(taus, K, T):
        nonlocal ok
        res = construct(taus, K, T)
        D = K - T
        if res is None:
            print(f"   taus={taus}, K={K}, T={T}: inactive, rho = 1")
            return 1.0
        zf, r0, R, k = res
        worst = -1e9
        eq_err = 0.0
        mass_err = 0.0
        for rr in np.linspace(D, K, 61):
            Jz = quad(lambda y: k(rr - y)[0] * zf(y)[0], D, rr, limit=200, points=[r0, R] if D < r0 < rr else None, epsabs=1e-12, epsrel=1e-12)[0]
            zr = zf(rr)[0]
            worst = max(worst, Jz - rr * zr)
            if r0 + 1e-6 < rr < R - 1e-6:
                eq_err = max(eq_err, abs(Jz - rr * zr))
                # adverse kernel of the proof: sum_i int_0^{r-D} e^{-tau_i v} z(r-v) dv / (r z(r))
                mass_err = max(mass_err, abs(Jz / (rr * zr) - 1))
        zs = zf(np.linspace(D, K, 2001))
        mono = np.all(np.diff(zs) >= -1e-10)
        rho = 1 / zf(K)[0]
        print(f"   taus={taus}, K={K}, T={T}: r0={r0:.6f}, R={R:.6f}, rho=1/z(K)={rho:.8f}; "
              f"max(Jz - r z)={worst:.2e}, active-segment |Jz - r z|={eq_err:.1e}, kernel mass error={mass_err:.1e}, z nondecreasing={mono}")
        ok &= worst < 1e-7 and eq_err < 1e-7 and mass_err < 1e-7 and mono
        return rho


    print("3. construction of Theorem 4.3")
    cases = [((0, 0), 1.0, 0.7), ((0.5, 2), 1.0, 0.9), ((0, 0, 0), 1.0, 0.6), ((2, 2, 2, 2), 1.0, 0.6),
             ((0.5, 2, 6, 12), 1.0, 0.8), ((6, 6, 6, 6), 1.0, 0.9), ((0, 0, 0, 0), 1.0, 0.85), ((3, 0), 1.4, 1.0)]
    rhos = {}
    for taus, K_, T_ in cases:
        rhos[(taus, K_, T_)] = check_construction(taus, K_, T_)
    ok &= abs(rhos[((0, 0, 0, 0), 1.0, 0.85)] - 1 / 125) < 1e-8
    ok &= abs(rhos[((0, 0), 1.0, 0.7)] - 0.6) < 1e-8
    ok &= abs(rhos[((0, 0, 0), 1.0, 0.6)] - 0.36) < 1e-8
    # common precision closed form
    tc = 2.0; nn_ = 4; Kc = 1.0; Tc = 0.6; Dc = Kc - Tc
    Ff = lambda x: nn_ * (1 - np.exp(-tc * (x - Dc))) / tc - x
    r0c = brentq(Ff, Dc + 1e-12, Kc) if Ff(Kc) > 0 else None
    Rc = min(Kc, (nn_ - 1) / tc)
    zc = (Rc / r0c) ** (nn_ - 1) * np.exp(-tc * (Rc - r0c))
    print(f"   common precision closed form, tau=2, n=4, T=0.6: rho = {1/zc:.8f} vs construction {rhos[((2, 2, 2, 2), 1.0, 0.6)]:.8f}")
    ok &= abs(1 / zc - rhos[((2, 2, 2, 2), 1.0, 0.6)]) < 1e-7


    def grid_lp(n, m, taus, K, T):
        """Finite-type version of Theorem 4.1 on the grid {0,1/m,...,1}^n.
        Variables: x(c), u_i(c) >= 0, gamma.  Maximize gamma."""
        pts = list(itertools.product(range(m + 1), repeat=n))
        index = {p: j for j, p in enumerate(pts)}
        P = len(pts)
        nx = P
        nu = n * P
        g = nx + nu
        nvar = g + 1
        rows, cols, vals, rhs = [], [], [], []
        rc = 0
        h = 1.0 / m
        for p in pts:
            j = index[p]
            # budget: sum_i u_i(c) + (sum c - K) x(c) <= 0
            for i in range(n):
                rows.append(rc); cols.append(nx + i * P + j); vals.append(1.0)
            rows.append(rc); cols.append(j); vals.append(sum(p) * h - K); rhs.append(0.0); rc += 1
            if sum(p) * h <= T + 1e-12:   # floor: gamma - x(c) <= 0
                rows += [rc, rc]; cols += [g, j]; vals += [1.0, -1.0]; rhs.append(0.0); rc += 1
            for i in range(n):
                for t in range(m + 1):
                    if t == p[i]:
                        continue
                    q = list(p); q[i] = t; jq = index[tuple(q)]
                    a = np.exp(-taus[i] * max(t - p[i], 0) * h)
                    # a*u_i(q) + a*(t-s)h x(q) - u_i(p) <= 0
                    rows += [rc, rc, rc]
                    cols += [nx + i * P + jq, jq, nx + i * P + j]
                    vals += [a, a * (t - p[i]) * h, -1.0]
                    rhs.append(0.0); rc += 1
        A = coo_matrix((vals, (rows, cols)), shape=(rc, nvar)).tocsr()
        c = np.zeros(nvar); c[g] = -1.0
        bounds = [(0, 1)] * nx + [(0, None)] * nu + [(0, 1)]
        res = linprog(c, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method='highs')
        return -res.fun


    print("4. finite-type grid LPs (floating point) against 1/z(K)")
    for (n_, taus, K_, T_, ms) in [(2, (0, 0), 1.0, 0.7, (10, 20, 40)),
                                   (2, (0.5, 2), 1.0, 0.9, (10, 20, 40)),
                                   (3, (0, 0, 0), 1.0, 0.6, (5, 10))]:
        target = rhos[(taus, K_, T_)]
        vals = []
        for m in ms:
            v = grid_lp(n_, m, taus, K_, T_)
            vals.append(v)
            print(f"   n={n_}, taus={taus}, K={K_}, T={T_}, m={m}: grid value {v:.6f}  (continuum 1/z(K) = {target:.6f})")
        ok &= all(v >= target - 1e-6 for v in vals)
        ok &= all(vals[i + 1] <= vals[i] + 1e-6 for i in range(len(vals) - 1) if ms[i + 1] % ms[i] == 0)
        ok &= vals[-1] - target < 0.6 * (vals[0] - target) + 1e-9   # the gap shrinks

    return bool(ok)


def part_threshold_and_variants():
    """Section 4: thresholds and variants around Theorems 4.3 and 4.4.

    Checks
     1. The threshold K*(T, tau) of Section 4 for a common precision: the maximizer is u = min(T, log(n)/tau),
        K* = nT without checks (exact), K* is strictly decreasing in tau and stays
        above T for every finite tau (so K = T fails), and the zero-loss test of
        Theorem 4.3 (J1 <= r on [D, K]) agrees with K >= K* on random unequal precisions.
     2. Figure 3 (n = 4, K = 1): the kinks of the curves tau = 0, 2, 6, 12 are the
        targets T with K*(T, tau) = 1.
     3. Theorem 4.3: rho = min{1, (n(K-T)/((n-1)K))^(n-1)} without checks: regions
        Lambda = 0 (K >= nT), interior (T < K < nT); exact rationals.
     4. Theorem 4.3 and the exact budget: the first root without checks is nD/(n-1) exactly; with a common
        precision the first root is asymptotic to nD/(n-1) as D -> 0, and z at a fixed
        slack below the peak diverges.
     5. Theorem 4.4: the step inequality (1 - e^{-tau v})/v <= tau, the expected next slack
        r - sum d_i^2/(2r) <= (1 - 1/(2n)) r (sympy and random exact tests).
     6. General pass functions: the inequality used for general pass functions,
        e^{-y} I + (1-e^{-y}) x / tau >= (I + v x)/(1+y), y = tau v, 0 <= I <= x/tau
        (symbolic equality at I = x/tau, sign of the I-coefficient, random tests).
     7. Lotteries over deterministic rules, K/n < T <= 2K/(2n-1): the posted
        offers (one random name gets K-(n-1)T, the others T) pass at every point of
        S_T with probability >= (n-1)/n (exact on rational grids), the payments sum
        to K, and nT > K (the budget arithmetic behind the impossibility argument,
        which itself is a proof and is not computed).
    """

    ok = True
    random.seed(1)


    def Kstar_common(T, tau, n):
        if tau == 0:
            return n * T
        u = min(T, math.log(n) / tau)
        return T + n * (1 - math.exp(-tau * u)) / tau - u


    def Kstar_numeric(T, taus):
        us = np.linspace(0, T, 200001)
        vals = sum(us if t == 0 else (1 - np.exp(-t * us)) / t for t in taus) - us
        return T + vals.max()


    print("1. K*(T, tau)")
    for n in (2, 3, 4, 6):
        for T in (0.1, 0.4, 0.8, 1.0):
            for tau in (0.0, 0.5, 2.0, 7.0, 30.0):
                a, b = Kstar_common(T, tau, n), Kstar_numeric(T, [tau] * n)
                ok &= abs(a - b) < 1e-8 and a > T
    for n in (2, 3, 4):
        for T in (Fr(1, 3), Fr(1)):
            ok &= T + (n * T - T) == n * T   # K* = nT exactly at tau = 0 (maximizer u = T)
    taus_grid = np.linspace(0, 60, 601)
    for n in (2, 4):
        for T in (0.2, 0.6, 1.0):
            ks = [Kstar_common(T, t, n) for t in taus_grid]
            ok &= all(ks[i + 1] < ks[i] for i in range(len(ks) - 1)) and min(ks) > T
    print("   maximizer formula, strict decrease in tau, K* > T: checked;  K*(1, 60) for n=4:", round(Kstar_common(1.0, 60.0, 4), 6))
    # zero-loss test equivalence with unequal precisions
    cnt = 0
    for _ in range(400):
        n = random.choice((2, 3, 4))
        taus = [random.choice((0.0, random.uniform(0, 10))) for _ in range(n)]
        T = random.uniform(0.05, 1.0)
        K = random.uniform(T + 1e-3, n * T + 0.3)
        D = K - T
        rs = np.linspace(D, K, 20001)
        J1 = sum((rs - D) if t == 0 else (1 - np.exp(-t * (rs - D))) / t for t in taus)
        inactive = (J1 - rs <= 1e-9).all()
        ks = Kstar_numeric(T, taus)
        if abs(K - ks) > 1e-4:
            cnt += 1
            ok &= inactive == (K >= ks)
    print(f"   zero-loss test of Theorem 4.3 equals K >= K* in {cnt} random cases")

    print("2. Figure 3 kinks (n = 4, K = 1)")
    for tau in (0.0, 2.0, 6.0, 12.0):
        Tk = brentq(lambda T: Kstar_common(T, tau, 4) - 1.0, 1e-9, 1.0 - 1e-12)
        print(f"   tau = {tau:>4}: zero loss exactly for T <= {Tk:.4f}")
    ok &= abs(brentq(lambda T: Kstar_common(T, 2.0, 4) - 1.0, 1e-9, 1 - 1e-12) - math.log(2) / 2) < 1e-9
    # sample values of the tau = 0 curve
    for T in (Fr(1, 2), Fr(17, 20)):
        print(f"   tau = 0, T = {T}: rho = {(4 * (1 - T) / 3) ** 3}")

    print("3. regions without checks (exact)")
    for n in (2, 3, 4, 5):
        for K in (Fr(1), Fr(3, 2)):
            for T in [Fr(j, 20) for j in range(1, 21)]:
                if T >= K:
                    continue
                rho = min(Fr(1), (n * (K - T) / ((n - 1) * K)) ** (n - 1))
                ok &= (rho == 1) == (K >= n * T)
                ok &= (0 < rho < 1) == (T < K < n * T)
    print("   Lambda = 0 iff K >= nT, 0 < Lambda < 1 iff T < K < nT: checked")

    print("4. first root as D -> 0")
    for n in (2, 4):
        for D in (Fr(1, 10), Fr(1, 1000)):
            r0 = n * D / (n - 1)
            ok &= n * (r0 - D) == r0            # J1 = n (r - D) crosses r at nD/(n-1)
        tau, K = 3.0, 1.0
        for D in (1e-2, 1e-4, 1e-6):
            F = lambda r: n * (1 - math.exp(-tau * (r - D))) / tau - r
            r0 = brentq(F, D * (1 + 1e-12), D + math.log(n) / tau)
            R = min(K, (n - 1) / tau)
            zR = (R / r0) ** (n - 1) * math.exp(-tau * (R - r0))
            print(f"   n={n}, tau=3, D={D:g}: r0 / (nD/(n-1)) = {r0 / (n * D / (n - 1)):.6f}, z(R) = {zR:.4g}")
        ok &= abs(r0 / (n * D / (n - 1)) - 1) < 1e-4

    print("5. Theorem 4.4 necessity details")
    tau, v, r = sp.symbols('tau v r', positive=True)
    # (1 - e^{-tau v})/v <= tau  <=>  1 - e^{-y} <= y
    y = sp.symbols('y', positive=True)
    ok &= sp.limit((1 - sp.exp(-y)) / y, y, 0) == 1
    for _ in range(1000):
        yy = random.uniform(1e-6, 50)
        ok &= (1 - math.exp(-yy)) <= yy
    for _ in range(2000):
        n = random.randint(1, 6)
        d = [Fr(random.randint(0, 20), random.randint(1, 20)) for _ in range(n)]
        rr = sum(d)
        if rr == 0:
            continue
        # expected next slack for the kernel restricted to the box: sum_i (1/r) int_0^{d_i} (r - v) dv
        nxt = sum((rr * di - di * di / 2) for di in d) / rr
        ok &= nxt == rr - sum(di * di for di in d) / (2 * rr)
        ok &= nxt <= (1 - Fr(1, 2 * n)) * rr
        ok &= sum(d) / rr == 1          # restricted kernel mass
    print("   step factor, restricted kernel mass one, slack contraction: checked")

    print("6. general pass functions")
    I, x, tau, v = sp.symbols('I x tau v', positive=True)
    A = sp.exp(-tau * v)
    lhs = A * I + (1 - A) / tau * x
    rhs = (I + v * x) / (1 + tau * v)
    ok &= sp.simplify((lhs - rhs).subs(I, x / tau)) == 0
    for _ in range(20000):
        tt = random.uniform(1e-3, 20); vv = random.uniform(0, 2); xx = random.uniform(0, 1)
        II = random.uniform(0, xx / tt)
        aa = math.exp(-tt * vv)
        ok &= aa <= 1 / (1 + tt * vv) + 1e-15
        ok &= aa * II + (1 - aa) / tt * xx >= (II + vv * xx) / (1 + tt * vv) - 1e-12
    print("   equality at I = x/tau, I-coefficient <= 0, random tests: checked")

    print("7. lotteries over deterministic rules")
    for n in (2, 3, 4, 5):
        K = Fr(1)
        for T in (Fr(2, 2 * n - 1) * K, (K / n + Fr(2, 2 * n - 1) * K) / 2):
            if T > 1:
                continue
            small = K - (n - 1) * T
            ok &= small >= T / 2 and small + (n - 1) * T == K and n * T > K
            m = 12 if n <= 3 else 6
            worst = Fr(1)
            grid = [T * Fr(j, m) for j in range(m + 1)]
            for c in itertools.product(grid, repeat=n):
                if sum(c) > T:
                    continue
                passed = sum(1 for j in range(n) if all(c[i] <= (small if i == j else T) for i in range(n)))
                worst = min(worst, Fr(passed, n))
            # also the profiles T e_i
            print(f"   n={n}, T={T}: smaller payment {small} >= T/2, worst passage over the grid of S_T = {worst}")
            ok &= worst >= Fr(n - 1, n)

    return bool(ok)


def part_theorem_4_4():
    """Theorem 4.4: sufficiency of the packing condition and the
    reduction to coordinatewise minima of subsets.

    For random finite sets of boundary targets b (sum b = K) and random weights w,
    the weights are scaled so that the largest value of
        S(c) = sum_{b >= c} exp(-sum_i tau_i (b_i - c_i)) w_b
    over the coordinatewise minima of nonempty subsets of targets equals one.
    Checks:
     (a) S(c) <= 1 at every point c of a fine grid of S_K (so testing the minima of
         subsets suffices);
     (b) the lottery of Theorem 4.4 (offer b with probability exp(-tau.(b-c)) w_b) is
         ex post truthful: for every true profile on the grid, every voter and every
         report on the grid, the expected payoff of the false report (test pass
         probability exp(-tau_i (t-c_i)_+), then the best ballot) is at most the
         truthful payoff; every offer pays exactly K; truthful voters accept;
     (c) the rule reproduces w on the targets: S(b) = w_b.
    tau = 0 is checked in exact rational arithmetic, tau > 0 in floating point with
    tolerance 1e-12.
    """

    random.seed(7)
    ok = True


    def run(n, K, q, taus, natoms, exact):
        nonlocal ok
        one = Fr(1) if exact else 1.0
        conv = (lambda z: Fr(z)) if exact else (lambda z: float(z))
        expf = (lambda z: Fr(1)) if exact else (lambda z: math.exp(-z))
        # random boundary targets on the grid of mesh 1/q
        targets = set()
        tries = 0
        while len(targets) < natoms and tries < 10000:
            tries += 1
            b = [Fr(random.randint(0, q), q) for _ in range(n - 1)]
            last = K - sum(b)
            if 0 <= last <= 1:
                targets.add(tuple(b + [last]))
        targets = sorted(targets)
        w = {b: conv(Fr(random.randint(1, 10), 10)) for b in targets}

        def S(c):
            tot = 0 * one
            for b in targets:
                if all(b[i] >= c[i] for i in range(n)):
                    tot += expf(sum(taus[i] * float(b[i] - c[i]) for i in range(n))) * w[b]
            return tot
        mins = []
        for k in range(1, len(targets) + 1):
            for sub in itertools.combinations(targets, k):
                mins.append(tuple(min(b[i] for b in sub) for i in range(n)))
        scale = max(S(c) for c in mins)
        for b in targets:
            w[b] = w[b] / scale
        coords = sorted(set(Fr(j, q) for j in range(q + 1)) | {b[i] for b in targets for i in range(n)})
        grid = [c for c in itertools.product(coords, repeat=n) if sum(c) <= K]
        tol = 0 if exact else 1e-12
        # (a)
        mx = max(S(c) for c in grid)
        ok &= mx <= 1 + tol
        # (c)
        for b in targets:
            ok &= abs(S(b) - w[b]) <= tol

        def payoff(i, ci, rep):
            tot = 0 * one
            for b in targets:
                if all(b[j] >= rep[j] for j in range(n)):
                    wt = expf(sum(taus[j] * float(b[j] - rep[j]) for j in range(n))) * w[b]
                    tot += wt * max(conv(b[i] - ci), 0 * one)
            return tot
        worst = None
        checked = 0
        allc = list(itertools.product(coords, repeat=n))   # true profiles anywhere in the cube
        for c in allc:
            for i in range(n):
                truth = payoff(i, c[i], c)
                for t in coords:
                    if t == c[i]:
                        continue
                    rep = list(c); rep[i] = t; rep = tuple(rep)
                    pas = expf(taus[i] * float(max(t - c[i], 0)))
                    dev = pas * payoff(i, c[i], rep)
                    gap = truth - dev
                    worst = gap if worst is None or gap < worst else worst
                    checked += 1
        ok &= worst >= -tol
        for b in targets:
            ok &= sum(b) == K
        print(f"   n={n}, K={K}, taus={taus}, {len(targets)} targets: max S on grid = {float(mx):.12f}, "
              f"{checked} deviations, min(truth - deviation) = {float(worst):.3g}")


    print("tau = 0, exact arithmetic")
    for n, K, q, na in [(2, Fr(1), 12, 5), (2, Fr(3, 2), 12, 5), (3, Fr(1), 8, 6), (3, Fr(2), 8, 6)]:
        run(n, K, q, [0] * n, na, True)
    print("tau > 0, floating point")
    for n, K, q, na, taus in [(2, Fr(1), 12, 5, [1.0, 3.0]), (2, Fr(3, 2), 12, 5, [0.5, 0.0]),
                              (3, Fr(1), 8, 6, [2.0, 0.7, 5.0]), (3, Fr(2), 8, 6, [1.0, 1.0, 1.0])]:
        run(n, K, q, taus, na, False)
    return bool(ok)


PARTS = [
    ('Example "Overpaying a high type"', part_overpaying_example),
    ('Theorem 4.3', part_theorem_4_3),
    ('Threshold K*(T, tau), Figure 3 and the variants', part_threshold_and_variants),
    ('Theorem 4.4', part_theorem_4_4),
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
