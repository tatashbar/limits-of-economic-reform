"""Section 7, financing with power-law losses and the strict separation of the two caps: Theorems 7.6 and 7.7,
Lemma 7.8 and the counterexample with analytic densities.

1. The examples of Theorems 7.6 and 7.7: bills 2(p+1)z/(2p+1), 6z/5, 3z/2; the illustration with
   71/128, 3407/4096, 57/64, 50207/54528, 48564/50207 (exact, sympy).
2. The algebra of the two-ceiling inequality in the proof of Theorem 7.7 (sympy; 20,000 exact rational points).
3. The slope bounds behind Theorems 7.6 and 7.7 for three voters (scipy adaptive quadrature).
4. The payment construction for two voters with different power laws (numerical, grids and Gauss nodes).
5. The counterexample: closed forms of every integral (sympy, 40 digits) against an independent quadrature
   (mpmath), B < K, R > 0, the least hard cap above 1.259 and a lost share above 1/1000.
Needs numpy, scipy, sympy, mpmath. About 40 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/financing/power_laws_and_separation.py and ends with RESULT: PASS or RESULT: FAIL.
"""
import sympy as sp
from fractions import Fraction as Fr
import random
import math
from scipy.integrate import quad
import numpy as np
import mpmath as mpm


def part_power_examples():
    """Exact checks of the examples of Theorems 7.6 and 7.7 (power-law costs).

    Theorem 7.6 example: two unit-width power draws with common exponent p, cutoff z <= 1.
    Theorem 7.7 illustration: unit widths, p1 = 1 (uniform), p2 = 2 (density 2y),
    T = 5/4, beta = 2, L = 11/2.  Integrals are done piecewise with sympy rationals.
    """

    ok = True
    def check(name, cond):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + name)
        ok = ok and bool(cond)

    v, p, z, x, y, u = sp.symbols('v p z x y u', positive=True)
    # power law on [0,w]: F = (v/w)^p, virtual cost v + F/f = (1+1/p) v
    w = sp.symbols('w', positive=True)
    Fp = (v/w)**p
    fp = sp.diff(Fp, v)
    check('virtual cost of a power law is (1+1/p) v', sp.simplify(v + Fp/fp - (1 + 1/p)*v) == 0)
    # mean of lambda*c given c <= d equals d (critical offer has the right mean)
    d = sp.symbols('d', positive=True)
    m = sp.integrate((1 + 1/p)*v*p*v**(p - 1), (v, 0, d))/d**p
    check('E[lambda c | c <= d] = d', sp.simplify(m - d) == 0)

    # Theorem 7.6 example: P(S <= v) = C v^{2p} for v <= 1, so S/z | S<=z has CDF u^{2p}
    # direct check of the scaling: P(c1+c2<=v) for v<=1
    for pv in [sp.Rational(1, 2), sp.Integer(1), sp.Integer(2), sp.Integer(3)]:
        Pv = sp.integrate(pv*x**(pv - 1)*(v - x)**pv, (x, 0, v))
        check(f'p={pv}: P0(S<=v) is a multiple of v^(2p) for v<=1', sp.simplify(Pv/v**(2*pv)).free_symbols == set())
        # S/z given S<=z has CDF u^(2p) on [0,1]; derive its mean by integration
        mean = z*sp.integrate(u*sp.diff(u**(2*pv), u), (u, 0, 1))
        bill = (1 + 1/pv)*mean
        check(f'p={pv}: bill (1+1/p)E[S|S<=z] = 2(p+1)z/(2p+1)', sp.simplify(bill - 2*(pv + 1)*z/(2*pv + 1)) == 0)
    check('p=2 gives 6z/5', sp.simplify(2*(2 + 1)*z/(2*2 + 1) - sp.Rational(6, 5)*z) == 0)
    check('p=1/2 gives 3z/2', sp.simplify(2*(sp.Rational(1, 2) + 1)*z/(2*sp.Rational(1, 2) + 1) - sp.Rational(3, 2)*z) == 0)

    # Theorem 7.7 illustration
    T = sp.Rational(5, 4); beta = 2; L = sp.Rational(11, 2)
    lam1, lam2 = 2, sp.Rational(3, 2)                 # 1+1/p for p=1, p=2
    f1 = 1; f2 = 2*y                                  # densities of c1 = x, c2 = y
    S = x + y; Hs = lam1*x + lam2*y
    check('S + beta H = 5x + 4y', sp.expand(S + beta*Hs - 5*x - 4*y) == 0)
    # crossing point of the two boundaries
    sol = sp.solve([x + y - T, 5*x + 4*y - L], [x, y])
    check('boundaries cross at (1/2, 3/4)', sol == {x: sp.Rational(1, 2), y: sp.Rational(3, 4)})
    def integrate_region(g, uppers):
        """int over x in [0,1], y in [0, min(uppers)] of g * f1 * f2, piecewise exactly."""
        pts = sorted(set([0, 1] + [r for e1 in uppers for e2 in uppers if e1 != e2
                        for r in sp.solve(sp.Eq(e1, e2), x) if 0 < r < 1]))
        tot = 0
        for l, r in zip(pts, pts[1:]):
            mid = (l + r)/2
            up = min(uppers, key=lambda e: e.subs(x, mid))
            assert up.subs(x, l) >= 0 and up.subs(x, r) >= 0
            tot += sp.integrate(sp.integrate(g*f1*f2, (y, 0, up)), (x, l, r))
        return sp.nsimplify(tot)
    upD = [sp.Integer(1), T - x, (L - 5*x)/4]
    upT = [sp.Integer(1), T - x]
    PD = integrate_region(1, upD)
    EHD = integrate_region(Hs, upD)
    ESD = integrate_region(S, upD)
    PT = integrate_region(1, upT)
    EHT = integrate_region(Hs, upT)
    EST = integrate_region(S, upT)
    print('P0(D) =', PD, ' E0[H 1_D] =', EHD, ' E0[S 1_D] =', ESD)
    print('P0(S<=T) =', PT, ' E0[H 1{S<=T}] =', EHT, ' E0[S 1{S<=T}] =', EST)
    check('P0(D) = 71/128', PD == sp.Rational(71, 128))
    check('E0[H 1_D] = 3407/4096', EHD == sp.Rational(3407, 4096))
    K = EHD/PD
    G = L - beta*K
    check('K = 3407/2272', K == sp.Rational(3407, 2272))
    check('G = L - 2K = 2841/1136', G == sp.Rational(2841, 1136))
    check('G > T (gains positive on the support)', G > T)
    num = G*PD - ESD
    den = G*PT - EST
    print('E0[(G-S)1_D] =', num, ' E0[(G-S)1{S<=T}] =', den, ' share =', num/den, '=', sp.N(num/den, 12))
    check('numerator 57/64', num == sp.Rational(57, 64))
    check('denominator 50207/54528', den == sp.Rational(50207, 54528))
    check('share 48564/50207', num/den == sp.Rational(48564, 50207))
    check('full adoption not affordable: E0[H|S<=T] > K', EHT/PT > K)
    check('budget binds on D: E0[(H-K)1_D] = 0', EHD - K*PD == 0)
    check('both boundaries bind: the region D is strictly smaller than {S<=T} and than {5x+4y<=11/2} within the box',
          PD < PT and PD < integrate_region(1, [sp.Integer(1), (L - 5*x)/4]))
    check('D is the Lagrangian region: G - S - 2(H-K) >= 0 iff S + 2H <= G + 2K = L', G + beta*K == L)
    return bool(ok)


def part_two_ceiling_identities():
    """Exact algebra behind the two-ceiling inequality in the proof of Theorem 7.7.

    Remaining costs c2, c3, c4 with lambda_j = 1 + 1/p_j <= lambda_1.  With a = 1 + beta*lambda_1,
    A = sum c_j, R = sum lambda_j c_j, B = (A + beta R)/a, r = max(A-T, B-L/a),
    D0 = A - B, J = R - A, e = T - L/a, q(d) = a d/(beta(lambda_1-1)) - T + (e-d)_+, the text
    claims: r = A - T + (e-D0)_+;  r = J/(lambda_1-1) + q(D0);
    R = r + T + J - (e-D0)_+ = lambda_1 (r + L/a) - lambda_1 (D0-e)_+ - D0/beta;
    D0 has nonnegative and J positive coefficients; q is increasing and convex;
    the region {r <= -v} equals {v + A <= T, v + A + beta(lambda_1 v + R) <= L}.
    Each identity is checked symbolically on both sides of the kink D0 = e, and
    the region identity on random rational points.
    """

    ok = True
    def check(name, cond):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + name)
        ok = ok and bool(cond)

    c2, c3, c4, beta, T, L, l1 = sp.symbols('c2 c3 c4 beta T L lambda1', positive=True)
    l2, l3, l4 = sp.symbols('lambda2 lambda3 lambda4', positive=True)
    a = 1 + beta*l1
    A = c2 + c3 + c4
    R = l2*c2 + l3*c3 + l4*c4
    B = (A + beta*R)/a
    D0 = sp.expand(A - B)
    J = sp.expand(R - A)
    e = T - L/a
    check('D0 = (beta/a) sum (lambda1 - lambda_j) c_j', sp.simplify(D0 - beta/a*((l1-l2)*c2 + (l1-l3)*c3 + (l1-l4)*c4)) == 0)
    check('J = sum (lambda_j - 1) c_j', sp.expand(J - ((l2-1)*c2 + (l3-1)*c3 + (l4-1)*c4)) == 0)
    for side, rr, pos_e, pos_d in [('D0 >= e', A - T, 0, D0 - e), ('D0 <= e', B - L/a, e - D0, 0)]:
        # on this side r equals rr, (e-D0)_+ = pos_e, (D0-e)_+ = pos_d
        check(f'[{side}] r = A - T + (e-D0)_+', sp.simplify(rr - (A - T + pos_e)) == 0)
        q = a*D0/(beta*(l1 - 1)) - T + pos_e
        check(f'[{side}] r = J/(lambda1-1) + q(D0)', sp.simplify(rr - (J/(l1 - 1) + q)) == 0)
        check(f'[{side}] R = r + T + J - (e-D0)_+', sp.simplify(R - (rr + T + J - pos_e)) == 0)
        check(f'[{side}] R = lambda1 (r + L/a) - lambda1 (D0-e)_+ - D0/beta', sp.simplify(R - (l1*(rr + L/a) - l1*pos_d - D0/beta)) == 0)
    # q increasing and convex: slopes a/(beta(l1-1)) - 1 below e and a/(beta(l1-1)) above
    check('slope of q below the kink is (1+beta)/(beta(lambda1-1)) > 0', sp.simplify(a/(beta*(l1-1)) - 1 - (1+beta)/(beta*(l1-1))) == 0)
    # region identity on random rationals
    random.seed(1)
    good = True
    for _ in range(20000):
        b_, T_, L_ = Fr(random.randint(1, 40), 10), Fr(random.randint(5, 30), 10), Fr(random.randint(5, 120), 10)
        lam = sorted([1 + Fr(10, random.randint(1, 60)) for _ in range(4)], reverse=True)
        v = Fr(random.randint(0, 100), 100)
        cs = [Fr(random.randint(0, 100), 100) for _ in range(3)]
        a_ = 1 + b_*lam[0]
        A_ = sum(cs); R_ = sum(l*c for l, c in zip(lam[1:], cs)); B_ = (A_ + b_*R_)/a_
        r_ = max(A_ - T_, B_ - L_/a_)
        lhs = r_ <= -v
        rhs = (v + A_ <= T_) and (v + A_ + b_*(lam[0]*v + R_) <= L_)
        good &= (lhs == rhs)
    check('region {r <= -v} = {S <= T, S + beta H <= L} (20000 random rational points)', good)
    return bool(ok)


def part_slope_bounds():
    """Numerical test of the slope bounds behind Theorems 7.6 and 7.7 (three voters).

    Voter 1 is removed; the remaining voters 2,3 have independent power laws
    F_j(c) = (c/w_j)^{p_j} on [0, w_j].  All conditional moments are one-dimensional
    integrals (inner integral in closed form), computed with scipy adaptive quadrature
    (absolute tolerance about 1e-13) on 40 sub-intervals.

    Theorem 7.6 (weighted cutoff r = a2 c2 + a3 c3 <= s): for increasing ceilings s,
       0 <= d mu <= d s,     d mu / a1 <= d b <= (lambda1/a1) d mu,
    with mu(s) = E0[r | r<=s], b(s) = E0[lambda2 c2 + lambda3 c3 | r<=s],
    when a_j and lambda_j/a_j are weakly decreasing with voter 1 first.
    Theorem 7.7 (two ceilings, the two-ceiling inequality):  d mu <= d b <= lambda1 d mu,
    r = max(A-T, B-L/a), A = c2+c3, R = lambda2 c2 + lambda3 c3, B = (A+beta R)/a,
    a = 1+beta*lambda1, under p1 <= p2 <= p3 and (p2 >= 1 or p2 = p3).
    A case that violates the hypothesis of Theorem 7.7 is also run and reported
    (not part of PASS/FAIL).
    """
    class _MP:
        inf = math.inf
        @staticmethod
        def mpf(v): return float(v)
        @staticmethod
        def quad(f, grid):
            return sum(quad(f, a, b, epsabs=1e-14, epsrel=1e-13, limit=200)[0] for a, b in zip(grid, grid[1:]))
        @staticmethod
        def nstr(v, n): return f'{v:.{n}g}'
    mp = _MP()
    ok = True

    def check(name, cond):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + name)
        ok = ok and bool(cond)

    def lam(p): return 1 + mp.mpf(1)/p

    class Power:
        def __init__(s, p, w): s.p, s.w = mp.mpf(p), mp.mpf(w)
        def F(s, u):
            u = min(max(u, 0.0), s.w); return (u/s.w)**s.p
        def M(s, u):   # int_0^u c dF
            u = min(max(u, 0.0), s.w); return s.p/(s.p+1)*u**(s.p+1)/s.w**s.p
        def f(s, c): return s.p*c**(s.p-1)/s.w**s.p if c > 0 else (s.p/s.w**s.p if s.p == 1 else (0.0 if s.p > 1 else 0.0))

    def moments(X2, X3, pieces, s, n_split=40):
        """pieces(c2, s) -> list of (lo, hi, alpha, gamma) meaning r = alpha + gamma*c3 on c3 in [lo,hi],
        already truncated to {r <= s}.  Returns V, E[c2 1], E[c3 1], E[r 1]."""
        def integrand(c2, which):
            tot = 0
            for lo, hi, al, ga in pieces(c2, s):
                if hi <= lo: continue
                dF = X3.F(hi) - X3.F(lo); dM = X3.M(hi) - X3.M(lo)
                if which == 0: tot += dF
                elif which == 1: tot += c2*dF
                elif which == 2: tot += dM
                else: tot += al*dF + ga*dM
            return tot*X2.f(c2)
        grid = [X2.w*k/n_split for k in range(n_split+1)]
        return [mp.quad(lambda c2: integrand(c2, k), grid) for k in range(4)]

    def run_weighted(name, p, w, acoef, svals):
        lam_ = [lam(q) for q in p]
        a1, a2, a3 = [mp.mpf(q) for q in acoef]
        X2, X3 = Power(p[1], w[1]), Power(p[2], w[2])
        def pieces(c2, s):
            hi = (s - a2*c2)/a3
            return [(mp.mpf(0), min(hi, X3.w), a2*c2, a3)]
        rows = []
        for s in svals:
            V, E2, E3, Er = moments(X2, X3, pieces, mp.mpf(s))
            rows.append((mp.mpf(s), Er/V, (lam_[1]*E2 + lam_[2]*E3)/V))
        good = True
        for (s0, m0, b0), (s1, m1, b1) in zip(rows, rows[1:]):
            dm, db, ds = m1-m0, b1-b0, s1-s0
            tol = 1e-10
            good &= (dm >= -tol) and (dm <= ds + tol) and (dm/a1 <= db + tol) and (db <= lam_[0]/a1*dm + tol)
        check(f'Thm 7.6 slope bounds, {name}', good)

    def run_two(name, p, w, beta, T, L, svals, report_only=False):
        lam_ = [lam(q) for q in p]
        beta, T, L = mp.mpf(beta), mp.mpf(T), mp.mpf(L)
        a = 1 + beta*lam_[0]
        k2, k3 = 1 + beta*lam_[1], 1 + beta*lam_[2]
        X2, X3 = Power(p[1], w[1]), Power(p[2], w[2])
        def pieces(c2, s):
            # r = max(c2+c3-T, (k2 c2 + k3 c3 - L)/a); feasible c3 up to min(s+T-c2, (a s + L - k2 c2)/k3, w3)
            hi = min(s + T - c2, (a*s + L - k2*c2)/k3, X3.w)
            if hi <= 0: return []
            lines = [(c2 - T, mp.mpf(1)), ((k2*c2 - L)/a, k3/a)]
            cuts = [mp.mpf(0), hi]
            if lines[0][1] != lines[1][1]:
                x = (lines[1][0] - lines[0][0])/(lines[0][1] - lines[1][1])
                if 0 < x < hi: cuts = [mp.mpf(0), x, hi]
            out = []
            for lo, up in zip(cuts, cuts[1:]):
                mid = (lo + up)/2
                al, ga = max(lines, key=lambda l: l[0] + l[1]*mid)
                out.append((lo, up, al, ga))
            return out
        rmin = max(-T, -L/a)                     # value of r at zero costs
        smax, nsteps = svals
        svals = sgrid(rmin + 0.01, smax, nsteps)
        rows = []
        for s in svals:
            V, E2, E3, Er = moments(X2, X3, pieces, mp.mpf(s))
            rows.append((mp.mpf(s), Er/V, (lam_[1]*E2 + lam_[2]*E3)/V))
        worst_low, worst_up, good = mp.inf, -mp.inf, True
        for (s0, m0, b0), (s1, m1, b1) in zip(rows, rows[1:]):
            dm, db, ds = m1-m0, b1-b0, s1-s0
            tol = 1e-10
            if dm > 1e-8:
                worst_low = min(worst_low, db/dm); worst_up = max(worst_up, db/dm)
            good &= (dm >= -tol) and (dm <= ds + tol) and (dm <= db + tol) and (db <= lam_[0]*dm + tol)
        msg = f'Thm 7.7 two-ceiling inequality, {name}: ratio db/dmu in [{mp.nstr(worst_low, 4)}, {mp.nstr(worst_up, 4)}], required [1, {mp.nstr(lam_[0], 4)}]'
        if report_only:
            print('info ' + msg + ('  [holds on this grid]' if good else '  [FAILS on this grid]'))
        else:
            check(msg, good)

    def sgrid(lo, hi, n): return [lo + (hi - lo)*k/n for k in range(1, n+1)]

    # Theorem 7.6: weights a_j and lambda_j/a_j weakly decreasing with voter 1 first
    run_weighted('equal weights, p = (0.3, 0.6, 2), unit widths', [0.3, 0.6, 2], [1, 1, 1], [1, 1, 1], (2, 30))
    for beta in [0.5, 2]:
        p = [0.4, 0.7, 3]
        acoef = [1 + beta*lam(q) for q in p]
        run_weighted(f'a_i = 1+beta*lambda_i, beta={beta}, p = {p}, widths (1,0.7,1.5)', p, [1, 0.7, 1.5], acoef,
                     sgrid(0, acoef[1]*0.7 + acoef[2]*1.5, 30))
    # Theorem 7.7 cases satisfying the hypothesis
    run_two('p=(0.5,1,2.5), unit widths, beta=0.7, T=1.4, L=3', [0.5, 1, 2.5], [1, 1, 1], 0.7, 1.4, 3, (0.65, 38))
    run_two('p=(0.3,1.2,4), widths (1,0.8,1.3), beta=2, T=1.5, L=5', [0.3, 1.2, 4], [1, 0.8, 1.3], 2, 1.5, 5, (0.7, 30))
    run_two('p=(0.2,0.4,0.4) equal remaining, beta=1, T=1.2, L=4', [0.2, 0.4, 0.4], [1, 1, 1], 1, 1.2, 4, (0.85, 33))
    run_two('p=(1,1,3), unit widths, beta=5, T=1.6, L=9', [1, 1, 3], [1, 1, 1], 5, 1.6, 9, (0.45, 30))
    # outside the hypothesis: p2 < 1 and p2 != p3 (report only)
    run_two('p=(0.15,0.2,6) OUTSIDE hypothesis, beta=1, T=1.3, L=4', [0.15, 0.2, 6], [1, 1, 1], 1, 1.3, 4, (0.75, 27), report_only=True)
    return bool(ok)


def part_pair_construction():
    """Numerical run of the payment construction of Theorems 7.6 and 7.7 for two voters with
    different power laws (the induction step of the construction after Theorem 7.6, with n = 2 and unit widths).

    c1 ~ F1(v) = v^p1, c2 ~ F2(v) = v^p2 on [0,1], p1 <= p2, so voter 1 has the larger
    lambda = 1 + 1/p.  The approval region D is a lower set given by its two section ends:
    d(r) = largest c1 allowed when c2 = r (critical price of voter 1),
    b(y) = largest c2 allowed when c1 = y (critical price of voter 2; for n = 2 this is also
    the inductive bill of the remaining voter).
    Case 1 (Theorem 7.6): p = (0.5, 2), support ceiling T = 1.5, D = {c1 + c2 <= 1.2}.
    Case 2 (Theorem 7.7, the exact illustration): p = (1, 2), T = 5/4, beta = 2, L = 11/2,
    D = {S <= T, S + beta*H <= L}, both boundaries active.
    The fixed point u = A(d+w), w = C(b+u-B), normalised by w(0) = 0, is computed by iteration
    on grids with Gauss-Legendre quadrature in the quantile variable.  Checks: B = E0[H|D];
    the normalising constant vanishes; coverage and bounds; monotonicity; equal section
    means; interim truth for a grid of true types and claims, with the true type's own
    support section (ceiling T) and the option to reject.  Tolerances are numerical.
    """

    NG, NQ = 1201, 600
    U, Wq = np.polynomial.legendre.leggauss(NQ)
    U = (U + 1)/2
    Wq = Wq/2
    ok = True


    def check(name, cond, val=None):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + name + ('' if val is None else f'  [{val:.2e}]'))
        ok = ok and bool(cond)


    def run(p1, p2, T, d, b, label):
        print('---', label)
        lam1, lam2 = 1 + 1/p1, 1 + 1/p2
        gy = np.linspace(0, 1, NG)
        gr = np.linspace(0, 1, NG)

        def A(fvals):   # average over r = c2 given y = c1: r = b(y) U^{1/p2}
            pts = b(gy)[:, None]*U[None, :]**(1/p2)
            return (np.interp(pts, gr, fvals)*Wq).sum(1)

        def C(gvals):   # average over y given r: y = d(r) U^{1/p1}
            pts = d(gr)[:, None]*U[None, :]**(1/p1)
            return (np.interp(pts, gy, gvals)*Wq).sum(1)

        Yq = U**(1/p1)
        mass_y = b(Yq)**p2
        PD = (mass_y*Wq).sum()
        Ed = np.array([(d(hh*U**(1/p2))*Wq).sum() for hh in b(Yq)])
        B = ((Ed + b(Yq))*mass_y*Wq).sum()/PD
        EH = ((lam1*Yq + np.array([(lam2*hh*U**(1/p2)*Wq).sum() for hh in b(Yq)]))*mass_y*Wq).sum()/PD
        w = np.zeros(NG)
        for it in range(500):
            u = A(d(gr) + w)
            wn = C(b(gy) + u - B)
            wn = wn - wn[0]
            if np.max(np.abs(wn - w)) < 1e-13:
                w = wn
                break
            w = wn
        u = A(d(gr) + w)
        resid = C(b(gy) + u - B) - w
        print(f'iterations {it+1}, P0(D) = {PD:.8f}, B = {B:.10f}, E0[H|D] = {EH:.10f}')
        check('B equals E0[H | D] (mean identity)', abs(B - EH) < 1e-6, abs(B - EH))
        check('second equation holds with zero constant', np.max(np.abs(resid)) < 1e-6, np.max(np.abs(resid)))

        def P(y, r):
            return np.interp(y, gy, u) - np.interp(r, gr, w)
        Y, R = np.meshgrid(gy, gr, indexing='ij')
        inD = Y <= d(R) + 1e-12
        PP = P(Y, R)
        tol = 2e-4
        check('voter 1 covered: P >= c1 on D', np.min((PP - Y)[inD]) > -tol, np.min((PP - Y)[inD]))
        check('voter 1 bounded: P <= 1', np.max(PP[inD]) < 1 + tol, np.max(PP[inD]) - 1)
        check('voter 2 covered: B - P >= c2 on D', np.min((B - PP - R)[inD]) > -tol, np.min((B - PP - R)[inD]))
        check('voter 2 bounded: B - P <= 1', np.max((B - PP)[inD]) < 1 + tol, np.max((B - PP)[inD]) - 1)
        check('w nondecreasing and d+w nonincreasing in r', np.all(np.diff(w) > -1e-9) and np.all(np.diff(d(gr) + w) < 1e-9))
        check('u nondecreasing and b+u nonincreasing in y', np.all(np.diff(u) > -1e-9) and np.all(np.diff(b(gy) + u) < 1e-9))

        def sec_int(f, hi, p):   # int_0^hi f(c) dF(c), F(c) = c^p on [0,1]
            hi = float(np.clip(hi, 0, 1))
            return (f(hi*U**(1/p))*Wq).sum()*hi**p
        worst = -np.inf
        types = np.linspace(0, 1, 81)
        for i, pother in enumerate([p2, p1]):
            own_end = b if i == 0 else d          # approval section end for own type
            if i == 0:
                def pay(v, c): return P(v, c)
            else:
                def pay(v, c): return B - P(c, v)
            for ut in types:
                hown = float(own_end(np.array(ut)))
                truth = sec_int(lambda c: pay(ut, c) - ut, hown, pother) if hown > 0 else 0.0
                for vc in types:
                    hi = min(float(own_end(np.array(vc))), T - ut)   # clipped by the true support
                    if hi <= 0:
                        continue
                    dev = sec_int(lambda c: np.maximum(pay(vc, c) - ut, 0), hi, pother)
                    worst = max(worst, dev - truth)
        check('interim truth: best deviation minus truthful rent <= 0, both voters', worst < tol, worst)
        m1 = max(abs(sec_int(lambda c: P(vv, c), float(b(np.array(vv))), p2)
                     - sec_int(lambda c: d(c), float(b(np.array(vv))), p2)) for vv in types)
        m2 = max(abs(sec_int(lambda c: B - P(c, vv), float(d(np.array(vv))), p1)
                     - sec_int(lambda c: b(c), float(d(np.array(vv))), p1)) for vv in types)
        check('voter 1 section means equal those of the critical price', m1 < tol, m1)
        check('voter 2 section means equal those of the critical price', m2 < tol, m2)
        return B, PD


    z = 1.2
    run(0.5, 2.0, 1.5, lambda r: np.clip(z - np.asarray(r, float), 0, 1),
        lambda y: np.clip(z - np.asarray(y, float), 0, 1), 'Theorem 7.6, p = (0.5, 2), D = {S <= 1.2}, T = 1.5')
    beta, L, T2 = 2.0, 5.5, 1.25
    a1, a2 = 1 + beta*2.0, 1 + beta*1.5
    B2, PD2 = run(1.0, 2.0, T2,
                  lambda r: np.clip(np.minimum(T2 - np.asarray(r, float), (L - a2*np.asarray(r, float))/a1), 0, 1),
                  lambda y: np.clip(np.minimum(T2 - np.asarray(y, float), (L - a1*np.asarray(y, float))/a2), 0, 1),
                  'Theorem 7.7 illustration, p = (1, 2), T = 5/4, beta = 2, L = 11/2')
    check('illustration: P0(D) near 71/128 and B near 3407/2272', abs(PD2 - 71/128) < 1e-6 and abs(B2 - 3407/2272) < 1e-6,
          max(abs(PD2 - 71/128), abs(B2 - 3407/2272)))
    return bool(ok)


def part_strict_separation():
    """Closed-form check of the strict-separation example after Lemma 7.8 (two voters, analytic costs).

    F(x) = 23x/(3+20x), H(y) = y/(21-20y) on [0,1]; T = 11/10, K = 1223/1000, G = 3, a = T-1.
    Every integral in the example is the integral of a rational function, so sympy returns
    exact closed forms (rationals and logarithms of rationals).  These are evaluated to 40
    digits and cross-checked by an independent mpmath quadrature.  The program also checks
    the densities, the virtual costs, the bound C < 5, the identity
    R = D(B-K) + F(a)(K-1-J) against the strip integral computed directly, and the final
    inequalities B < K, R > 0, K* > 1.259 and (G-T)R/(5GD) > 1/1000.
    """

    mpm.mp.dps = 40
    x, y, t = sp.symbols('x y t', positive=True)
    T = sp.Rational(11, 10)
    K = sp.Rational(1223, 1000)
    G = sp.Integer(3)
    a = T - 1
    F = 23*x/(3 + 20*x)
    H = y/(21 - 20*y)
    f = sp.cancel(sp.diff(F, x))
    h = sp.cancel(sp.diff(H, y))
    ok = True


    def check(name, cond):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + name)
        ok = ok and bool(cond)


    def I(expr, var, lo, hi):
        return sp.integrate(sp.apart(sp.cancel(expr), var), (var, lo, hi))


    check('F(0)=0, F(1)=1, H(0)=0, H(1)=1', F.subs(x, 0) == 0 and F.subs(x, 1) == 1 and H.subs(y, 0) == 0 and H.subs(y, 1) == 1)
    check('f = 69/(3+20x)^2 (pole at x=-3/20, outside [0,1])', sp.cancel(f - 69/(3 + 20*x)**2) == 0)
    check('h = 21/(21-20y)^2 (pole at y=21/20, outside [0,1])', sp.cancel(h - 21/(21 - 20*y)**2) == 0)
    phiX = sp.cancel(x + F/f)
    phiY = sp.cancel(y + H/h)
    check('phi_X = 2x + 20x^2/3 (strictly increasing)', sp.expand(phiX - (2*x + sp.Rational(20, 3)*x**2)) == 0)
    check('phi_Y = 2y - 20y^2/21 (derivative 2 - 40y/21 > 0 on [0,1])', sp.expand(phiY - (2*y - sp.Rational(20, 21)*y**2)) == 0)
    lcF = sp.cancel(sp.diff(sp.log(F), x, 2))
    lcH = sp.cancel(sp.diff(sp.log(H), y, 2))
    check('F is log concave: (log F)\'\' = -1/x^2 + 400/(3+20x)^2 < 0',
          sp.cancel(lcF - (-1/x**2 + 400/(3 + 20*x)**2)) == 0)
    check('H is not log concave: (log H)\'\'(1) = 399 > 0', lcH.subs(y, 1) == 399)

    # p(u) = min(1, T-u) = 1 on [0,a], T-u on [a,1]
    Fa, Ha = F.subs(x, a), H.subs(y, a)
    EX = I(1 - F, x, 0, 1)
    EY = I(1 - H, y, 0, 1)
    D = Fa + I(H.subs(y, T - x)*f, x, a, 1)
    D_alt = Ha + I(F.subs(x, T - y)*h, y, a, 1)
    DB = Fa + I((T - x)*H.subs(y, T - x)*f, x, a, 1) + Ha + I((T - y)*F.subs(x, T - y)*h, y, a, 1)
    J = Ha + I((T - y)*h, y, a, 1)
    B = DB/D
    R = D*(B - K) + Fa*(K - 1 - J)
    # direct strip integral at full adoption, int_A C dF dH
    check('int_0^t phi_Y dH = t H(t)', sp.cancel(sp.integrate(sp.cancel(phiY*h), (y, 0, t)) - t*H.subs(y, t)) == 0)
    phiXa = x + (F - Fa)/f
    check('int_a^t phi_{X,a} dF = t(F(t)-F(a))', sp.cancel(sp.integrate(sp.cancel(phiXa*f), (x, a, t)) - t*(F.subs(x, t) - Fa)) == 0)
    R_direct = (Fa + I((T - x)*H.subs(y, T - x)*f, x, a, 1)          # int_A phi_Y
                - K*D + (K - 1)*Fa                                   # -K D, strip term
                + Ha*(1 - Fa) + I((T - y)*(F.subs(x, T - y) - Fa)*h, y, a, 1))  # int_{A minus L} phi_{X,a}

    P = 40
    N = lambda e: sp.N(e, P)
    print('closed forms:')
    for name, e in [('E0 X', EX), ('E0 Y', EY), ('D', D), ('J', J), ('D*B', DB)]:
        print(f'  {name:5s} =', sp.nsimplify(sp.expand(e)) if False else sp.expand(e))
    vals = {'E0(X+Y)': EX + EY, 'D': D, 'B': B, 'J': J, 'R': R, 'F(a)': Fa, 'D - F(a)': D - Fa, 'K - B': K - B}
    for k, v in vals.items():
        print(f'{k:10s} = {N(v)}')
    check('R from the identity equals the direct strip integral', abs(N(R - R_direct)) < 1e-35)
    check('D computed in both orders agrees', abs(N(D - D_alt)) < 1e-35)

    # independent quadrature
    Fm = lambda u: mpm.mpf(23)*u/(3 + 20*u)
    Hm = lambda u: u/(21 - 20*mpm.mpf(u))
    fm = lambda u: mpm.mpf(69)/(3 + 20*u)**2
    hm = lambda u: mpm.mpf(21)/(21 - 20*u)**2
    Tm, am = mpm.mpf(11)/10, mpm.mpf(1)/10
    pm = lambda u: min(mpm.mpf(1), Tm - u)
    Dq = mpm.quad(lambda u: Hm(pm(u))*fm(u), [0, am, 1])
    DBq = mpm.quad(lambda u: pm(u)*Hm(pm(u))*fm(u), [0, am, 1]) + mpm.quad(lambda u: pm(u)*Fm(pm(u))*hm(u), [0, am, 1])
    Jq = mpm.quad(lambda u: pm(u)*hm(u), [0, am, 1])
    check('quadrature agrees with closed forms (D, D*B, J)',
          max(abs(Dq - mpm.mpf(str(N(D)))), abs(DBq - mpm.mpf(str(N(DB)))), abs(Jq - mpm.mpf(str(N(J))))) < mpm.mpf('1e-30'))

    check('E0(X+Y) < T', N(EX + EY - T) < 0)
    check('printed 1.09142 < E0(X+Y) < 1.09163', 1.09142 < N(EX + EY) < 1.09163)
    check('printed .61229 < D < .61248', 0.61229 < N(D) < 0.61248)
    check('printed 1.22200 < B < 1.22281', 1.22200 < N(B) < 1.22281)
    check('printed .20953 < J < .20964', 0.20953 < N(J) < 0.20964)
    check('printed .00553 < R < .00608', 0.00553 < N(R) < 0.00608)
    check('average cap allows full adoption: B < K', N(K - B) > 0)
    check('hard cap excludes full adoption: R > 0', N(R) > 0)
    Kstar = K + R/(D - Fa)
    print('K* = K + R/(D-F(a)) =', sp.N(Kstar, 15))
    check('D > F(a) and K* > 1.259', N(D - Fa) > 0 and N(Kstar) > 1.259)
    check('1/f <= 23/3 on [0,1] (1/f = (3+20x)^2/69 increasing)', sp.cancel((1/f).subs(x, 1)) == sp.Rational(23, 3))
    check('phi_{X,a} <= 1 + (1-F(a))*23/3 = 5.14', 1 + (1 - Fa)*sp.Rational(23, 3) == sp.Rational(514, 100))
    check('phi_Y <= 22/21, so C <= 5.14 + 22/21 - K < 5 off the strip and C <= 1/21 on it',
          phiY.subs(y, 1) == sp.Rational(22, 21) and sp.Rational(514, 100) + sp.Rational(22, 21) - K < 5)
    loss = (G - T)*R/(5*G*D)
    print('lower bound on the lost share (G-T)R/(5GD) =', sp.N(loss, 15))
    check('lost share > 1/1000', N(loss) > sp.Rational(1, 1000))
    return bool(ok)


PARTS = [
    ('Examples of Theorems 7.6 and 7.7', part_power_examples),
    ('Algebra of the two-ceiling inequality', part_two_ceiling_identities),
    ('Slope bounds behind Theorems 7.6 and 7.7', part_slope_bounds),
    ('Payment construction for two power laws', part_pair_construction),
    ('Strict separation example', part_strict_separation),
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
