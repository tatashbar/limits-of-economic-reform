"""Section 9, exact attainment in every reporting equilibrium: Proposition 9.6, Theorem 9.7 and the two-voter figure.

1. The two-voter example behind 95.43757 percent: cubic, cutoff, passage probability, rho_2, the hypotheses of
   Theorem 9.7 and the multiplier signs of the smaller-menu argument (exact rationals).
2. Proposition 9.6: the optional-check mechanism for n = 2, 3, 4 and both tie conventions (exact rationals).
3. Theorem 9.7: the finite steps of the proof (challenge algebra, the two understatement tests, the room identity,
   the inequalities of the inflation step on 20,000 random rational cases, the final panel, the positive option).
4. Strict room to vary prices, numerically (floating point; an illustration of an analytic claim, not a proof).
Needs numpy, sympy, scipy. About 60 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/equilibrium_selection/exact_attainment.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
import sympy as sp
import random
import numpy as np


def part_two_voter_share():
    """Two-voter example behind the 95.43757 percent figure (Sections 7 and 9).

    Conditioned uniform costs, n = 2, cost ceiling T = 13/10, budget K = 8/5,
    benefit G = 3 (s = 0.65, t = 0.8, g = 1.5).  Exact rational arithmetic.

    Checks:
     1. the budget equation 2 M(z) = K A(z) is the cubic 5 z^3 - 21 z^2 + 24 z - 7 = 0;
     2. its root in [1, 13/10] is the LARGEST z <= T with 2 M(z) <= K A(z)
        (checked by sign analysis on a rational bracket);
     3. bracket of z, of the passage probability A(z)/A(T) and of the share
        rho_2 = (G A(z) - M(z)) / (G A(T) - M(T)) against the printed decimals;
     4. hypotheses of Theorem 9.7 hold for this example (1 < T < K < n, G > n);
     5. strict loss in the smaller menu (Section 9): beta = (G - z)/(2z - K) > 0 and the
        adjusted coefficient G - S - beta (2S - K) is > 0 for S < z and < 0 for S > z.
    """

    ok = True


    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and bool(cond)


    def A(u):  # unconditioned volume of {c1 + c2 <= u} in the unit square
        if u <= 0:
            return Fr(0)
        if u <= 1:
            return u * u / 2
        if u < 2:
            return 1 - (2 - u) ** 2 / 2
        return Fr(1)


    def M(u):  # E0[S 1{S <= u}]
        if u <= 0:
            return Fr(0)
        if u <= 1:
            return u ** 3 / 3
        if u < 2:
            return 1 - (2 - u) ** 2 + Fr(1, 3) * (2 - u) ** 3
        return Fr(1)


    n, T, K, G = 2, Fr(13, 10), Fr(8, 5), Fr(3)

    # 1. cubic
    z = sp.symbols('z')
    Az = 1 - (2 - z) ** 2 / 2
    Mz = 1 - (2 - z) ** 2 + (2 - z) ** 3 / 3
    expr = sp.expand(15 * (2 * Mz - sp.Rational(8, 5) * Az))
    cubic = -(5 * z ** 3 - 21 * z ** 2 + 24 * z - 7)
    check("15(2M - K A) = -2(5z^3-21z^2+24z-7) on [1,2]", sp.expand(expr - 2 * cubic) == 0)
    print("   15(2M-KA) =", expr)

    # 2./3. bracket root by bisection
    f = lambda x: 5 * x ** 3 - 21 * x ** 2 + 24 * x - 7
    lo, hi = Fr(1), Fr(13, 10)
    check("sign change on [1, 13/10]", f(lo) * f(hi) < 0)
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    print("   z in [%.15f, %.15f]" % (float(lo), float(hi)))
    check("z = 1.240701519262 to 12 places", abs(float(lo) - 1.240701519262) < 5e-13)
    # largest z <= T with 2M <= K A: g(u) = 2M - K A; on (z, T] must be > 0
    g = lambda u: 2 * M(u) - K * A(u)
    grid = [hi + (T - hi) * Fr(k, 400) for k in range(1, 401)]
    check("2M > K A on (z, T] (400 rational points)", all(g(u) > 0 for u in grid))
    check("2M <= K A at lower bracket", g(lo) <= 0)
    # derivative sign of cubic on [lo, T] to exclude a second root
    fp = lambda x: 15 * x ** 2 - 42 * x + 24
    check("cubic has no other root in (z, T]: f' < 0 there and f(T) < 0", all(fp(u) < 0 for u in grid) and f(T) < 0)

    pas_lo, pas_hi = A(lo) / A(T), A(hi) / A(T)
    check("passage probability 0.942692594138", abs(float(pas_lo) - 0.942692594138) < 1e-12)
    rho = lambda u: (G * A(u) - M(u)) / (G * A(T) - M(T))
    r_lo, r_hi = rho(lo), rho(hi)
    print("   rho_2 in [%.15f, %.15f]" % (float(r_lo), float(r_hi)))
    check("rho_2 = 0.954375700242 (12 places)", abs(float(r_lo) - 0.954375700242) < 1e-12)
    check("rounded 95.43757 percent", round(float(r_lo) * 100, 5) == 95.43757)
    check("conditional expected gain 2.073923707103", abs(float((G * A(lo) - M(lo)) / A(T)) - 2.073923707103) < 1e-11)
    check("benchmark conditional gain 2.173068432671", abs(float((G * A(T) - M(T)) / A(T)) - 2.173068432671) < 1e-11)

    # 4. hypotheses of Theorem 9.7
    check("1 < T < K < n and G > n", 1 < T < K < n and G > n)
    B = 2 * M(lo) / A(lo)
    check("budget binds: B = 2 mu(z) equals K up to bracket", abs(float(B - K)) < 1e-15)
    a = min(Fr(1), lo)
    b = max(Fr(0), lo - n + 1)
    D = K - (n - 1) * a
    print("   a = %s, b = %.12f, D = B-(n-1)a = %.12f" % (a, float(b), float(D)))
    check("z < B < n a", lo < K < n * a)

    # 5. strict loss in the smaller menu, z < T case
    zz = lo
    beta = (G - zz) / (2 * zz - K)
    check("beta > 0", beta > 0)
    coef = lambda S: G - S - beta * (2 * S - K)
    check("adjusted coefficient > 0 below z, < 0 above z",
          all(coef(zz * Fr(k, 100)) > 0 for k in range(0, 100)) and
          all(coef(zz + (T - zz) * Fr(k, 100)) < 0 for k in range(1, 101)))
    check("coefficient vanishes at the exact root (|coef(z)| tiny)", abs(float(coef(zz))) < 1e-15)

    return bool(ok)


def part_proposition_9_6():
    """Proposition 9.6: optional perfect check chosen after sealed messages.

    Exact rational arithmetic on random rational profiles, n = 2, 3, 4, both ballot
    tie conventions.  The mechanism of Proposition 9.6:
      draw an ordered pair (i, j), i != j, uniformly;
      with probability eta*h(k_i), h(k) = k/(1+k), SKIP checks:
          supported reports (sum r <= T): offer r_l + eps to all, and the whole
          remaining budget K - sum(r_l + eps) in addition to j;
          unsupported reports: offer eps to everybody;
      otherwise CHECK everybody: cancel if some claim is false or reports are
          unsupported, else offer r_l + eps to every l.
    Sincere ballots: approve iff offer >= cost (ties in favour) or offer > cost.

    Checks
      P0  parameter conditions n eps < K - T, 1 + 2 n eps < K, 1 + n eps < T, eta K < eps
      P1  every offer is nonnegative and every bill is at most K
      P2  designated truth: against truthful opponents with zero integers, truth
          gives expected utility >= eps for every own integer; every false claim
          gives at most eta K < eps
      P3  "increasing one's integer never hurts": for every profile of costs,
          claims and integers and every target j, the controller's SKIP payoff is
          >= its CHECK payoff
      P4  first strict gain: all costs <= eps/2 and some claim false, any claims of
          the others: the controller's SKIP payoff is > 0 = its CHECK payoff
      P5  second strict gain: all costs except j's are <= eps/2 and truthful, j lies
          (any cost and claim in [0,1]): reports supported, target j receives > 1,
          every offer exceeds the cost, controller gains strictly
      P6  with all claims truthful, every realised offer passes (full adoption)
    """

    random.seed(20261218)
    ok = True
    counts = {}


    def check(name, cond):
        nonlocal ok
        counts[name] = counts.get(name, 0) + 1
        if not cond:
            ok = False
            print("FAIL", name)


    def offers(branch, c, r, j, T, K, eps):
        n = len(r)
        supported = sum(r) <= T
        if branch == 'check':
            if any(r[l] != c[l] for l in range(n)) or not supported:
                return None
            return [r[l] + eps for l in range(n)]
        if supported:
            o = [r[l] + eps for l in range(n)]
            o[j] += K - sum(o)
            return o
        return [eps] * n


    def payoff(o, c, l, favour):
        if o is None:
            return Fr(0)
        passes = all((o[m] >= c[m]) if favour else (o[m] > c[m]) for m in range(len(c)))
        return o[l] - c[l] if passes else Fr(0)


    def rand_frac(lo, hi, den=997):
        return lo + (hi - lo) * Fr(random.randint(0, den), den)


    def rand_costs(n, T, cap=Fr(1)):
        while True:
            c = [rand_frac(Fr(0), cap) for _ in range(n)]
            if sum(c) <= T:
                return c


    def expected_payoff(l, c, r, k, T, K, eps, eta, favour):
        n = len(c)
        tot = Fr(0)
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        for (i, j) in pairs:
            q = eta * Fr(k[i], 1 + k[i])
            tot += q * payoff(offers('skip', c, r, j, T, K, eps), c, l, favour)
            tot += (1 - q) * payoff(offers('check', c, r, j, T, K, eps), c, l, favour)
        return tot / len(pairs)


    setups = {2: (Fr(13, 10), Fr(8, 5)), 3: (Fr(17, 10), Fr(5, 2)), 4: (Fr(5, 2), Fr(7, 2))}
    for n, (T, K) in setups.items():
        eps = min((K - T) / n, (K - 1) / (2 * n), (T - 1) / n) / 2
        eta = eps / K / 2
        check("P0 parameter conditions", n * eps < K - T and 1 + 2 * n * eps < K and 1 + n * eps < T
              and eta * K < eps and 0 < eta < 1 and 1 < T < K < n)
        print("n=%d T=%s K=%s eps=%s eta=%s" % (n, T, K, eps, eta))
        for favour in (True, False):
            for trial in range(300):
                c = rand_costs(n, T)
                r = [rand_frac(Fr(0), Fr(1)) if random.random() < 0.5 else c[l] for l in range(n)]
                k = [random.choice([0, 1, 2, 7, 50]) for _ in range(n)]
                for j in range(n):
                    for br in ('skip', 'check'):
                        o = offers(br, c, r, j, T, K, eps)
                        if o is not None:
                            check("P1 offers nonnegative, bill <= K", min(o) >= 0 and sum(o) <= K)
                # P3 for every controller i and target j
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            s = payoff(offers('skip', c, r, j, T, K, eps), c, i, favour)
                            h = payoff(offers('check', c, r, j, T, K, eps), c, i, favour)
                            check("P3 skip payoff >= check payoff for the controller", s >= h)
                # P2 designated truth
                l = random.randrange(n)
                kk = [0] * n
                truth_r = list(c)
                for own_k in (0, 1, 5, 1000):
                    kk[l] = own_k
                    check("P2 truth gives at least eps",
                          expected_payoff(l, c, truth_r, kk, T, K, eps, eta, favour) >= eps)
                    lie = list(c)
                    lie[l] = rand_frac(Fr(0), Fr(1))
                    if lie[l] != c[l]:
                        check("P2 a false claim gives at most eta K < eps",
                              expected_payoff(l, c, lie, kk, T, K, eps, eta, favour) <= eta * K < eps)
                # P6
                for j in range(n):
                    for br in ('skip', 'check'):
                        o = offers(br, c, truth_r, j, T, K, eps)
                        check("P6 truthful offers pass",
                              all((o[m] >= c[m]) if favour else (o[m] > c[m]) for m in range(n)))
                # P4
                c4 = [rand_frac(Fr(0), eps / 2) for _ in range(n)]
                r4 = [rand_frac(Fr(0), Fr(1)) for _ in range(n)]
                if any(r4[m] != c4[m] for m in range(n)):
                    for i in range(n):
                        for j in range(n):
                            if i != j:
                                s = payoff(offers('skip', c4, r4, j, T, K, eps), c4, i, favour)
                                h = payoff(offers('check', c4, r4, j, T, K, eps), c4, i, favour)
                                check("P4 strict gain with all costs <= eps/2", s > 0 == h)
                # P5
                j = random.randrange(n)
                c5 = [rand_frac(Fr(0), eps / 2) for _ in range(n)]
                c5[j] = rand_frac(Fr(0), Fr(1))
                r5 = list(c5)
                r5[j] = rand_frac(Fr(0), Fr(1))
                if r5[j] != c5[j] and sum(c5) <= T:
                    o = offers('skip', c5, r5, j, T, K, eps)
                    check("P5 reports supported", sum(r5) <= T)
                    check("P5 target receives more than one", o[j] > 1)
                    check("P5 every offer exceeds the cost", all(o[m] > c5[m] for m in range(n)))
                    for i in range(n):
                        if i != j:
                            s = payoff(o, c5, i, favour)
                            h = payoff(offers('check', c5, r5, j, T, K, eps), c5, i, favour)
                            check("P5 controller gains strictly", s > 0 == h)

    for k_, v_ in sorted(counts.items()):
        print("%6d  %s" % (v_, k_))
    return bool(ok)


def part_theorem_9_7_steps():
    """Finite steps in the proof of Theorem 9.7, exact arithmetic.

    S1  challenge deviation: with a test of value U_test, regular value
        U_reg in [0, Kmax] and residual value >= 0, the gain of challenging is
        (1/n)[(1-1/N)(U_test - U_reg) + (1/N)(U_res - U_reg)], positive for large N
        whenever U_test > U_reg; against truthful opponents the residual cancels and
        an admissible test gives at most U_truth.                       (sympy)
    S2  first-case understatement test: on a pair (P_i, Q_i) with
        s0 < P_i < Q_i, using Q with probability (P_i-s0)/(Q_i-s0) and s0 otherwise
        keeps the sender's mean; for a true cost u > P_i the sender never loses and
        gains when Q_i > u and the rivals approve.            (random rationals)
    S3  second-case test: if every price is accepted by the rivals and u < P_i, the
        new expected rent exceeds the old by (1-ratio)(u - s0) > 0. (random rationals)
    S4  room to move: sum_{j!=i}(a - Q_j) = Q_i - D when sum Q = B, D = B-(n-1)a,
        so lowering Q_i to any value above D can be spread below a.     (sympy)
    S5  inflation step: for random rational n, z in (0, n), T in [z, n),
        active u in [0, a), v > max(u, b), v <= 1:
          z - v < (n-1) a,  (n-1) b <= z - a < T - u,  z - v < T - u,
        hence the open interval of opponent sums in ((n-1)b, (n-1)a) and in
        (z - v, T - u) is nonempty.
    S6  final panel: if b > 0, a cost or claim <= b plus n-1 numbers < 1 sums to < z;
        also b < 1 = a when b > 0.
    S7  positive option, n = 2, uniform costs, rational cutoffs z:
        gamma_s = int_{Y(s)} (h - s) dy / (1 + K) lies in (0, 1], and for every
        true u < s the test pays at most gamma_s * s, below the truthful
        unnormalised utility int_{Y(u)} (h - u) dy.             (exact rationals)
    """

    random.seed(97)
    ok = True
    cnt = {}


    def check(name, cond):
        nonlocal ok
        cnt[name] = cnt.get(name, 0) + 1
        if not cond:
            ok = False
            print("FAIL", name)


    def rf(lo, hi, den=1009):
        return lo + (hi - lo) * Fr(random.randint(1, den - 1), den)


    # S1
    n, N, Ut, Ur, Ures, Utr = sp.symbols('n N U_t U_r U_res U_truth', positive=True)
    gain = sp.Rational(1) / n * ((1 - 1 / N) * (Ut - Ur) + (Ures - Ur) / N)
    lim = sp.limit(gain * n, N, sp.oo)
    check("S1 limit of n*gain as N->oo equals U_test - U_reg", sp.simplify(lim - (Ut - Ur)) == 0)
    # against truthful opponents: residual cancels (0), U_test <= U_truth, regular part unchanged
    dev = (1 - 1 / N) * Ut  # payoff on the focal branch after a challenge
    check("S1 truthful opponents: (1-1/N) U_test <= U_truth when U_test <= U_truth",
          sp.simplify((Utr - dev).subs(Ut, Utr) - Utr / N) == 0)

    # S2, S3
    for _ in range(20000):
        s0 = rf(Fr(0), Fr(1, 2))
        P = rf(s0, Fr(1))
        Q = rf(P, Fr(1))
        ratio = (P - s0) / (Q - s0)
        check("S2 ratio in (0,1)", 0 < ratio < 1)
        check("S2 mean preserved", ratio * Q + (1 - ratio) * s0 == P)
        u = rf(P, Fr(3, 2))  # first case: true cost above P_i (sender vetoes P_i)
        for rivals_ok_Q in (True, False):
            old = Fr(0)  # P_i < u: veto
            new = ratio * (max(Q - u, 0) if rivals_ok_Q else 0)  # s0 < u: veto
            check("S2 never loses", new >= old)
            if rivals_ok_Q and Q > u:
                check("S2 strict gain when Q_i > u and rivals approve", new > old)
        # S3: u in (s0, P): all rivals approve every price
        u3 = rf(s0, P)
        old3 = P - u3
        new3 = ratio * (Q - u3) + (1 - ratio) * 0  # veto at s0 < u3
        check("S3 gain equals (1-ratio)(u-s0) > 0", new3 - old3 == (1 - ratio) * (u3 - s0) and new3 > old3)

    # S4
    nn = sp.symbols('n', integer=True, positive=True)
    Bs, a_, Qi = sp.symbols('B a Q_i')
    Qsum_others = Bs - Qi
    room = (nn - 1) * a_ - Qsum_others
    check("S4 room identity", sp.simplify(room - (Qi - (Bs - (nn - 1) * a_))) == 0)

    # S5, S6
    for _ in range(20000):
        n_ = random.randint(2, 7)
        z = rf(Fr(0), Fr(n_))
        T = rf(z, Fr(n_)) if random.random() < 0.8 else z
        a = min(Fr(1), z)
        b = max(Fr(0), z - n_ + 1)
        u = rf(Fr(0), a)
        lo_v = max(u, b)
        if lo_v >= 1:
            continue
        v = rf(lo_v, Fr(1))
        check("S5 z - v < (n-1)a", z - v < (n_ - 1) * a)
        check("S5 (n-1)b <= z - a", (n_ - 1) * b <= z - a)
        check("S5 z - a < T - u", z - a < T - u)
        check("S5 z - v < T - u", z - v < T - u)
        lo_s = max(z - v, (n_ - 1) * b)
        hi_s = min(T - u, (n_ - 1) * a)
        check("S5 open interval of opponent sums nonempty", lo_s < hi_s)
        if b > 0:
            check("S6 b < 1 = a", b < 1 and a == 1)
            low = rf(Fr(0), b)
            others = [rf(Fr(0), Fr(1)) for _ in range(n_ - 1)]
            check("S6 sum < z", low + sum(others) < z)

    # S7: n = 2 uniform, rational z; Y(s) = [0, min(1, z - s)), h(y) = min(1, z - y)
    def I(s, z):
        """int_0^{min(1,z-s)} (min(1, z-y) - s) dy, exact."""
        top = min(Fr(1), z - s)
        k = max(Fr(0), min(top, z - 1))  # part where h = 1
        part1 = k * (1 - s)
        # part where h = z - y, y in [k, top]
        part2 = (z - s) * (top - k) - (top ** 2 - k ** 2) / 2
        return part1 + part2


    for z in [Fr(9, 10), Fr(6, 5), Fr(5, 4), Fr(31, 25), Fr(3, 2), Fr(7, 4)]:
        a = min(Fr(1), z)
        K = Fr(19, 10)
        for _ in range(400):
            s = rf(Fr(0), a)
            g = I(s, z) / (1 + K)
            check("S7 gamma_s in (0,1]", 0 < g <= 1)
            u = rf(Fr(0), s)
            check("S7 truthful utility of u < s exceeds the option's maximal pay", I(u, z) > g * s)

    for k_, v_ in sorted(cnt.items()):
        print("%6d  %s" % (v_, k_))
    return bool(ok)


def part_strict_room():
    """Strict room to vary prices, checked numerically.

    Independent costs with F(v) = v^p on [0,1] (before conditioning), unit weights,
    cutoff z.  We build the FIRST-POSITION offer of the power construction
    (Section 7): d(r) = min(1, z - r), b(v) = lam * mu_m(z - v),
    lam = 1 + 1/p, m = n - 1, and iterate
          u = A(d + w),   w = C(b + u - B),   w(0) = 0,
    with A = average of r given own cost v on {r <= z - v} (law of the sum of m
    power draws), C = average of v given r, v = d(r) U^(1/p).  First offer P = u(v) - w(r).

    Checks for each case (n, p, z):
      K0  E[d + b] = B on D_z, B = lam E0[S | S <= z]           (combined mean)
      K1  the normalising constant kappa vanishes at the limit
      K2  w is flat where d is flat and d + w strictly decreasing where d falls
          (the strict slope claim "Delta w < -Delta d")
      K3  l(v) < P(v, r) < a on every row, l(v) = max(b0, v), b0 = max(0, z - n + 1)
      K4  first-position gap G1(v, s) = int [(d - s)_+ - (P - s)_+] dV_m > 0
          on the compact sets used for the allowance g_k (rows v <= a - 1/20,
          s inside (l(v), a) away from the ends), and G1 -> 0 at both ends
      K5  z < B < n a 
    For n = 2 also the order-averaged offer P*(v, y) = [P(v,y) + B - P(y,v)] / 2:
      K6  l(v) < P* < a and L(v, s) = int [(h - s)_+ - (P* - s)_+] dF(y) > 0
          (rows v <= a - 1/20, s away from the ends)
      K7  (p = 1) P* agrees with the closed form of Theorem 7.4.
    Floating point on fine grids; tolerances are printed.  This is a numerical
    illustration of an analytic claim, not a proof.
    """

    NR = 3001      # grid points for the remaining sum
    NV = 1201      # grid points for own cost
    NQ = 400       # Gauss-Legendre nodes for averages over U
    xg, wg = np.polynomial.legendre.leggauss(NQ)
    TQ = 0.5 * (xg + 1.0)
    WQ = 0.5 * wg

    ok = True


    def check(name, cond, info=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + ("  " + info if info else ""))
        ok = ok and bool(cond)


    _CACHE = {}


    def _tables(p, mmax):
        """V_k and the cumulative integral of V_k on a fine grid, k = 0..mmax."""
        key = (p, mmax)
        if key in _CACHE:
            return _CACHE[key]
        G = np.linspace(0, mmax, 8000 * mmax + 1)
        tabs = {1: np.clip(G, 0, 1) ** p}
        x = TQ ** (1.0 / p)
        for k in range(2, mmax + 1):
            prev = tabs[k - 1]
            cur = np.zeros_like(G)
            for t, wt in zip(x, WQ):
                cur += wt * np.interp(G - t, G, prev, left=0.0, right=1.0)
            tabs[k] = cur
        cum = {k: np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(G))]) for k, v in tabs.items()}
        _CACHE[key] = (G, tabs, cum)
        return _CACHE[key]


    def cdf_sum(m, p, s):
        """CDF of the sum of m independent power-p draws on [0,1], at array s."""
        s = np.asarray(s, dtype=float)
        if m == 1:
            return np.clip(s, 0, 1) ** p
        G, tabs, cum = _tables(p, 4)
        return np.interp(s, G, tabs[m], left=0.0, right=1.0)


    def trunc_mean(m, p, s, grid=None):
        """mu_m(s) = E[r | r <= s] = s - int_0^s V_m / V_m(s)."""
        s = float(s)
        if s <= 0:
            return 0.0
        s = min(s, float(m))
        if m == 1:
            return s * p / (p + 1)
        G, tabs, cum = _tables(p, 4)
        return s - np.interp(s, G, cum[m]) / np.interp(s, G, tabs[m])


    def run_case(n, p, z, verbose=True):
        lam = 1 + 1 / p
        m = n - 1
        a = min(1.0, z)
        b0 = max(0.0, z - n + 1)
        R = min(float(m), z)
        r = np.linspace(0, R, NR)
        Vr = cdf_sum(m, p, r)
        dV = np.diff(Vr)
        rm = 0.5 * (r[1:] + r[:-1])
        v = np.linspace(0, a, NV)
        d = lambda x: np.minimum(1.0, z - x)
        B = lam * trunc_mean(n, p, z)
        # b(v) = lam mu_m(z - v)
        bv = np.array([lam * trunc_mean(m, p, z - x, 1501) for x in v])
        bfun = lambda x: np.interp(x, v, bv)

        ubv = np.minimum(z - v, R)
        jv = np.clip(np.searchsorted(r, ubv), 1, NR - 1)
        fracv = (ubv - r[jv - 1]) / (r[jv] - r[jv - 1])
        denv = Vr[jv - 1] + fracv * (Vr[jv] - Vr[jv - 1])

        def Aop(fvals_mid):
            # (A f)(v) = int_0^{z-v} f dV_m / V_m(z-v), f given at midpoints rm
            cum = np.concatenate([[0.0], np.cumsum(fvals_mid * dV)])
            num = cum[jv - 1] + fracv * (cum[jv] - cum[jv - 1])
            return np.where(denv > 1e-300, num / np.maximum(denv, 1e-300), fvals_mid[0])

        def Cop(gfun):
            # (C g)(r) = int_0^1 g(d(r) t^{1/p}) dt
            dd = d(r)
            x = np.outer(dd, TQ ** (1 / p))
            return (gfun(x) * WQ).sum(axis=1)

        w = np.zeros(NR)
        for it in range(4000):
            wfun_mid = np.interp(rm, r, w)
            u = Aop(d(rm) + wfun_mid)
            ufun = lambda x: np.interp(x, v, u)
            wn_raw = Cop(lambda x: bfun(x) + ufun(x) - B)
            wn = wn_raw - wn_raw[0]
            if np.max(np.abs(wn - w)) < 1e-13:
                w = wn
                break
            w = wn
        kappa = wn_raw[0]
        # K0: E[d + b] = B on D_z: integrate over own cost v (density p v^{p-1}) and r
        # E[d|v-row] via A, E over v with weight V_m(z - v) f(v)
        Ed_row = Aop(d(rm))
        # integrate in t = v^p (law of own cost is uniform in t)
        tq = np.linspace(0, a ** p, 20001)
        vq = tq ** (1 / p)
        wt = cdf_sum(m, p, z - vq)
        Edb = np.trapezoid(wt * (np.interp(vq, v, Ed_row) + bfun(vq)), tq) / np.trapezoid(wt, tq)
        res = {}
        res['K0'] = abs(Edb - B)
        res['K1'] = abs(kappa)
        # K2
        dr = d(r)
        flat = r <= z - 1 + 1e-12
        falls = ~flat
        dw = np.diff(w)
        flat_ok = np.max(np.abs(w[flat] - w[0])) if flat.sum() > 1 else 0.0
        dpw = np.diff(dr + w)
        seg_fall = falls[1:] & falls[:-1]
        strict_dec = np.max(dpw[seg_fall]) if seg_fall.any() else -1.0
        res['K2_flat'] = flat_ok
        res['K2_maxinc'] = strict_dec
        res['w_mono'] = np.min(dw)
        # K3, K4
        min_lo, min_hi, min_gap_rel = 1e9, 1e9, 1e9
        end_gap = 0.0
        for k in range(0, NV - 1, 20):
            if v[k] > a - 0.05:
                continue  # compact set {v <= a - 1/20}, as in the allowance g_k
            x = v[k]
            ub = min(z - x, R)
            rr = np.unique(np.concatenate([np.linspace(0, ub, 2001),
                                           ub - np.geomspace(1e-7, min(0.1, ub), 2000), [ub]]))
            rr = rr[rr >= 0]
            P = u[k] - np.interp(rr, r, w)
            lv = max(b0, x)
            min_lo = min(min_lo, np.min(P) - lv)
            min_hi = min(min_hi, a - np.max(P))
            Vrr = cdf_sum(m, p, rr)
            dVrr = np.diff(Vrr)
            dm = d(0.5 * (rr[1:] + rr[:-1]))
            Pm = 0.5 * (P[1:] + P[:-1])
            span = a - lv
            if span < 1e-3:
                continue
            for frac in (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98):
                s = lv + frac * span
                if frac <= 0.5:
                    # equal row means: gap = E(d - s)_- - E(P - s)_-  (no cancellation)
                    gap = np.sum((np.maximum(s - dm, 0) - np.maximum(s - Pm, 0)) * dVrr)
                else:
                    gap = np.sum((np.maximum(dm - s, 0) - np.maximum(Pm - s, 0)) * dVrr)
                min_gap_rel = min(min_gap_rel, gap / Vrr[-1])
            for s in (lv + 1e-9, a - 1e-9):
                gap = np.sum((np.maximum(dm - s, 0) - np.maximum(Pm - s, 0)) * dVrr)
                end_gap = max(end_gap, abs(gap))
        res['K3_lo'] = min_lo
        res['K3_hi'] = min_hi
        res['K4'] = min_gap_rel
        res['K4_end'] = end_gap
        res['B'] = B
        res['K5'] = (z < B < n * a)
        return res, (v, u, r, w, B, a, b0)


    cases = [(2, 1.0, 1.2407015192615), (2, 1.0, 0.9), (2, 0.5, 1.3), (2, 2.0, 1.5), (2, 2.0, 0.7),
             (3, 1.0, 1.2), (3, 1.0, 2.4), (3, 0.5, 2.2), (3, 2.0, 1.6), (4, 1.0, 2.0), (4, 1.0, 3.3)]
    store = {}
    for (n, p, z) in cases:
        res, data = run_case(n, p, z)
        store[(n, p, z)] = data
        tag = "n=%d p=%.1f z=%.4f B=%.6f" % (n, p, z, res['B'])
        print(tag)
        check("  K0 E[d+b]=B", res['K0'] < 2e-4, "err=%.2e" % res['K0'])
        check("  K1 kappa = 0", res['K1'] < 2e-4, "kappa=%.2e" % res['K1'])
        check("  K2 w flat where d flat, nondecreasing", res['K2_flat'] < 1e-6 and res['w_mono'] > -1e-9,
              "flat dev=%.1e min dw=%.1e" % (res['K2_flat'], res['w_mono']))
        check("  K2 d+w strictly decreasing where d falls", res['K2_maxinc'] < 0, "max step=%.2e" % res['K2_maxinc'])
        check("  K3 l(v) < P < a", res['K3_lo'] > 0 and res['K3_hi'] > 0,
              "min P-l=%.4f, min a-P=%.4f" % (res['K3_lo'], res['K3_hi']))
        check("  K4 first-position gap > 0 for v <= a-1/20, s in [l+0.02(a-l), a-0.02(a-l)]", res['K4'] > 0, "min normalised gap=%.2e" % res['K4'])
        check("  K4 gap -> 0 at the ends", res['K4_end'] < 1e-6, "max end gap=%.1e" % res['K4_end'])
        check("  K5 z < B < n a", res['K5'])

    # n = 2: order-averaged offer and Theorem 7.4
    for (n, p, z) in [(2, 1.0, 1.2407015192615), (2, 1.0, 0.9), (2, 0.5, 1.3), (2, 2.0, 1.5)]:
        v, u, r, w, B, a, b0 = store[(n, p, z)]
        Pf = lambda x, y: np.interp(x, v, u) - np.interp(y, r, w)
        Pstar = lambda x, y: 0.5 * (Pf(x, y) + B - Pf(y, x))
        minlo, minhi, mingap = 1e9, 1e9, 1e9
        maxdiff74 = 0.0
        if p == 1.0 and z > 1:
            zz = z
            aa = zz - 1
            Dd = B - zz
            from scipy.integrate import quad
            H = lambda x: quad(lambda t: (zz - t) * (t - Dd), x, 1)[0]
            hh = lambda x: H(x) / (x * (zz - x) ** 2)
            xs = np.linspace(aa, 1, 801)
            hv = np.array([hh(x) for x in xs])
            phi_tab = np.concatenate([[0.0], np.cumsum(0.5 * (hv[1:] + hv[:-1]) * np.diff(xs))])
            phi = lambda x: np.interp(np.maximum(x, aa), xs, phi_tab)
            p74 = lambda x, y: B / 2 + phi(x) - phi(y)
        elif p == 1.0:
            p74 = lambda x, y: 2 * z / 3 + (x - y) / 3
        else:
            p74 = None
        for x in np.linspace(0, a - 0.05, 200):
            ub = min(z - x, 1.0)
            ys = np.linspace(0, ub, 2001)
            Ps = Pstar(x, ys)
            lv = max(b0, x)
            minlo = min(minlo, np.min(Ps) - lv)
            minhi = min(minhi, a - np.max(Ps))
            if p74 is not None:
                maxdiff74 = max(maxdiff74, np.max(np.abs(Ps - p74(x, ys))))
            h = np.minimum(1.0, z - ys)
            fy = p * np.maximum(ys, 1e-300) ** (p - 1)
            if a - lv < 1e-3:
                continue
            for frac in (0.05, 0.25, 0.5, 0.75, 0.95):
                s = lv + frac * (a - lv)
                # integrate in t = y^p to remove the density singularity
                tt = np.linspace(0, ub ** p, 4001)
                yy = tt ** (1 / p)
                hy = np.minimum(1.0, z - yy)
                Py = Pstar(x, yy)
                L = np.trapezoid(np.maximum(hy - s, 0) - np.maximum(Py - s, 0), tt)
                mingap = min(mingap, L)
        print("n=2 p=%.1f z=%.4f order-averaged offer" % (p, z))
        check("  K6 l(v) < P* < a", minlo > 0 and minhi > 0, "min P*-l=%.4f min a-P*=%.4f" % (minlo, minhi))
        check("  K6 L(v,s) > 0 for v <= a-1/20, s in [l+0.05(a-l), a-0.05(a-l)]", mingap > 0, "min L=%.2e" % mingap)
        if p74 is not None:
            check("  K7 P* equals the Theorem 7.4 closed form", maxdiff74 < 2e-3, "max diff=%.1e" % maxdiff74)

    return bool(ok)


PARTS = [
    ('Two-voter example, 95.43757 percent', part_two_voter_share),
    ('Proposition 9.6', part_proposition_9_6),
    ('Finite steps of the proof of Theorem 9.7', part_theorem_9_7_steps),
    ('Strict room to vary prices (numerical)', part_strict_room),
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
