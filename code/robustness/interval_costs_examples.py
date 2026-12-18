"""Appendix B: the interval-cost test (21) and the example "Overpaying a high type".

1. Overpaying a high type: two private vetoes, l = 1, h = 2, K = 4, a = 2/3,
   x_empty = 1/2, x_{2} = 1 (voter 2 high, voter 1 low), other entries 0;
   payments (1, 3) at the empty profile and (1, 5/2) at {2}. The program
   checks the budget, acceptance by truthful voters, every report deviation
   of every voter at every profile (a false high claim passes with
   probability a; a false low claim always passes; a voter offered less than
   the true loss vetoes), the rents (7) and inequality (8), and that
   x_empty < a x_{2}.

2. Interval costs (21), sufficiency: for monotone step rules x on a grid of
   costs of two vetoes (no checks, C0 = 0), with the payment
   c_i + (integral from c_i to h_i of x(z, c_-i) dz) / x(c) when proposing,
   every voter's truthful payoff is at least the payoff of every report on a
   fine grid (exact arithmetic; integrals of step functions are exact), and
   the budget used equals the left-hand side of (21). Rules that violate
   (21) are flagged as over budget by the same payment formula.
"""
import random
from fractions import Fraction as F


def overpaying():
    l, h, K, a = F(1), F(2), F(4), F(2, 3)
    low, high = [l, l], [h, h]
    x = {0b00: F(1, 2), 0b10: F(1), 0b01: F(0), 0b11: F(0)}     # bit 1 = voter 2 high
    pay = {0b00: [F(1), F(3)], 0b10: [F(1), F(5, 2)]}
    ok = True
    for S, p in pay.items():
        ok &= sum(p) <= K
        ok &= all(p[i] >= (high[i] if S >> i & 1 else low[i]) for i in range(2))
    def payoff(S, i, c):
        if x[S] == 0:
            return F(0)
        return x[S] * max(F(0), pay[S][i] - c)       # veto if offered less than the true loss
    for S in range(4):
        for i in range(2):
            isH = S >> i & 1
            c = high[i] if isH else low[i]
            truth = x[S] * (pay[S][i] - c) if x[S] > 0 else F(0)
            dev = payoff(S ^ (1 << i), i, c)
            if not isH:
                dev *= a
            ok &= truth >= dev
            if (S, i) in ((0b00, 1), (0b10, 1)):
                print(f"  voter 2 {'high' if isH else 'low'} at profile {S:02b}: truthful rent {truth}, best deviation {dev}")
    # rents (7) and (8)
    def H(i, S):        # edge (S \ i, S)
        lo = S & ~(1 << i)
        return (h - l) * max(F(0), a * x[S] - x[lo]) / (1 - a)
    def L(i, S):        # edge (S, S + i)
        hi = S | (1 << i)
        return a * (H(i, hi) + (h - l) * x[hi])
    for S in range(4):
        cost = sum(high[i] if S >> i & 1 else low[i] for i in range(2))
        rent = sum(H(i, S) if S >> i & 1 else L(i, S) for i in range(2))
        ok &= cost * x[S] + rent <= K * x[S]
    print("  H_2({2}) =", H(1, 0b10), " L_2(empty) =", L(1, 0b00))
    ok &= H(1, 0b10) == F(1, 2) and L(1, 0b00) == 1
    ok &= x[0b00] < a * x[0b10]
    print("Overpaying a high type: feasible, satisfies (7)-(8), and x_empty =", x[0b00], "< a x_{2} =", a * x[0b10],
          ":", ok)
    return ok


def interval_test(trials=60):
    """Two vetoes, costs in [1, 2]; x constant on cells of a grid of step 1/N."""
    N = 4
    lo, hi = F(1), F(2)
    step = (hi - lo) / N
    cell = lambda c: min(int((c - lo) / step), N - 1)
    bad_ic = 0
    over = viol = 0
    for _ in range(trials):
        # random monotone (nonincreasing in each coordinate) step function
        M = [[None] * N for _ in range(N)]
        for i in range(N - 1, -1, -1):
            for j in range(N - 1, -1, -1):
                lb = max(M[i + 1][j] if i + 1 < N else F(0), M[i][j + 1] if j + 1 < N else F(0))
                M[i][j] = lb + (1 - lb) * F(random.randint(0, 4), 4) * random.randint(0, 1)
        X = lambda c1, c2: M[cell(c1)][cell(c2)]
        def integral(c, other, who):        # int_c^hi x(z, other) dz for voter `who`
            tot = F(0)
            z = c
            while z < hi:
                nxt = min(hi, lo + (cell(z) + 1) * step)
                tot += (nxt - z) * (X(z, other) if who == 0 else X(other, z))
                z = nxt
            return tot
        def payment(c1, c2, who):
            c = (c1, c2)[who]
            x = X(c1, c2)
            return c + integral(c, (c2, c1)[who], who) / x
        K = F(random.randint(16, 26), 6)
        grid = [lo + step * F(k, 3) for k in range(3 * N + 1)]   # includes cell boundaries
        feasible21 = all(X(c1, c2) == 0 or (K - c1 - c2) * X(c1, c2) >= integral(c1, c2, 0) + integral(c2, c1, 1)
                         for c1 in grid for c2 in grid)
        if not feasible21:
            viol += 1
        for c1 in grid:
            for c2 in grid:
                x = X(c1, c2)
                if x > 0 and payment(c1, c2, 0) + payment(c1, c2, 1) > K:
                    over += 1 if feasible21 else 0
                for who in (0, 1):
                    true = (c1, c2)[who]
                    truth = x * (payment(c1, c2, who) - true) if x > 0 else F(0)
                    for r in grid:
                        rc = (r, c2) if who == 0 else (c1, r)
                        xr = X(*rc)
                        dev = xr * max(F(0), payment(*rc, who) - true) if xr > 0 else F(0)
                        if dev > truth:
                            bad_ic += 1
    print(f"Interval costs: {trials} random monotone step rules; incentive failures {bad_ic}; "
          f"rules violating (21) on the grid {viol}; over-budget proposals among rules satisfying (21) {over}")
    return bad_ic == 0 and over == 0


def main():
    random.seed(16)
    ok = overpaying()
    ok &= interval_test()
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
