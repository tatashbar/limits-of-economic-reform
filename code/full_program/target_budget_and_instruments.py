"""Section 12 of the text: the minimum credible budget (17) and the instrument thresholds.

Checks:
  1. (17): for vetoes with heterogeneous low losses l_i, common increment d, common false-high
     pass rate a and a public-coalition cost C0, the least K at which "certain adoption whenever
     at most t losses are high" is feasible in the full program of Theorem 2 (bisection on K)
     equals K_t = H + d*max{t, t-1+a(n-t+1)} (t >= 1), K_0 = H.
  2. The information threshold: with fixed K and t >= 1 the least pass rate that works is
     (b-t+1)/(n-t+1) when b >= t, none when b < t.
  3. (18): the least z is found by a breakpoint scan; compared with a fine grid.
Runs from the repository root with python3 -I -B code/full_program/target_budget_and_instruments.py; ends with RESULT: PASS or RESULT: FAIL.
"""
import os
import sys
import random
from fractions import Fraction as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from full_program import Prog

ok = True
rng = random.Random(7)


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def Kt_formula(n, t, a, d, H):
    if t == 0:
        return H
    return H + d * max(t, t - 1 + a * (n - t + 1))


def feasible(n, low, d, a, C0, K, t):
    prog = Prog(n, low, [v + d for v in low], K - C0, lambda A: len(A) == n, a=a)
    xfix = {th: 1.0 for th in prog.profiles if sum(th) <= t}
    res = prog.solve(xfix=xfix)
    return res.status == 0


maxerr = 0.0
cnt = 0
for n in [2, 3, 4]:
    for trial in range(5 if n < 4 else 2):
        low = [rng.choice([0.5, 1.0, 2.0]) for _ in range(n)]
        d = rng.choice([0.5, 1.0, 1.5])
        a = rng.choice([0.0, 0.25, 0.5, 0.8, 1.0])
        C0 = rng.choice([0.0, 0.7])
        H = C0 + sum(low)
        for t in range(n + 1):
            lo, hi = H - 1.0, H + n * d + 2.0
            if feasible(n, low, d, a, C0, lo, t):
                kmin = lo
            else:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if feasible(n, low, d, a, C0, mid, t):
                        hi = mid
                    else:
                        lo = mid
                kmin = hi
            err = abs(kmin - Kt_formula(n, t, a, d, H))
            maxerr = max(maxerr, err)
            cnt += 1
            if err > 1e-6:
                print("   mismatch", n, low, d, a, C0, t, kmin, Kt_formula(n, t, a, d, H))
check(maxerr < 1e-6, f"(17) equals the bisection minimum of the full program on {cnt} cases (max error {maxerr:.1e})")

# 2. information threshold, exact
good = True
for trial in range(2000):
    n = rng.randint(1, 8)
    t = rng.randint(1, n)
    b = F(rng.randint(0, 4 * n), 4)
    a = F(rng.randint(0, 20), 20)
    # set of a' in [0,1] with b >= max{t, t-1+a'(n-t+1)} should be [0, (b-t+1)/(n-t+1)] if b >= t
    if b < t:
        expect = None
    else:
        expect = (b - t + 1) / (n - t + 1)
    # brute force on a grid of a' (multiples of 1/400) plus the candidate
    grid = [F(j, 400) for j in range(401)]
    feas = [ap for ap in grid if b >= max(t, t - 1 + ap * (n - t + 1))]
    if expect is None:
        if feas:
            good = False
    else:
        if not (b >= max(t, t - 1 + min(expect, 1) * (n - t + 1))):
            good = False
        if any(ap > expect for ap in feas) or F(0) not in feas:
            good = False
        red = max(F(0), a - expect)
        if red != max(F(0), a - (b - t + 1) / (n - t + 1)):
            good = False
check(good, "information threshold [a - (b-t+1)/(n-t+1)]_+ and the condition b >= t (2000 exact cases)")

# 3. (18) breakpoint scan versus a grid
def lhs18(z, L, M, Hs, pi, delta):
    return delta * sum(p * (max(F(0), min(l + z, m)) - h) for p, l, m, h in zip(pi, L, M, Hs))


good = True
for trial in range(300):
    S = rng.randint(1, 4)
    pi = [F(rng.randint(1, 5)) for _ in range(S)]
    tot = sum(pi); pi = [p / tot for p in pi]
    delta = F(rng.randint(1, 9), 10)
    L = [F(rng.randint(-6, 8), 2) for _ in range(S)]
    M = [F(rng.randint(-2, 10), 2) for _ in range(S)]
    Hs = [max(F(0), min(l, m)) for l, m in zip(L, M)]
    J = F(rng.randint(0, 12), 4)
    # scan breakpoints: z where l + z = 0 or l + z = m
    bps = sorted(set([F(0)] + [z for l, m in zip(L, M) for z in (-l, m - l) if z > 0]))
    zstar = None
    prev = F(0)
    for z in bps:
        if lhs18(z, L, M, Hs, pi, delta) >= J:
            # interpolate on [prev, z]
            a0, a1 = lhs18(prev, L, M, Hs, pi, delta), lhs18(z, L, M, Hs, pi, delta)
            zstar = prev if a0 >= J else prev + (J - a0) * (z - prev) / (a1 - a0)
            break
        prev = z
    # grid check
    grid = [F(j, 8) for j in range(0, 8 * 12)]
    gfeas = [z for z in grid if lhs18(z, L, M, Hs, pi, delta) >= J]
    if zstar is None:
        if gfeas:
            good = False
    else:
        if lhs18(zstar, L, M, Hs, pi, delta) < J:
            good = False
        if any(z < zstar for z in gfeas):
            good = False
check(good, "(18): breakpoint scan with interpolation gives the least z (300 exact cases against a grid)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
