"""Sections 10 and 11 of the text: quota votes, Theorem 8 and its explicit solutions.

Checks:
  A. Theorem 8 value: the reduced program (15) against the full program of Theorem 2
     (all labels, asymmetric mechanisms allowed) at the independent prior, random instances.
  B. Theorem 8 as an iff: for symmetric target vectors x, feasibility in the full program
     agrees with (15) (instances with a clear margin either way).
  C. Section 10 worst prior: for random priors in (4) the full-program share is at least the
     share at the independent prior Q.
  D. Labels of size q and q+1 suffice in (2); size q alone understates once K >= (q+1)l.
  E. "An extra supporter": d > (n-q)l, K = nl gives x_k = 1 exactly for k <= m.
  F. Exact (fractions): (15) <=> (16); the running-maximum step; r = 0; the m = 1 and m = 2
     formulas against the reduced program; the switch example n=4, q=2, l=2, d=1, K=9/2, G=14.
Runs from the repository root with python3 -I -B code/full_program/quota_against_full_program.py; ends with RESULT: PASS or RESULT: FAIL.
"""
import os
import sys
import random
from fractions import Fraction as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from math import comb
import numpy as np
from scipy.optimize import linprog
from full_program import Prog

ok = True
rng = random.Random(20261218)


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def cond15(x, n, q, l, d, r):
    """max over k of LHS-RHS of (15) for symmetric x (list length n+1); exact if fractions."""
    m = n - q
    h = l + d
    worst = None
    for k in range(m + 1):
        uk = 0 if k == 0 else h * max(0, x[k] - F(m - k + 1, n - k + 1) * x[k - 1]) if isinstance(x[0], F) else \
            (0 if k == 0 else h * max(0.0, x[k] - (m - k + 1) / (n - k + 1) * x[k - 1]))
        if k < m:
            al = F(m - k, n - k) if isinstance(x[0], F) else (m - k) / (n - k)
            Dk = x[k + 1] - al * x[k]
            vk = max(d * Dk, -l * Dk)
        else:
            vk = 0
        s = k * uk + (n - k) * vk - r * x[k]
        worst = s if worst is None else max(worst, s)
    extra = max(x[k] for k in range(m + 1, n + 1)) if m < n else 0
    return worst, extra


def reduced(n, q, l, d, r, w):
    """Maximize sum_k w_k x_k subject to 0<=x<=1, (15), x_k = 0 for k > m."""
    m = n - q
    h = l + d
    nx = m + 1
    iu = lambda k: nx + (k - 1)          # u_1..u_m
    iv = lambda k: nx + m + k            # v_0..v_{m-1}
    N = nx + 2 * m
    A, b = [], []
    for k in range(m):
        al = (m - k) / (n - k)
        row = np.zeros(N); row[k + 1] = h; row[k] = -h * al; row[iu(k + 1)] = -1; A.append(row); b.append(0)
        row = np.zeros(N); row[k + 1] = d; row[k] = -d * al; row[iv(k)] = -1; A.append(row); b.append(0)
        row = np.zeros(N); row[k + 1] = -l; row[k] = l * al; row[iv(k)] = -1; A.append(row); b.append(0)
    for k in range(m + 1):
        row = np.zeros(N)
        if k > 0:
            row[iu(k)] = k
        if k < m:
            row[iv(k)] = n - k
        row[k] = -r
        A.append(row); b.append(0)
    c = np.zeros(N); c[:nx] = -np.array(w[:nx])
    bounds = [(0, 1)] * nx + [(0, None)] * (2 * m)
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method='highs')
    return -res.fun, res.x[:nx]


def quota(q):
    return lambda A: len(A) >= q


def prior_Q(n, p):
    return {th: p ** sum(th) * (1 - p) ** (n - sum(th)) for th in __import__('itertools').product([0, 1], repeat=n)}


# ---------- A. value of the reduced program equals the full program at Q
cases = [(3, 1), (3, 2), (4, 2), (4, 3), (4, 1)]
maxerr = 0.0
count = 0
for (n, q) in cases:
    for trial in range(4):
        l = rng.choice([1.0, 2.0, 3.0])
        d = rng.choice([0.5, 1.0, 2.0])
        r = rng.uniform(0, 0.98) * min(l, d)
        p = rng.choice([0.2, 0.5, 0.7])
        h = l + d
        G = n * h + rng.choice([0.5, 2.0, 5.0])
        K = q * l + r
        prog = Prog(n, [l] * n, [h] * n, K, quota(q))
        Q = prior_Q(n, p)
        wts = {th: Q[th] * (G - n * l - sum(th) * d) for th in prog.profiles}
        res = prog.solve(weights=wts)
        full = -res.fun
        w = [comb(n, k) * p ** k * (1 - p) ** (n - k) * (G - n * l - k * d) for k in range(n + 1)]
        red, xr = reduced(n, q, l, d, r, w)
        maxerr = max(maxerr, abs(full - red))
        count += 1
check(maxerr < 1e-7, f"A: {count} instances, full program value = reduced (15) value, max error {maxerr:.2e}")

# ---------- B. iff for symmetric x
agree = disagree = skipped = 0
nfeas = ninfeas = 0
for (n, q) in [(3, 1), (3, 2), (4, 2), (4, 3)]:
    m = n - q
    for trial in range(30):
        l = rng.choice([1.0, 2.0]); d = rng.choice([0.5, 1.0, 2.0])
        r = rng.uniform(0, 0.95) * min(l, d)
        h = l + d
        # random target: x_0 = 1, x_k = b_k f_k with f a random walk; zero above m
        x = [0.0] * (n + 1)
        f = 1.0
        for k in range(m + 1):
            bk = comb(m, k) / comb(n, k)
            x[k] = min(1.0, bk * f)
            f *= rng.uniform(0.8, 1.3)
        s, _ = cond15(x, n, q, l, d, r)
        if abs(s) < 1e-4:
            skipped += 1
            continue
        prog = Prog(n, [l] * n, [h] * n, q * l + r, quota(q))
        res = prog.solve(xfix={th: x[sum(th)] for th in prog.profiles})
        feas = res.status == 0
        nfeas += feas
        ninfeas += (not feas)
        if feas == (s <= 0):
            agree += 1
        else:
            disagree += 1
            print("   disagreement", n, q, l, d, r, x, s, res.status)
check(disagree == 0 and agree > 50 and nfeas > 10 and ninfeas > 10,
      f"B: symmetric targets, {agree} agree ({nfeas} feasible, {ninfeas} infeasible), {disagree} disagree, {skipped} skipped near the boundary")

# ---------- C. worst prior under (4)
from itertools import product
worst_gap = 1.0
for (n, q) in [(3, 2), (4, 2)]:
    for trial in range(6):
        l, d = 2.0, 1.0
        r = rng.uniform(0.05, 0.95)
        p = rng.choice([0.3, 0.5, 0.6])
        h = l + d
        G = n * h + 1.0
        prog = Prog(n, [l] * n, [h] * n, q * l + r, quota(q))
        Q = prior_Q(n, p)
        g = {th: G - n * l - sum(th) * d for th in prog.profiles}
        vQ = -prog.solve(weights={th: Q[th] * g[th] for th in prog.profiles}).fun / sum(Q[th] * g[th] for th in prog.profiles)
        for rep in range(3):
            # f decreasing under inclusion: f(S) = sum_{T contains S} c_T with c_T >= 0
            eps = [1.0, 0.05, 0.001][rep]
            cT = {th: eps * rng.random() ** 3 for th in prog.profiles}
            cT[tuple([1] * n)] += 1.0   # f constant (P = Q) plus a perturbation of size eps
            fS = {S: sum(cT[T] for T in prog.profiles if all(T[i] >= S[i] for i in range(n))) for S in prog.profiles}
            P = {S: fS[S] * Q[S] for S in prog.profiles}
            Z = sum(P.values()); P = {S: v / Z for S, v in P.items()}
            # check (4)
            in4 = all(P[tuple(1 if j == i else S[j] for j in range(n))] <= p / (1 - p) * P[S] + 1e-12
                      for S in prog.profiles for i in range(n) if S[i] == 0)
            vP = -prog.solve(weights={th: P[th] * g[th] for th in prog.profiles}).fun / sum(P[th] * g[th] for th in prog.profiles)
            worst_gap = min(worst_gap, vP - vQ)
            if not in4:
                worst_gap = -1
check(worst_gap > -1e-8, f"C: random priors in (4) never do worse than Q (min share difference {worst_gap:.3e})")

# ---------- D. labels of size q and q+1 suffice; q alone understates with an extra supporter
maxdiff_qq1 = 0.0
under = []
for (n, q) in [(3, 1), (4, 2), (4, 1)]:
    for K_extra in [0.5, 1.0, 1.7, 2.5, 3.5]:
        l, d, p = 1.0, 1.5, 0.4
        h = l + d
        G = n * h + 1.0
        K = q * l + K_extra
        Q = prior_Q(n, p)
        progA = Prog(n, [l] * n, [h] * n, K, quota(q))
        wts = {th: Q[th] * (G - n * l - sum(th) * d) for th in progA.profiles}
        vA = -progA.solve(weights=wts).fun
        vB = -Prog(n, [l] * n, [h] * n, K, quota(q), labels=lambda A, q=q: len(A) in (q, q + 1)).solve(weights=wts).fun
        vC = -Prog(n, [l] * n, [h] * n, K, quota(q), labels=lambda A, q=q: len(A) == q).solve(weights=wts).fun
        maxdiff_qq1 = max(maxdiff_qq1, abs(vA - vB))
        under.append((n, q, K_extra, vA - vC))
check(maxdiff_qq1 < 1e-7, f"D: labels of sizes q, q+1 give the full value (max diff {maxdiff_qq1:.2e})")
check(all(gap < 1e-7 for (n, q, e, gap) in under if e < 1.0), "D: below K = (q+1)l, size-q labels alone lose nothing")
check(any(gap > 1e-4 for (n, q, e, gap) in under if e >= 1.0), "D: at or above K = (q+1)l, size-q labels alone understate in some case")

# ---------- E. extra supporter: d > (n-q) l and K = n l
for (n, q) in [(3, 2), (4, 3), (4, 2)]:
    m = n - q
    l = 1.0
    d = m * l + 0.5
    h = l + d
    G = n * h + 1.0
    p = 0.5
    prog = Prog(n, [l] * n, [h] * n, n * l, quota(q), labels=lambda A, q=q: len(A) in (q, q + 1))
    Q = prior_Q(n, p)
    wts = {th: Q[th] * (G - n * l - sum(th) * d) for th in prog.profiles}
    v = -prog.solve(weights=wts).fun
    target = sum(wts[th] for th in prog.profiles if sum(th) <= m)
    check(abs(v - target) < 1e-7, f"E: n={n}, q={q}: value = first best restricted to k <= m")

# ---------- F. exact checks of Section 11
def f_of_x(x, n, m):
    return [x[k] / F(comb(m, k), comb(n, k)) for k in range(m + 1)]


def cond16(f, n, m, l, d, r):
    h = l + d
    worst = None
    for k in range(m + 1):
        s = 0
        if k > 0:
            s += k * h * max(0, f[k] - f[k - 1])
        if k < m:
            s += (m - k) * max(d * (f[k + 1] - f[k]), l * (f[k] - f[k + 1]))
        s -= r * f[k]
        worst = s if worst is None else max(worst, s)
    return worst


eqv = True
runmax_ok = True
dec_ok = True
for trial in range(3000):
    n = rng.randint(2, 7); q = rng.randint(1, n - 1); m = n - q
    l = F(rng.randint(1, 6), rng.randint(1, 3)); d = F(rng.randint(1, 6), rng.randint(1, 3))
    r = min(l, d) * F(rng.randint(0, 9), 10)
    x = [F(0)] * (n + 1)
    f = F(1)
    for k in range(m + 1):
        bk = F(comb(m, k), comb(n, k))
        x[k] = min(F(1), bk * f)
        f *= F(rng.randint(85, 125), 100)
    s15, _ = cond15(x, n, q, l, d, r)
    fx = f_of_x(x, n, m)
    s16 = cond16(fx, n, m, l, d, r)
    if (s15 <= 0) != (s16 <= 0):
        eqv = False
    if s15 <= 0:
        # decreasing x
        if any(x[k + 1] > x[k] for k in range(m)):
            dec_ok = False
        # running maximum stays feasible and within caps
        Fm = [max(fx[:k + 1]) for k in range(m + 1)]
        if cond16(Fm, n, m, l, d, r) > 0 or any(Fm[k] * F(comb(m, k), comb(n, k)) > 1 for k in range(m + 1)):
            runmax_ok = False
check(eqv, "F: (15) and (16) agree on 3000 exact random instances")
check(dec_ok, "F: (15) implies x decreasing")
check(runmax_ok, "F: running maximum of f keeps (16) and the caps")

# r = 0 gives constant f; x_k = b_k is the optimum
for (n, q) in [(3, 1), (4, 2), (5, 2), (5, 3)]:
    m = n - q
    w = [comb(n, k) * 0.5 ** n * (20 - k) for k in range(n + 1)]
    v, xr = reduced(n, q, 2.0, 1.0, 0.0, w)
    bk = [comb(m, k) / comb(n, k) for k in range(m + 1)]
    check(max(abs(xr[k] - bk[k]) for k in range(m + 1)) < 1e-8, f"F: r=0, n={n}, q={q}: optimum x_k = C(m,k)/C(n,k)")

# m = 1 and m = 2 formulas against the reduced program
mx = 0.0
for trial in range(200):
    m = rng.choice([1, 2]); q = rng.randint(1, 4); n = q + m
    l = rng.uniform(0.5, 3); d = rng.uniform(0.5, 3); r = rng.uniform(0, 0.99) * min(l, d); h = l + d
    p = rng.uniform(0.05, 0.95)
    G = n * h + rng.uniform(0.1, 5)
    g = [G - n * l - k * d for k in range(n + 1)]
    w = [comb(n, k) * p ** k * (1 - p) ** (n - k) * g[k] for k in range(n + 1)]
    v, xr = reduced(n, q, l, d, r, w)
    if m == 1:
        xf = [1.0, h / (n * (h - r))]
    else:
        A = min(1 + r / (2 * d), h / (h - r)); T = 1 / (1 - r / (2 * h)); M = min(A, h / (l - r + d * T))
        sgn = 2 * (1 - p) * g[1] * d - p * g[2] * (l - r)
        f1 = A if sgn >= 0 else M
        f2 = min(T * f1, (h - (l - r) * f1) / d)
        xf = [1.0, f1 * 2 / n, f2 * 2 / (n * (n - 1))]
    vf = sum(w[k] * xf[k] for k in range(m + 1))
    mx = max(mx, abs(v - vf))
check(mx < 1e-8, f"F: m=1 and m=2 closed forms match the reduced program on 200 instances (max diff {mx:.1e})")

# switch example, exact
n, q, l, d, K, G = 4, 2, F(2), F(1), F(9, 2), F(14)
h = l + d; r = K - q * l; m = n - q
A = min(1 + r / (2 * d), h / (h - r)); T = 1 / (1 - r / (2 * h)); M = min(A, h / (l - r + d * T))
g = [G - n * l - k * d for k in range(n + 1)]
print(f"   switch example: r={r}, A={A}, T={T}, M={M}, g={[str(v) for v in g]}")
ptie = None
for p in [F(1, 2), F(5, 8), F(3, 4)]:
    sgn = 2 * (1 - p) * g[1] * d - p * g[2] * (l - r)
    f1 = A if sgn >= 0 else M
    f2 = min(T * f1, (h - (l - r) * f1) / d)
    x = [F(1), f1 * F(2, n), f2 * F(2, n * (n - 1))]
    print(f"   p={p}: slope sign {sgn}, x = {[str(v) for v in x]}")
    if p == F(1, 2):
        check(x == [1, F(3, 5), F(1, 5)], "switch example at p=1/2: (1, 3/5, 1/5)")
    if p == F(3, 4):
        check(x == [1, F(11, 19), F(4, 19)], "switch example at p=3/4: (1, 11/19, 4/19)")
    if p == F(5, 8):
        check(sgn == 0, "switch example: tie at p = 5/8")
        xa = [F(1), A * F(1, 2), min(T * A, (h - (l - r) * A) / d) * F(1, 6)]
        xm = [F(1), M * F(1, 2), min(T * M, (h - (l - r) * M) / d) * F(1, 6)]
        Bk = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        va = sum(Bk[k] * g[k] * xa[k] for k in range(3)); vm = sum(Bk[k] * g[k] * xm[k] for k in range(3))
        check(va == vm, "switch example: the two rules give equal value at p = 5/8")
    # exact feasibility of the printed vectors in (15)
    s, _ = cond15(x + [F(0)] * (n + 1 - 3), n, q, l, d, r)
    check(s <= 0, f"switch example p={p}: printed vector satisfies (15) exactly")
# full program at p = 1/2 and 3/4
for p, xexp in [(0.5, [1, 0.6, 0.2]), (0.75, [1, 11 / 19, 4 / 19])]:
    prog = Prog(4, [2.0] * 4, [3.0] * 4, 4.5, quota(2))
    Q = prior_Q(4, p)
    wts = {th: Q[th] * (14 - 8 - sum(th)) for th in prog.profiles}
    v = -prog.solve(weights=wts).fun
    vexp = sum(comb(4, k) * p ** k * (1 - p) ** (4 - k) * (6 - k) * xexp[k] for k in range(3))
    check(abs(v - vexp) < 1e-8, f"switch example: full program value at p={p} equals the printed rule ({v:.8f})")

print("RESULT: PASS" if ok else "RESULT: FAIL")
