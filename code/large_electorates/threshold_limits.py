"""Section 9 of the text: Theorem 6, the threshold a* for checking claims.

Growth economy: n voters, low loss 1, high loss 2, G = 3n, K = (1+beta)n, so b = beta*n and
g_k = 2n - k.  The sharp retained share is R_n(a) = sum_k B_k g_k X_k / sum_k B_k g_k with
X_k from the recursion (9).  We compute R_n in floating point with logarithms for growing n and
compare with the limits (13) and (14).  The closed form of (13) at a = a* is checked
symbolically, and (14) by numerical integration.
Runs from the repository root with python3 -I -B code/large_electorates/threshold_limits.py; ends with RESULT: PASS or RESULT: FAIL.
"""
import math
import numpy as np
from scipy.stats import binom
from scipy.integrate import quad
import sympy as sp

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def retained(n, p, beta, a):
    b = beta * n
    logX = np.full(n + 1, -np.inf)
    logX[0] = 0.0 if b >= 0 else -np.inf
    for k in range(n):
        if k + 1 > b or logX[k] == -np.inf:
            logX[k + 1] = -np.inf
        elif a == 0:
            logX[k + 1] = 0.0
        else:
            logX[k + 1] = logX[k] + min(0.0, math.log((b - k) / (a * (n - k))))
    k = np.arange(n + 1)
    Bk = binom.pmf(k, n, p)
    g = 2.0 * n - k
    X = np.exp(logX)
    return float(np.sum(Bk * g * X) / np.sum(Bk * g))


def limit14(p, beta, u):
    astar = (beta - p) / (1 - p)
    gam = (1 - beta) / ((beta - p) * (1 - p))
    sig = math.sqrt(p * (1 - p))
    c = u / (astar * gam)
    f = lambda z: math.exp(-0.5 * gam * max(0.0, sig * z + c) ** 2) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    v1, _ = quad(f, -40, -c / sig)
    v2, _ = quad(f, -c / sig, 40)
    return v1 + v2


# symbolic check of the closed form at u = 0
p_, b_ = sp.symbols('p beta', positive=True)
gam_ = (1 - b_) / ((b_ - p_) * (1 - p_))
expr = sp.simplify((1 + gam_ * p_ * (1 - p_)) - b_ * (1 - p_) / (b_ - p_))
check(expr == 0, "1 + gamma sigma^2 = beta(1-p)/(beta-p) (symbolic)")
# Taylor coefficient: d/dt log((beta-t)/(1-t)) at t=p equals -gamma
t = sp.symbols('t')
der = sp.diff(sp.log((b_ - t) / (1 - t)), t).subs(t, p_)
check(sp.simplify(der + gam_) == 0, "derivative of log((beta-t)/(1-t)) at p is -gamma")

p, beta = 0.25, 0.5
astar = (beta - p) / (1 - p)
closed = 0.5 * (1 + math.sqrt((beta - p) / (beta * (1 - p))))
print(f"   a* = {astar:.6f}, closed form (13) at a*: {closed:.6f}")
check(abs(astar - 1 / 3) < 1e-12, "a* = 1/3")
check(abs(closed - 0.9082) < 5e-5, "limit at a* is 0.9082 to four places")
check(abs(limit14(p, beta, 0.0) - closed) < 1e-8, "(14) at u = 0 equals (13)")

print("   n, R_n(1/5), R_n(1/3), R_n(2/5), R_n(1)")
for n in [20, 100, 500, 2000, 10000, 50000, 200000]:
    vals = [retained(n, p, beta, a) for a in (0.2, 1 / 3, 0.4, 1.0)]
    print(f"   {n:7d} " + " ".join(f"{v:.6f}" for v in vals))
r_big = retained(200000, p, beta, 1 / 3)
check(abs(r_big - closed) < 5e-3, f"R_n(a*) at n=200000 = {r_big:.6f} close to {closed:.6f}")
check(retained(200000, p, beta, 0.4) < 1e-6, "a = 2/5 > a*: share near 0 at n=200000")
check(retained(200000, p, beta, 0.2) > 1 - 1e-6, "a = 1/5 < a*: share near 1 at n=200000")

# moving boundary a_n = a* + u/sqrt(n)
for u in [-0.3, -0.1, 0.1, 0.3]:
    lim = limit14(p, beta, u)
    row = []
    for n in [2000, 20000, 200000, 1000000]:
        row.append(retained(n, p, beta, astar + u / math.sqrt(n)))
    print(f"   u={u:+.1f}: limit (14) {lim:.6f}; finite n " + " ".join(f"{v:.6f}" for v in row))
    check(abs(row[-1] - lim) < 5e-3, f"u={u}: n = 10^6 value within 0.005 of (14)")
    check(abs(row[-1] - lim) <= abs(row[0] - lim) + 1e-9, f"u={u}: error does not grow from n=2000 to 10^6")

print("RESULT: PASS" if ok else "RESULT: FAIL")
