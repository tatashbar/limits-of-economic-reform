"""Private vetoes with binary losses (Theorem 5 and Appendix C of the text).

For each instance of a grid this program, in exact rational arithmetic,
  1. computes the recursion X_0, ..., X_n of Theorem 5;
  2. builds the contract of Section 6 (pay each high voter h_i and each low
     voter l_i + a d X_{k+1}/X_k when proposing at a profile with k high
     reports) and checks, profile by profile, the budget and every report
     deviation of every voter (the payoff of a deviation is a times the
     positive part of the offered net gain for a false high claim, and the
     positive part for a false low claim, since every private voter holds a
     veto);
  3. checks the rents of Theorem 4, equations (7)-(8), at x_S = X_|S|;
  4. builds the backward dual certificate of Appendix C for the relaxation
     on layer means and checks dual feasibility, the identity
     z_j + alpha_{j-1} mu_{j-1} - beta_j mu_j = w_j, the equality
     sum w_j X_j = sum z_j c_j, and that every row with a positive price is
     tight at X.
It also reproduces the payment table of Section 8 (three veto holders).
"""
from fractions import Fraction as F
from itertools import product
from math import comb


def recursion(n, b, a):
    """X_0..X_n of Theorem 5 (b real, 0 <= a <= 1)."""
    X = [F(1) if b >= 0 else F(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        elif a == 0:
            X.append(F(1))
        else:
            X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
    return X


def dual_certificate(n, b, a, w):
    """Backward construction of Appendix C. Returns (z, mu)."""
    alpha = [a * (n - j) for j in range(n + 1)]
    beta = [b - j for j in range(n + 1)]
    z = [F(0)] * (n + 1)
    mu = [F(0)] * (n + 1)          # mu_j is the price of row j (exists iff j+1 <= b)
    for j in range(n, -1, -1):
        v = w[j] + beta[j] * mu[j]
        if j == 0 or j > b or alpha[j - 1] <= beta[j - 1]:
            z[j] = v
        else:
            mu[j - 1] = v / alpha[j - 1]
    return z, mu, alpha, beta


def check_certificate(n, b, a, w, X):
    z, mu, alpha, beta = dual_certificate(n, b, a, w)
    cap = [F(1) if j <= b else F(0) for j in range(n + 1)]
    rows = [j for j in range(n) if j + 1 <= b]
    ok = all(v >= 0 for v in z) and all(v >= 0 for v in mu)
    ok &= all(mu[j] == 0 for j in range(n + 1) if j not in rows)
    for j in range(n + 1):
        lhs = z[j] + (alpha[j - 1] * mu[j - 1] if j >= 1 else 0) - beta[j] * mu[j]
        ok &= lhs == w[j]
    # primal feasibility of X in the relaxation
    ok &= all(0 <= X[j] <= cap[j] for j in range(n + 1))
    ok &= all(alpha[j] * X[j + 1] - beta[j] * X[j] <= 0 for j in rows)
    # tightness of priced rows
    ok &= all(X[j] == cap[j] for j in range(n + 1) if z[j] > 0)
    ok &= all(alpha[j] * X[j + 1] == beta[j] * X[j] for j in rows if mu[j] > 0)
    ok &= sum(w[j] * X[j] for j in range(n + 1)) == sum(z[j] * cap[j] for j in range(n + 1))
    return ok


def check_contract(n, low, d, a, C0, K, X):
    """Profile-by-profile check of the Section 6 contract."""
    high = [l + d for l in low]
    b = (K - C0 - sum(low)) / d

    def offer(S):
        k = bin(S).count("1")
        if X[k] == 0:
            return None
        nxt = X[k + 1] if k + 1 <= n else F(0)
        return [high[i] if S >> i & 1 else low[i] + a * d * nxt / X[k] for i in range(n)]

    for S in range(1 << n):
        k = bin(S).count("1")
        o = offer(S)
        if o is None:
            continue
        if C0 + sum(o) > K:                       # budget in every realized proposal
            return False
        for i in range(n):
            c = high[i] if S >> i & 1 else low[i]
            if o[i] < c:                           # truthful voter must accept
                return False
    for S in range(1 << n):
        k = bin(S).count("1")
        for i in range(n):
            isH = S >> i & 1
            c = high[i] if isH else low[i]
            o, x = offer(S), X[k]
            truth = x * (o[i] - c) if o is not None else F(0)
            T = S ^ (1 << i)
            oT, xT = offer(T), X[bin(T).count("1")]
            dev = xT * max(F(0), oT[i] - c) if oT is not None else F(0)
            if not isH:
                dev = a * dev                      # false high claim passes with probability a
            if truth < dev:
                return False
    return True


def check_edge_rents(n, low, d, a, C0, K, X):
    """Rents (7) and inequality (8) at x_S = X_|S| (common d and a)."""
    x = lambda S: X[bin(S).count("1")]
    for S in range(1 << n):
        cost = C0 + sum(low[i] + (d if S >> i & 1 else 0) for i in range(n))
        rent = F(0)
        for i in range(n):
            if S >> i & 1:                          # H_i(S), edge (S\i, S)
                lo = S & ~(1 << i)
                if a < 1:
                    rent += d * max(F(0), a * x(S) - x(lo)) / (1 - a)
                elif x(lo) < x(S):
                    return False
            else:                                   # L_i(S), edge (S, S+i)
                hi = S | (1 << i)
                if a < 1:
                    H = d * max(F(0), a * x(hi) - x(S)) / (1 - a)
                    rent += a * (H + d * x(hi))
                else:
                    if x(S) < x(hi):
                        return False
                    rent += d * x(hi)
        if cost * x(S) + rent > K * x(S):
            return False
    return True


def payment_table_example():
    n, low, d, G, K = 3, [F(1)] * 3, F(1), F(9), F(5)
    p = F(1, 2)
    B = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
    g = [G - 3 - k for k in range(n + 1)]
    out = {}
    for a in (F(1), F(1, 2)):
        X = recursion(n, (K - 3) / d, a)
        pay = [1 + a * X[k + 1] / X[k] if X[k] > 0 and k < n else None for k in range(n + 1)]
        out[a] = (X, pay[:3], sum(B[k] * g[k] * X[k] for k in range(n + 1)))
    X1, pay1, W1 = out[F(1)]
    X2, pay2, W2 = out[F(1, 2)]
    WG = sum(B[k] * g[k] for k in range(n + 1))
    print("Section 8 table, a = 1: X =", [str(v) for v in X1], " low payments =", [str(v) for v in pay1],
          " welfare =", W1)
    print("Section 8, a = 1/2: X =", [str(v) for v in X2], " low payments =", [str(v) for v in pay2],
          " welfare =", W2, " first best =", WG)
    bills = [3 * pay1[0], 2 * pay1[1] + 2, pay1[2] + 4]
    ok = (X1 == [1, F(2, 3), F(1, 3), 0] and pay1 == [F(5, 3), F(3, 2), 1] and bills == [5, 5, 5]
          and W1 == F(5, 2) and X2 == [1, 1, 1, 0] and pay2 == [F(3, 2), F(3, 2), 1]
          and W2 == F(33, 8) and WG == F(9, 2))
    print("Section 8 table and welfare levels reproduced:", ok)
    return ok


def main():
    allok = payment_table_example()
    a_grid = [F(0), F(1, 5), F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(3, 4), F(1)]
    p_grid = [F(1, 5), F(1, 2), F(3, 4)]
    count = bad_cert = bad_contract = bad_t3 = 0
    for n in range(2, 7):
        b_grid = sorted({F(-1, 2)} | {F(j, 2) for j in range(0, 2 * n + 3)} | {F(n, 3), F(2 * n, 5)})
        for b, a, p in product(b_grid, a_grid, p_grid):
            X = recursion(n, b, a)
            B = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
            g = [F(n + 2) - k for k in range(n + 1)]       # G - sum l - k d with d = 1, all g_k > 0
            w = [B[k] * g[k] for k in range(n + 1)]
            count += 1
            if not check_certificate(n, b, a, w, X):
                bad_cert += 1
            # heterogeneous low losses, d = 1, public chamber C0 = 1/2
            low = [F(1 + (i % 3), 2) for i in range(n)]
            C0, d = F(1, 2), F(1)
            K = C0 + sum(low) + b * d
            if not check_contract(n, low, d, a, C0, K, X):
                bad_contract += 1
            if not check_edge_rents(n, low, d, a, C0, K, X):
                bad_t3 += 1
    print(f"instances (n = 2..6, b, a, p grid): {count}")
    print(f"dual certificate failures: {bad_cert}")
    print(f"contract (budget or incentive) failures: {bad_contract}")
    print(f"Theorem 4 rent test failures at x = X: {bad_t3}")
    allok &= bad_cert == 0 and bad_contract == 0 and bad_t3 == 0
    print("RESULT: PASS" if allok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
