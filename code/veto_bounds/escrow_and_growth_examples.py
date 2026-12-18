"""Section 8 of the text: exact checks of the three-voter example of the introduction and the growth bound.

Checks, in exact rational arithmetic:
  1. credible capacity K = U0 + delta * sum_s pi_s H_s for the escrow-versus-promise example;
  2. the recursion (9) of Theorem 5 for the three-voter economy of the introduction (n = 3, losses 1 or 2, G = 9,
     K = 5, p = 1/2) at a = 1 and a = 1/2: probabilities, offers, bills, gains, welfare;
  3. every incentive and budget condition of the Theorem 5 offers in these two cases,
     checked profile by profile (all 8 loss profiles, every unilateral misreport);
  4. the claim that paying reported losses and passing for k <= 2 is not truthful;
  5. the growth economy: X_k <= beta^k, the bound (12), and retained share -> 1 when a < a*.
Runs from the repository root with python3 -I -B code/veto_bounds/escrow_and_growth_examples.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
from itertools import product
from math import comb

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        ok = False


def H_s(B, D, RF):
    return max(F(0), min(B, D, RF))


# 1. escrow versus promises; delta is arbitrary in (0,1); take delta = 4/5
delta = F(4, 5)
pi = [F(1, 2), F(1, 2)]
B = [5 / delta, 5 / delta]
RF = [5 / delta, 5 / delta]          # R_s + F_s >= 5/delta; equality is the weakest case
D = [5 / delta, F(0)]
K = delta * sum(p * H_s(b, d, rf) for p, b, d, rf in zip(pi, B, D, RF))
check(delta * sum(p * b for p, b in zip(pi, B)) == 5, "discounted fiscal capacity is 5")
check(K == F(5, 2), "credible value K = 5/2")
check(K < 3, "K below Q(l) = 3, so no profile can pass")
K2 = delta * sum(p * H_s(b, d, rf) for p, b, d, rf in zip(pi, B, RF, [5 / delta, 1 / delta]))
check(K2 == 3, "raising the weak successor's D to 1/delta gives K = 3")
K3 = delta * sum(p * H_s(b, d, rf) for p, b, d, rf in zip(pi, B, RF, [5 / delta, 5 / delta]))
check(K3 == 5, "D = 5/delta in both states gives K = 5")


# 2. Theorem 5 recursion
def X_rec(n, b, a):
    X = [F(1) if b >= 0 else F(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        elif a == 0:
            X.append(F(1))
        else:
            X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
    return X


n, l, d, G, Kc, p = 3, F(1), F(1), F(9), F(5), F(1, 2)
h = l + d
b = (Kc - n * l) / d
Bk = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
gk = [G - n * l - k * d for k in range(n + 1)]
WG = sum(B_ * g_ for B_, g_ in zip(Bk, gk))
check(WG == F(9, 2), "first-best welfare 9/2")

for a, Xexp, lowexp, Wexp in [(F(1), [1, F(2, 3), F(1, 3), 0], [F(5, 3), F(3, 2), 1], F(5, 2)),
                              (F(1, 2), [1, 1, 1, 0], [F(3, 2), F(3, 2), 1], F(33, 8))]:
    X = X_rec(n, b, a)
    check(X == [F(v) for v in Xexp], f"a={a}: X = {[str(v) for v in X]}")
    Xn = X + [F(0)]
    low = [l + a * d * Xn[k + 1] / Xn[k] for k in range(n) if Xn[k] > 0]
    check(low == [F(v) for v in lowexp], f"a={a}: low offers {[str(v) for v in low]}")
    bills = [(n - k) * low[k] + k * h for k in range(len(low))]
    print(f"   a={a}: bills {[str(v) for v in bills]}, gains {[str(v) for v in gk]}")
    check(all(bl <= Kc for bl in bills), f"a={a}: every bill <= 5")
    W = sum(Bk[k] * gk[k] * X[k] for k in range(n + 1))
    check(W == Wexp, f"a={a}: welfare {W}")
    print(f"   a={a}: loss share {1 - W / WG}")

    # 3. profile-by-profile incentive check of the Theorem 5 offers (vetoes, test a for false high)
    def offer(i, prof):
        k = sum(prof)
        if Xn[k] == 0:
            return None
        return h if prof[i] == 1 else l + a * d * Xn[k + 1] / Xn[k]

    def payoff(true_c, i, rep):
        # voter i with true loss true_c, others' reports in rep (rep[i] is i's report);
        # i then votes optimally; under a veto rule i is decisive.
        k = sum(rep)
        if Xn[k] == 0:
            return F(0)
        o = offer(i, rep)
        # all others vote yes (truthful types receive at least their loss)
        return Xn[k] * max(F(0), o - true_c)

    allgood = True
    for prof in product([0, 1], repeat=n):
        for i in range(n):
            tc = h if prof[i] else l
            truth = payoff(tc, i, prof)
            # truthful voters accept
            k = sum(prof)
            if Xn[k] > 0 and offer(i, prof) < tc:
                allgood = False
            dev = list(prof)
            dev[i] = 1 - prof[i]
            pass_prob = a if prof[i] == 0 else F(1)   # a false high claim passes w.p. a
            lie = pass_prob * payoff(tc, i, tuple(dev))
            if lie > truth:
                allgood = False
                print("   violation", prof, i, truth, lie)
    check(allgood, f"a={a}: every truthful voter accepts and no misreport pays")

# 4. paying reported losses, passing for k <= 2, no checks: a low type facing two lows gains 1
truth = 1 * (l - l)
lie = 1 * (h - l)
check(truth == 0 and lie == 1, "public-loss rule: truth 0, inflating gives 1")

# 5. growth economy: l=1, d=1, G=3n, K=(1+beta)n, b = beta*n, a = 1
beta, pp = F(1, 2), F(1, 4)
for nn in [4, 10, 25, 60]:
    bb = beta * nn
    X = X_rec(nn, bb, F(1))
    c1 = all(X[k] <= beta**k for k in range(nn + 1))
    Bq = [comb(nn, k) * pp**k * (1 - pp)**(nn - k) for k in range(nn + 1)]
    g = [2 * nn - k for k in range(nn + 1)]
    share = sum(Bq[k] * g[k] * X[k] for k in range(nn + 1)) / sum(Bq[k] * g[k] for k in range(nn + 1))
    bound = 2 * (1 - pp + pp * beta)**nn
    check(c1 and share <= bound and share > 0,
          f"n={nn}: X_k <= beta^k, 0 < share = {float(share):.6f} <= 2(1-p+p beta)^n = {float(bound):.6f}")
# a < a* = (beta - p)/(1-p) = 1/3: retained share rises toward one
astar = (beta - pp) / (1 - pp)
check(astar == F(1, 3), "a* = 1/3 at p = 1/4, beta = 1/2")
prev = None
for nn in [20, 80, 200]:
    X = X_rec(nn, beta * nn, F(1, 5))
    Bq = [comb(nn, k) * pp**k * (1 - pp)**(nn - k) for k in range(nn + 1)]
    g = [2 * nn - k for k in range(nn + 1)]
    share = sum(Bq[k] * g[k] * X[k] for k in range(nn + 1)) / sum(Bq[k] * g[k] for k in range(nn + 1))
    print(f"   a=1/5, n={nn}: retained share {float(share):.6f}")
    prev = share
check(prev > F(99, 100), "a=1/5 < a*: retained share above 0.99 at n = 200")

print("RESULT: PASS" if ok else "RESULT: FAIL")
