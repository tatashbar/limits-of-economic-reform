"""Proposition 10: mandatory one-sided checks under a quota at budget K = q l.

A fixed set I of voters must undergo a check: a false high claim by a low
member of I passes with probability a_i < 1 (otherwise the vote is cancelled);
a false low claim always passes; voters outside I have a_i = 1. The full
program of Theorem 2 (equations (2)-(3), every winning set a label, one mass
and one transfer first moment per voter at every report profile) is solved
exactly (rational linear arithmetic of the z3 solver).

Claims checked for every quota 1 <= q < n, n = 3, 4, every set I and two
check strengths:
  - some passage is possible iff |I| <= q (largest feasible passage
    probability at the empty profile, and in total);
  - when |I| <= q the best value at the independent prior equals the no-test
    value sum_k B_k g_k C(m,k)/C(n,k), m = n - q.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb
import z3


def Q(v):
    v = F(v)
    return z3.Q(v.numerator, v.denominator)


def rat(v):
    return v.as_fraction() if hasattr(v, "as_fraction") else F(str(v))


def full_program(n, q, low, high, K, aLH, aHL, weights):
    winning = [A for A in range(1 << n) if bin(A).count("1") >= q]
    wset = set(winning)
    D = {A: [i for i in range(n) if A >> i & 1 and (A & ~(1 << i)) not in wset] for A in winning}
    opt = z3.Optimize()
    m, y, x = {}, {}, {}
    for th in range(1 << n):
        for A in winning:
            m[th, A] = z3.Real(f"m_{th}_{A}")
            opt.add(m[th, A] >= 0)
            for i in range(n):
                y[th, A, i] = z3.Real(f"y_{th}_{A}_{i}")
                opt.add(y[th, A, i] >= 0)
                if A >> i & 1:
                    c = high[i] if th >> i & 1 else low[i]
                    opt.add(y[th, A, i] >= Q(c) * m[th, A])
            opt.add(z3.Sum([y[th, A, i] for i in range(n)]) <= Q(K) * m[th, A])
        x[th] = z3.Sum([m[th, A] for A in winning])
        opt.add(x[th] <= 1)
    cnt = 0
    for th in range(1 << n):
        for i in range(n):
            isH = th >> i & 1
            c = high[i] if isH else low[i]
            a = aHL[i] if isH else aLH[i]
            tp = th ^ (1 << i)
            lhs = z3.Sum([y[th, A, i] - Q(c) * m[th, A] for A in winning])
            terms = []
            for A in winning:
                u = y[tp, A, i] - Q(c) * m[tp, A]
                if i in D[A]:
                    s = z3.Real(f"s_{cnt}")
                    cnt += 1
                    opt.add(s >= 0, s >= u)
                    terms.append(s)
                else:
                    terms.append(u)
            opt.add(lhs >= Q(a) * z3.Sum(terms))
    return opt, x


def maximize(n, q, low, high, K, aLH, aHL, weights):
    opt, x = full_program(n, q, low, high, K, aLH, aHL, weights)
    h = opt.maximize(z3.Sum([Q(weights[th]) * x[th] for th in range(1 << n)]))
    assert opt.check() == z3.sat
    return rat(h.value())


def main():
    ok = True
    cases = 0
    l, d, p = F(1), F(1), F(1, 2)
    for n in (3, 4):
        G = n * (l + d) + 1
        low, high = [l] * n, [l + d] * n
        wq = {th: p**bin(th).count("1") * (1 - p)**(n - bin(th).count("1"))
              * (G - n * l - bin(th).count("1") * d) for th in range(1 << n)}
        ones = {th: F(1) for th in range(1 << n)}
        for q in range(1, n):
            m = n - q
            K = q * l
            notest = maximize(n, q, low, high, K, [F(1)] * n, [F(1)] * n, wq)
            formula = sum(comb(n, k) * p**k * (1 - p)**(n - k) * (G - n * l - k * d)
                          * F(comb(m, k), comb(n, k)) for k in range(m + 1))
            ok &= notest == formula
            print(f"n={n} q={q}: no-test value {notest} (formula {formula})")
            for size in range(0, n + 1):
                for I in combinations(range(n), size):
                    for acheck in (F(0), F(1, 2)):
                        if size == 0 and acheck > 0:
                            continue
                        aLH = [acheck if i in I else F(1) for i in range(n)]
                        val = maximize(n, q, low, high, K, aLH, [F(1)] * n, wq)
                        total = maximize(n, q, low, high, K, aLH, [F(1)] * n, ones)
                        expect = formula if size <= q else F(0)
                        good = val == expect and ((total > 0) == (size <= q))
                        cases += 1
                        ok &= good
                        if not good or I == tuple(range(size)):
                            print(f"   I={I}, a_I={acheck}: value {val}, expected {expect}, "
                                  f"max total passage {total}" + ("" if good else "   MISMATCH"))
    print(f"cases: {cases}")
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
