"""Private vetoes: the full program of Theorem 2 against the closed forms.

The full program of Theorem 2 (equations (2)-(3)) has a separate mass and a
separate transfer first moment for every voter at every report profile. It is
solved here exactly (rational linear arithmetic of the z3 solver). Every
private voter holds a veto, so the only label is the grand coalition and every
private voter is decisive; the cheapest public coalition costs C0 and is folded
into the budget. A false high claim by a low type passes with probability a,
a false low claim by a high type always passes.

Checks:
  A. maximum expected gain at the independent prior Q against formula (9)
     (Theorem 5), for n = 2, 3 and heterogeneous low losses;
  B. fixed two-voter rules: feasibility in the full program against the rent
     test (7)-(8) of Theorem 4;
  C. the minimum credible budget (17) for the target x_k = 1{k <= t}:
     the full program reaches K_t, and is infeasible at K_t - 1/100 whatever
     the passage probabilities above layer t are.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
import z3


def Q(v):
    v = F(v)
    return z3.Q(v.numerator, v.denominator)


def full_program(n, low, high, aLH, aHL, K=None, x_fixed=None, solver=None):
    """Theorem 2 for n private vetoes (label = grand coalition).
    K: budget net of C0 (a number) or None (then K is a variable).
    x_fixed: dict profile -> passage probability, or None (variables)."""
    s = solver if solver is not None else z3.Optimize()
    Kv = z3.Real("K") if K is None else Q(K)
    x, y = {}, {}
    for th in range(1 << n):
        x[th] = Q(x_fixed[th]) if x_fixed is not None and th in x_fixed else z3.Real(f"x_{th}")
        s.add(x[th] >= 0, x[th] <= 1)
        for i in range(n):
            y[th, i] = z3.Real(f"y_{th}_{i}")
            c = high[i] if th >> i & 1 else low[i]
            s.add(y[th, i] >= Q(c) * x[th])
        s.add(z3.Sum([y[th, i] for i in range(n)]) <= Kv * x[th])
    for th in range(1 << n):
        for i in range(n):
            isH = th >> i & 1
            c = high[i] if isH else low[i]
            a = aHL[i] if isH else aLH[i]
            tp = th ^ (1 << i)
            pos = z3.Real(f"pos_{th}_{i}")
            s.add(pos >= 0, pos >= y[tp, i] - Q(c) * x[tp])
            s.add(y[th, i] - Q(c) * x[th] >= Q(a) * pos)
    return s, x, Kv


def recursion(n, b, a):
    X = [F(1) if b >= 0 else F(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        elif a == 0:
            X.append(F(1))
        else:
            X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
    return X


def rat(v):
    return v.as_fraction() if hasattr(v, "as_fraction") else F(str(v))


def check_A():
    bad = cnt = 0
    for n in (2, 3):
        lows = [F(1)] * n if n == 2 else [F(1), F(3, 2), F(2)]
        for d, a, p, b in product((F(1), F(2)), (F(0), F(1, 3), F(1, 2), F(2, 3), F(1)),
                                  (F(1, 3), F(1, 2)),
                                  [F(-1, 2), F(0), F(1, 2), F(1), F(4, 3), F(2), F(5, 2), F(n)]):
            high = [l + d for l in lows]
            Knet = sum(lows) + b * d                # K - C0
            G = sum(high) + 2                       # every g_k > 0
            s, x, _ = full_program(n, lows, high, [a] * n, [F(1)] * n, K=Knet)
            obj = []
            for th in range(1 << n):
                k = bin(th).count("1")
                gth = G - sum(high[i] if th >> i & 1 else lows[i] for i in range(n))
                obj.append(Q(p**k * (1 - p)**(n - k) * gth) * x[th])
            h = s.maximize(z3.Sum(obj))
            assert s.check() == z3.sat
            val = rat(h.value())
            X = recursion(n, b, a)
            formula = sum(comb(n, k) * p**k * (1 - p)**(n - k) * (G - sum(lows) - k * d) * X[k]
                          for k in range(n + 1))
            cnt += 1
            if val != formula:
                bad += 1
                print("  mismatch", n, d, a, p, b, val, formula)
    print(f"A. full program optimum at Q versus formula (9): {cnt} instances, {bad} mismatches")
    return bad == 0


def edge_rents_feasible(x, low, high, a, Knet):
    """Rent test (7)-(8) for two voters (C0 folded into Knet)."""
    n = 2
    d = [high[i] - low[i] for i in range(n)]
    for S in range(1 << n):
        cost = sum(high[i] if S >> i & 1 else low[i] for i in range(n))
        rent = F(0)
        for i in range(n):
            if S >> i & 1:
                lo = S & ~(1 << i)
                if a < 1:
                    rent += d[i] * max(F(0), a * x[S] - x[lo]) / (1 - a)
                elif x[lo] < x[S]:
                    return False
            else:
                hi = S | (1 << i)
                if a < 1:
                    H = d[i] * max(F(0), a * x[hi] - x[S]) / (1 - a)
                    rent += a * (H + d[i] * x[hi])
                else:
                    if x[S] < x[hi]:
                        return False
                    rent += d[i] * x[hi]
        if cost * x[S] + rent > Knet * x[S]:
            return False
    return True


def check_B():
    vals = [F(0), F(1, 2), F(1)]
    tested = feas = disagree = 0
    for (l1, h1, l2, h2), a, Knet in product([(1, 2, 1, 2), (1, 3, 2, 3)],
                                             (F(0), F(1, 3), F(2, 3), F(1)),
                                             (F(2), F(3), F(7, 2), F(4), F(5))):
        low, high = [F(l1), F(l2)], [F(h1), F(h2)]
        for xs in product(vals, repeat=4):
            x = dict(enumerate(xs))
            s = z3.Solver()
            full_program(2, low, high, [a, a], [F(1), F(1)], K=Knet, x_fixed=x, solver=s)
            lp = s.check() == z3.sat
            t3 = edge_rents_feasible(x, low, high, a, Knet)
            tested += 1
            feas += lp
            disagree += lp != t3
    print(f"B. fixed two-voter rules: {tested} tested, {feas} feasible in the full program, "
          f"{disagree} disagreements with (7)-(8)")
    return disagree == 0


def check_C():
    cases = bad = 0
    for n in (2, 3):
        lows = [F(1)] * n if n == 2 else [F(1), F(3, 2), F(2)]
        for d, a in product((F(1), F(2)), (F(0), F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(1))):
            high = [l + d for l in lows]
            H = sum(lows)                                 # C0 = 0 here
            for t in range(n + 1):
                Kt = H if t == 0 else H + d * max(F(t), t - 1 + a * (n - t + 1))
                target = {th: (F(1) if bin(th).count("1") <= t else F(0)) for th in range(1 << n)}
                s, x, Kv = full_program(n, lows, high, [a] * n, [F(1)] * n, K=None, x_fixed=target)
                h = s.minimize(Kv)
                assert s.check() == z3.sat
                kmin = rat(h.value())
                # below K_t: infeasible even with free passage above layer t
                fixed = {th: F(1) for th in range(1 << n) if bin(th).count("1") <= t}
                s2 = z3.Solver()
                full_program(n, lows, high, [a] * n, [F(1)] * n, K=Kt - F(1, 100), x_fixed=fixed, solver=s2)
                below = s2.check()
                cases += 1
                if kmin != Kt or below != z3.unsat:
                    bad += 1
                    print("  mismatch", n, d, a, t, kmin, Kt, below)
    print(f"C. minimum budget (17): {cases} cases, {bad} mismatches")
    return bad == 0


def main():
    ok = check_A()
    ok &= check_B()
    ok &= check_C()
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
