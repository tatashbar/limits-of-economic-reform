"""Proposition 12 (Appendix A): choosing escrow b and evidence a.

Objective (20): V(b, a) = sum_k w_k X_k(b, a) - c_b (b - b_L) - c_a (a_U - a)
on the rectangle [b_L, b_U] x [a_L, a_U], with X the recursion of Theorem 5.

The program
  1. reproduces the example of Appendix A (three-voter example of the introduction: n = 3, l = 1,
     h = 2, G = 9, p = 1/2, K = 5, so b = 2; price 3 per unit of detection);
  2. tests the one-dimensional claim (fixed b: compare the endpoints and the
     pass rates (b - j)/(n - j), j + 1 <= b) on random rational instances
     against a fine rational grid of a, in exact arithmetic;
  3. implements the two-dimensional candidate search of the proof
     (candidate lines b = 0..n, b = b_L, b_U, b = j + a(n - j); split each
     line at its intersections; on each segment test the real zeros of the
     derivative of the rational function and the endpoints) and compares it on
     random instances with a fine grid of the rectangle. The search value
     must be attained at a feasible point and be at least the grid maximum.
"""
import random
from fractions import Fraction as F
from math import comb
import sympy as sp
import mpmath as mp

mp.mp.dps = 40


def recursion(n, b, a):
    X = [1 if b >= 0 else 0]
    for k in range(n):
        if k + 1 > b:
            X.append(0)
        elif a == 0:
            X.append(1)
        else:
            X.append(X[k] * min(1, (b - k) / (a * (n - k))))
    return X


def value(inst, b, a):
    n, w, bL, bU, aL, aU, cb, ca = inst
    X = recursion(n, b, a)
    return sum(w[k] * X[k] for k in range(n + 1)) - cb * (b - bL) - ca * (aU - a)


def example():
    n, G, p, b = 3, F(9), F(1, 2), F(2)
    w = [comb(n, k) * p**k * (1 - p)**(n - k) * (G - 3 - k) for k in range(n + 1)]
    cands = sorted({F(0), F(1)} | {(b - j) / (n - j) for j in range(n) if j + 1 <= b})
    gross = [sum(w[k] * X for k, X in enumerate(recursion(n, b, a))) for a in cands]
    net = [g - 3 * (1 - a) for g, a in zip(gross, cands)]
    print("Example: candidates", [str(a) for a in cands], " gross", [str(g) for g in gross],
          " net", [str(v) for v in net])
    best = cands[max(range(len(net)), key=lambda i: net[i])]
    print("  optimal pass rate", best, "(share of inflated claims caught:", 1 - best, ")")
    return (cands == [0, F(1, 2), F(2, 3), 1] and gross == [F(33, 8), F(33, 8), F(15, 4), F(5, 2)]
            and net == [F(9, 8), F(21, 8), F(11, 4), F(5, 2)] and best == F(2, 3))


def rand_frac(lo, hi, den=12):
    return F(random.randint(int(lo * den), int(hi * den)), den)


def random_instance(normalized):
    n = random.randint(2, 4)
    p = F(random.randint(1, 9), 10)
    G = n + 1 + rand_frac(0, 2)
    w = [comb(n, k) * p**k * (1 - p)**(n - k) * (G - k) for k in range(n + 1)]
    if normalized:
        s = sum(w)
        w = [v / s for v in w]
    bL = rand_frac(-1, n)
    bU = bL + rand_frac(F(1, 2), n + 1 - bL if n + 1 - bL > F(1, 2) else 1)
    aL = rand_frac(0, F(1, 2), 10) if random.random() < 0.7 else F(0)
    aU = aL + rand_frac(F(1, 10), 1 - aL, 10)
    cb = rand_frac(0, 1, 8) * (max(w) * n)
    ca = rand_frac(0, 3, 8) * max(w)
    return (n, w, bL, bU, aL, aU, cb, ca)


def one_dim_test(trials=300):
    bad = 0
    for _ in range(trials):
        inst = random_instance(random.random() < 0.5)
        n, w, bL, bU, aL, aU, cb, ca = inst
        b = rand_frac(bL, bU)
        cands = {aL, aU} | {(b - j) / (n - j) for j in range(n) if j + 1 <= b}
        cands = [a for a in cands if aL <= a <= aU]
        best = max(value(inst, b, a) for a in cands)
        grid = max(value(inst, b, aL + (aU - aL) * F(i, 240)) for i in range(241))
        if grid > best:
            bad += 1
    print(f"one-dimensional search: {trials} random instances, {bad} with a grid point above the candidates")
    return bad == 0


def segment_value_expr(inst, line, a_lo, a_hi):
    """Objective along a candidate line on the open segment (a_lo, a_hi), a > 0,
    as a sympy rational function of the symbol A."""
    n, w, bL, bU, aL, aU, cb, ca = inst
    A = sp.Symbol("A", positive=True)
    am = (a_lo + a_hi) / 2
    bexpr = line(A)
    bm = F(str(sp.Rational(line(sp.Rational(am.numerator, am.denominator)))))
    X = [sp.Integer(1) if bm >= 0 else sp.Integer(0)]
    for k in range(n):
        if k + 1 > bm:
            X.append(sp.Integer(0))
        else:
            ratio_m = (bm - k) / (am * (n - k))
            X.append(X[k] * ((bexpr - k) / (A * (n - k))) if ratio_m < 1 else X[k])
    expr = sum(sp.Rational(w[k].numerator, w[k].denominator) * X[k] for k in range(n + 1)) \
        - sp.Rational(cb.numerator, cb.denominator) * (bexpr - sp.Rational(bL.numerator, bL.denominator)) \
        - sp.Rational(ca.numerator, ca.denominator) * (sp.Rational(aU.numerator, aU.denominator) - A)
    return A, sp.together(expr)


def two_dim_search(inst):
    n, w, bL, bU, aL, aU, cb, ca = inst
    lines = []          # (function of a giving b, description, slope data for intersections)
    for m in range(0, n + 1):
        if bL <= m <= bU:
            lines.append((lambda A, m=m: sp.Integer(m) if isinstance(A, sp.Basic) else F(m), ("const", F(m))))
    for bb in (bL, bU):
        lines.append((lambda A, bb=bb: sp.Rational(bb.numerator, bb.denominator) if isinstance(A, sp.Basic) else bb,
                      ("const", bb)))
    for j in range(n):
        lines.append((lambda A, j=j: j + A * (n - j), ("slope", j)))
    best = None

    def consider(b, a, exact=True):
        nonlocal best
        if not (bL <= b <= bU and aL <= a <= aU):
            return
        v = value(inst, b, a)
        v = mp.mpf(v.numerator) / v.denominator
        if best is None or v > best[0]:
            best = (v, b, a, exact)

    for f, (kind, par) in lines:
        # breakpoints in a: rectangle edges, intersections with all other lines
        pts = {aL, aU}
        for g, (kind2, par2) in lines:
            if kind == "const" and kind2 == "slope":
                pts.add((par - par2) / (n - par2))
            if kind == "slope" and kind2 == "const":
                pts.add((par2 - par) / (n - par))
            if kind == "slope" and kind2 == "slope" and par2 != par:
                # j + a(n-j) = i + a(n-i)  ->  a = (i - j)/(i - j) = 1
                pts.add(F(1))
        if kind == "slope":
            pts |= {(bL - par) / (n - par), (bU - par) / (n - par)}
        pts = sorted(a for a in pts if aL <= a <= aU)
        for a in pts:
            b = f(a)
            consider(b, a)
        for lo, hi in zip(pts, pts[1:]):
            if hi <= lo or hi <= 0:
                continue
            lo2 = max(lo, F(0))
            mid = (lo2 + hi) / 2
            if not (bL <= f(mid) <= bU):
                continue
            A, expr = segment_value_expr(inst, f, lo2, hi)
            num = sp.numer(sp.together(sp.diff(expr, A)))
            poly = sp.Poly(sp.expand(num), A)
            if poly.is_zero or poly.degree() <= 0:
                continue
            for root in sp.real_roots(poly):
                r = sp.N(root, 40)
                if lo2 < r < hi:
                    a_r = mp.mpf(str(r))
                    if kind == "const":
                        b_r = mp.mpf(par.numerator) / par.denominator
                    else:
                        b_r = par + a_r * (n - par)
                    v = mp_value(inst, b_r, a_r)
                    if best is None or v > best[0]:
                        best = (v, b_r, a_r, False)
    return best


def mp_value(inst, b, a):
    n, w, bL, bU, aL, aU, cb, ca = inst
    q = lambda v: mp.mpf(v.numerator) / v.denominator if isinstance(v, F) else mp.mpf(v)
    X = [mp.mpf(1) if b >= 0 else mp.mpf(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(mp.mpf(0))
        elif a == 0:
            X.append(mp.mpf(1))
        else:
            X.append(X[k] * min(mp.mpf(1), (b - k) / (a * (n - k))))
    return sum(q(w[k]) * X[k] for k in range(n + 1)) - q(cb) * (b - q(bL)) - q(ca) * (q(aU) - a)


def two_dim_test(trials=120, grid=40):
    bad = interior = 0
    for _ in range(trials):
        inst = random_instance(random.random() < 0.5)
        n, w, bL, bU, aL, aU, cb, ca = inst
        v, b, a, exact = two_dim_search(inst)
        interior += (not exact)
        vbest = v
        gmax = max(value(inst, bL + (bU - bL) * F(i, grid), aL + (aU - aL) * F(j, grid))
                   for i in range(grid + 1) for j in range(grid + 1))
        gmax = mp.mpf(gmax.numerator) / gmax.denominator
        if gmax > vbest + mp.mpf(10)**-30:
            bad += 1
            print("  grid above search", inst, gmax, vbest)
    print(f"two-dimensional search: {trials} random instances, {bad} with a grid point above the search value; "
          f"maximum at an interior zero of the derivative in {interior} instances")
    return bad == 0


def interior_instance():
    """An instance found by random search where the joint maximum lies at an
    interior zero of the derivative along a candidate line (irrational a)."""
    w = [F(2241, 40000), F(4473, 10000), F(26019, 20000), F(16121, 10000), F(16807, 24000)]
    inst = (4, w, F(19, 6), F(29, 6), F(1, 2), F(4, 5), F(16121, 10000), F(274057, 80000))
    v, b, a, exact = two_dim_search(inst)
    n, w, bL, bU, aL, aU, cb, ca = inst
    grid = 200
    gmax = max(value(inst, bL + (bU - bL) * F(i, grid), aL + (aU - aL) * F(j, grid))
               for i in range(grid + 1) for j in range(grid + 1))
    gmax = mp.mpf(gmax.numerator) / gmax.denominator
    print(f"interior instance: search value {mp.nstr(v, 15)} at b = {mp.nstr(b, 12)}, a = {mp.nstr(a, 12)} "
          f"(interior zero: {not exact}); best of a 201 x 201 grid {mp.nstr(gmax, 15)}")
    return (not exact) and gmax <= v


def main():
    random.seed(20261218)
    ok = example()
    ok &= one_dim_test()
    ok &= two_dim_test()
    ok &= interior_instance()
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
