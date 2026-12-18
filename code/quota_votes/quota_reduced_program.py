"""Quota votes (q of n private voters, no tests): Theorem 8 and Section 11.

All programs are solved exactly (rational linear arithmetic of the z3 solver).

Checks:
  A. the reduced program (15) against the full program of Theorem 2 with one
     mass and one transfer first moment per voter for every report profile and
     every winning set, at the independent prior Q, for budgets
     K = q l + r with 0 <= r < min(l, d);
  B. the closed forms of Section 11: r = 0 gives x_k = C(m,k)/C(n,k); one
     possible dissenter gives x_1 = h/[n(h - r)]; two possible dissenters give
     the A, T, M rule; each against the optimum of (15);
  C. the switch example (n = 4, q = 2, l = 2, d = 1, K = 9/2, G = 14): the
     optimal triples at p = 1/2 and p = 3/4, the tie at p = 5/8, and the
     vertices of the feasible set of (15);
  D. extra support (budgets K = n l with d > (n - q) l): the full program with
     all winning sets reaches the fiscal upper bound sum_{k <= m} B_k g_k,
     labels of sizes q and q + 1 give the same value, labels of size q alone
     give less; and x_1 just below K = n l for m = 1.
"""
from fractions import Fraction as F
from itertools import product, combinations
from math import comb
import z3


def Q(v):
    v = F(v)
    return z3.Q(v.numerator, v.denominator)


def rat(v):
    return v.as_fraction() if hasattr(v, "as_fraction") else F(str(v))


def full_program(n, q, low, high, K, labels, aLH, aHL, weights):
    """Theorem 2, equations (2)-(3), with the given family of labels
    (winning sets, as bit masks). Returns the exact maximum of
    sum_theta weights[theta] x_theta."""
    labels = list(labels)
    winning = {A for A in range(1 << n) if bin(A).count("1") >= q}
    D = {A: [i for i in range(n) if A >> i & 1 and (A & ~(1 << i)) not in winning] for A in labels}
    opt = z3.Optimize()
    m, y, x = {}, {}, {}
    for th in range(1 << n):
        for A in labels:
            m[th, A] = z3.Real(f"m_{th}_{A}")
            opt.add(m[th, A] >= 0)
            for i in range(n):
                y[th, A, i] = z3.Real(f"y_{th}_{A}_{i}")
                opt.add(y[th, A, i] >= 0)
                if A >> i & 1:
                    c = high[i] if th >> i & 1 else low[i]
                    opt.add(y[th, A, i] >= Q(c) * m[th, A])
            opt.add(z3.Sum([y[th, A, i] for i in range(n)]) <= Q(K) * m[th, A])
        x[th] = z3.Sum([m[th, A] for A in labels])
        opt.add(x[th] <= 1)
    cnt = 0
    for th in range(1 << n):
        for i in range(n):
            isH = th >> i & 1
            c = high[i] if isH else low[i]
            a = aHL[i] if isH else aLH[i]
            tp = th ^ (1 << i)
            lhs = z3.Sum([y[th, A, i] - Q(c) * m[th, A] for A in labels])
            terms = []
            for A in labels:
                u = y[tp, A, i] - Q(c) * m[tp, A]
                if i in D[A]:
                    s = z3.Real(f"s_{cnt}")
                    cnt += 1
                    opt.add(s >= 0, s >= u)
                    terms.append(s)
                else:
                    terms.append(u)
            opt.add(lhs >= Q(a) * z3.Sum(terms))
    h = opt.maximize(z3.Sum([Q(weights[th]) * x[th] for th in range(1 << n)]))
    assert opt.check() == z3.sat
    return rat(h.value())


def quota_value(n, q, l, d, K, p, G, label_sizes=None):
    sizes = label_sizes if label_sizes is not None else range(q, n + 1)
    labels = [A for A in range(1 << n) if bin(A).count("1") in sizes]
    low, high = [l] * n, [l + d] * n
    w = {th: p**bin(th).count("1") * (1 - p)**(n - bin(th).count("1")) *
         (G - n * l - bin(th).count("1") * d) for th in range(1 << n)}
    return full_program(n, q, low, high, K, labels, [F(1)] * n, [F(1)] * n, w)


def reduced_program(n, q, l, d, r, weights):
    """Program (15): maximize sum_k weights[k] x_k. Returns (value, x)."""
    m = n - q
    h = l + d
    opt = z3.Optimize()
    x = [z3.Real(f"x{k}") for k in range(m + 1)]
    for v in x:
        opt.add(v >= 0, v <= 1)
    U = [None] + [z3.Real(f"U{k}") for k in range(1, m + 1)]
    V = [z3.Real(f"V{k}") for k in range(m)] + [None]
    for k in range(m):
        alpha = F(m - k, n - k)
        delta = x[k + 1] - Q(alpha) * x[k]
        opt.add(U[k + 1] >= 0, U[k + 1] >= Q(h) * delta)
        opt.add(V[k] >= Q(d) * delta, V[k] >= -Q(l) * delta)
    for k in range(m + 1):
        lhs = []
        if k >= 1:
            lhs.append(k * U[k])
        if k < m:
            lhs.append((n - k) * V[k])
        opt.add(z3.Sum(lhs) <= Q(r) * x[k] if lhs else Q(0) <= Q(r) * x[k])
    hd = opt.maximize(z3.Sum([Q(weights[k]) * x[k] for k in range(m + 1)]))
    assert opt.check() == z3.sat
    mod = opt.model()
    return rat(hd.value()), [rat(mod.eval(v, model_completion=True)) for v in x]


def layer_weights(n, l, d, p, G):
    return [comb(n, k) * p**k * (1 - p)**(n - k) * (G - n * l - k * d) for k in range(n + 1)]


def check_A():
    cnt = bad = 0
    for (n, q), (l, d), p in product([(3, 1), (3, 2), (4, 2), (4, 3)],
                                     [(F(2), F(1)), (F(1), F(2))], (F(1, 3), F(1, 2), F(3, 4))):
        for r in (F(0), min(l, d) / 4, min(l, d) / 2, 3 * min(l, d) / 4):
            G = n * (l + d) + 1
            K = q * l + r
            full = quota_value(n, q, l, d, K, p, G)
            red, _ = reduced_program(n, q, l, d, r, layer_weights(n, l, d, p, G))
            cnt += 1
            if full != red:
                bad += 1
                print("  mismatch", n, q, l, d, p, r, full, red)
    print(f"A. full program versus reduced program (15): {cnt} instances, {bad} mismatches")
    return bad == 0


def two_dissenter_formula(n, l, d, r, p, G):
    h = l + d
    A = min(1 + r / (2 * d), h / (h - r))
    T = 1 / (1 - r / (2 * h))
    M = min(A, h / (l - r + d * T))
    g1, g2 = G - n * l - d, G - n * l - 2 * d
    sign = 2 * (1 - p) * g1 * d - p * g2 * (l - r)
    f1 = A if sign >= 0 else M
    f2 = min(T * f1, (h - (l - r) * f1) / d)
    b = [F(1), F(2, n), F(2, n * (n - 1))]
    x = [F(1), f1 * b[1], f2 * b[2]]
    w = layer_weights(n, l, d, p, G)
    return sum(w[k] * x[k] for k in range(3)), x


def check_B():
    cnt = bad = 0
    for n in (3, 4, 5, 6):
        for (l, d), p in product([(F(1), F(1)), (F(2), F(1)), (F(1), F(2)), (F(3), F(2))],
                                 (F(1, 4), F(1, 2), F(3, 4))):
            G = n * (l + d) + 1
            w = layer_weights(n, l, d, p, G)
            # r = 0: x_k = C(m,k)/C(n,k) for every quota
            for q in range(1, n):
                m = n - q
                val, x = reduced_program(n, q, l, d, F(0), w)
                cnt += 1
                if val != sum(w[k] * F(comb(m, k), comb(n, k)) for k in range(m + 1)):
                    bad += 1
                    print("  r=0 mismatch", n, q, l, d, p)
            for r in (min(l, d) / 3, min(l, d) / 2, 4 * min(l, d) / 5):
                # one possible dissenter
                val, x = reduced_program(n, n - 1, l, d, r, w)
                x1 = (l + d) / (n * (l + d - r))
                cnt += 1
                if val != w[0] + w[1] * x1:
                    bad += 1
                    print("  m=1 mismatch", n, l, d, p, r, val, w[0] + w[1] * x1)
                # two possible dissenters
                if n >= 3:
                    val, x = reduced_program(n, n - 2, l, d, r, w)
                    fval, fx = two_dissenter_formula(n, l, d, r, p, G)
                    cnt += 1
                    if val != fval:
                        bad += 1
                        print("  m=2 mismatch", n, l, d, p, r, val, fval, x, fx)
    print(f"B. closed forms of Section 11 against program (15): {cnt} instances, {bad} mismatches")
    return bad == 0


def vertices_15(n, q, l, d, r, fix_x0=None):
    """Vertices of {x in [0,1]^{m+1}: (15)} by enumerating tight systems of the
    linear inequalities obtained by expanding every max."""
    m = n - q
    h = l + d
    dim = m + 1
    rows = []                         # (coefficient vector, bound): coef . x <= bound
    for k in range(dim):
        e = [F(0)] * dim
        e[k] = F(1)
        rows.append((e, F(1)))
        rows.append(([-v for v in e], F(0)))
    def delta(k):                     # coefficients of Delta_k
        c = [F(0)] * dim
        c[k + 1] += 1
        c[k] -= F(m - k, n - k)
        return c
    for k in range(m + 1):
        in_opts = [[F(0)] * dim] if k == 0 else [[F(0)] * dim, [k * h * v for v in delta(k - 1)]]
        out_opts = [[F(0)] * dim] if k == m else [[(n - k) * d * v for v in delta(k)],
                                                   [-(n - k) * l * v for v in delta(k)]]
        for a_, b_ in product(in_opts, out_opts):
            c = [a_[j] + b_[j] for j in range(dim)]
            c[k] -= r
            rows.append((c, F(0)))
    if fix_x0 is not None:
        e = [F(1)] + [F(0)] * (dim - 1)
        rows.append((e, F(fix_x0)))
        rows.append(([-v for v in e], -F(fix_x0)))
    verts = set()
    for idx in combinations(range(len(rows)), dim):
        Mx = [list(rows[i][0]) + [rows[i][1]] for i in idx]
        # Gaussian elimination in fractions
        sol = solve(Mx, dim)
        if sol is None:
            continue
        if all(sum(c[j] * sol[j] for j in range(dim)) <= bnd for c, bnd in rows):
            verts.add(tuple(sol))
    return sorted(verts)


def solve(Mx, dim):
    Mx = [row[:] for row in Mx]
    for col in range(dim):
        piv = next((r for r in range(col, dim) if Mx[r][col] != 0), None)
        if piv is None:
            return None
        Mx[col], Mx[piv] = Mx[piv], Mx[col]
        for r in range(dim):
            if r != col and Mx[r][col] != 0:
                f = Mx[r][col] / Mx[col][col]
                Mx[r] = [Mx[r][j] - f * Mx[col][j] for j in range(dim + 1)]
    return [Mx[i][dim] / Mx[i][i] for i in range(dim)]


def check_C():
    n, q, l, d, K, G = 4, 2, F(2), F(1), F(9, 2), F(14)
    r = K - q * l
    ok = True
    res = {}
    for p in (F(1, 2), F(5, 8), F(3, 4)):
        w = layer_weights(n, l, d, p, G)
        val, x = reduced_program(n, q, l, d, r, w)
        vA = sum(w[k] * xk for k, xk in enumerate([F(1), F(3, 5), F(1, 5)]))
        vM = sum(w[k] * xk for k, xk in enumerate([F(1), F(11, 19), F(4, 19)]))
        full = quota_value(n, q, l, d, K, p, G)
        res[p] = (val, vA, vM, full)
        print(f"C. p = {p}: optimum of (15) = {val}, rule (1,3/5,1/5) gives {vA}, "
              f"rule (1,11/19,4/19) gives {vM}, full program gives {full}")
        ok &= full == val
    ok &= res[F(1, 2)][0] == res[F(1, 2)][1] > res[F(1, 2)][2]
    ok &= res[F(3, 4)][0] == res[F(3, 4)][2] > res[F(3, 4)][1]
    ok &= res[F(5, 8)][0] == res[F(5, 8)][1] == res[F(5, 8)][2]
    V3 = vertices_15(n, q, l, d, r)
    V2 = vertices_15(n, q, l, d, r, fix_x0=1)
    print(f"   vertices of the feasible set of (15) in (x0,x1,x2): {len(V3)}: "
          + ", ".join("(" + ",".join(str(v) for v in t) + ")" for t in V3))
    print(f"   vertices of its slice x0 = 1: {len(V2)}: "
          + ", ".join("(" + ",".join(str(v) for v in t) + ")" for t in V2))
    print("   switch example reproduced:", ok)
    return ok


def check_D():
    ok = True
    for n, q, l, d in [(3, 2, F(1), F(2)), (4, 2, F(1), F(3)), (4, 3, F(1), F(2))]:
        m = n - q
        p, G = F(1, 2), n * (l + d) + 1
        K = n * l
        w = layer_weights(n, l, d, p, G)
        bound = sum(w[k] for k in range(m + 1))
        v_all = quota_value(n, q, l, d, K, p, G)
        v_q1 = quota_value(n, q, l, d, K, p, G, label_sizes=(q, q + 1))
        v_q = quota_value(n, q, l, d, K, p, G, label_sizes=(q,))
        print(f"D. n={n}, q={q}, l={l}, d={d}, K={K}: all labels {v_all}, labels q and q+1 {v_q1}, "
              f"labels q only {v_q}, fiscal upper bound {bound}")
        ok &= v_all == v_q1 == bound and v_q < v_all
    # m = 1, d > l: x_1 just below K = n l
    n, q, l, d = 3, 2, F(1), F(2)
    h = l + d
    for r in (F(9, 10), F(99, 100)):
        p, G = F(1, 2), n * h + 1
        w = layer_weights(n, l, d, p, G)
        val, x = reduced_program(n, q, l, d, r, w)
        full = quota_value(n, q, l, d, q * l + r, p, G)
        print(f"   m=1, r={r}: x1 = {x[1]} (formula h/[n(h-r)] = {h / (n * (h - r))}), full program {full}, "
              f"reduced {val}")
        ok &= x[1] == h / (n * (h - r)) and full == val
    print("   limit of x1 as r -> l:", h / (n * (h - l)))
    return ok


def main():
    ok = check_A()
    ok &= check_B()
    ok &= check_C()
    ok &= check_D()
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
