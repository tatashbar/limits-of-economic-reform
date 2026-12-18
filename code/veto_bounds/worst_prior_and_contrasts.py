"""Supplementary exact checks for Sections 1-7 of the text.

1. Theorem 3, program (5): the worst-case retained share
       z* = min over priors in class (4) of max over implementable x
   is computed as ONE linear program by dualising the inner maximisation (no
   vertex enumeration), and the reverse order max_x min_P is computed by
   dualising the inner minimisation.  They agree (minimax), so one robust
   mechanism attains z* for every prior in the class.  With a common
   increment d the value equals Theorem 5's formula.  We also report, for an
   economy with UNEQUAL increments, whether the independent prior is still the
   worst one (Theorem 5 does not claim it).
2. Table 1 of the introduction, row "5, no checks": the probabilities in the table are layer
   averages; individual profile probabilities are not unique among optimal
   mechanisms (we maximise x at one singleton profile subject to optimality).
3. Solution concept: with interim (Bayesian) incentive constraints instead of
   the per-profile constraints (3) of the text, the value of row
   "5, no checks" at the independent prior is 25/8, not 5/2.  This shows the
   table depends on the ex post reading.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
import sys

# ----------------------------------------------------------------- simplex
def lp_max(nvars, obj, rows):
    """Maximise obj.x subject to rows, x >= 0.
    obj: dict j->coef.  rows: list of (dict j->coef, sense, rhs), sense in
    '<=', '>=', '=='.  Exact (Fractions), dense tableau, Bland's rule.
    Returns ('optimal', value, x), ('infeasible', None, None) or
    ('unbounded', None, None)."""
    norm = []
    for coefs, sense, rhs in rows:
        coefs = {j: F(v) for j, v in coefs.items() if v != 0}
        rhs = F(rhs)
        if rhs < 0:
            coefs = {j: -v for j, v in coefs.items()}
            rhs = -rhs
            sense = {'<=': '>=', '>=': '<=', '==': '=='}[sense]
        norm.append((coefs, sense, rhs))
    m = len(norm)
    ncol = nvars
    slack, art = {}, {}
    for r, (c, s, b) in enumerate(norm):
        if s != '==':
            slack[r] = ncol
            ncol += 1
    for r, (c, s, b) in enumerate(norm):
        if s != '<=':
            art[r] = ncol
            ncol += 1
    T, basis = [], []
    for r, (c, s, b) in enumerate(norm):
        row = [F(0)] * (ncol + 1)
        for j, v in c.items():
            row[j] = v
        if s == '<=':
            row[slack[r]] = F(1)
            basis.append(slack[r])
        else:
            if s == '>=':
                row[slack[r]] = F(-1)
            row[art[r]] = F(1)
            basis.append(art[r])
        row[-1] = b
        T.append(row)
    arts = set(art.values())
    allowed = [True] * ncol

    def objrow(cost):
        # z-row: reduced costs d_j = cost_j - c_B B^-1 A_j ; last entry = -value
        z = list(cost) + [F(0)]
        for r in range(m):
            cb = cost[basis[r]]
            if cb:
                Tr = T[r]
                z = [a - cb * b for a, b in zip(z, Tr)]
        return z

    def pivot(r, j, z):
        pv = T[r][j]
        if pv != 1:
            T[r] = [v / pv for v in T[r]]
        Tr = T[r]
        nz = [k for k, v in enumerate(Tr) if v != 0]
        for i in range(m):
            f = T[i][j]
            if i != r and f != 0:
                Ti = T[i]
                for k in nz:
                    Ti[k] -= f * Tr[k]
        f = z[j]
        if f != 0:
            for k in nz:
                z[k] -= f * Tr[k]
        basis[r] = j

    def run(z):
        while True:
            enter = None
            for j in range(ncol):
                if allowed[j] and z[j] > 0:
                    enter = j
                    break
            if enter is None:
                return 'optimal'
            best = None
            for r in range(m):
                a = T[r][enter]
                if a > 0:
                    ratio = T[r][-1] / a
                    if best is None or ratio < best[0] or (ratio == best[0] and basis[r] < basis[best[1]]):
                        best = (ratio, r)
            if best is None:
                return 'unbounded'
            pivot(best[1], enter, z)

    if arts:
        cost1 = [F(0)] * ncol
        for j in arts:
            cost1[j] = F(-1)
        z = objrow(cost1)
        run(z)
        if any(T[r][-1] != 0 for r in range(m) if basis[r] in arts):
            return ('infeasible', None, None)
        for r in range(m):
            if basis[r] in arts:
                for j in range(ncol):
                    if j not in arts and T[r][j] != 0:
                        pivot(r, j, z)
                        break
        for j in arts:
            allowed[j] = False
    cost2 = [F(0)] * ncol
    for j, v in obj.items():
        cost2[j] = F(v)
    z = objrow(cost2)
    for j in range(ncol):
        if not allowed[j]:
            z[j] = F(0)
    if run(z) == 'unbounded':
        return ('unbounded', None, None)
    x = [F(0)] * nvars
    for r in range(m):
        if basis[r] < nvars:
            x[basis[r]] = T[r][-1]
    val = sum(F(v) * x[j] for j, v in obj.items())
    return ('optimal', val, x)




def subsets(n):
    return [frozenset(c) for k in range(n + 1) for c in combinations(range(n), k)]


def direct_polytope(n, low, high, K, avec):
    """Rows (all in '<=' form) of the direct LP over v = (x_S, T_{S,i}) >= 0."""
    sets = subsets(n)
    sidx = {S: j for j, S in enumerate(sets)}
    nv = len(sets)
    tidx = {}
    for S in sets:
        for i in range(n):
            tidx[(S, i)] = nv
            nv += 1
    rows = []  # (dict, rhs) meaning dict.v <= rhs
    for S in sets:
        rows.append(({sidx[S]: F(1)}, F(1)))
        for i in range(n):
            c = high[i] if i in S else low[i]
            rows.append(({tidx[(S, i)]: F(-1), sidx[S]: c}, F(0)))
        r = {tidx[(S, i)]: F(1) for i in range(n)}
        r[sidx[S]] = -F(K)
        rows.append((r, F(0)))
    for S in sets:
        for i in range(n):
            if i in S:
                continue
            Si = S | {i}
            a = avec[i]
            if a != 0:
                r = {tidx[(S, i)]: F(-1), sidx[S]: low[i], tidx[(Si, i)]: a, sidx[Si]: -a * low[i]}
                rows.append((r, F(0)))
            r = {tidx[(Si, i)]: F(-1), sidx[Si]: high[i], tidx[(S, i)]: F(1), sidx[S]: -high[i]}
            rows.append((r, F(0)))
    return sets, sidx, tidx, nv, rows


def minmax(n, low, high, K, avec, G, p):
    """z* = min_w max_v sum_S w_S g_S x_S  (w in normalised class (4))."""
    sets, sidx, tidx, nv, rows = direct_polytope(n, low, high, K, avec)
    g = {S: G - sum(high[i] if i in S else low[i] for i in range(n)) for S in sets}
    m = len(rows)
    # dual variables lam_r >= 0 (index r), then w_S (index m + j)
    widx = {S: m + j for j, S in enumerate(sets)}
    nvar = m + len(sets)
    cons = []
    # A^T lam >= c(w): for each primal var j: sum_r A_rj lam_r - c_j(w) >= 0
    col = {}
    for r, (d, rhs) in enumerate(rows):
        for j, v in d.items():
            col.setdefault(j, {})[r] = v
    for j in range(nv):
        row = dict(col.get(j, {}))
        for S in sets:
            if sidx[S] == j:
                row[widx[S]] = -g[S]
        cons.append((row, '>=', 0))
    cons.append(({widx[S]: g[S] for S in sets}, '==', 1))
    for S in sets:
        for i in range(n):
            if i not in S:
                cons.append(({widx[S | {i}]: 1 - p, widx[S]: -p}, '<=', 0))
    obj = {r: -rhs for r, (d, rhs) in enumerate(rows) if rhs != 0}
    st, val, sol = lp_max(nvar, obj, cons)
    assert st == 'optimal', st
    w = {S: sol[widx[S]] for S in sets}
    tot = sum(w.values())
    P = {S: w[S] / tot for S in sets}
    return -val, P


def maxmin(n, low, high, K, avec, G, p):
    """max_v min_w : inner min over w dualised: max mu s.t.
    mu g_S - sum_{edges} nu ... <= g_S x_S."""
    sets, sidx, tidx, nv, rows = direct_polytope(n, low, high, K, avec)
    g = {S: G - sum(high[i] if i in S else low[i] for i in range(n)) for S in sets}
    edges = [(S, i) for S in sets for i in range(n) if i not in S]
    # variables: v (nv), mu+ , mu- , nu_e
    mup, mum = nv, nv + 1
    nuidx = {e: nv + 2 + k for k, e in enumerate(edges)}
    nvar = nv + 2 + len(edges)
    cons = [(d, '<=', rhs) for d, rhs in rows]
    # inner primal: min sum_S g_S x_S w_S s.t. sum g w = 1 (dual mu free),
    # (1-p) w_{Si} - p w_S <= 0  (dual nu_e <= 0 in a min problem; use nu>=0 with sign)
    # dual: max mu s.t. for each S: mu g_S - sum_e nu_e * coef_e(S) <= g_S x_S, nu >= 0
    for S in sets:
        row = {mup: g[S], mum: -g[S], sidx[S]: -g[S]}
        for e in edges:
            T, i = e
            coef = F(0)
            if T | {i} == S:
                coef += 1 - p
            if T == S:
                coef += -p
            if coef != 0:
                row[nuidx[e]] = row.get(nuidx[e], 0) - coef
        cons.append((row, '<=', 0))
    st, val, sol = lp_max(nvar, {mup: 1, mum: -1}, cons)
    assert st == 'optimal', st
    return val


def recursion_X(n, b, a):
    X = [F(1) if b >= 0 else F(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        elif a == 0:
            X.append(F(1))
        else:
            X.append(X[k] * min(F(1), F(b - k) / (a * (n - k))))
    return X


def lp_value(n, low, high, K, avec, G, prior, extra=None, objective=None):
    sets, sidx, tidx, nv, rows = direct_polytope(n, low, high, K, avec)
    cons = [(d, '<=', rhs) for d, rhs in rows]
    g = {S: G - sum(high[i] if i in S else low[i] for i in range(n)) for S in sets}
    obj = {sidx[S]: prior[S] * g[S] for S in sets}
    if extra is not None:
        cons.append((obj, '>=', extra))
    st, val, sol = lp_max(nv, objective(sidx) if objective else obj, cons)
    return val, {S: sol[sidx[S]] for S in sets}


def bayes_value(n, low, high, K, a, G, p):
    """Independent prior p; interim IC: E_{-i}[truth rent] >= a E_{-i}[ [dev]_+ ]."""
    sets = subsets(n)
    sidx = {S: j for j, S in enumerate(sets)}
    nv = len(sets)
    tidx = {}
    for S in sets:
        for i in range(n):
            tidx[(S, i)] = nv
            nv += 1
    cons = []
    for S in sets:
        cons.append(({sidx[S]: 1}, '<=', 1))
        for i in range(n):
            c = high[i] if i in S else low[i]
            cons.append(({tidx[(S, i)]: 1, sidx[S]: -c}, '>=', 0))
        r = {tidx[(S, i)]: 1 for i in range(n)}
        r[sidx[S]] = -F(K)
        cons.append((r, '<=', 0))
    zc = nv
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for hi in (0, 1):
            c = high[i] if hi else low[i]
            aa = a if hi == 0 else F(1)
            row = {}
            for bits in product((0, 1), repeat=n - 1):
                O = frozenset(j for j, bt in zip(others, bits) if bt)
                pr = p ** len(O) * (1 - p) ** (n - 1 - len(O))
                S = O | {i} if hi else O
                Sp = O if hi else O | {i}
                row[tidx[(S, i)]] = row.get(tidx[(S, i)], 0) + pr
                row[sidx[S]] = row.get(sidx[S], 0) - pr * c
                z = zc
                zc += 1
                cons.append(({z: 1, tidx[(Sp, i)]: -1, sidx[Sp]: c}, '>=', 0))
                row[z] = row.get(z, 0) - aa * pr
            cons.append((row, '>=', 0))
    g = {S: G - sum(high[i] if i in S else low[i] for i in range(n)) for S in sets}
    obj = {sidx[S]: p ** len(S) * (1 - p) ** (n - len(S)) * g[S] for S in sets}
    st, val, sol = lp_max(zc, obj, cons)
    return val, {S: sol[sidx[S]] for S in sets}


def main():
    ok = True
    # 1a. table economy: common d
    n, G = 3, F(9)
    low, high = [F(1)] * 3, [F(2)] * 3
    for K, a in ((F(5), F(1)), (F(5), F(1, 2)), (F(4), F(1)), (F(9, 2), F(2, 3))):
        p = F(1, 2)
        z1, P = minmax(n, low, high, K, [a] * n, G, p)
        z2 = maxmin(n, low, high, K, [a] * n, G, p)
        X = recursion_X(n, K - 3, a)
        Bk = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        gk = [G - 3 - k for k in range(n + 1)]
        th4 = sum(Bk[k] * gk[k] * X[k] for k in range(n + 1)) / sum(Bk[k] * gk[k] for k in range(n + 1))
        print(f"common d, K={K}, a={a}: min_P max_x = {z1}, max_x min_P = {z2}, Theorem 5 retained share = {th4}")
        ok &= z1 == z2 == th4
    # 1b. unequal increments (outside Theorem 5)
    lowu, highu = [F(1), F(1), F(1)], [F(2), F(3), F(3)]
    Gu = F(12)
    for K, a, p in ((F(6), F(1), F(1, 2)), (F(5), F(1), F(1, 2)), (F(13, 2), F(1, 2), F(1, 3))):
        z1, P = minmax(3, lowu, highu, K, [a] * 3, Gu, p)
        z2 = maxmin(3, lowu, highu, K, [a] * 3, Gu, p)
        sets = subsets(3)
        Q = {S: p ** len(S) * (1 - p) ** (3 - len(S)) for S in sets}
        vQ, _ = lp_value(3, lowu, highu, K, [a] * 3, Gu, Q)
        WGQ = sum(Q[S] * (Gu - sum(highu[i] if i in S else lowu[i] for i in range(3))) for S in sets)
        print(f"unequal d (h=2,3,3), K={K}, a={a}, p={p}: min_P max_x = {z1}, max_x min_P = {z2}, "
              f"retained share at independent prior = {vQ / WGQ}  -> independent prior worst: {z1 == vQ / WGQ}")
        ok &= z1 == z2
        # confirm the minimising prior is in class (4) and gives retained share z1
        inclass = all(P[S | {i}] <= p / (1 - p) * P[S] for S in sets for i in range(3) if i not in S)
        vP, _ = lp_value(3, lowu, highu, K, [a] * 3, Gu, P)
        WGP = sum(P[S] * (Gu - sum(highu[i] if i in S else lowu[i] for i in range(3))) for S in sets)
        print(f"   minimising prior P* = { {tuple(sorted(i + 1 for i in S)): str(v) for S, v in P.items()} }; "
              f"in class (4): {inclass}; optimum retained share at P* = {vP / WGP}")
        ok &= inclass and vP / WGP == z1
    # 2. non-uniqueness of profile probabilities in row "5, no checks"
    sets = subsets(3)
    Q = {S: F(1, 8) for S in sets}
    opt, _ = lp_value(3, low, high, F(5), [F(1)] * 3, G, Q)
    S0 = frozenset({0})
    mx, xs = lp_value(3, low, high, F(5), [F(1)] * 3, G, Q, extra=opt, objective=lambda sidx: {sidx[S0]: 1})
    print(f"row '5, no checks': optimum {opt}; largest x at profile {{voter 1 high}} among optimal mechanisms = {mx}")
    print("   an optimal mechanism attaining it:", {tuple(sorted(i + 1 for i in S)): str(v) for S, v in xs.items()})
    ok &= opt == F(5, 2)
    # 3. Bayesian contrast
    for a in (F(1), F(1, 2)):
        bv, xs = bayes_value(3, low, high, F(5), a, G, F(1, 2))
        print(f"interim (Bayesian) IC, K=5, a={a}: value {bv}; x = "
              f"{ {tuple(sorted(i + 1 for i in S)): str(v) for S, v in xs.items()} }")
        if a == 1:
            ok &= bv == F(25, 8)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
