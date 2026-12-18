"""Theorems 4 and 5 of the text and the claims of Section 7,
checked against the mechanism-design linear program written from first
principles, in exact rational arithmetic.

Direct model (private vetoes, a public chamber of known minimum cost C0):
profiles are sets S of high voters; x_S = proposal probability; T_{S,i} =
unconditional expected payment to private voter i (constant offers are without
loss, see three_voter_example.py).  Constraints:
  T_{S,i} >= c_i(S) x_S ;  sum_i T_{S,i} + C0 x_S <= K x_S ;
  low i at S claiming high:  T_{S,i} - l_i x_S >= a_i [T_{Si,i} - l_i x_{Si}]_+
  high i at Si claiming low: T_{Si,i} - h_i x_{Si} >= [T_{S,i} - h_i x_S]_+ .

Checks
 1. Theorem 4: for random targets x, the least capacity K_min(x) given by
    (7)-(8) makes the direct LP feasible, and K_min - 1/100 does not; when
    (7)-(8) declare x impossible at every capacity, the direct LP is
    infeasible at K = 1000.
 2. Theorem 5: for random n, unequal low losses, common d, a, b, p:
    (i) the direct LP optimum at the independent prior equals sum B_k g_k X_k;
    (ii) the anonymous contract X is feasible;
    (iii) the minimum over the prior class (4) of the retained share of the
          contract equals the retained share at the independent prior;
    (iv) at random correlated priors in (4) the optimum retained share is
          at least the independent-prior value.
 3. Uneven evidence: the contract built with a stays feasible for
    every a_i <= a.
 4. Equation (11) at n=3, K=5, a=1, p=1/2: vertex formula vs the direct LP at
    the layer-uniform witness prior.
 5. Revealing the lottery before claims, n=4, a=1, b=5/2: all
    deterministic feasible rules (down-sets) have layer averages at most
    C(t,k)/C(n,k), attained; the recursion X is strictly larger at k=1.
 6. Equation (6) regions for the 3-voter example under unanimity.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb
import random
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


def direct_rows(n, low, high, K, avec, C0, sidx, tidx, xfixed=None):
    """Rows of the direct LP.  If xfixed is given, x is a constant."""
    rows = []
    sets = subsets(n)

    def X(S):
        # returns (dict part, constant) for x_S
        if xfixed is None:
            return {sidx[S]: F(1)}, F(0)
        return {}, F(xfixed[S])

    def add(row, d, coef):
        for j, v in d.items():
            row[j] = row.get(j, 0) + coef * v

    for S in sets:
        if xfixed is None:
            rows.append(({sidx[S]: 1}, '<=', 1))
        for i in range(n):
            c = high[i] if i in S else low[i]
            dx, cx = X(S)
            row = {tidx[(S, i)]: F(1)}
            add(row, dx, -c)
            rows.append((row, '>=', c * cx))
        dx, cx = X(S)
        row = {tidx[(S, i)]: F(1) for i in range(n)}
        add(row, dx, -(F(K) - C0))
        rows.append((row, '<=', (F(K) - C0) * cx))
    for S in sets:
        for i in range(n):
            if i in S:
                continue
            Si = S | {i}
            dS, cS = X(S)
            dSi, cSi = X(Si)
            a = avec[i]
            # low at S: T_{S,i} - l x_S >= a (T_{Si,i} - l x_Si)
            if a != 0:
                row = {tidx[(S, i)]: F(1), tidx[(Si, i)]: -a}
                add(row, dS, -low[i])
                add(row, dSi, a * low[i])
                rows.append((row, '>=', low[i] * cS - a * low[i] * cSi))
            # high at Si: T_{Si,i} - h x_Si >= T_{S,i} - h x_S   (and >= 0, implied)
            row = {tidx[(Si, i)]: F(1), tidx[(S, i)]: F(-1)}
            add(row, dSi, -high[i])
            add(row, dS, high[i])
            rows.append((row, '>=', high[i] * cSi - high[i] * cS))
    return rows


def index(n, with_x=True):
    sets = subsets(n)
    sidx = {S: j for j, S in enumerate(sets)} if with_x else {}
    nv = len(sidx)
    tidx = {}
    for S in sets:
        for i in range(n):
            tidx[(S, i)] = nv
            nv += 1
    return sets, sidx, tidx, nv


def direct_opt(n, low, high, K, avec, C0, G, prior):
    sets, sidx, tidx, nv = index(n)
    rows = direct_rows(n, low, high, K, avec, C0, sidx, tidx)
    obj = {sidx[S]: prior[S] * (G - sum(high[i] if i in S else low[i] for i in range(n))) for S in sets}
    st, val, sol = lp_max(nv, obj, rows)
    assert st == 'optimal'
    return val, {S: sol[sidx[S]] for S in sets}


def direct_feasible(n, low, high, K, avec, C0, x):
    sets, sidx, tidx, nv = index(n, with_x=False)
    rows = direct_rows(n, low, high, K, avec, C0, sidx, tidx, xfixed=x)
    st, val, sol = lp_max(nv, {}, rows)
    return st == 'optimal'


def kmin_formula(n, low, high, avec, C0, x):
    """Least K with x feasible by (7)-(8); None if impossible at every K."""
    sets = subsets(n)
    d = [high[i] - low[i] for i in range(n)]

    def H(i, S):   # rent of high i at S (i in S), edge (S-i, S)
        Sm = S - {i}
        a = avec[i]
        if a == 1:
            return F(0)
        return d[i] * max(F(0), a * x[S] - x[Sm]) / (1 - a)

    def L(i, S):   # rent of low i at S (i not in S)
        Si = S | {i}
        a = avec[i]
        if a == 1:
            return d[i] * x[Si]
        return a * (H(i, Si) + d[i] * x[Si])
    for S in sets:
        for i in range(n):
            if i not in S and avec[i] == 1 and x[S] < x[S | {i}]:
                return None
    best = F(0)
    for S in sets:
        rent = sum(H(i, S) for i in S) + sum(L(i, S) for i in range(n) if i not in S)
        base = C0 + sum(high[i] if i in S else low[i] for i in range(n))
        if x[S] == 0:
            if rent != 0:
                return None
            continue
        best = max(best, base + rent / x[S])
    return best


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


def check_edge_rents(rng, trials):
    bad = 0
    count = {'finite': 0, 'impossible': 0}
    for _ in range(trials):
        n = rng.choice([2, 3])
        low = [F(rng.randint(1, 4), 2) for _ in range(n)]
        high = [low[i] + F(rng.randint(1, 4), 2) for i in range(n)]
        avec = [rng.choice([F(0), F(1, 3), F(1, 2), F(3, 4), F(1)]) for _ in range(n)]
        C0 = F(rng.randint(0, 2), 2)
        sets = subsets(n)
        mode = rng.random()
        x = {}
        for S in sets:
            if mode < 0.5:   # decreasing-ish
                x[S] = F(max(0, 4 - len(S) - rng.randint(0, 2)), 4)
            else:
                x[S] = F(rng.randint(0, 4), 4)
        if all(v == 0 for v in x.values()):
            x[frozenset()] = F(1)
        km = kmin_formula(n, low, high, avec, C0, x)
        if km is None:
            count['impossible'] += 1
            if direct_feasible(n, low, high, F(1000), avec, C0, x):
                bad += 1
        else:
            count['finite'] += 1
            if not direct_feasible(n, low, high, km, avec, C0, x):
                bad += 1
            if direct_feasible(n, low, high, km - F(1, 100), avec, C0, x):
                bad += 1
    return bad, count


def check_veto_recursion(rng, trials):
    bad = 0
    for _ in range(trials):
        n = rng.choice([2, 3, 3, 4])
        d = F(rng.randint(1, 3), 2)
        low = [F(rng.randint(1, 6), 3) for _ in range(n)]
        high = [l + d for l in low]
        a = rng.choice([F(0), F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(1)])
        b = rng.choice([F(-1, 2), F(0), F(1, 2), F(1), F(3, 2), F(2), F(7, 3), F(5, 2), F(3), F(n), F(n + 1)])
        p = rng.choice([F(1, 3), F(1, 2), F(3, 5)])
        C0 = F(rng.randint(0, 2), 2)
        K = C0 + sum(low) + b * d
        G = sum(low) + n * d + F(rng.randint(1, 6), 2)
        sets = subsets(n)
        Q = {S: p ** len(S) * (1 - p) ** (n - len(S)) for S in sets}
        Bk = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        g = [G - sum(low) - k * d for k in range(n + 1)]
        X = recursion_X(n, b, a)
        formula = sum(Bk[k] * g[k] * X[k] for k in range(n + 1))
        WG = sum(Bk[k] * g[k] for k in range(n + 1))
        avec = [a] * n
        val, xs = direct_opt(n, low, high, K, avec, C0, G, Q)
        if val != formula:
            bad += 1
            print("  MISMATCH (i)", n, a, b, p, val, formula)
        xc = {S: X[len(S)] for S in sets}
        if not direct_feasible(n, low, high, K, avec, C0, xc):
            bad += 1
            print("  MISMATCH (ii)", n, a, b)
        # (iii) min over class (4) of the retained share of contract X
        rho = p / (1 - p)
        idx = {S: j for j, S in enumerate(sets)}
        rows = [({idx[S]: g[len(S)] for S in sets}, '==', 1)]
        for S in sets:
            for i in range(n):
                if i not in S:
                    rows.append(({idx[S | {i}]: 1, idx[S]: -rho}, '<=', 0))
        st, v, w = lp_max(len(sets), {idx[S]: -g[len(S)] * X[len(S)] for S in sets}, rows)
        if -v != formula / WG:
            bad += 1
            print("  MISMATCH (iii)", n, a, b, p, -v, formula / WG)
        # (iv) a random correlated prior in class (4)
        if n <= 3:
            u = [F(rng.randint(1, 4), 4) for _ in range(n)]
            vdec = [F(1)]
            for k in range(n):
                vdec.append(vdec[-1] * F(rng.randint(1, 4), 4))
            f = {}
            for S in sets:
                prod = F(1)
                for i in S:
                    prod *= u[i]
                f[S] = prod * vdec[len(S)]
            Z = sum(Q[S] * f[S] for S in sets)
            P = {S: Q[S] * f[S] / Z for S in sets}
            for S in sets:     # confirm P is in class (4)
                for i in range(n):
                    if i not in S and P[S | {i}] > rho * P[S]:
                        bad += 1
            valP, _ = direct_opt(n, low, high, K, avec, C0, G, P)
            WGP = sum(P[S] * (G - sum(high[i] if i in S else low[i] for i in range(n))) for S in sets)
            if valP / WGP < formula / WG:
                bad += 1
                print("  MISMATCH (iv)", n, a, b, p)
        # uneven evidence: a_i <= a with the same contract
        if a > 0:
            av2 = [rng.choice([F(0), a / 2, a]) for _ in range(n)]
            if not direct_feasible(n, low, high, K, av2, C0, xc):
                bad += 1
                print("  MISMATCH (uneven)", n, a, b, av2)
    return bad


def check_eq11():
    n, G, K, a, p = 3, F(9), F(5), F(1), F(1, 2)
    low, high = [F(1)] * 3, [F(2)] * 3
    X = recursion_X(n, K - 3, a)
    g = [G - 3 - k for k in range(n + 1)]
    np_ = n * p
    cands = []
    for k in range(n + 1):
        if k <= np_:
            cands.append(({k: F(1)}, X[k]))
    for j in range(n + 1):
        for k in range(j + 1, n + 1):
            if j < np_ < k:
                mk = (np_ - j) / (k - j)
                mu = {j: 1 - mk, k: mk}
                r = sum(mu[i] * g[i] * X[i] for i in mu) / sum(mu[i] * g[i] for i in mu)
                cands.append((mu, r))
    mu, rmin = min(cands, key=lambda c: c[1])
    sets = subsets(n)
    prior = {S: mu.get(len(S), F(0)) / comb(n, len(S)) for S in sets}
    val, _ = direct_opt(n, low, high, K, [a] * n, F(0), G, prior)
    WG = sum(prior[S] * (G - 3 - len(S)) for S in sets)
    print(f"  (11): minimising vertex mu = { {k: str(v) for k, v in mu.items()} }, value {rmin}; "
          f"direct LP optimum at layer-uniform witness = {val / WG}; independent-prior value 5/9")
    return rmin == val / WG and rmin == F(14, 27)


def check_reveal():
    n, b, d = 4, F(5, 2), F(1)
    low = [F(1)] * n
    high = [F(2)] * n
    K = sum(low) + b * d
    sets = subsets(n)
    t = 2
    # enumerate down-sets (x_S >= x_Si) with 0/1 values
    feas = []
    for mask in range(1 << len(sets)):
        x = {S: F((mask >> j) & 1) for j, S in enumerate(sets)}
        okd = all(x[S] >= x[S | {i}] for S in sets for i in range(n) if i not in S)
        if not okd:
            continue
        km = kmin_formula(n, low, high, [F(1)] * n, F(0), x)
        if km is not None and km <= K:
            feas.append(x)
    bound = [F(comb(t, k), comb(n, k)) for k in range(n + 1)]
    good = True
    best = [F(0)] * (n + 1)
    for x in feas:
        lay = [sum(x[S] for S in sets if len(S) == k) / comb(n, k) for k in range(n + 1)]
        for k in range(n + 1):
            if lay[k] > bound[k]:
                good = False
            best[k] = max(best[k], lay[k])
    # cross-check a few with the direct LP
    for x in feas[:10]:
        good &= direct_feasible(n, low, high, K, [F(1)] * n, F(0), x)
    Xr = recursion_X(n, b, F(1))
    print(f"  reveal: {len(feas)} feasible deterministic rules; best layer averages {[str(v) for v in best]}; "
          f"bound C(t,k)/C(n,k) {[str(v) for v in bound]}; recursion X {[str(v) for v in Xr]}")
    return good and best == bound and Xr[1] > bound[1]


def check_eq6():
    n, G = 3, F(9)
    low, high = [F(1)] * 3, [F(2)] * 3
    sets = subsets(n)
    Q = {S: F(1, 8) for S in sets}
    WG = F(9, 2)
    out = []
    for K in (F(29, 10), F(3), F(59, 10), F(6)):
        val, _ = direct_opt(n, low, high, K, [F(1)] * n, F(0), G, Q)
        out.append((K, val / WG))
    print("  (6) under unanimity, no checks: retained share at the independent prior for K = 29/10, 3, 59/10, 6:",
          [str(v) for _, v in out])
    return out[0][1] == 0 and 0 < out[1][1] < 1 and 0 < out[2][1] < 1 and out[3][1] == 1


def main():
    rng = random.Random(1812)
    ok = True
    b3, cnt = check_edge_rents(rng, 150)
    print(f"Theorem 4: {cnt} random targets, disagreements with the direct LP: {b3}")
    ok &= b3 == 0
    b4 = check_veto_recursion(rng, 60)
    print(f"Theorem 5 (i)-(iv) and uneven evidence: 60 random economies, disagreements: {b4}")
    ok &= b4 == 0
    e11 = check_eq11()
    print("Equation (11) example:", "OK" if e11 else "MISMATCH")
    ok &= e11
    rv = check_reveal()
    print("Revealing the lottery before claims:", "OK" if rv else "MISMATCH")
    ok &= rv
    e6 = check_eq6()
    print("Equation (6) regions:", "OK" if e6 else "MISMATCH")
    ok &= e6
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
