"""Section 8, quota votes and evidence: Theorem 8.2, Corollary 8.3, Theorems 8.4, 8.5 and 8.7 and their examples.

1. Theorem 8.2: the reduced program against the full ballot program of Theorem 2.2 (48 exact comparisons with z3 on
   small instances, 150 in floating point with scipy HiGHS), the sum of the two layer inequalities (sympy),
   Corollary 8.3 against the program on a grid with n = 2 to 5, and the printed examples (exact).
2. Corollary 8.3: the printed interval update equals the exact projection (20,000 random instances, fractions).
3. Theorems 8.4 and 8.5: the exact optima of the examples by column generation over corners and edges, each
   certified by the Lagrangian bound over the whole continuum; the 19 downward closed sets; the marginal class;
   the printed contract replayed (exact, z3).
4. Theorem 8.7: contract, the 24 truth margins, the value 46/3 + 13r/6, certificate rows, the general-fee inequality
   (fractions); a grid search over intensities (numerical evidence, not part of the proof).
Needs sympy, z3-solver, numpy, scipy. About 1.8 minutes (measured one program at a time).

Runs from the repository root with python3 -I -B code/quota_evidence/quota_evidence.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as Fr
from itertools import combinations
from math import comb, floor
from math import floor
from itertools import combinations, product
import z3
import os
import sys
import random
from math import comb
import sympy as sp


# Small linear-programming helpers used by the Section 8 checks.
#
# An LP is kept as a list of variables (names) and a list of rows
# sum_j a_j x_j  (<=, >=, ==)  rhs
# with Fraction coefficients; all variables are nonnegative unless stated.
# Two solvers: HiGHS through SciPy (floating point, for wide scans) and z3
# (exact rational optimum, for certified values).
#


class LP:
    def __init__(self):
        self.names = []
        self.index = {}
        self.free = set()
        self.ub = {}
        self.rows = []  # (dict var->coef, sense, rhs)
        self.obj = {}

    def var(self, name, free=False, ub=None):
        if name not in self.index:
            self.index[name] = len(self.names)
            self.names.append(name)
        if free:
            self.free.add(name)
        if ub is not None:
            self.ub[name] = Fr(ub)
        return self.index[name]

    def row(self, coefs, sense, rhs):
        d = {}
        for v, a in coefs:
            if a == 0:
                continue
            self.var(v)
            d[v] = d.get(v, 0) + Fr(a)
        self.rows.append((d, sense, Fr(rhs)))

    def maximize(self, coefs):
        self.obj = {}
        for v, a in coefs:
            self.var(v)
            self.obj[v] = self.obj.get(v, 0) + Fr(a)

    # ---------------- floating point -----------------
    def solve_highs(self):
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        nv = len(self.names)
        c = np.zeros(nv)
        for v, a in self.obj.items():
            c[self.index[v]] = -float(a)
        ui, uj, ux, ub = [], [], [], []
        ei, ej, ex, eb = [], [], [], []
        nu = ne = 0
        for d, s, r in self.rows:
            if s == '==':
                for v, a in d.items():
                    ei.append(ne); ej.append(self.index[v]); ex.append(float(a))
                eb.append(float(r)); ne += 1
            else:
                sg = 1.0 if s == '<=' else -1.0
                for v, a in d.items():
                    ui.append(nu); uj.append(self.index[v]); ux.append(sg * float(a))
                ub.append(sg * float(r)); nu += 1
        Aub = coo_matrix((ux, (ui, uj)), shape=(nu, nv)).tocsr() if nu else None
        Aeq = coo_matrix((ex, (ei, ej)), shape=(ne, nv)).tocsr() if ne else None
        bounds = []
        for v in self.names:
            lo = None if v in self.free else 0.0
            hi = float(self.ub[v]) if v in self.ub else None
            bounds.append((lo, hi))
        res = linprog(c, A_ub=Aub, b_ub=ub if nu else None, A_eq=Aeq,
                      b_eq=eb if ne else None, bounds=bounds, method='highs')
        if res.status != 0:
            return None, res
        return -res.fun, res

    # ---------------- exact -----------------
    def solve_z3(self, timeout_ms=600000):
        import z3
        opt = z3.Optimize()
        opt.set('timeout', timeout_ms)
        X = {v: z3.Real('v%d' % i) for i, v in enumerate(self.names)}
        for v in self.names:
            if v not in self.free:
                opt.add(X[v] >= 0)
            if v in self.ub:
                opt.add(X[v] <= z3.RealVal(str(self.ub[v])))
        for d, s, r in self.rows:
            e = z3.Sum([z3.RealVal(str(a)) * X[v] for v, a in d.items()]) if d else z3.RealVal(0)
            rr = z3.RealVal(str(r))
            if s == '<=':
                opt.add(e <= rr)
            elif s == '>=':
                opt.add(e >= rr)
            else:
                opt.add(e == rr)
        f = z3.Sum([z3.RealVal(str(a)) * X[v] for v, a in self.obj.items()])
        h = opt.maximize(f)
        r = opt.check()
        if r != z3.sat:
            return None, None
        val = opt.upper(h)
        m = opt.model()

        def tofr(zv):
            s = zv.as_fraction() if hasattr(zv, 'as_fraction') else None
            return Fr(s.numerator, s.denominator)
        sol = {}
        for v in self.names:
            zv = m.eval(X[v], model_completion=True)
            sol[v] = Fr(zv.as_fraction().numerator, zv.as_fraction().denominator)
        value = sum(a * sol[v] for v, a in self.obj.items())
        return value, sol

    def check_exact(self, sol):
        """Return True if sol satisfies all rows and bounds exactly."""
        for v in self.names:
            if v not in self.free and sol[v] < 0:
                return False
            if v in self.ub and sol[v] > self.ub[v]:
                return False
        for d, s, r in self.rows:
            e = sum(a * sol[v] for v, a in d.items())
            if s == '<=' and e > r:
                return False
            if s == '>=' and e < r:
                return False
            if s == '==' and e != r:
                return False
        return True


# Two programs for binary quota voting without checks (Section 8).
#
# full_lp:    the ballot program of Theorem 2.2 (no tests, every false claim
# passes), written over every report profile and every winning set
# of supporters, with no symmetry imposed.
# reduced_lp: the program of Theorem 8.2 (blocks of q and q+1 certified
# supporters at each count k of high claims).
#
# Both maximize sum_k w_k * xbar_k, where xbar_k is the average passage
# probability over profiles with k high claims.
#


def full_lp(n, q, l, d, K, w):
    l, d, K = Fr(l), Fr(d), Fr(K)
    h = l + d
    P = LP()
    sets = {}
    for th in range(1 << n):
        c = [h if th >> i & 1 else l for i in range(n)]
        S = []
        for b in range(q, n + 1):
            for A in combinations(range(n), b):
                if sum(c[i] for i in A) <= K:
                    S.append(A)
        sets[th] = S
        xs = []
        for A in S:
            m = ('m', th, A)
            xs.append((m, 1))
            P.row([(('y', th, A, i), 1) for i in range(n)] + [(m, -K)], '<=', 0)
            for i in A:
                P.row([(('y', th, A, i), 1), (m, -c[i])], '>=', 0)
            for i in range(n):
                P.var(('y', th, A, i))
        P.row(xs + [(('x', th), -1)], '==', 0)
        P.var(('x', th), ub=1)
    for th in range(1 << n):
        for i in range(n):
            tp = th ^ (1 << i)
            ci = h if th >> i & 1 else l
            lhs = []
            for A in sets[th]:
                lhs += [(('y', th, A, i), 1), (('m', th, A), -ci)]
            for A in sets[tp]:
                if len(A) == q and i in A:
                    wv = ('w', tp, A, i)
                    P.row([(wv, 1), (('y', tp, A, i), -1), (('m', tp, A), ci)], '>=', 0)
                    lhs.append((wv, -1))
                else:
                    lhs += [(('y', tp, A, i), -1), (('m', tp, A), ci)]
            P.row(lhs, '>=', 0)
    obj = []
    for th in range(1 << n):
        k = bin(th).count('1')
        obj.append((('x', th), Fr(w[k]) / comb(n, k)))
    P.maximize(obj)
    return P


def blocks(n, q, l, d, K, k):
    """Label sizes b with their (j0, j1) for k high claims (Theorem 8.2)."""
    l, d, K = Fr(l), Fr(d), Fr(K)
    out = []
    for b in (q, q + 1):
        if b > n or K < b * l:
            continue
        j0 = max(0, b - n + k)
        j1 = min(k, b, floor((K - b * l) / d))
        if j0 <= j1:
            out.append((b, j0, j1))
    return out


def reduced_lp(n, q, l, d, K, w):
    l, d, K = Fr(l), Fr(d), Fr(K)
    h = l + d
    P = LP()
    for k in range(n + 1):
        xs = []
        Ak, Bk = [], []
        for b, j0, j1 in blocks(n, q, l, d, K, k):
            z, J, A, B = ('z', k, b), ('J', k, b), ('A', k, b), ('B', k, b)
            P.row([(J, 1), (z, -j0)], '>=', 0)
            P.row([(J, 1), (z, -j1)], '<=', 0)
            P.row([(A, 1), (J, -h)], '>=', 0)
            P.row([(B, 1), (z, -l * b), (J, l)], '>=', 0)
            P.row([(A, 1), (B, 1), (z, -K)], '<=', 0)
            if k == 0:
                P.row([(A, 1)], '==', 0)
            if k == n:
                P.row([(B, 1)], '==', 0)
            xs.append((z, 1)); Ak.append(A); Bk.append(B)
            if b == q:
                P.row([(('D', k), 1), (z, -h * q), (J, h), (B, 1)], '>=', 0)
        P.row(xs + [(('x', k), -1)], '==', 0)
        P.var(('x', k), ub=1)
        P.row([(a, 1) for a in Ak] + [(('A', k), -1)], '==', 0)
        P.row([(a, 1) for a in Bk] + [(('B', k), -1)], '==', 0)
        P.var(('D', k))
    for k in range(n):
        # B_k/(n-k) - l x_k >= A_{k+1}/(k+1) - l x_{k+1}
        P.row([(('B', k), Fr(1, n - k)), (('x', k), -l),
               (('A', k + 1), -Fr(1, k + 1)), (('x', k + 1), l)], '>=', 0)
        # A_{k+1}/(k+1) - h x_{k+1} >= (B_k + D_k)/(n-k) - h x_k
        P.row([(('A', k + 1), Fr(1, k + 1)), (('x', k + 1), -h),
               (('B', k), -Fr(1, n - k)), (('D', k), -Fr(1, n - k)), (('x', k), h)], '>=', 0)
    P.maximize([(('x', k), Fr(w[k])) for k in range(n + 1)])
    return P


def welfare_weights(n, l, d, G, p):
    p = Fr(p)
    return [comb(n, k) * p ** k * (1 - p) ** (n - k) * (Fr(G) - n * Fr(l) - k * Fr(d))
            for k in range(n + 1)]


# The fiscal-cutoff test of Corollary 8.3, as printed and as an exact projection.
#
# text_test: the interval recursion printed in Corollary 8.3.
# true_test: the same recursion, but each new interval is the exact projection
# of the convex set described in the text (the paragraph "To check
# the update"), computed with fractions.
# Both return (verdict, list of intervals).
#


def params(n, q, l, d, K):
    l, d, K = Fr(l), Fr(d), Fr(K)
    s = floor((K - q * l) / d)
    r = K - q * l - s * d
    M = n - q + s
    return l, d, K, l + d, s, r, M


def text_test(n, q, l, d, K):
    l, d, K, h, s, r, M = params(n, q, l, d, K)
    assert q * l <= K < q * h
    if M == 0:
        return True, []
    if q == n or r < l:
        return False, []
    L, U = (q + 1) * l / n, K / n
    iv = [(L, U)]
    for k in range(1, M):
        b, ll = q + 1, n - k
        j0, j1 = max(0, b - ll), min(k, s)
        if j0 > j1 or k * U < h * j0:
            return False, iv
        L, U = l * (b - min(j1, k * U / h)) / ll, (K - max(k * L, h * j0)) / ll
        iv.append((L, U))
        if L > U:
            return False, iv
    lo, hi = s * h / M, (s * h + r) / M
    return max(L, lo) <= min(U, hi), iv


def true_test(n, q, l, d, K):
    l, d, K, h, s, r, M = params(n, q, l, d, K)
    assert q * l <= K < q * h
    if M == 0:
        return True, []
    if q == n or r < l:
        return False, []
    L, U = (q + 1) * l / n, K / n
    iv = [(L, U)]
    for k in range(1, M):
        b, ll = q + 1, n - k
        j0, j1 = max(0, b - ll), min(k, s)
        if j0 > j1:
            return False, iv
        amin = max(k * L, h * j0)
        if amin > k * U:
            return False, iv
        phi = lambda a: l * (b - min(Fr(j1), a / h))
        psi = lambda a: K - a
        if phi(amin) > psi(amin):
            return False, iv
        if phi(k * U) <= psi(k * U):
            astar = k * U
        else:
            # psi - phi is strictly decreasing; find its root in [amin, kU]
            a1 = (K - l * b) / (1 - l / h)        # root on the branch a <= h j1
            if amin <= a1 <= h * j1:
                astar = a1
            else:
                astar = K - l * (b - j1)          # root on the branch a >= h j1
            assert amin <= astar <= k * U and phi(astar) == psi(astar)
        L, U = phi(astar) / ll, psi(amin) / ll
        iv.append((L, U))
    lo, hi = s * h / M, (s * h + r) / M
    return max(L, lo) <= min(U, hi), iv


# Quota voting with checks on claims (Section 8, Theorems 8.4, 8.5, 8.7).
#
# Voters i = 0..n-1 (voter 1 of the text is i = 0).  A report s is a bitmask
# (bit i set: voter i claims the high loss).  A branch at report s is
# (A, p, e): a label A of q or q+1 certified supporters, payments p, check
# intensities e.  For voter i:
# truthful part      p_i - c_{s,i}
# deviation part     (1 - e_i) * b_{s,i}(p, A),
# b_{s,i} = [p_i - c_{s^i,i}]_+ if i in A and |A| = q, else p_i - c_{s^i,i},
# where s^i flips bit i (the deviator's true loss is c_{s^i,i}).
# Welfare on the branch: g_s - f(e).  Feasibility: p_i >= c_{s,i} on A,
# p >= 0, f(e) <= U, sum p + f(e) <= K.
#
# The fee f is linear here: f(e) = sum_i price_i e_i (Theorems 8.4-8.5).
# Check modes (checks only on high claims, as in the examples):
# 'none'        e = 0
# 'binary'      e_i in {0,1} on high claims (randomized all-or-nothing)
# 'optional'    e_i in [0,1] on high claims
# 'compulsory'  e_i = 1 on high claims
#
# Exact optimum by column generation: the restricted primal and dual are solved
# exactly (z3); pricing maximizes the Lagrangian contribution of Theorem 8.5
# exactly over the whole continuum of branches (vertices and the edges on which
# only p_i and e_i of one voter move with the joint cap tight).  At the end the
# primal value equals the Lagrangian upper bound sum_s max(0, sup_s), which is a
# certificate of optimality over all lotteries.
#


class Problem:
    def __init__(self, n, q, low, high, price, K, U, G, prior, mode):
        self.n, self.q = n, q
        self.low = [Fr(x) for x in low]
        self.high = [Fr(x) for x in high]
        self.price = [Fr(x) for x in price]
        self.K, self.U, self.G = Fr(K), Fr(U), Fr(G)
        self.prior = {s: Fr(prior[s]) for s in range(1 << n)}
        self.mode = mode

    def c(self, s, i):
        return self.high[i] if s >> i & 1 else self.low[i]

    def g(self, s):
        return self.G - sum(self.c(s, i) for i in range(self.n))

    def labels(self, s):
        out = []
        for b in (self.q, self.q + 1):
            if b > self.n:
                continue
            for A in combinations(range(self.n), b):
                if sum(self.c(s, i) for i in A) <= self.K:
                    out.append(A)
        return out

    def ebounds(self, s):
        """List of e-boxes (each a list of (lo,hi) per voter)."""
        n = self.n
        hi_claims = [i for i in range(n) if s >> i & 1]
        if self.mode == 'none':
            return [[(Fr(0), Fr(0))] * n]
        if self.mode == 'compulsory':
            return [[(Fr(1), Fr(1)) if i in hi_claims else (Fr(0), Fr(0)) for i in range(n)]]
        if self.mode == 'optional':
            return [[(Fr(0), Fr(1)) if i in hi_claims else (Fr(0), Fr(0)) for i in range(n)]]
        if self.mode == 'binary':
            out = []
            for bits in product((0, 1), repeat=len(hi_claims)):
                eb = [(Fr(0), Fr(0))] * n
                for i, bt in zip(hi_claims, bits):
                    eb[i] = (Fr(bt), Fr(bt))
                out.append(eb)
            return out
        raise ValueError

    def pboxes(self, s, A):
        """Payment boxes: each voter's interval split at the deviation kink."""
        n, K = self.n, self.K
        per = []
        for i in range(n):
            lo = self.c(s, i) if i in A else Fr(0)
            ivs = [(lo, K)]
            if i in A and len(A) == self.q:
                kink = self.c(s ^ (1 << i), i)
                if lo < kink < K:
                    ivs = [(lo, kink), (kink, K)]
            per.append(ivs)
        return [list(t) for t in product(*per)]

    def evaluate(self, s, A, p, e):
        n = self.n
        f = sum(self.price[i] * e[i] for i in range(n))
        W = self.g(s) - f
        Uv = [p[i] - self.c(s, i) for i in range(n)]
        Dv = []
        for i in range(n):
            t = self.c(s ^ (1 << i), i)
            b = p[i] - t
            if i in A and len(A) == self.q:
                b = max(b, Fr(0))
            Dv.append((1 - e[i]) * b)
        return W, Uv, Dv

    def feasible(self, s, A, p, e):
        n = self.n
        f = sum(self.price[i] * e[i] for i in range(n))
        if f > self.U or sum(p) + f > self.K:
            return False
        for i in range(n):
            if p[i] < 0 or e[i] < 0 or e[i] > 1:
                return False
            if i in A and p[i] < self.c(s, i):
                return False
        return True

    # ---- candidate points of one box: vertices and the special edges ----
    def box_points(self, s, A, pb, eb):
        """Vertices of box x caps; and edges (i, fixed point data)."""
        n = self.n
        coords = [('p', i) for i in range(n)] + [('e', i) for i in range(n)]
        bnd = {('p', i): pb[i] for i in range(n)}
        bnd.update({('e', i): eb[i] for i in range(n)})
        movable = [x for x in coords if bnd[x][0] < bnd[x][1]]
        fixedc = [x for x in coords if bnd[x][0] == bnd[x][1]]
        verts = []
        edges = []
        for nf in range(0, 3):
            for F in combinations(movable, nf):
                rest = [x for x in movable if x not in F]
                for choice in product((0, 1), repeat=len(rest)):
                    val = {x: bnd[x][0] for x in fixedc}
                    for x, cb in zip(rest, choice):
                        val[x] = bnd[x][cb]
                    sols = self._solve_free(F, val)
                    for sol in sols:
                        v = dict(val); v.update(sol)
                        p = [v[('p', i)] for i in range(n)]
                        e = [v[('e', i)] for i in range(n)]
                        if all(bnd[x][0] <= v[x] <= bnd[x][1] for x in coords) and self.feasible(s, A, p, e):
                            verts.append((tuple(p), tuple(e)))
                    if nf == 2 and F[0][1] == F[1][1] and {F[0][0], F[1][0]} == {'p', 'e'}:
                        i = F[0][1]
                        edges.append((i, dict(val), bnd[('p', i)], bnd[('e', i)]))
        return list(set(verts)), edges

    def _solve_free(self, F, val):
        n, K, U = self.n, self.K, self.U
        pr = self.price
        fixed_f = sum(pr[i] * val[('e', i)] for i in range(n) if ('e', i) in val)
        fixed_p = sum(val[('p', i)] for i in range(n) if ('p', i) in val)
        if len(F) == 0:
            return [{}]
        if len(F) == 1:
            x = F[0]
            out = []
            if x[0] == 'p':
                out.append({x: K - fixed_f - fixed_p})          # joint cap tight
            else:
                i = x[1]
                out.append({x: (U - fixed_f) / pr[i]})         # escrow cap tight
                out.append({x: (K - fixed_f - fixed_p) / pr[i]})  # joint cap tight
            return out
        # two free: both caps tight
        x, y = F
        # U-cap: sum over e price*e = U ; K-cap: sum p + sum price e = K
        # => sum of free p = K - U - fixed_p ; sum over free e of price e = U - fixed_f
        fp = [z for z in F if z[0] == 'p']
        fe = [z for z in F if z[0] == 'e']
        if len(fp) == 2 or len(fe) == 2:
            return []          # not a vertex: a one-dimensional family
        (pz,), (ez,) = fp, fe
        ev = (U - fixed_f) / pr[ez[1]]
        pv = K - U - fixed_p
        return [{pz: pv, ez: ev}]

    def edge_range(self, s, edge):
        """Feasible e_i interval on an edge and the constant C = p_i + k_i e_i."""
        i, val, pbi, ebi = edge
        n, K, U, pr = self.n, self.K, self.U, self.price
        other_f = sum(pr[j] * val[('e', j)] for j in range(n) if j != i)
        other_p = sum(val[('p', j)] for j in range(n) if j != i)
        C = K - other_f - other_p
        lo = max(ebi[0], (C - pbi[1]) / pr[i])
        hi = min(ebi[1], (C - pbi[0]) / pr[i], (U - other_f) / pr[i])
        return lo, hi, C

    def edge_point(self, edge, C, ei):
        i, val, pbi, ebi = edge
        n = self.n
        p = [val[('p', j)] if j != i else C - self.price[i] * ei for j in range(n)]
        e = [val[('e', j)] if j != i else ei for j in range(n)]
        return tuple(p), tuple(e)

    def all_points(self, s, A):
        pts, edges = [], []
        for eb in self.ebounds(s):
            for pb in self.pboxes(s, A):
                v, ed = self.box_points(s, A, pb, eb)
                pts += v
                edges += ed
        return list(set(pts)), edges

    # ------------------- Lagrangian -------------------
    def lag(self, s, A, p, e, lam):
        W, Uv, Dv = self.evaluate(s, A, p, e)
        val = self.prior[s] * W
        for i in range(self.n):
            val += lam[(s, i)] * Uv[i] - lam[(s ^ (1 << i), i)] * Dv[i]
        return val

    def price_report(self, s, lam, cache):
        """Exact sup of the Lagrangian contribution over all branches at s."""
        best, arg = None, None
        for A in self.labels(s):
            pts, edges = cache[(s, A)]
            for (p, e) in pts:
                v = self.lag(s, A, p, e, lam)
                if best is None or v > best:
                    best, arg = v, (A, p, e)
            for ed in edges:
                lo, hi, C = self.edge_range(s, ed)
                if lo > hi:
                    continue
                cands = [lo, hi]
                # the contribution is quadratic in e_i along the edge
                f0 = self.lag(s, A, *self.edge_point(ed, C, lo), lam)
                f1 = self.lag(s, A, *self.edge_point(ed, C, hi), lam)
                if lo < hi:
                    m = (lo + hi) / 2
                    fm = self.lag(s, A, *self.edge_point(ed, C, m), lam)
                    # fit a + b t + c t^2 on t in {lo, m, hi}
                    hh = (hi - lo) / 2
                    c2 = (f0 - 2 * fm + f1) / (2 * hh * hh)
                    b1 = (f1 - f0) / (2 * hh)
                    if c2 < 0:
                        t = m - b1 / (2 * c2)
                        if lo < t < hi:
                            cands.append(t)
                for t in cands:
                    pe = self.edge_point(ed, C, t)
                    assert self.feasible(s, A, *pe)
                    v = self.lag(s, A, *pe, lam)
                    if best is None or v > best:
                        best, arg = v, (A, pe[0], pe[1])
        return best, arg


def z3val(v):
    f = v.as_fraction()
    return Fr(f.numerator, f.denominator)


def solve_restricted(P, cols):
    """cols: dict s -> list of (A,p,e).  Exact primal value and dual (lam, nu)."""
    n = P.n
    # primal
    opt = z3.Optimize()
    mu = {}
    for s in cols:
        for j, col in enumerate(cols[s]):
            mu[(s, j)] = z3.Real('m_%d_%d' % (s, j))
            opt.add(mu[(s, j)] >= 0)
        opt.add(z3.Sum([mu[(s, j)] for j in range(len(cols[s]))] + [z3.RealVal(0)]) <= 1)
    ev = {(s, j): P.evaluate(s, *cols[s][j]) for s in cols for j in range(len(cols[s]))}
    R = lambda x: z3.RealVal(str(x))
    for s in range(1 << n):
        for i in range(n):
            sp = s ^ (1 << i)
            lhs = z3.Sum([R(ev[(s, j)][1][i]) * mu[(s, j)] for j in range(len(cols[s]))] + [R(0)])
            rhs = z3.Sum([R(ev[(sp, j)][2][i]) * mu[(sp, j)] for j in range(len(cols[sp]))] + [R(0)])
            opt.add(lhs >= rhs)
    obj = z3.Sum([R(P.prior[s] * ev[(s, j)][0]) * mu[(s, j)] for s in cols for j in range(len(cols[s]))])
    h = opt.maximize(obj)
    assert opt.check() == z3.sat
    m = opt.model()
    sol = {k: z3val(m.eval(v, model_completion=True)) for k, v in mu.items()}
    pval = sum(P.prior[s] * ev[(s, j)][0] * sol[(s, j)] for (s, j) in sol)
    # dual: min sum nu_s ; nu_s >= prior W + sum lam_si U - sum lam_{s^i i} D
    od = z3.Optimize()
    lam = {(s, i): z3.Real('l_%d_%d' % (s, i)) for s in range(1 << n) for i in range(n)}
    nu = {s: z3.Real('n_%d' % s) for s in range(1 << n)}
    for v in list(lam.values()) + list(nu.values()):
        od.add(v >= 0)
    for (s, j), (W, Uv, Dv) in ev.items():
        expr = R(P.prior[s] * W) + z3.Sum([R(Uv[i]) * lam[(s, i)] - R(Dv[i]) * lam[(s ^ (1 << i), i)] for i in range(n)])
        od.add(nu[s] >= expr)
    hd = od.minimize(z3.Sum(list(nu.values())))
    assert od.check() == z3.sat
    md = od.model()
    lamv = {k: z3val(md.eval(v, model_completion=True)) for k, v in lam.items()}
    return pval, sol, lamv


def solve_exact(P, max_iter=60, verbose=False):
    n = P.n
    cache = {}
    cols = {s: [] for s in range(1 << n)}
    for s in range(1 << n):
        for A in P.labels(s):
            pts, edges = P.all_points(s, A)
            cache[(s, A)] = (pts, edges)
            cols[s] += [(A, p, e) for (p, e) in pts]
    for it in range(max_iter):
        pval, sol, lam = solve_restricted(P, cols)
        ub = Fr(0)
        added = 0
        for s in range(1 << n):
            best, arg = P.price_report(s, lam, cache)
            ub += max(Fr(0), best if best is not None else Fr(0))
            if arg is not None and arg not in cols[s]:
                # add when it could improve (reduced cost positive)
                cur = max([P.lag(s, *c, lam) for c in cols[s]] + [Fr(0)])
                if best > cur:
                    cols[s].append(arg)
                    added += 1
        if verbose:
            print('  iteration', it, 'primal', pval, 'upper', ub, 'added', added)
        if ub == pval:
            return pval, ub, sol, cols, lam, cache
        if added == 0:
            return pval, ub, sol, cols, lam, cache
    return pval, ub, sol, cols, lam, cache


def part_theorem_8_2():
    """Theorem 8.2, the layer inequality, Corollary 8.3 and their examples.

    1. Theorem 8.2: the reduced program (nine variables per count of high claims)
       and the full ballot program of Theorem 2.2 (every profile, every winning
       set, no symmetry) give the same maximum of sum_k w_k xbar_k.
       (a) exact (z3, rational) on a set of small instances, with random signed
           weights and welfare weights;
       (b) floating point (HiGHS) on a larger random set, tolerance 1e-7.
    2. Adding the two layer inequalities of the proof of Theorem 8.2 gives
       d (x_k - x_{k+1}) >= D_k/(n-k)  (symbolic check).
    3. Corollary 8.3: the printed interval test, an exact projection version and
       the reduced program agree on whether the fiscal cutoff can be attained,
       on a grid of instances (the program is solved in floating point; the
       intervals in fractions).
    4. The printed examples: n = 3, 4, 5 with q = 2, low = 1, h = 3, K = 5
       (intervals, verdicts, the optimal adoption vectors at G = 4n, p = 1/2,
       exactly), and the n = 4, q = 3 example after Theorem 8.5 (value 563/625 and
       the layer averages (1, 1, 6/7, 3/7, 0)).
    """

    fails = []


    def check(cond, msg):
        print(('ok   ' if cond else 'FAIL ') + msg)
        sys.stdout.flush()
        if not cond:
            fails.append(msg)


    # ---------------- 1(a) exact comparisons ----------------
    random.seed(20261218)
    print('1(a) Theorem 8.2: reduced program = full ballot program, exact')
    cases = []
    for n in (2, 3, 4):
        for q in range(1, n + 1):
            for (l, d) in ((Fr(1), Fr(1)), (Fr(1), Fr(2)), (Fr(2), Fr(1))):
                h = l + d
                for K in sorted({q * l, q * l + d / 2, q * l + d, q * l + l, q * h - Fr(1, 2), q * h, q * h + l}):
                    if K < q * l:
                        continue
                    cases.append((n, q, l, d, K))
    random.shuffle(cases)
    cases = cases[:24]
    nexact = 0
    for (n, q, l, d, K) in cases:
        for kind in ('signed', 'welfare'):
            if kind == 'signed':
                w = [Fr(random.randint(-4, 6)) for _ in range(n + 1)]
            else:
                w = welfare_weights(n, l, d, n * (l + d) + 1, Fr(random.choice([1, 1, 2, 3]), 4))
            vr, _ = reduced_lp(n, q, l, d, K, w).solve_z3()
            vf, _ = full_lp(n, q, l, d, K, w).solve_z3()
            nexact += 1
            if vr != vf:
                check(False, 'n=%d q=%d l=%s d=%s K=%s w=%s: reduced %s full %s' % (n, q, l, d, K, w, vr, vf))
    check(True, '%d exact comparisons finished (any disagreement is listed above)' % nexact)

    # ---------------- 1(b) floating point scan ----------------
    print('1(b) Theorem 8.2: floating-point scan with n up to 5')
    bad = 0
    cnt = 0
    for trial in range(150):
        n = random.choice([3, 4, 4, 5]); q = random.randint(1, n)
        l = Fr(random.randint(1, 4), random.choice([1, 2])); d = Fr(random.randint(1, 6), random.choice([1, 2]))
        h = l + d
        K = random.choice([q * l + Fr(random.randint(0, 8), 8) * q * d, q * l + random.randint(0, q) * d + random.choice([0, l, l / 2, d / 2]), q * h + random.choice([0, l, Fr(1, 2)])])
        if random.random() < 0.5:
            w = [Fr(random.randint(-5, 9)) for _ in range(n + 1)]
        else:
            w = welfare_weights(n, l, d, n * h + random.randint(1, 5), Fr(random.randint(1, 9), 10))
        vr, _ = reduced_lp(n, q, l, d, K, w).solve_highs()
        vf, _ = full_lp(n, q, l, d, K, w).solve_highs()
        cnt += 1
        if vr is None or vf is None or abs(vr - vf) > 1e-7 * (1 + abs(vf)):
            bad += 1
            print('   disagreement', n, q, l, d, K, w, vr, vf)
    check(bad == 0, '%d floating-point comparisons, %d disagreements' % (cnt, bad))

    # ---------------- 2. adding the two inequalities ----------------
    print('2. Sum of the two layer inequalities of the proof of Theorem 8.2')
    Bk, Ak1, xk, xk1, Dk, L, H, nn, kk = sp.symbols('B_k A_k1 x_k x_k1 D_k l h n k')
    first = (Bk / (nn - kk) - L * xk) - (Ak1 / (kk + 1) - L * xk1)
    second = (Ak1 / (kk + 1) - H * xk1) - ((Bk + Dk) / (nn - kk) - H * xk)
    check(sp.simplify(first + second - ((H - L) * (xk - xk1) - Dk / (nn - kk))) == 0,
          'first + second = d (x_k - x_{k+1}) - D_k/(n-k)')

    # ---------------- 3. Corollary 8.3 ----------------
    print('3. Corollary 8.3: interval test against the reduced program')
    tot = agree_text = agree_true = att = 0
    for n in range(2, 6):
        for q in range(1, n + 1):
            for l in (Fr(1), Fr(2), Fr(1, 2)):
                for d in (Fr(1), Fr(2), Fr(3), Fr(7, 2), Fr(6)):
                    h = l + d
                    for j in range(0, 4 * q * 2 + 1):
                        K = q * l + Fr(j, 8) * d
                        if not (q * l <= K < q * h):
                            continue
                        _, _, _, _, s, r, M = params(n, q, l, d, K)
                        w = [1 if k <= M else 0 for k in range(n + 1)]
                        v, _ = reduced_lp(n, q, l, d, K, w).solve_highs()
                        lp = v > M + 1 - 1e-9
                        tot += 1; att += lp
                        agree_text += (text_test(n, q, l, d, K)[0] == lp)
                        agree_true += (true_test(n, q, l, d, K)[0] == lp)
    check(agree_text == tot and agree_true == tot,
          '%d instances, cutoff attainable in %d; printed test agrees in %d, exact projection in %d'
          % (tot, att, agree_text, agree_true))

    # ---------------- 4. printed examples ----------------
    print('4. Printed examples')
    ok3, iv3 = text_test(3, 2, 1, 2, 5)
    ok4, iv4 = text_test(4, 2, 1, 2, 5)
    ok5, iv5 = text_test(5, 2, 1, 2, 5)
    check(not ok3 and iv3 == [(Fr(1), Fr(5, 3))], 'n=3: high payment at k=1 at most 5/3, test fails')
    check(not ok4 and iv4 == [(Fr(3, 4), Fr(5, 4)), (Fr(31, 36), Fr(17, 12))] and 2 * Fr(17, 12) == Fr(17, 6),
          'n=4: first update [31/36,17/12], whole high group at k=2 at most 17/6 < 3')
    check(ok5 and iv5 == [(Fr(3, 5), Fr(1)), (Fr(2, 3), Fr(11, 10)), (Fr(34, 45), Fr(11, 9)), (Fr(1), Fr(1))],
          'n=5: intervals [3/5,1],[2/3,11/10],[34/45,11/9],[1,1]; terminal [3/4,1] meets at 1')
    for n, expect in ((3, [1, 1, Fr(8, 9), 0]), (4, [1, 1, 1, Fr(71, 72), 0])):
        w = welfare_weights(n, 1, 2, 4 * n, Fr(1, 2))
        P = reduced_lp(n, 2, 1, 2, 5, w)
        v, sol = P.solve_z3()
        # the optimum adoption vector is unique: check by fixing each coordinate's extremes
        vec = [sol[('x', k)] for k in range(n + 1)]
        val_exp = sum(wk * xk for wk, xk in zip(w, expect))
        check(v == val_exp, 'n=%d, G=%d, p=1/2: optimum %s attained by %s (solver vector %s)'
              % (n, 4 * n, v, [str(x) for x in expect], [str(x) for x in vec]))
        # uniqueness of the optimal vector: minimize and maximize each x_k on the optimal face
        uniq = True
        for k in range(n + 1):
            for sgn in (1, -1):
                Q = reduced_lp(n, 2, 1, 2, 5, w)
                Q.row([(('x', j), w[j]) for j in range(n + 1)], '>=', v)
                Q.maximize([(('x', k), sgn)])
                vk, _ = Q.solve_z3()
                uniq &= (sgn * vk == expect[k])
        check(uniq, 'n=%d: the optimal adoption vector is unique' % n)
    w5 = welfare_weights(5, 1, 2, 20, Fr(1, 2))
    v5, _ = reduced_lp(5, 2, 1, 2, 5, w5).solve_z3()
    check(v5 == sum(w5[k] for k in range(5)), 'n=5: every affordable layer (k<=4) passes at the optimum')

    w = welfare_weights(4, 1, 1, 12, Fr(9, 10))
    vr, _ = reduced_lp(4, 3, 1, 1, 5, w).solve_z3()
    F = full_lp(4, 3, 1, 1, 5, w)
    vf, _ = F.solve_z3()
    check(vr == vf == Fr(563, 625), 'n=4, q=3, K=5, p=9/10: reduced and full optimum 563/625')
    target = [Fr(1), Fr(1), Fr(6, 7), Fr(3, 7), Fr(0)]
    for k in range(5):
        F.row([(('x', th), Fr(1, comb(4, k))) for th in range(16) if bin(th).count('1') == k], '==', target[k])
    vt, _ = F.solve_z3()
    check(vt == Fr(563, 625), 'layer averages (1,1,6/7,3/7,0) are attained by an optimal full contract')

    return bool(not fails)


def part_interval_projection():
    """Corollary 8.3: the printed interval update is the exact projection.

    For random instances with q*low <= K < q*h, the printed recursion and the exact
    projection of the convex set {(a, j, t)} described in the text are run in
    fractions; they must give identical verdicts and identical intervals (up to
    the step where one of them stops: the printed test also records the empty
    interval at which it rejects).  The key
    inequality behind the agreement, (q+1) low + d j1 <= K whenever r >= low and
    j1 <= s, is also checked on every step.
    """

    random.seed(83)
    cnt = dif_v = dif_i = key_bad = acc = 0
    for t in range(20000):
        n = random.randint(2, 30); q = random.randint(1, n)
        l = Fr(random.randint(1, 12), random.randint(1, 4)); d = Fr(random.randint(1, 30), random.randint(1, 4))
        h = l + d
        K = q * l + Fr(random.randint(0, 999), 1000) * q * d
        if not (q * l <= K < q * h):
            continue
        a, ia = text_test(n, q, l, d, K)
        b, ib = true_test(n, q, l, d, K)
        cnt += 1; acc += a
        dif_v += (a != b)
        m = min(len(ia), len(ib))
        dif_i += (ia[:m] != ib[:m]) or (a and ia != ib)
        _, _, _, _, s, r, M = params(n, q, l, d, K)
        if r >= l and q < n:
            for k in range(1, M):
                j1 = min(k, s)
                if (q + 1) * l + d * j1 > K:
                    key_bad += 1
    print('instances', cnt, 'accepted', acc)
    print('verdict differences', dif_v, 'interval differences', dif_i, 'key inequality failures', key_bad)
    return bool(dif_v == dif_i == key_bad == 0)


def part_theorems_8_4_8_5():
    """Examples of Theorems 8.4-8.5: exact optima with certificates.

    Each optimum is computed by column generation over the corners and edges of
    Theorem 8.4 and certified by the Lagrangian bound of Theorem 8.5: the exact
    primal value equals sum_s max(0, sup_s), where the sup is taken over the whole
    continuum of branches (see the helper code at the top of this program).

    1. Unequal increments: three voters, q = 2, low (1,1,3), increments
       (2,3,4), prices (2,5,4), K = U = 6, G = 34, high probability 2/3, checks on
       high claims.  Table values 959/81, 365/27, 259/81 and shares; corner and
       edge counts; the 19 downward closed sets; the marginal-only class (29/69).
    2. Intermediate intensities: low (2,2,3), increments (2,6,4),
       prices (2,4,1), K = U = 7, G = 39, equal odds.  1037/66 without checks and
       with random all-or-nothing checks, 197/12 with continuous intensities; the
       printed contract replayed exactly.
    3. Recovering Theorem 8.2: four identical voters, q = 3, no checks,
       K = 5, p = 9/10: value 563/625.
    """

    fails = []


    def check(cond, msg):
        print(('ok   ' if cond else 'FAIL ') + msg)
        sys.stdout.flush()
        if not cond:
            fails.append(msg)


    def indep(n, p):
        p = Fr(p)
        return {s: p ** bin(s).count('1') * (1 - p) ** (n - bin(s).count('1')) for s in range(1 << n)}


    def downsets(n):
        subsets = list(range(1 << n))
        out = []
        for mask in range(1, 1 << (1 << n)):
            D = [s for s in subsets if mask >> s & 1]
            if all((t in D) for s in D for t in subsets if t & s == t):
                out.append(D)
        return out


    def W_of(P, cols, sol):
        W = {s: Fr(0) for s in range(1 << P.n)}
        for (s, j), m in sol.items():
            W[s] += m * P.evaluate(s, *cols[s][j])[0]
        return W


    def feasible_with(P, cols, extra):
        """z3 feasibility over the given columns with extra linear conditions on W."""
        n = P.n
        S = z3.Solver()
        mu = {}
        R = lambda x: z3.RealVal(str(x))
        ev = {}
        for s in cols:
            for j, col in enumerate(cols[s]):
                mu[(s, j)] = z3.Real('m_%d_%d' % (s, j))
                S.add(mu[(s, j)] >= 0)
                ev[(s, j)] = P.evaluate(s, *col)
            S.add(z3.Sum([mu[(s, j)] for j in range(len(cols[s]))] + [R(0)]) <= 1)
        for s in range(1 << n):
            for i in range(n):
                sp_ = s ^ (1 << i)
                lhs = z3.Sum([R(ev[(s, j)][1][i]) * mu[(s, j)] for j in range(len(cols[s]))] + [R(0)])
                rhs = z3.Sum([R(ev[(sp_, j)][2][i]) * mu[(sp_, j)] for j in range(len(cols[sp_]))] + [R(0)])
                S.add(lhs >= rhs)
        Wz = {s: z3.Sum([R(ev[(s, j)][0]) * mu[(s, j)] for j in range(len(cols[s]))] + [R(0)]) for s in range(1 << n)}
        for cond in extra(Wz, R):
            S.add(cond)
        return S.check() == z3.sat


    # ---------------------------------------------------------------- 1
    print('1. Unequal increments, q = 2 of 3')
    low, high, price = [1, 1, 3], [3, 4, 7], [2, 5, 4]
    Q = indep(3, Fr(2, 3))
    expect = {'none': (Fr(959, 81), 58, 0), 'optional': (Fr(365, 27), 69, 11), 'compulsory': (Fr(259, 81), 25, 0)}
    results = {}
    for mode in ('none', 'binary', 'optional', 'compulsory'):
        P = Problem(3, 2, low, high, price, 6, 6, 34, Q, mode)
        bench = sum(P.prior[s] * P.g(s) for s in range(8))
        pv, ub, sol, cols, lam, cache = solve_exact(P)
        results[mode] = (P, pv, sol, cols)
        npts = sum(len(cache[k][0]) for k in cache)
        edges = set()
        for (s, A), (pts, eds) in cache.items():
            for ed in eds:
                lo, hi, C = P.edge_range(s, ed)
                if lo < hi:
                    edges.add((s, A, P.edge_point(ed, C, lo), P.edge_point(ed, C, hi)))
        print('   %-10s value %s (upper bound %s), share %s = %.4f, corners %d, nondegenerate edges %d'
              % (mode, pv, ub, pv / bench, float(pv / bench), npts, len(edges)))
        check(pv == ub, '%s: exact optimum certified by the Lagrangian bound' % mode)
        if mode in expect:
            check(pv == expect[mode][0] and bench == 23, '%s: value %s, benchmark 23' % (mode, expect[mode][0]))
    check(abs(float(Fr(365, 621)) - 0.59) < 0.005 and abs(float(Fr(259, 1863)) - 0.14) < 0.005,
          'shares 365/621 about 59 percent, 259/1863 about 14 percent')

    # conditional-odds class: Q conditioned on the 19 nonempty downward closed sets
    Ds = downsets(3)
    check(len(Ds) == 19, 'there are 19 nonempty downward closed families of subsets of three voters')
    p = Fr(2, 3)
    for D in Ds:
        PD = {s: (Q[s] if s in D else Fr(0)) for s in range(8)}
        ok = all((1 - p) * PD[s | (1 << i)] <= p * PD[s] for s in range(8) for i in range(3) if not s >> i & 1)
        if not ok:
            check(False, 'Q conditioned on %s violates the odds bound' % D)
    check(True, 'each Q conditioned on a downward closed set satisfies the conditional odds bound')
    for mode in ('none', 'optional', 'compulsory'):
        P, pv, sol, cols = results[mode]
        share = pv / 23
        gD = {tuple(D): sum(Q[s] * P.g(s) for s in D) for D in Ds}

        def extra(Wz, R, D_list=Ds, Pq=P, share=share, gD=gD):
            conds = [z3.Sum([R(Q[s]) * Wz[s] for s in range(8)]) == R(share * 23)]
            for D in D_list:
                conds.append(z3.Sum([R(Q[s]) * Wz[s] for s in D]) >= R(share * gD[tuple(D)]))
            return conds
        check(feasible_with(P, cols, extra),
              '%s: an optimal contract clears share %s on all 19 laws (equality at Q)' % (mode, share))

    # marginal-only class
    P, pv, sol, cols = results['optional']
    Wt = [Fr(29), Fr(26), Fr(26), Fr(12), Fr(25), Fr(23, 2), Fr(22), Fr(0)]
    check(sum(Q[s] * Wt[s] for s in range(8)) == Fr(365, 27), 'printed net gain vector has expected value 365/27 at Q')
    check(all(Wt[s] >= Fr(29) * (3 - bin(s).count('1')) / 3 for s in range(8)), 'it is at least 29(3-|s|)/3 in every state')
    check(feasible_with(P, cols, lambda Wz, R: [Wz[s] == R(Wt[s]) for s in range(8)]),
          'a feasible optional contract has exactly this net gain vector')
    corr = {s: Fr(0) for s in range(8)}; corr[0] = Fr(1, 3); corr[7] = Fr(2, 3)
    Pc = Problem(3, 2, low, high, price, 6, 6, 34, corr, 'optional')
    vc, ubc, *_ = solve_exact(Pc)
    benchc = sum(corr[s] * Pc.g(s) for s in range(8))
    check(vc == ubc == Fr(29, 3) and benchc == 23, 'perfectly correlated law: optimum 29/3 of 23, share 29/69')

    # ---------------------------------------------------------------- 2
    print('2. Intermediate intensities')
    low2, high2, price2 = [2, 2, 3], [4, 8, 7], [2, 4, 1]
    Q2 = indep(3, Fr(1, 2))
    for mode, val in (('none', Fr(1037, 66)), ('binary', Fr(1037, 66)), ('optional', Fr(197, 12))):
        P2 = Problem(3, 2, low2, high2, price2, 7, 7, 39, Q2, mode)
        pv, ub, *_ = solve_exact(P2)
        check(pv == ub == val, '%s: exact optimum %s' % (mode, val))
    check(sum(Q2[s] * P2.g(s) for s in range(8)) == 26, 'benchmark 26')
    # replay the printed contract (voter 1 = bit 0; report {1} = 1, {2} = 2, {3} = 4, {1,3} = 5)
    z = (Fr(0),) * 3
    table = {0: [(Fr(1, 3), (5, 2, 0), z), (Fr(2, 3), (2, 2, 3), z)],
             1: [(Fr(1), (4, 2, 0), (Fr(1, 2), 0, 0))],
             2: [(Fr(2, 3), (2, 2, 3), z)],
             4: [(Fr(1, 2), (2, 2, 3), z), (Fr(1, 2), (4, 2, 1), z)],
             5: [(Fr(1), (4, 2, 0), (Fr(1, 2), 0, 0))]}
    P2 = Problem(3, 2, low2, high2, price2, 7, 7, 39, Q2, 'optional')
    Uagg = {(s, i): Fr(0) for s in range(8) for i in range(3)}
    Dagg = dict(Uagg)
    val = Fr(0)
    ok = True
    for s, rows in table.items():
        ok &= sum(m for m, _, _ in rows) <= 1
        for m, pp, e in rows:
            pp = tuple(Fr(x) for x in pp); e = tuple(Fr(x) for x in e)
            yes = tuple(i for i in range(3) if pp[i] >= P2.c(s, i))
            A = yes if len(yes) == 2 else yes[:3]
            ok &= len(yes) >= 2 and P2.feasible(s, A, pp, e)
            ok &= sum(pp) + sum(P2.price[i] * e[i] for i in range(3)) == 7
            W, Uv, Dv = P2.evaluate(s, A, pp, e)
            val += Q2[s] * m * W
            for i in range(3):
                Uagg[(s, i)] += m * Uv[i]
                Dagg[(s, i)] += m * Dv[i]
    margins = [Uagg[(s, i)] - Dagg[(s ^ (1 << i), i)] for s in range(8) for i in range(3)]
    check(ok, 'printed contract: every bill is 7, supporters certified, fee within escrow')
    check(min(margins) >= 0, 'printed contract: all 24 truth margins nonnegative')
    check(val == Fr(197, 12), 'printed contract: expected net gain 197/12')
    check(Uagg[(0, 0)] == 1 and Dagg[(1, 0)] == 1, 'at all lows voter one earns 1, equal to the gain from inflating')
    check(Fr(7) - 2 < 6, 'a full check on voter one (cost 2) leaves 5 < 6 for (4,2,0)')

    # ---------------------------------------------------------------- 3
    print('3. Recovering Theorem 8.2')
    P3 = Problem(4, 3, [1] * 4, [2] * 4, [1] * 4, 5, 5, 12, indep(4, Fr(9, 10)), 'none')
    pv, ub, *_ = solve_exact(P3)
    check(pv == ub == Fr(563, 625), 'identical voters, n=4, q=3, K=5, p=9/10: value 563/625 in the program of Theorem 8.4')

    return bool(not fails)


def part_theorem_8_7():
    """Theorem 8.7: a sharp majority guarantee for curved prices.

    Three voters, quota two, low losses (2,2,3), high losses (4,8,7), independent
    equal odds, G = 39, K = U = 7, checks only on high claims, fee
    F(e) = (e1/r)^2 + 4 e2^2 + e3^2 with 1/3 <= r <= 1.

    Checked here, with fractions, for r in a list of rational values:
     1. the contract of the table is feasible (bills, fee, certified supporters);
     2. all 24 truth margins: zero except voter one at report 1, margin 2r;
     3. its expected net gain equals 46/3 + 13r/6;
     4. the no-check maxima of the weighted contributions (certificate rows of
        the proof of Theorem 8.7) are (121/12, 26/5, 0, 0, 2/3, 0, 0, 0);
     5. the contributions C_1, C_5 of the contract at reports 1 and 5 and their sum
        with the no-check entries, 46/3 + 13r/6;
     6. the general-fee inequality after Theorem 8.7 for the two coefficient pairs;
     7. a grid search over check intensities (exact payments at each grid point)
        finds no branch whose weighted contribution exceeds the certificate entry
        (a numerical check of the continuous argument, not a proof);
     8. the condition 1 - F(e) <= 6 (r - e1) for the quadratic fee (symbolic).
    """

    n, q = 3, 2
    LOW = [Fr(2), Fr(2), Fr(3)]
    HIGH = [Fr(4), Fr(8), Fr(7)]
    K = U = Fr(7)
    G = Fr(39)
    fails = []


    def c(s, i):
        return HIGH[i] if s >> i & 1 else LOW[i]


    def g(s):
        return G - sum(c(s, i) for i in range(n))


    def fee(e, r):
        return (e[0] / r) ** 2 + 4 * e[1] ** 2 + e[2] ** 2


    def evaluate(s, A, p, e, r):
        W = g(s) - fee(e, r)
        Uv = [p[i] - c(s, i) for i in range(n)]
        Dv = []
        for i in range(n):
            b = p[i] - c(s ^ (1 << i), i)
            if i in A and len(A) == q:
                b = max(b, Fr(0))
            Dv.append((1 - e[i]) * b)
        return W, Uv, Dv


    def supporters(s, p):
        return tuple(i for i in range(n) if p[i] >= c(s, i))


    def contract(r):
        a = 2 * (1 - r) / 3
        L, H = (Fr(2), Fr(2), Fr(3)), (Fr(4), Fr(2), Fr(0))
        z = (Fr(0),) * 3
        er = (r, Fr(0), Fr(0))
        return {0: [(a, (Fr(5), Fr(2), Fr(0)), z), (1 - a, L, z)],
                1: [(Fr(1), H, er)], 5: [(Fr(1), H, er)],
                2: [(1 - a, L, z)],
                4: [(r, L, z), (1 - r, (Fr(4), Fr(2), Fr(1)), z)],
                3: [], 6: [], 7: []}


    def label(s, p):
        """Actual yes set if exactly q approve, else any q+1 approving voters."""
        S = supporters(s, p)
        assert len(S) >= q
        return S if len(S) == q else S[:q + 1]


    LAM = {0: (Fr(3, 8), 0, 0), 1: (0, 0, Fr(7, 20)), 2: (Fr(13, 24), Fr(13, 24), 0),
           3: (0, Fr(23, 96), 0), 4: (Fr(17, 24), 0, Fr(17, 24)), 5: (0, 0, Fr(9, 20)),
           6: (0, 0, 0), 7: (0, 0, 0)}
    LAM = {s: tuple(Fr(x) for x in v) for s, v in LAM.items()}


    def contribution(s, A, p, e, r):
        W, Uv, Dv = evaluate(s, A, p, e, r)
        v = W / 8
        for i in range(n):
            v += LAM[s][i] * Uv[i] - LAM[s ^ (1 << i)][i] * Dv[i]
        return v


    def p_vertices(s, A, cap):
        """Vertices of {p >= 0, p_i >= c_si on A, sum p <= cap}, split at kinks."""
        per = []
        for i in range(n):
            lo = c(s, i) if i in A else Fr(0)
            pts = [lo]
            if i in A and len(A) == q:
                kink = c(s ^ (1 << i), i)
                if lo < kink:
                    pts.append(kink)
            per.append(pts)
        out = set()
        for base in product(*per):
            tot = sum(base)
            if tot > cap:
                continue
            out.add(tuple(base))
            # one coordinate raised until the next breakpoint or the cap
            for i in range(n):
                nxt = [x for x in per[i] if x > base[i]]
                top = cap - (tot - base[i])
                for t in nxt + [top]:
                    if base[i] < t <= top:
                        pp = list(base); pp[i] = t
                        out.add(tuple(pp))
        return out


    def labels(s):
        out = []
        for b in (q, q + 1):
            for A in combinations(range(n), b):
                if sum(c(s, i) for i in A) <= K:
                    out.append(A)
        return out


    def best_at(s, e, r):
        F = fee(e, r)
        if F > U:
            return None
        best = None
        for A in labels(s):
            for p in p_vertices(s, A, K - F):
                v = contribution(s, A, p, e, r)
                if best is None or v > best:
                    best = v
        return best


    def check(cond, msg):
        print(('ok   ' if cond else 'FAIL ') + msg)
        if not cond:
            fails.append(msg)


    R_LIST = [Fr(1, 3), Fr(2, 5), Fr(1, 2), Fr(2, 3), Fr(3, 4), Fr(9, 10), Fr(1)]
    print('Theorem 8.7: contract and certificate')
    for r in R_LIST:
        C = contract(r)
        tot = Fr(0)
        Uagg = {(s, i): Fr(0) for s in range(8) for i in range(n)}
        Dagg = {(s, i): Fr(0) for s in range(8) for i in range(n)}
        ok = True
        for s in range(8):
            mass = sum(m for m, _, _ in C[s])
            ok &= mass <= 1
            for m, p, e in C[s]:
                F = fee(e, r)
                ok &= F <= U and sum(p) + F == K and min(p) >= 0
                A = label(s, p)
                W, Uv, Dv = evaluate(s, A, p, e, r)
                tot += Fr(1, 8) * m * W
                for i in range(n):
                    Uagg[(s, i)] += m * Uv[i]
                    Dagg[(s, i)] += m * Dv[i]
        check(ok, 'r=%s: every approved bill equals seven, fee within escrow' % r)
        margins = {(s, i): Uagg[(s, i)] - Dagg[(s ^ (1 << i), i)] for s in range(8) for i in range(n)}
        nonzero = {k: v for k, v in margins.items() if v != 0}
        check(all(v >= 0 for v in margins.values()) and nonzero == {(1, 0): 2 * r},
              'r=%s: 24 truth margins, only voter one at report 1 nonzero (=2r)' % r)
        check(tot == Fr(46, 3) + 13 * r / 6, 'r=%s: expected net gain %s = 46/3+13r/6' % (r, tot))

    print('no-check maxima of the weighted contributions')
    nocheck = [max([Fr(0)] + [v for v in [best_at(s, (Fr(0),) * 3, Fr(1, 2))] if v is not None]) for s in range(8)]
    print('   ', [str(x) for x in nocheck])
    check(nocheck == [Fr(121, 12), Fr(26, 5), 0, 0, Fr(2, 3), 0, 0, 0], 'no-check vector as printed')

    for r in R_LIST:
        C = contract(r)
        C1 = contribution(1, (0, 1), C[1][0][1], C[1][0][2], r)
        C5 = contribution(5, (0, 1), C[5][0][1], C[5][0][2], r)
        check(C1 == Fr(199, 40) + 3 * r / 4 and C5 == Fr(-47, 120) + 17 * r / 12,
              'r=%s: C1=%s, C5=%s as printed' % (r, C1, C5))
        check(C1 >= nocheck[1] and C5 >= nocheck[5], 'r=%s: C1, C5 dominate the no-check entries' % r)
        total = nocheck[0] + C1 + nocheck[2] + nocheck[3] + nocheck[4] + C5 + nocheck[6] + nocheck[7]
        check(total == Fr(46, 3) + 13 * r / 6, 'r=%s: certificate sum equals the contract value' % r)

    # 6. coefficients of the general-fee inequality
    for (a_s, b_s) in [(Fr(3, 8), Fr(0)), (Fr(17, 24), Fr(1, 10))]:
        check(6 * (Fr(1, 8) + b_s) - 2 * a_s <= 0, 'coefficient 6(1/8+b)-2a = %s <= 0' % (6 * (Fr(1, 8) + b_s) - 2 * a_s))
    # the p3 marginal bounds b_s
    check(max(Fr(0), LAM[1][2] - LAM[5][2]) == 0 and max(Fr(0), LAM[5][2] - LAM[1][2]) == Fr(1, 10),
          'marginal value of the third payment at reports 1 and 5 (no third check): 0 and 1/10')

    # 7. grid search over intensities
    print('grid search over check intensities (numerical evidence for the continuous bound)')
    for r in [Fr(1, 3), Fr(1, 2), Fr(1)]:
        worst = Fr(-10 ** 9)
        C = contract(r)
        entries = list(nocheck)
        entries[1] = contribution(1, (0, 1), C[1][0][1], C[1][0][2], r)
        entries[5] = contribution(5, (0, 1), C[5][0][1], C[5][0][2], r)
        for s in range(8):
            hs = [i for i in range(n) if s >> i & 1]
            N = {1: 60, 2: 24, 3: 10}.get(len(hs), 1)
            grids = [[Fr(j, N) for j in range(N + 1)] if (s >> i & 1) else [Fr(0)] for i in range(n)]
            for e in product(*grids):
                v = best_at(s, e, r)
                if v is not None:
                    worst = max(worst, v - entries[s])
        check(worst <= 0, 'r=%s: no grid branch exceeds its certificate entry (max excess %s)' % (r, worst))

    # 8. the condition on the quadratic fee
    E1, E2, E3, Rs = sp.symbols('e1 e2 e3 r', nonnegative=True)
    expr = sp.factor(1 - (E1 / Rs) ** 2)
    check(sp.simplify(expr - (Rs - E1) * (Rs + E1) / Rs ** 2) == 0, '1-(e1/r)^2 = (r-e1)(r+e1)/r^2')
    # for e1 <= r and r >= 1/3: (r+e1)/r^2 <= 2/r <= 6
    for r in R_LIST:
        ok = all((1 - fee((e1, e2, e3), r)) <= 6 * (r - e1)
                 for e1 in [Fr(j, 30) for j in range(31)] for e2 in [Fr(0), Fr(1, 4), Fr(1, 2)]
                 for e3 in [Fr(0), Fr(1, 2), Fr(1)] if fee((e1, e2, e3), r) <= 1)
        check(ok, 'r=%s: 1-F(e) <= 6(r-e1) whenever F(e) <= 1 (grid)' % r)

    print('values at r=1/2 and r=1/3:', Fr(46, 3) + Fr(13, 12), Fr(46, 3) + Fr(13, 18))
    check(Fr(46, 3) + Fr(13, 12) == Fr(197, 12) and Fr(46, 3) + Fr(13, 18) == Fr(289, 18), '197/12 and 289/18')
    check(Fr(289, 18) > Fr(1037, 66), '289/18 > 1037/66')
    check(fee((Fr(1), 0, 0), Fr(1, 3)) == 9, 'full check of voter one at r=1/3 costs 9')
    return bool(not fails)


PARTS = [
    ('Theorem 8.2, Corollary 8.3 and examples', part_theorem_8_2),
    ('Corollary 8.3, interval update', part_interval_projection),
    ('Examples of Theorems 8.4 and 8.5', part_theorems_8_4_8_5),
    ('Theorem 8.7', part_theorem_8_7),
]


def main():
    results = []
    for title, part in PARTS:
        print()
        print("=== " + title)
        good = bool(part())
        print("part %s: %s" % ("PASS" if good else "FAIL", title))
        results.append(good)
    print()
    print("RESULT: PASS" if all(results) else "RESULT: FAIL")


if __name__ == "__main__":
    main()
