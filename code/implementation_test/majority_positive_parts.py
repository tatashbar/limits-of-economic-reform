"""Section 3, "Why the distinction matters": replacing every deviation payoff in
(3) by its positive part gives a wrong (too strict) test under majority rule.
Exact LP values for 2-of-3 majority, losses 1 or 2, benefit 9, p = 1/2, no
checks: the correct test (2)-(3) and the all-positive-parts variant differ,
and the mechanism attaining the larger value is verified by brute force
(true implementability), so the stricter test rejects implementable rules.
"""
from fractions import Fraction as F
from itertools import combinations, product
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




def all_sets(N):
    return [frozenset(c) for k in range(len(N) + 1) for c in combinations(N, k)]


class Env:
    def __init__(self, n_inf, public_loss, rule, low, high, K, a):
        self.n = n_inf                      # informed voters 0..n-1
        self.pub = public_loss              # list of known losses of public voters
        self.N = list(range(n_inf + len(public_loss)))
        self.rule = rule                    # function frozenset -> bool (monotone)
        self.V = [A for A in all_sets(self.N) if rule(A)]
        self.low, self.high, self.K, self.a = low, high, F(K), F(a)
        self.profiles = list(product((0, 1), repeat=n_inf))  # 1 = high

    def cost(self, th, i):
        if i < self.n:
            return self.high[i] if th[i] else self.low[i]
        return self.pub[i - self.n]

    def passprob(self, true_t, rep_t):
        # probability that a claim passes the test
        if true_t == rep_t:
            return F(1)
        return self.a if (true_t == 0 and rep_t == 1) else F(1)  # deflation always passes

    def D(self, A):
        return {i for i in A if not self.rule(A - {i})}


def labelled_moments(env, mech):
    """mech[th] = list of (prob, offer-vector).  Label each passing offer by
    its sincere yes set under th."""
    m, y = {}, {}
    for th in env.profiles:
        for pr, t in mech[th]:
            A = frozenset(i for i in env.N if t[i] >= env.cost(th, i))
            if env.rule(A):
                m[(th, A)] = m.get((th, A), 0) + pr
                for i in env.N:
                    y[(th, A, i)] = y.get((th, A, i), 0) + pr * t[i]
    return m, y


def truthful_payoff(env, mech, th, i):
    c = env.cost(th, i)
    tot = F(0)
    for pr, t in mech[th]:
        A = frozenset(j for j in env.N if t[j] >= env.cost(th, j))
        if env.rule(A):
            tot += pr * (t[i] - c)
    return tot


def best_dev_payoff(env, mech, th, i, r):
    """Report r_i (other type), others truthful & sincere, deviator ballots
    optimally at every offer.  Returns payoff conditional on passing the test."""
    thp = tuple(r if j == i else th[j] for j in range(env.n))
    c = env.cost(th, i)            # true loss
    tot = F(0)
    for pr, t in mech[thp]:
        others = frozenset(j for j in env.N if j != i and t[j] >= env.cost(thp, j))
        opts = [F(0) if not env.rule(others) else t[i] - c]          # vote no
        opts.append(t[i] - c if env.rule(others | {i}) else F(0))     # vote yes
        tot += pr * max(opts)
    return tot


def rhs3(env, m, y, th, i, r):
    thp = tuple(r if j == i else th[j] for j in range(env.n))
    c = env.cost(th, i)
    tot = F(0)
    for A in env.V:
        mm = m.get((thp, A), 0)
        if mm == 0 and y.get((thp, A, i), 0) == 0:
            continue
        u = y.get((thp, A, i), 0) - c * mm
        tot += max(u, 0) if i in env.D(A) else u
    return tot


def lhs3(env, m, y, th, i):
    c = env.cost(th, i)
    return sum(y.get((th, A, i), 0) - c * m.get((th, A), 0) for A in env.V)


def random_mech(env, rng):
    mech = {}
    for th in env.profiles:
        k = rng.randint(1, 3)
        ws = [rng.randint(0, 4) for _ in range(k)]
        tot = sum(ws) + rng.randint(0, 3)
        if tot == 0:
            tot = 1
        lot = []
        for w in ws:
            # random offer with sum <= K, often near the losses
            t = []
            for j in env.N:
                base = env.cost(th, j)
                t.append(max(F(0), F(base) + F(rng.randint(-4, 4), 4)))
            s = sum(t)
            if s > env.K:
                t = [v * env.K / s for v in t]
            lot.append((F(w, tot), t))
        mech[th] = lot
    return mech


def part_A(env, rng, trials):
    bad = 0
    for _ in range(trials):
        mech = random_mech(env, rng)
        m, y = labelled_moments(env, mech)
        for th in env.profiles:
            for i in range(env.n):
                if truthful_payoff(env, mech, th, i) != lhs3(env, m, y, th, i):
                    bad += 1
                r = 1 - th[i]
                if best_dev_payoff(env, mech, th, i, r) < rhs3(env, m, y, th, i, r):
                    bad += 1
    return bad


def build_lp(env, weights):
    """Variables m_{th,A}, y_{th,A,i}, z_{th',A,i} (positive parts)."""
    idx = {}

    def v(key):
        if key not in idx:
            idx[key] = len(idx)
        return idx[key]
    rows = []
    for th in env.profiles:
        rows.append(({v(('m', th, A)): 1 for A in env.V}, '<=', 1))
        for A in env.V:
            bud = {v(('y', th, A, i)): 1 for i in env.N}
            bud[v(('m', th, A))] = -env.K
            rows.append((bud, '<=', 0))
            for i in A:
                rows.append(({v(('y', th, A, i)): 1, v(('m', th, A)): -env.cost(th, i)}, '>=', 0))
    for th in env.profiles:
        for i in range(env.n):
            r = 1 - th[i]
            a = env.passprob(th[i], r)
            thp = tuple(r if j == i else th[j] for j in range(env.n))
            c = env.cost(th, i)
            row = {}
            for A in env.V:
                row[v(('y', th, A, i))] = row.get(v(('y', th, A, i)), 0) + 1
                row[v(('m', th, A))] = row.get(v(('m', th, A)), 0) - c
            for A in env.V:
                if i in env.D(A) or getattr(env, 'allpos', False):
                    zk = v(('z', thp, A, i, c))
                    rows.append(({zk: 1, v(('y', thp, A, i)): -1, v(('m', thp, A)): c}, '>=', 0))
                    row[zk] = row.get(zk, 0) - a
                else:
                    row[v(('y', thp, A, i))] = row.get(v(('y', thp, A, i)), 0) - a
                    row[v(('m', thp, A))] = row.get(v(('m', thp, A)), 0) + a * c
            rows.append((row, '>=', 0))
    obj = {v(('m', th, A)): weights[th] for th in env.profiles for A in env.V}
    return idx, rows, obj


def part_B(env, rng, trials, fixed_weights=None):
    bad = 0
    vals = []
    for _ in range(trials):
        weights = fixed_weights or {th: F(rng.randint(1, 9)) for th in env.profiles}
        idx, rows, obj = build_lp(env, weights)
        st, val, sol = lp_max(len(idx), obj, rows)
        assert st == 'optimal'
        vals.append(val)
        # build mechanism of the proof
        mech = {}
        xs = {}
        for th in env.profiles:
            lot = []
            for A in env.V:
                mm = sol[idx[('m', th, A)]]
                if mm > 0:
                    lot.append((mm, [sol[idx[('y', th, A, i)]] / mm for i in env.N]))
            mech[th] = lot
            xs[th] = sum(sol[idx[('m', th, A)]] for A in env.V)
        for th in env.profiles:
            # budget and passage
            for pr, t in mech[th]:
                if sum(t) > env.K or min(t) < 0:
                    bad += 1
            passp = sum(pr for pr, t in mech[th]
                        if env.rule(frozenset(j for j in env.N if t[j] >= env.cost(th, j))))
            if passp != xs[th]:
                bad += 1
            for i in range(env.n):
                tru = truthful_payoff(env, mech, th, i)
                r = 1 - th[i]
                dev = env.passprob(th[i], r) * best_dev_payoff(env, mech, th, i, r)
                if dev > tru:
                    bad += 1
                # ballot deviation after a truthful report cannot help (sincere is weakly dominant)
                c = env.cost(th, i)
                alt = F(0)
                for pr, t in mech[th]:
                    others = frozenset(j for j in env.N if j != i and t[j] >= env.cost(th, j))
                    opts = [F(0) if not env.rule(others) else t[i] - c,
                            t[i] - c if env.rule(others | {i}) else F(0)]
                    alt += pr * max(opts)
                if alt > tru:
                    bad += 1
    return bad, vals


def main():
    ok = True
    maj = lambda A: len(A) >= 2
    rng = random.Random(7)
    for K in (F(3), F(4)):
        env = Env(3, [], maj, [F(1)] * 3, [F(2)] * 3, K, F(1))
        w = {th: F(1, 8) * (9 - 3 - sum(th)) for th in env.profiles}
        idx, rows, obj = build_lp(env, w)
        st, v1, sol = lp_max(len(idx), obj, rows)
        env.allpos = True
        idx2, rows2, obj2 = build_lp(env, w)
        st2, v2, sol2 = lp_max(len(idx2), obj2, rows2)
        env.allpos = False
        print(f"2-of-3 majority, K={K}, no checks: value with test (3) = {v1}; with positive parts everywhere = {v2}")
        ok &= v1 > v2
    # brute-force confirmation that the larger value is implementable
    env = Env(3, [], maj, [F(1)] * 3, [F(2)] * 3, F(3), F(1))
    w = {th: F(1, 8) * (9 - 3 - sum(th)) for th in env.profiles}
    bad, vals = part_B(env, rng, 1, fixed_weights=w)
    print(f"brute force: the mechanism built from the optimum of test (3) at K=3 (value {vals[0]}) is budget-feasible,"
          f" passes with the stated probabilities and has no profitable report or ballot deviation:", "OK" if bad == 0 else "FAIL")
    ok &= bad == 0
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
