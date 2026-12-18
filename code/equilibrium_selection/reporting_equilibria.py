"""Section 9, which reporting equilibria the rules admit: Theorems 9.1 to 9.5 and the two-voter examples.

1. Binary losses: for two voters every mixed Bayesian reporting equilibrium is enumerated exactly (support
   enumeration, exact polytope vertices) for the constructions of Theorems 9.1, 9.2 and 9.3 and the two-voter rules;
   for three voters iterated strict dominance against every pure strategy map; C(b,k)/C(n,k) by drawing b names;
   the example in which tests on and no premium give a worse equilibrium (fractions).
2. Theorem 9.4 and the two-voter example with countably many messages: every ex post inequality of the proof over
   finite message sets, the constants of the example, and all equilibria of finite truncations (fractions).
3. Theorem 9.5: the extra lottery branch on random rational profiles (fractions), the two-voter cutoff and share,
   strict coverage on a grid (floating point), and the blocking claim when T < n - 1.
Standard library. About 35 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/equilibrium_selection/reporting_equilibria.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
from itertools import product, combinations
from math import comb
import random


def part_binary_equilibria():
    """Exact checks of Section 9 (binary losses): Theorems 9.1-9.3, the two-voter
    examples and the direct-claim nonattainment argument.

    Model: n private veto holders, loss l (low) or l+d (high).  A low
    type that claims high passes its test with probability a; every other claim
    passes.  One failed test cancels.  The rule maps the claims (after tests) to a
    lottery over offer vectors or cancellation.  Ballots are sincere: approve iff
    offer >= cost (ties in favour) or offer > cost (strict ballots).  Equilibrium
    notion: Bayesian Nash equilibrium of the reporting stage, mixed strategies,
    with these sincere ballots fixed ("Bayesian reporting equilibrium").

    For two voters every Bayesian reporting equilibrium is enumerated exactly
    (support enumeration; the equilibrium set of a support pair is a product of two
    polytopes, whose vertices are found exactly), and the worst and best welfare
    shares over ALL equilibria are reported.  For three voters the program checks
    iterated strict dominance of truth against every pure strategy map of the
    others (this rules out every mixed equilibrium other than truth), or verifies
    that a stated bad profile is an equilibrium, and lists all pure equilibria.

    All arithmetic uses fractions.Fraction.
    """

    FAIL = []


    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            FAIL.append(msg)


    # ----------------------------------------------------------------- algebra
    def rref_param(A, b, m):
        """Solutions of A x = b (x in Q^m) as x0 + N y.  Returns (x0, N) or None."""
        rows = [list(A[i]) + [b[i]] for i in range(len(A))]
        piv = []
        r = 0
        for c in range(m):
            p = None
            for i in range(r, len(rows)):
                if rows[i][c] != 0:
                    p = i
                    break
            if p is None:
                continue
            rows[r], rows[p] = rows[p], rows[r]
            pv = rows[r][c]
            rows[r] = [v / pv for v in rows[r]]
            for i in range(len(rows)):
                if i != r and rows[i][c] != 0:
                    f = rows[i][c]
                    rows[i] = [vi - f * vr for vi, vr in zip(rows[i], rows[r])]
            piv.append(c)
            r += 1
        for i in range(r, len(rows)):
            if rows[i][m] != 0:
                return None
        free = [c for c in range(m) if c not in piv]
        x0 = [F(0)] * m
        for i, c in enumerate(piv):
            x0[c] = rows[i][m]
        N = []
        for f in free:
            v = [F(0)] * m
            v[f] = F(1)
            for i, c in enumerate(piv):
                v[c] = -rows[i][f]
            N.append(v)
        return x0, N


    def solve_square(A, b):
        q = len(A)
        res = rref_param(A, b, q)
        if res is None or res[1]:
            return None
        return res[0]


    def vertices(m, Aeq, beq, Ain, bin_):
        """Vertices of {x : Aeq x = beq, Ain x <= bin}."""
        res = rref_param(Aeq, beq, m)
        if res is None:
            return []
        x0, N = res
        q = len(N)
        G = [[sum(row[k] * N[j][k] for k in range(m)) for j in range(q)] for row in Ain]
        h = [bin_[i] - sum(Ain[i][k] * x0[k] for k in range(m)) for i in range(len(Ain))]
        pts = []
        if q == 0:
            cands = [[]]
        else:
            cands = []
            for J in combinations(range(len(G)), q):
                y = solve_square([G[j] for j in J], [h[j] for j in J])
                if y is not None:
                    cands.append(y)
        seen = set()
        for y in cands:
            if all(sum(G[i][j] * y[j] for j in range(q)) <= h[i] for i in range(len(G))):
                x = tuple(x0[k] + sum(N[j][k] * y[j] for j in range(q)) for k in range(m))
                if x not in seen:
                    seen.add(x)
                    pts.append(x)
        return pts


    # ----------------------------------------------------------------- game
    class Game:
        """msgs: list of messages; claim(m) in {'L','H'}; mech(mprofile) -> list of
        (prob, offers or None).  Costs: low l, high l+d."""

        def __init__(self, n, l, d, b, a, G, msgs, claim, mech, strict=False):
            self.n, self.l, self.d, self.b, self.a, self.G = n, F(l), F(d), F(b), F(a), F(G)
            self.K = n * self.l + self.b * self.d
            self.msgs, self.claim, self.mech, self.strict = msgs, claim, mech, strict
            self.cache = {}

        def cost(self, t):
            return self.l + self.d * t

        def gain(self, th):
            return self.G - sum(self.cost(t) for t in th)

        def outcome(self, th, mp):
            key = (th, mp)
            if key in self.cache:
                return self.cache[key]
            n = self.n
            f = sum(1 for i in range(n) if th[i] == 0 and self.claim(mp[i]) == 'H')
            pp = self.a ** f
            u = [F(0)] * n
            w = F(0)
            if pp != 0:
                for pr, off in self.mech(mp):
                    if off is None or pr == 0:
                        continue
                    assert sum(off) <= self.K, ("bill above K", mp, off)
                    assert all(o >= 0 for o in off)
                    c = [self.cost(t) for t in th]
                    ok = all((off[i] > c[i]) if self.strict else (off[i] >= c[i]) for i in range(n))
                    if ok:
                        for i in range(n):
                            u[i] += pp * pr * (off[i] - c[i])
                        w += pp * pr * self.gain(th)
            self.cache[key] = (u, w)
            return u, w


    def bern_prior(n, p):
        p = F(p)
        return {th: p ** sum(th) * (1 - p) ** (n - sum(th)) for th in product((0, 1), repeat=n)}


    def first_best(g, P):
        return sum(P[th] * max(F(0), g.gain(th)) for th in P)


    def R_layers(n, p, gk, v, kmax=None):
        p = F(p)
        ks = range(n + 1) if kmax is None else range(kmax + 1)
        B = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        return sum(B[k] * gk[k] * v[k] for k in ks) / sum(B[k] * gk[k] for k in ks)


    def Xrec(n, b, a, strict=False):
        b, a = F(b), F(a)
        X = [F(1) if ((0 < b) if strict else (0 <= b)) else F(0)]
        for k in range(n):
            okk = (k + 1 < b) if strict else (k + 1 <= b)
            if not okk:
                X.append(F(0))
            elif a == 0:
                X.append(X[k])
            else:
                X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
        return X


    # ---------------------------------------------------- equilibria, two voters
    def all_bne_two(g, P):
        """All Bayesian reporting equilibria of a two-voter game (exact).
        Returns list of (sigma1, sigma2, welfare)."""
        M = list(range(len(g.msgs)))
        marg = [{t: sum(P[th] for th in P if th[i] == t) for t in (0, 1)} for i in range(2)]
        sup_types = [[t for t in (0, 1) if marg[i][t] > 0] for i in range(2)]
        subsets = [S for r in range(1, len(M) + 1) for S in combinations(M, r)]

        def U(i, ti, mi, tj, mj):
            th = (ti, tj) if i == 0 else (tj, ti)
            mp = (g.msgs[mi], g.msgs[mj]) if i == 0 else (g.msgs[mj], g.msgs[mi])
            return g.outcome(th, mp)[0][i]

        def joint(i, ti, tj):
            return P[(ti, tj)] if i == 0 else P[(tj, ti)]

        def polytope(j, Sj, Si):
            """sigma_j (voter j) on support Sj (dict type->subset) such that voter
            i=1-j's supports Si (dict type->subset) are best replies."""
            i = 1 - j
            var = [(t, m) for t in sup_types[j] for m in Sj[t]]
            idx = {v: k for k, v in enumerate(var)}
            mdim = len(var)
            Aeq, beq, Ain, bin_ = [], [], [], []
            for t in sup_types[j]:
                row = [F(0)] * mdim
                for m in Sj[t]:
                    row[idx[(t, m)]] = F(1)
                Aeq.append(row)
                beq.append(F(1))
            for k in range(mdim):
                row = [F(0)] * mdim
                row[k] = F(-1)
                Ain.append(row)
                bin_.append(F(0))
            for ti in sup_types[i]:
                def coeff(mi):
                    row = [F(0)] * mdim
                    for (tj, mj), k in idx.items():
                        row[k] += joint(i, ti, tj) * U(i, ti, mi, tj, mj)
                    return row
                S = Si[ti]
                base = coeff(S[0])
                for mi in S[1:]:
                    r = coeff(mi)
                    Aeq.append([x - y for x, y in zip(r, base)])
                    beq.append(F(0))
                for mi in M:
                    if mi not in S:
                        r = coeff(mi)
                        Ain.append([x - y for x, y in zip(r, base)])
                        bin_.append(F(0))
            pts = vertices(mdim, Aeq, beq, Ain, bin_)
            out = []
            for x in pts:
                s = {t: [F(0)] * len(M) for t in (0, 1)}
                for (t, m), k in idx.items():
                    s[t][m] = x[k]
                for t in (0, 1):
                    if t not in sup_types[j]:
                        s[t][0] = F(1)
                out.append(s)
            return out

        def supp_dicts(j):
            lists = [subsets if t in sup_types[j] else [(0,)] for t in (0, 1)]
            for a0, a1 in product(*lists):
                yield {0: a0, 1: a1}

        S1s = list(supp_dicts(0))
        S2s = list(supp_dicts(1))
        P1 = {}
        P2 = {}
        for s1 in S1s:
            for s2 in S2s:
                P1[(id(s1), id(s2))] = polytope(0, s1, s2)
                P2[(id(s2), id(s1))] = polytope(1, s2, s1)
        eqs = []
        for s1 in S1s:
            for s2 in S2s:
                V1 = P1[(id(s1), id(s2))]
                V2 = P2[(id(s2), id(s1))]
                for v1 in V1:
                    for v2 in V2:
                        W = F(0)
                        for th in P:
                            if P[th] == 0:
                                continue
                            for m1 in M:
                                for m2 in M:
                                    pr = v1[th[0]][m1] * v2[th[1]][m2]
                                    if pr:
                                        W += P[th] * pr * g.outcome(th, (g.msgs[m1], g.msgs[m2]))[1]
                        eqs.append((v1, v2, W))
        return eqs


    def report_two(g, P, label):
        fb = first_best(g, P)
        eqs = all_bne_two(g, P)
        ws = [W / fb for _, _, W in eqs]
        lo, hi = min(ws), max(ws)
        print(f"  [{label}] equilibrium vertices found: {len(eqs)}; worst share {lo} ; best share {hi}")
        return lo, hi, eqs


    # ----------------------------------------------- n voters: dominance tools
    def exp_payoff(g, P, i, ti, mi, maps):
        """Unnormalised expected payoff of voter i of type ti sending mi when the
        others use pure maps (maps[j] = (msg if low, msg if high))."""
        tot = F(0)
        for th, pr in P.items():
            if th[i] != ti or pr == 0:
                continue
            mp = tuple(mi if j == i else maps[j][th[j]] for j in range(g.n))
            tot += pr * g.outcome(th, mp)[0][i]
        return tot


    def truth_msg(g, t):
        return g.msgs[0] if t == 0 else g.msgs[1]  # convention: msgs[0]=L, msgs[1]=H


    def iterated_truth_dominance(g, P):
        """Iterated strict dominance of the truthful message against every pure
        map profile of the others.  Returns True if every supported type is forced
        to the truth (then truth is the only Bayesian reporting equilibrium,
        mixed strategies included)."""
        n = g.n
        marg = [{t: sum(P[th] for th in P if th[i] == t) for t in (0, 1)} for i in range(n)]
        fixed = {(i, t): False for i in range(n) for t in (0, 1)}
        changed = True
        while changed:
            changed = False
            for i in range(n):
                for t in (0, 1):
                    if fixed[(i, t)] or marg[i][t] == 0:
                        continue
                    allowed = []
                    for j in range(n):
                        opts = []
                        for mL in g.msgs:
                            for mH in g.msgs:
                                if fixed[(j, 0)] and mL != truth_msg(g, 0):
                                    continue
                                if fixed[(j, 1)] and mH != truth_msg(g, 1):
                                    continue
                                opts.append((mL, mH))
                        allowed.append(opts)
                    strict = True
                    for prof in product(*[allowed[j] if j != i else [None] for j in range(n)]):
                        tv = exp_payoff(g, P, i, t, truth_msg(g, t), prof)
                        for m in g.msgs:
                            if m == truth_msg(g, t):
                                continue
                            if not exp_payoff(g, P, i, t, m, prof) < tv:
                                strict = False
                                break
                        if not strict:
                            break
                    if strict:
                        fixed[(i, t)] = True
                        changed = True
        return all(fixed[(i, t)] or marg[i][t] == 0 for i in range(n) for t in (0, 1))


    def is_pure_bne(g, P, maps):
        n = g.n
        for i in range(n):
            for t in (0, 1):
                if sum(P[th] for th in P if th[i] == t) == 0:
                    continue
                cur = exp_payoff(g, P, i, t, maps[i][t], maps)
                for m in g.msgs:
                    if exp_payoff(g, P, i, t, m, maps) > cur:
                        return False
        return True


    def welfare_pure(g, P, maps):
        W = F(0)
        for th, pr in P.items():
            mp = tuple(maps[j][th[j]] for j in range(g.n))
            W += pr * g.outcome(th, mp)[1]
        return W / first_best(g, P)


    def expost_truth(g):
        """Truth is an ex post equilibrium on the whole domain (all type profiles)."""
        n = g.n
        for th in product((0, 1), repeat=n):
            tm = tuple(truth_msg(g, t) for t in th)
            u0 = g.outcome(th, tm)[0]
            for i in range(n):
                for m in g.msgs:
                    mp = tuple(m if j == i else tm[j] for j in range(n))
                    if g.outcome(th, mp)[0][i] > u0[i]:
                        return False
        return True


    def all_pure_bne(g, P):
        res = []
        for maps in product(product(g.msgs, repeat=2), repeat=g.n):
            if is_pure_bne(g, P, maps):
                res.append((maps, welfare_pure(g, P, maps)))
        return res


    # ------------------------------------------------------------ mechanisms
    def ident(m):
        return m


    def mech_thm91(n, l, d, b, a, eta, eps, tau, strict=False):
        """Construction in the proof of Theorem 9.1 (1<b<n); with strict=True and
        the Y recursion it is the construction used for Theorem 9.2."""
        l, d, b, a, eta, eps, tau = map(F, (l, d, b, a, eta, eps, tau))
        X = Xrec(n, b, a, strict)
        x = [(1 - eta) ** k * X[k] for k in range(n + 1)] + [F(0)]
        act = (lambda k: k < b)
        e = [eps if act(k) else F(0) for k in range(n + 2)]
        c = [None] * (n + 1)
        for k in range(n + 1):
            if x[k] > 0:
                c[k] = a * (d + e[k + 1]) * x[k + 1] / x[k] + e[k]
        subsets = {}
        for i in range(n):
            others = [j for j in range(n) if j != i]
            subsets[i] = [set(T) for r in range(n) for T in combinations(others, r) if r < b]

        def mech(mp):
            k = sum(1 for m in mp if m == 'H')
            out = []
            if x[k] > 0:
                off = tuple(l + d + e[k] if m == 'H' else l + c[k] for m in mp)
                out.append(((1 - eta) * x[k], off))
            for i in range(n):
                Ts = subsets[i]
                for T in Ts:
                    base = (eta / n) / len(Ts)
                    others = [l + d * (1 if j in T else 0) + eps for j in range(n)]
                    if mp[i] == 'L':
                        off = list(others)
                        off[i] = l + eps
                        out.append((base, tuple(off)))
                    elif len(T) + 1 < b:
                        off = list(others)
                        off[i] = l + d + eps
                        out.append((base * tau, tuple(off)))
            return out
        return mech, X, c


    def mech_thm32(n, l, d, b, a):
        """Selected-truth optimum of Theorem 3.2: propose X_k, pay highs h, lows l+a d X_{k+1}/X_k."""
        l, d = F(l), F(d)
        X = Xrec(n, b, a) + [F(0)]

        def mech(mp):
            k = sum(1 for m in mp if m == 'H')
            if X[k] == 0:
                return []
            return [(X[k], tuple(l + d if m == 'H' else l + F(a) * d * X[k + 1] / X[k] for m in mp))]
        return mech


    def mech_draw_names(n, l, d, b):
        """Integer b: fund b uniformly drawn names at high cost (claims ignored)."""
        l, d = F(l), F(d)
        sets = list(combinations(range(n), int(b)))

        def mech(mp):
            return [(F(1, len(sets)), tuple(l + d if i in T else l for i in range(n))) for T in sets]
        return mech


    # ---------------------------------------------------------------- tests
    def main():
        print("Section 9, binary losses: exact equilibrium checks")

        # ---------------- Theorem 9.1, construction for 1<b<n, two voters
        print("\nTheorem 9.1, construction for 1<b<n (n=2): every equilibrium is truthful")
        for (b, a) in [(F(3, 2), F(1)), (F(3, 2), F(1, 2)), (F(5, 4), F(9, 10)), (F(7, 4), F(1, 3))]:
            n, l, d, G = 2, 1, 1, 6
            eta, eps = F(1, 10), F(1, 100)
            tau = eps / (d + eps) / 2
            mech, X, c = mech_thm91(n, l, d, b, a, eta, eps, tau)
            g = Game(n, l, d, b, a, G, ['L', 'H'], ident, mech)
            check(all(ck is None or ck < d for ck in c), f"b={b}, a={a}: low premia c_k={c} below d")
            check(expost_truth(g), f"b={b}, a={a}: truth is an ex post equilibrium")
            for p in [F(1, 2), F(1, 4)]:
                P = bern_prior(n, p)
                lo, hi, _ = report_two(g, P, f"b={b},a={a},p={p}")
                gk = [g.gain((1,) * k + (0,) * (n - k)) for k in range(n + 1)]
                target = R_layers(n, p, gk, X)
                check(lo == hi, "unique equilibrium outcome (worst = best)")
                check(lo >= (1 - eta) ** (n + 1) * target and lo <= target,
                      f"worst share {float(lo):.6f} in [(1-eta)^(n+1) R_Q(X), R_Q(X)={float(target):.6f}]")
            # a prior in the odds class without full support: P(HH)=0
            p = F(1, 3)
            P = {(0, 0): F(1, 2), (1, 0): F(1, 4), (0, 1): F(1, 4), (1, 1): F(0)}
            assert all((1 - p) * P[(1, t)] <= p * P[(0, t)] and (1 - p) * P[(t, 1)] <= p * P[(t, 0)] for t in (0, 1))
            P = {(0, 0): F(2, 3), (1, 0): F(1, 6), (0, 1): F(1, 6), (1, 1): F(0)}
            lo, hi, _ = report_two(g, P, f"b={b},a={a},prior without HH")
            check(lo == hi, "unique equilibrium outcome at a prior without full support")
            # shrinking eta drives the worst share to R_Q(X)
        n, l, d, G, b, a = 2, 1, 1, 6, F(3, 2), F(1)
        P = bern_prior(2, F(1, 2))
        vals = []
        for eta in [F(1, 10), F(1, 100), F(1, 1000)]:
            eps = eta / 10
            mech, X, c = mech_thm91(n, l, d, b, a, eta, eps, eps / (d + eps) / 2)
            g = Game(n, l, d, b, a, G, ['L', 'H'], ident, mech)
            vals.append(all_bne_two(g, P)[0][2] / first_best(g, P))
        print("  worst shares as eta falls:", [float(v) for v in vals], " target 17/24 =", float(F(17, 24)))
        check(vals[0] < vals[1] < vals[2] < F(17, 24) and F(17, 24) - vals[2] < F(1, 100),
              "worst shares increase to R_Q(X)=17/24 at b=3/2, a=1, p=1/2")

        # three voters: iterated strict dominance
        print("\nTheorem 9.1 construction, three voters: truth strictly dominant (unique equilibrium)")
        for (b, a) in [(F(3, 2), F(1, 2)), (F(2), F(1)), (F(5, 2), F(2, 3)), (F(2), F(1, 3))]:
            n, l, d, G = 3, 1, 1, 9
            eta, eps = F(1, 10), F(1, 200)
            tau = eps / (d + eps) / 2
            mech, X, c = mech_thm91(n, l, d, b, a, eta, eps, tau)
            g = Game(n, l, d, b, a, G, ['L', 'H'], ident, mech)
            check(expost_truth(g), f"b={b}, a={a}: truth ex post")
            for P in [bern_prior(3, F(1, 2)), bern_prior(3, F(1, 5))]:
                check(iterated_truth_dominance(g, P), f"b={b}, a={a}: truth strictly dominant for every supported type")
            pure = all_pure_bne(g, bern_prior(3, F(1, 2)))
            check(len(pure) == 1, f"b={b}, a={a}: exactly one pure equilibrium (truth)")

        # ---------------- Theorem 9.1 at b=1: pooling
        print("\nTheorem 9.1, exceptional budget b=1")
        n, l, d, G = 2, 1, 1, 6
        P = bern_prior(2, F(1, 2))
        # the two-voter example rule at b = 1: a=1/2, increments (1/2,1/2), (1,0), cancel
        def mech_ex(mp):
            k = sum(1 for m in mp if m == 'H')
            if k == 0:
                return [(F(1), (F(3, 2), F(3, 2)))]
            if k == 1:
                return [(F(1), tuple(F(2) if m == 'H' else F(1) for m in mp))]
            return []
        g = Game(2, 1, 1, 1, F(1, 2), 6, ['L', 'H'], ident, mech_ex)
        check(expost_truth(g), "two-voter example rule (b=1, a=1/2): truth is ex post")
        W = welfare_pure(g, P, (('L', 'H'), ('L', 'H')))
        check(W == F(5, 6), f"two-voter example rule: selected (truthful) share = {W} = 5/6")
        check(is_pure_bne(g, P, (('L', 'L'), ('L', 'L'))), "two-voter example rule: pooling on the low claim is an equilibrium")
        lo, hi, _ = report_two(g, P, "two-voter example rule")
        check(lo == 0 and hi == F(5, 6),
              "two-voter example rule: best share 5/6; its own worst equilibrium (all claim high) gives 0 (text claims only 5/6 for selected truth)")
        # the name-drawing rule with tests off
        g = Game(2, 1, 1, 1, 1, 6, ['L', 'H'], ident, mech_draw_names(2, 1, 1, 1))
        lo, hi, _ = report_two(g, P, "draw one name, tests off")
        check(lo == hi == F(7, 12), "draw-one-name rule: every equilibrium gives 7/12")
        gk = [F(4), F(3), F(2)]
        check(R_layers(2, F(1, 2), gk, [1, F(1, 2), 0]) == F(7, 12), "R_Q(1,1/n,0) = 7/12 (Theorem 9.1 exception)")
        check(F(4 + 6 * 1, 12) == F(5, 6) and F(4 + 3, 12) == F(7, 12), "share formula (4+6x)/12")
        # strict ballots at b=1: increments below 1/2 for both lows
        def mech_s(mp):
            return [(F(1), (F(1) + F(2, 5), F(1) + F(2, 5)))]
        g = Game(2, 1, 1, 1, 1, 6, ['L', 'H'], ident, mech_s, strict=True)
        lo, hi, _ = report_two(g, P, "strict ballots, b=1, fixed increments 2/5")
        check(lo == hi == F(1, 3), "strict ballots at b=1: every equilibrium gives 1/3 = R_Q(Y)")
        Y = Xrec(2, 1, 1, strict=True)
        check(R_layers(2, F(1, 2), gk, Y) == F(1, 3), "R_Q(Y)=1/3 at b=1")
        # pooling in the Theorem 3.2 contracts at b=1, three voters
        for a in [F(1, 4), F(1, 2), F(1)]:
            g = Game(3, 1, 1, 1, a, 9, ['L', 'H'], ident, mech_thm32(3, 1, 1, 1, a))
            P3 = bern_prior(3, F(1, 2))
            check(expost_truth(g), f"n=3, b=1, a={a}: Theorem 3.2 contract truthful ex post")
            pool = tuple(('L', 'L') for _ in range(3))
            check(is_pure_bne(g, P3, pool), f"n=3, b=1, a={a}: pooling on low is an equilibrium")
            wp = welfare_pure(g, P3, pool)
            gk3 = [g.gain((1,) * k + (0,) * (3 - k)) for k in range(4)]
            bound = R_layers(3, F(1, 2), gk3, [1, F(1, 3), 0, 0])
            check(wp <= bound, f"   pooling share {wp} <= R_Q(1,1/3,0,0) = {bound}")
        g = Game(3, 1, 1, 1, 1, 9, ['L', 'H'], ident, mech_draw_names(3, 1, 1, 1))
        pure = all_pure_bne(g, bern_prior(3, F(1, 2)))
        gk3 = [F(9 - 3 - k) for k in range(4)]
        check(all(w == R_layers(3, F(1, 2), gk3, [1, F(1, 3), 0, 0]) for _, w in pure),
              "n=3, b=1: draw-one-name rule gives R_Q(1,1/3,0,0) in every pure equilibrium (claims ignored)")

        # fixed low offers at 0<=b<1 need the tests switched off (or a premium)
        def mech_fixed_low(mp):
            return [(F(1), (F(1), F(1)))]
        P = bern_prior(2, F(1, 2))
        for a in [F(1, 2), F(1)]:
            g = Game(2, 1, 1, F(1, 2), a, 6, ['L', 'H'], ident, mech_fixed_low)
            lo, hi, _ = report_two(g, P, f"fixed low offers, b=1/2, tests a={a}")
            if a == 1:
                check(lo == hi == F(1, 3), "tests off: every equilibrium gives R_Q(1,0,0) = 1/3")
            else:
                check(lo < F(1, 3) and hi == F(1, 3),
                      f"tests on (a=1/2), no premium: an equilibrium with false high claims gives {lo} < 1/3")

        # ---------------- after Theorem 9.2: a=1, integer b, drawing b names
        print("\nAfter Theorem 9.2: a=1, integer b: drawing b names implements C(b,k)/C(n,k)")
        for n in [2, 3, 4, 5]:
            for b in range(0, n + 1):
                X = Xrec(n, b, 1)
                check(all(X[k] == F(comb(b, k), comb(n, k)) for k in range(n + 1)),
                      f"n={n}, b={b}: X_k = C(b,k)/C(n,k)")
                sets = list(combinations(range(n), b))
                for k in range(n + 1):
                    S = set(range(k))
                    pas = F(sum(1 for T in sets if S <= set(T)), len(sets))
                    if pas != X[k]:
                        check(False, f"   passage at layer {k}")

        # ---------------- nonattainment with direct claims (after Theorem 9.2, two-voter examples)
        print("\nDirect claims at b=3/2 (two voters)")
        P = bern_prior(2, F(1, 2))
        g = Game(2, 1, 1, F(3, 2), 1, 6, ['L', 'H'], ident, mech_thm32(2, 1, 1, F(3, 2), 1))
        check(expost_truth(g), "Theorem 3.2 contract at b=3/2, a=1: truthful ex post")
        check(welfare_pure(g, P, (('L', 'H'), ('L', 'H'))) == F(17, 24), "its truthful share is 17/24")
        check(is_pure_bne(g, P, (('L', 'L'), ('L', 'L'))), "pooling on low is an equilibrium of that contract")
        lo, hi, _ = report_two(g, P, "Theorem 3.2 contract, b=3/2")
        check(lo < F(17, 24), f"its worst equilibrium share {lo} is below 17/24")
        for strict in [False, True]:
            e = F(1, 10)
            q = F(2, 3)  # q < 3/(4(1+e)) = 15/22
            def mech_q(mp, e=e, q=q):
                k = sum(1 for m in mp if m == 'H')
                if k == 0:
                    return [(F(1), (F(7, 4), F(7, 4)))]
                if k == 1:
                    return [(q, tuple(2 + e if m == 'H' else F(5, 4) for m in mp))]
                return []
            g = Game(2, 1, 1, F(3, 2), 1, 6, ['L', 'H'], ident, mech_q, strict=strict)
            check(expost_truth(g), f"two-voter example rule (e=1/10, q=2/3, strict={strict}): truth ex post")
            lo, hi, _ = report_two(g, P, f"two-voter example rule, strict={strict}")
            check(lo == hi == F(4 + 6 * q, 12), f"every equilibrium gives (4+6q)/12 = {F(4 + 6 * q, 12)}")
        # random direct rules attaining 17/24 at truth: pooling always an equilibrium
        import random
        random.seed(7)
        count = 0
        for trial in range(400):
            # offers at one high claim: lottery over (high offer, low offer) with
            # mass 3/4 accepted by the high and zero high rent; low offers at {}:
            # each low earns exactly its imitation value; extra branches rejected
            # by the high may pay the low at most its cost.
            r1 = F(random.randint(0, 4), 4)
            branches_1 = [(F(3, 4), (F(2), F(1) + F(random.randint(0, 2), 4)))]
            rest = F(1, 4)
            if random.random() < .5:
                branches_1.append((rest, (F(1) + F(random.randint(0, 3), 4), F(1))))  # high rejects; low imitator gets <= ...
            def mech_r(mp, br=branches_1):
                k = sum(1 for m in mp if m == 'H')
                if k == 0:
                    return [(F(1), (F(7, 4), F(7, 4)))]
                if k == 1:
                    i = mp.index('H')
                    out = []
                    for pr, (oh, ol) in br:
                        off = [None, None]
                        off[i] = oh
                        off[1 - i] = ol
                        out.append((pr, tuple(off)))
                    return out
                return []
            g = Game(2, 1, 1, F(3, 2), 1, 6, ['L', 'H'], ident, mech_r)
            if not expost_truth(g):
                continue
            if welfare_pure(g, P, (('L', 'H'), ('L', 'H'))) != F(17, 24):
                continue
            count += 1
            if not is_pure_bne(g, P, (('L', 'L'), ('L', 'L'))):
                check(False, f"pooling fails for attaining rule {branches_1}")
        check(count > 0, f"{count} random direct rules attaining 17/24 at truth: pooling is an equilibrium in each")

        # ---------------- Theorem 9.2
        print("\nTheorem 9.2 (rejection at equality)")
        for (n, b, a, G) in [(2, F(3, 2), F(1, 2), 6), (2, F(7, 4), F(1), 6), (3, F(5, 2), F(1, 2), 9),
                             (3, F(2), F(1, 2), 9), (3, F(3), F(9, 10), 9)]:
            eta, eps = F(1, 10), F(1, 200)
            tau = eps / (1 + eps) / 2
            mech, Y, c = mech_thm91(n, 1, 1, b, a, eta, eps, tau, strict=True)
            g = Game(n, 1, 1, b, a, G, ['L', 'H'], ident, mech, strict=True)
            check(expost_truth(g), f"n={n}, b={b}, a={a}: truth ex post (strict ballots)")
            P = bern_prior(n, F(1, 2))
            if n == 2:
                lo, hi, _ = report_two(g, P, f"Thm 9.2 construction n=2 b={b} a={a}")
                check(lo == hi, "unique equilibrium outcome")
            else:
                check(iterated_truth_dominance(g, P), "truth strictly dominant (unique equilibrium)")
            gk = [g.gain((1,) * k + (0,) * (n - k)) for k in range(n + 1)]
            tv = welfare_pure(g, P, tuple(('L', 'H') for _ in range(n)))
            RY = R_layers(n, F(1, 2), gk, Y)
            check((1 - eta) ** (n + 1) * RY <= tv <= RY, f"truthful share {float(tv):.6f} within (1-eta)^(n+1) of R_Q(Y)={float(RY):.6f}")
        # converse construction (no edge with k+1<b and b-k<=a(n-k)): attained exactly
        for (n, b, a) in [(2, F(3, 2), F(1, 2)), (3, F(5, 2), F(1, 2)), (3, F(2), F(1, 2)), (3, F(3), F(1, 3))]:
            edge = any(k + 1 < b and b - k <= a * (n - k) for k in range(n))
            check(not edge, f"n={n}, b={b}, a={a}: no critical edge")
            eps = F(1, 100)
            def mech_c(mp, n=n, b=b, a=a, eps=eps):
                k = sum(1 for m in mp if m == 'H')
                if k < b:
                    ck = eps + a * (1 + eps) * (1 if k + 1 < b else 0)
                    return [(F(1), tuple(F(2) + eps if m == 'H' else 1 + ck for m in mp))]
                return [(F(1), tuple(1 + eps for m in mp))]
            g = Game(n, 1, 1, b, a, 3 * n, ['L', 'H'], ident, mech_c, strict=True)
            check(expost_truth(g), "   converse rule: truth ex post")
            P = bern_prior(n, F(1, 2))
            gk = [g.gain((1,) * k + (0,) * (n - k)) for k in range(n + 1)]
            Y = Xrec(n, b, a, strict=True)
            target = R_layers(n, F(1, 2), gk, Y)
            if n == 2:
                lo, hi, _ = report_two(g, P, f"converse rule n=2 b={b}")
                check(lo == hi == target, f"   every equilibrium attains R_Q(Y)={target}")
            else:
                check(iterated_truth_dominance(g, P), "   truth forced by iterated strict dominance")
                check(welfare_pure(g, P, tuple(('L', 'H') for _ in range(n))) == target, f"   truth attains R_Q(Y)={target}")
        # nonattainment at a critical edge: exact LP-free check of the counting step,
        # n=2, b=3/2, a=1: Y_1=3/4 needs zero high rent, impossible with strict ballots
        print("  (nonattainment at a critical edge is an inequality argument; see report)")

        # ---------------- Theorem 9.3
        print("\nTheorem 9.3 (perfect tests a=0 or none)")
        def mech_F(n, b, eps):
            def mech(mp):
                lows = [i for i in range(n) if mp[i] == 'L']
                if not lows:
                    return []
                return [(F(1, len(lows)), tuple(F(1) + eps if j == i else F(2) + eps for j in range(n))) for i in lows]
            return mech
        for n, b in [(2, F(3, 2)), (3, F(5, 2)), (3, F(11, 4))]:
            eps = (b - n + 1) / (2 * n)
            g = Game(n, 1, 1, b, 0, 3 * n, ['L', 'H'], ident, mech_F(n, b, eps))
            check(expost_truth(g), f"n={n}, b={b}: F rule truthful ex post under perfect tests")
            P = bern_prior(n, F(1, 2))
            gk = [g.gain((1,) * k + (0,) * (n - k)) for k in range(n + 1)]
            Fv = [F(1) if k <= b else F(0) for k in range(n + 1)]
            if n == 2:
                lo, hi, _ = report_two(g, P, f"F rule n=2 b={b}")
                check(lo == hi == R_layers(n, F(1, 2), gk, Fv), "every equilibrium implements F")
            else:
                check(iterated_truth_dominance(g, P), "truth forced by iterated strict dominance (full support)")
                # prior supported on k <= n-2: universal high claims is an equilibrium with zero welfare
                Qm = {th: (pr if sum(th) <= n - 2 else F(0)) for th, pr in P.items()}
                Z = sum(Qm.values())
                Qm = {th: pr / Z for th, pr in Qm.items()}
                allH = tuple(('H', 'H') for _ in range(n))
                check(is_pure_bne(g, Qm, allH) and welfare_pure(g, Qm, allH) == 0,
                      "prior Q^- : universal high claims is an equilibrium with zero welfare")
            # R_{Q^-}(N) and R_Q(F)
            N = Xrec(n, b, 1)
            RQm = R_layers(n, F(1, 2), gk, N, kmax=n - 2)
            print(f"   n={n}, b={b}: R_Q-(N) = {RQm} ({float(RQm):.6f}), R_Q(F) = {R_layers(n, F(1,2), gk, Fv)}")
        # b <= n-1: universal high claims is an equilibrium of every perfect-test rule tried
        for n, b in [(2, F(1)), (3, F(2)), (3, F(3, 2)), (3, F(1))]:
            for mk, mech in [("Thm 3.2 contract a=0", mech_thm32(n, 1, 1, b, 0)),
                             ("F-type rule", mech_F(n, b, F(0)))]:
                try:
                    g = Game(n, 1, 1, b, 0, 3 * n, ['L', 'H'], ident, mech)
                    allH = tuple(('H', 'H') for _ in range(n))
                    for P in [bern_prior(n, F(1, 2)), bern_prior(n, F(1, 4))]:
                        ok = is_pure_bne(g, P, allH) and welfare_pure(g, P, allH) == 0
                        check(ok, f"n={n}, b={b}, {mk}: universal high claims is an equilibrium, welfare 0")
                except AssertionError:
                    print(f"   n={n}, b={b}, {mk}: rule not affordable, skipped")

        print()
        return bool(not FAIL)


    return main()


def part_auxiliary_messages():
    """Exact checks of Theorem 9.4 (auxiliary messages restore attainment) and of
    the two-voter example after Theorem 9.4 (countably many messages; finite
    truncation fails).

    Equilibrium notion: Bayesian Nash equilibrium of the reporting stage, mixed
    strategies allowed, with sincere ballots that approve at equality ("Bayesian
    reporting equilibrium").  The countable message set cannot be enumerated; the
    program checks every ex post inequality the proof uses, over all profiles of
    types and of messages drawn from a finite set of z values, and enumerates ALL
    equilibria (exactly) of finite truncations of the two-voter rule.
    """

    FAIL = []


    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            FAIL.append(msg)


    # ----------------------------------------------------------------- algebra
    def rref_param(A, b, m):
        """Solutions of A x = b (x in Q^m) as x0 + N y.  Returns (x0, N) or None."""
        rows = [list(A[i]) + [b[i]] for i in range(len(A))]
        piv = []
        r = 0
        for c in range(m):
            p = None
            for i in range(r, len(rows)):
                if rows[i][c] != 0:
                    p = i
                    break
            if p is None:
                continue
            rows[r], rows[p] = rows[p], rows[r]
            pv = rows[r][c]
            rows[r] = [v / pv for v in rows[r]]
            for i in range(len(rows)):
                if i != r and rows[i][c] != 0:
                    f = rows[i][c]
                    rows[i] = [vi - f * vr for vi, vr in zip(rows[i], rows[r])]
            piv.append(c)
            r += 1
        for i in range(r, len(rows)):
            if rows[i][m] != 0:
                return None
        free = [c for c in range(m) if c not in piv]
        x0 = [F(0)] * m
        for i, c in enumerate(piv):
            x0[c] = rows[i][m]
        N = []
        for f in free:
            v = [F(0)] * m
            v[f] = F(1)
            for i, c in enumerate(piv):
                v[c] = -rows[i][f]
            N.append(v)
        return x0, N


    def solve_square(A, b):
        q = len(A)
        res = rref_param(A, b, q)
        if res is None or res[1]:
            return None
        return res[0]


    def vertices(m, Aeq, beq, Ain, bin_):
        """Vertices of {x : Aeq x = beq, Ain x <= bin}."""
        res = rref_param(Aeq, beq, m)
        if res is None:
            return []
        x0, N = res
        q = len(N)
        G = [[sum(row[k] * N[j][k] for k in range(m)) for j in range(q)] for row in Ain]
        h = [bin_[i] - sum(Ain[i][k] * x0[k] for k in range(m)) for i in range(len(Ain))]
        pts = []
        if q == 0:
            cands = [[]]
        else:
            cands = []
            for J in combinations(range(len(G)), q):
                y = solve_square([G[j] for j in J], [h[j] for j in J])
                if y is not None:
                    cands.append(y)
        seen = set()
        for y in cands:
            if all(sum(G[i][j] * y[j] for j in range(q)) <= h[i] for i in range(len(G))):
                x = tuple(x0[k] + sum(N[j][k] * y[j] for j in range(q)) for k in range(m))
                if x not in seen:
                    seen.add(x)
                    pts.append(x)
        return pts


    # ----------------------------------------------------------------- game
    class Game:
        """msgs: list of messages; claim(m) in {'L','H'}; mech(mprofile) -> list of
        (prob, offers or None).  Costs: low l, high l+d."""

        def __init__(self, n, l, d, b, a, G, msgs, claim, mech, strict=False):
            self.n, self.l, self.d, self.b, self.a, self.G = n, F(l), F(d), F(b), F(a), F(G)
            self.K = n * self.l + self.b * self.d
            self.msgs, self.claim, self.mech, self.strict = msgs, claim, mech, strict
            self.cache = {}

        def cost(self, t):
            return self.l + self.d * t

        def gain(self, th):
            return self.G - sum(self.cost(t) for t in th)

        def outcome(self, th, mp):
            key = (th, mp)
            if key in self.cache:
                return self.cache[key]
            n = self.n
            f = sum(1 for i in range(n) if th[i] == 0 and self.claim(mp[i]) == 'H')
            pp = self.a ** f
            u = [F(0)] * n
            w = F(0)
            if pp != 0:
                for pr, off in self.mech(mp):
                    if off is None or pr == 0:
                        continue
                    assert sum(off) <= self.K, ("bill above K", mp, off)
                    assert all(o >= 0 for o in off)
                    c = [self.cost(t) for t in th]
                    ok = all((off[i] > c[i]) if self.strict else (off[i] >= c[i]) for i in range(n))
                    if ok:
                        for i in range(n):
                            u[i] += pp * pr * (off[i] - c[i])
                        w += pp * pr * self.gain(th)
            self.cache[key] = (u, w)
            return u, w


    def bern_prior(n, p):
        p = F(p)
        return {th: p ** sum(th) * (1 - p) ** (n - sum(th)) for th in product((0, 1), repeat=n)}


    def first_best(g, P):
        return sum(P[th] * max(F(0), g.gain(th)) for th in P)


    def R_layers(n, p, gk, v, kmax=None):
        p = F(p)
        ks = range(n + 1) if kmax is None else range(kmax + 1)
        B = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        return sum(B[k] * gk[k] * v[k] for k in ks) / sum(B[k] * gk[k] for k in ks)


    def Xrec(n, b, a, strict=False):
        b, a = F(b), F(a)
        X = [F(1) if ((0 < b) if strict else (0 <= b)) else F(0)]
        for k in range(n):
            okk = (k + 1 < b) if strict else (k + 1 <= b)
            if not okk:
                X.append(F(0))
            elif a == 0:
                X.append(X[k])
            else:
                X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
        return X


    # ---------------------------------------------------- equilibria, two voters
    def all_bne_two(g, P):
        """All Bayesian reporting equilibria of a two-voter game (exact).
        Returns list of (sigma1, sigma2, welfare)."""
        M = list(range(len(g.msgs)))
        marg = [{t: sum(P[th] for th in P if th[i] == t) for t in (0, 1)} for i in range(2)]
        sup_types = [[t for t in (0, 1) if marg[i][t] > 0] for i in range(2)]
        subsets = [S for r in range(1, len(M) + 1) for S in combinations(M, r)]

        def U(i, ti, mi, tj, mj):
            th = (ti, tj) if i == 0 else (tj, ti)
            mp = (g.msgs[mi], g.msgs[mj]) if i == 0 else (g.msgs[mj], g.msgs[mi])
            return g.outcome(th, mp)[0][i]

        def joint(i, ti, tj):
            return P[(ti, tj)] if i == 0 else P[(tj, ti)]

        def polytope(j, Sj, Si):
            """sigma_j (voter j) on support Sj (dict type->subset) such that voter
            i=1-j's supports Si (dict type->subset) are best replies."""
            i = 1 - j
            var = [(t, m) for t in sup_types[j] for m in Sj[t]]
            idx = {v: k for k, v in enumerate(var)}
            mdim = len(var)
            Aeq, beq, Ain, bin_ = [], [], [], []
            for t in sup_types[j]:
                row = [F(0)] * mdim
                for m in Sj[t]:
                    row[idx[(t, m)]] = F(1)
                Aeq.append(row)
                beq.append(F(1))
            for k in range(mdim):
                row = [F(0)] * mdim
                row[k] = F(-1)
                Ain.append(row)
                bin_.append(F(0))
            for ti in sup_types[i]:
                def coeff(mi):
                    row = [F(0)] * mdim
                    for (tj, mj), k in idx.items():
                        row[k] += joint(i, ti, tj) * U(i, ti, mi, tj, mj)
                    return row
                S = Si[ti]
                base = coeff(S[0])
                for mi in S[1:]:
                    r = coeff(mi)
                    Aeq.append([x - y for x, y in zip(r, base)])
                    beq.append(F(0))
                for mi in M:
                    if mi not in S:
                        r = coeff(mi)
                        Ain.append([x - y for x, y in zip(r, base)])
                        bin_.append(F(0))
            pts = vertices(mdim, Aeq, beq, Ain, bin_)
            out = []
            for x in pts:
                s = {t: [F(0)] * len(M) for t in (0, 1)}
                for (t, m), k in idx.items():
                    s[t][m] = x[k]
                for t in (0, 1):
                    if t not in sup_types[j]:
                        s[t][0] = F(1)
                out.append(s)
            return out

        def supp_dicts(j):
            lists = [subsets if t in sup_types[j] else [(0,)] for t in (0, 1)]
            for a0, a1 in product(*lists):
                yield {0: a0, 1: a1}

        S1s = list(supp_dicts(0))
        S2s = list(supp_dicts(1))
        P1 = {}
        P2 = {}
        for s1 in S1s:
            for s2 in S2s:
                P1[(id(s1), id(s2))] = polytope(0, s1, s2)
                P2[(id(s2), id(s1))] = polytope(1, s2, s1)
        eqs = []
        for s1 in S1s:
            for s2 in S2s:
                V1 = P1[(id(s1), id(s2))]
                V2 = P2[(id(s2), id(s1))]
                for v1 in V1:
                    for v2 in V2:
                        W = F(0)
                        for th in P:
                            if P[th] == 0:
                                continue
                            for m1 in M:
                                for m2 in M:
                                    pr = v1[th[0]][m1] * v2[th[1]][m2]
                                    if pr:
                                        W += P[th] * pr * g.outcome(th, (g.msgs[m1], g.msgs[m2]))[1]
                        eqs.append((v1, v2, W))
        return eqs


    def report_two(g, P, label):
        fb = first_best(g, P)
        eqs = all_bne_two(g, P)
        ws = [W / fb for _, _, W in eqs]
        lo, hi = min(ws), max(ws)
        print(f"  [{label}] equilibrium vertices found: {len(eqs)}; worst share {lo} ; best share {hi}")
        return lo, hi, eqs


    # ----------------------------------------------- n voters: dominance tools
    def exp_payoff(g, P, i, ti, mi, maps):
        """Unnormalised expected payoff of voter i of type ti sending mi when the
        others use pure maps (maps[j] = (msg if low, msg if high))."""
        tot = F(0)
        for th, pr in P.items():
            if th[i] != ti or pr == 0:
                continue
            mp = tuple(mi if j == i else maps[j][th[j]] for j in range(g.n))
            tot += pr * g.outcome(th, mp)[0][i]
        return tot


    def truth_msg(g, t):
        return g.msgs[0] if t == 0 else g.msgs[1]  # convention: msgs[0]=L, msgs[1]=H


    def iterated_truth_dominance(g, P):
        """Iterated strict dominance of the truthful message against every pure
        map profile of the others.  Returns True if every supported type is forced
        to the truth (then truth is the only Bayesian reporting equilibrium,
        mixed strategies included)."""
        n = g.n
        marg = [{t: sum(P[th] for th in P if th[i] == t) for t in (0, 1)} for i in range(n)]
        fixed = {(i, t): False for i in range(n) for t in (0, 1)}
        changed = True
        while changed:
            changed = False
            for i in range(n):
                for t in (0, 1):
                    if fixed[(i, t)] or marg[i][t] == 0:
                        continue
                    allowed = []
                    for j in range(n):
                        opts = []
                        for mL in g.msgs:
                            for mH in g.msgs:
                                if fixed[(j, 0)] and mL != truth_msg(g, 0):
                                    continue
                                if fixed[(j, 1)] and mH != truth_msg(g, 1):
                                    continue
                                opts.append((mL, mH))
                        allowed.append(opts)
                    strict = True
                    for prof in product(*[allowed[j] if j != i else [None] for j in range(n)]):
                        tv = exp_payoff(g, P, i, t, truth_msg(g, t), prof)
                        for m in g.msgs:
                            if m == truth_msg(g, t):
                                continue
                            if not exp_payoff(g, P, i, t, m, prof) < tv:
                                strict = False
                                break
                        if not strict:
                            break
                    if strict:
                        fixed[(i, t)] = True
                        changed = True
        return all(fixed[(i, t)] or marg[i][t] == 0 for i in range(n) for t in (0, 1))


    def is_pure_bne(g, P, maps):
        n = g.n
        for i in range(n):
            for t in (0, 1):
                if sum(P[th] for th in P if th[i] == t) == 0:
                    continue
                cur = exp_payoff(g, P, i, t, maps[i][t], maps)
                for m in g.msgs:
                    if exp_payoff(g, P, i, t, m, maps) > cur:
                        return False
        return True


    def welfare_pure(g, P, maps):
        W = F(0)
        for th, pr in P.items():
            mp = tuple(maps[j][th[j]] for j in range(g.n))
            W += pr * g.outcome(th, mp)[1]
        return W / first_best(g, P)


    def expost_truth(g):
        """Truth is an ex post equilibrium on the whole domain (all type profiles)."""
        n = g.n
        for th in product((0, 1), repeat=n):
            tm = tuple(truth_msg(g, t) for t in th)
            u0 = g.outcome(th, tm)[0]
            for i in range(n):
                for m in g.msgs:
                    mp = tuple(m if j == i else tm[j] for j in range(n))
                    if g.outcome(th, mp)[0][i] > u0[i]:
                        return False
        return True


    def all_pure_bne(g, P):
        res = []
        for maps in product(product(g.msgs, repeat=2), repeat=g.n):
            if is_pure_bne(g, P, maps):
                res.append((maps, welfare_pure(g, P, maps)))
        return res



    # ------------------------------------------------- Theorem 9.4 construction
    def aux_mech(n, b, a, two_voter_cancel=False):
        """Offers of Theorem 9.4 with l=1, d=1 (increments over the low loss).
        Messages: 'H' or ('L', z)."""
        b, a = F(b), F(a)
        D = b - 1
        r = b / n
        x = min(F(1), r / a)
        h = D / (n - 1)
        t = x * D / (4 * (n - 1))

        def mech(mp):
            H = [i for i in range(n) if mp[i] == 'H']
            Ls = [i for i in range(n) if mp[i] != 'H']
            if not H:
                zs = sum(mp[i][1] for i in range(n))
                q = zs / n
                out = []
                for i in range(n):
                    out.append((q / n, tuple(F(2) if j == i else 1 + h for j in range(n))))
                out.append((1 - q, tuple(1 + r for j in range(n))))
                return out
            if len(H) == 1:
                s = sum(mp[i][1] for i in Ls) / (n - 1)
                w = x * (1 - s / 2)
                off = tuple(1 + 1 + D * s / 2 if mp[i] == 'H' else 1 + t * (1 - mp[i][1] ** 2) / w for i in range(n))
                return [(w, off)]
            if two_voter_cancel:
                return []
            kap = min(F(1, 2), b / (2 * n))
            return [(F(1), tuple(F(1) if mp[i] == 'H' else 1 + kap for i in range(n)))]
        return mech, dict(D=D, r=r, x=x, h=h, t=t)


    def claim_aux(m):
        return 'H' if m == 'H' else 'L'


    def aux_lemmas(n, b, a, zs):
        """Ex post statements used in the proof of Theorem 9.4, over every profile of
        opponents' types and messages from the finite set zs."""
        mech, par = aux_mech(n, b, a)
        msgs = ['H'] + [('L', z) for z in zs]
        g = Game(n, 1, 1, b, a, 3 * n, msgs, claim_aux, mech)
        D, h, t = par['D'], par['h'], par['t']
        L0 = ('L', F(0))
        ok_bill = ok_dom = ok_high = ok_truth = ok_gain = ok_cost = True
        for mp in product(msgs, repeat=n):
            for pr, off in mech(mp):
                if sum(off) > g.K or any(o < 1 for o in off):
                    ok_bill = False
                if sum(1 for m in mp if m == 'H') == 1:
                    if any(off[i] - 1 >= 1 for i in range(n) if mp[i] != 'H'):
                        ok_bill = False
        for th in product((0, 1), repeat=n):
            for i in range(n):
                oth = [j for j in range(n) if j != i]
                for om in product(msgs, repeat=n - 1):
                    def mp_with(mi):
                        lst = list(om)
                        lst.insert(i, mi)
                        return tuple(lst)
                    ui = lambda mi: g.outcome(th, mp_with(mi))[0][i]
                    if th[i] == 0:
                        # L (z=0) weakly beats H against every opponents' types and messages
                        if ui(L0) < ui('H'):
                            ok_dom = False
                        # gain / cost of a positive z
                        one_high = sum(th[j] for j in oth) == 1
                        nH = sum(1 for m in om if m == 'H')
                        for z in zs:
                            if z == 0:
                                continue
                            diff = ui(('L', z)) - ui(L0)
                            if nH == 0 and one_high:
                                if diff != h * z / n ** 2:
                                    ok_gain = False
                            elif nH == 0:
                                if diff != 0:
                                    ok_gain = False
                            elif nH == 1:
                                if not (-t * z ** 2 <= diff <= 0):
                                    ok_cost = False
                            else:
                                if diff != 0:
                                    ok_cost = False
                    else:
                        # a high type earns zero from any low claim
                        for z in zs:
                            if ui(('L', z)) != 0:
                                ok_high = False
            # ex post truth at this type profile
            tm = tuple('H' if tt else L0 for tt in th)
            u0 = g.outcome(th, tm)[0]
            for i in range(n):
                for m in msgs:
                    mp = tuple(m if j == i else tm[j] for j in range(n))
                    if g.outcome(th, mp)[0][i] > u0[i]:
                        ok_truth = False
        check(ok_bill, f"n={n}, b={b}, a={a}: every bill <= K, increments >= 0, low increments < 1 after one H")
        check(ok_truth, f"n={n}, b={b}, a={a}: truth (L with z=0 / H) is an ex post equilibrium")
        check(ok_dom, f"n={n}, b={b}, a={a}: for a low type L weakly beats H against all opponents")
        check(ok_high, f"n={n}, b={b}, a={a}: a high type earns zero from every low claim")
        check(ok_gain, f"n={n}, b={b}, a={a}: no-H events: z gains exactly h z/n^2 with one hidden high, else 0")
        check(ok_cost, f"n={n}, b={b}, a={a}: one-H events cost between 0 and t z^2; other events 0")
        # adoption under truth
        for k in range(n + 1):
            th = (1,) * k + (0,) * (n - k)
            tm = tuple('H' if tt else L0 for tt in th)
            X = Xrec(n, b, a)
            w = g.outcome(th, tm)[1]
            if w != X[k] * g.gain(th):
                check(False, f"   adoption at layer {k}")
        check(True, f"n={n}, b={b}, a={a}: truthful adoption equals X")


    def main():
        print("Theorem 9.4 and the two-voter example: exact checks")
        zs = [F(0), F(1), F(1, 2), F(1, 3)]
        for (n, b, a) in [(2, F(3, 2), F(1)), (2, F(5, 4), F(1, 2)), (3, F(3, 2), F(1)), (3, F(7, 4), F(2, 3)),
                          (3, F(6, 5), F(1, 3))]:
            aux_lemmas(n, b, a, zs)

        # the two-voter numbers
        mech, par = aux_mech(2, F(3, 2), 1)
        check(par == dict(D=F(1, 2), r=F(3, 4), x=F(3, 4), h=F(1, 2), t=F(3, 32)),
              "two-voter constants: D=1/2, r=x=3/4, h=1/2, t=3/32")
        ok = all(F(3, 4) * (1 - z / 2) * (F(1, 2) - z / 4) >= F(3, 32) for z in [F(k, 100) for k in range(101)])
        check(ok, "two-voter example: w(1/2-z/4) >= 3/32 on z in [0,1] (grid of 101 points)")
        check(par['h'] / 4 == F(1, 8), "gain per unit z against a hidden high: h/n^2 = 1/8")

        # finite truncations of the two-voter rule: all Bayesian reporting equilibria
        P = bern_prior(2, F(1, 2))
        for zset in [[F(1)], [F(1, 2)]]:
            mech, par = aux_mech(2, F(3, 2), 1, two_voter_cancel=True)
            msgs = [('L', F(0)), 'H'] + [('L', z) for z in zset]
            g = Game(2, 1, 1, F(3, 2), 1, 6, msgs, claim_aux, mech)
            m = min(zset)
            # the hiding equilibrium of the panel: lows L, highs L w.p. alpha
            for alpha in [F(1, 10), 3 * m / 4 / (1 + 3 * m / 4) - F(1, 1000)]:
                okeq = True
                for i in (0, 1):
                    for ti in (0, 1):
                        vals = []
                        for mi in msgs:
                            tot = F(0)
                            for tj in (0, 1):
                                pj = P[(ti, tj)] if i == 0 else P[(tj, ti)]
                                sj = {msgs[0]: F(1)} if tj == 0 else {msgs[0]: alpha, 'H': 1 - alpha}
                                for mj, q in sj.items():
                                    th = (ti, tj) if i == 0 else (tj, ti)
                                    mp = (mi, mj) if i == 0 else (mj, mi)
                                    tot += pj * q * g.outcome(th, mp)[0][i]
                            vals.append(tot)
                        best = max(vals)
                        used = [msgs[0]] if ti == 0 else [msgs[0], 'H']
                        for mi in used:
                            if vals[msgs.index(mi)] != best:
                                okeq = False
                check(okeq, f"truncation z in {[str(z) for z in zset]}: lows L, highs hide w.p. {alpha} is an equilibrium")
            check(alpha / (1 - alpha) < 3 * m / 4, "   (alpha/(1-alpha) < 3m/4)")
            lo, hi, eqs = report_two(g, P, f"truncation z in {[str(z) for z in zset]}")
            check(hi == F(17, 24) and lo < F(17, 24), "truncated rule: best share 17/24, worst strictly lower")
            # passage share of the hiding equilibrium at the bound alpha -> 3m/(4+3m)
            alpha_max = 3 * m / (4 + 3 * m)
            share = (4 + 6 * F(3, 4) * (1 - alpha_max)) / 12
            print(f"   hiding equilibria with alpha up to {alpha_max}: share down to {share} ({float(share):.6f}); enumerated worst {lo} ({float(lo):.6f})")
        print()
        return bool(not FAIL)


    return main()


def part_continuous_lottery():
    """Checks of Theorem 9.5 (the small lottery with one extra integer per voter)
    and of the remarks after it (ties, the change of message restrictions).

    Model: conditioned uniform economy of Theorem 7.2 (costs in [0,1], sum at most
    T = s n, cap K = t n, 1/2 < s < t < 1 < g).  Equilibrium notion: Bayesian
    reporting equilibrium (mixed reports and integers) with sincere ballots, either
    tie convention.

    The extra branch of Theorem 9.5 is checked exactly (fractions) on random
    rational cost profiles, claims and price draws:
      (1) against a truthful target, raising the challenger's integer changes no
          passage and no payoff (designated truth survives);
      (2) raising the integer never lowers the challenger's payoff, whatever the
          claims (the "never hurts" step);
      (3) for every lie of the target an explicit rational witness draw lies in
          the open price set, all other offers strictly exceed their costs, and the
          extra probability turns a failure into a passage with a strictly positive
          gain for the challenger (both branches, both tie conventions).
    Then the two-voter example of Theorem 7.4 (s=0.65, t=0.8, g=1.5) is recomputed
    and the strict-coverage claim of the "Ties" paragraph is tested numerically on
    the two-voter payment formula, and the zero-welfare equilibrium of the remarks after Theorem 9.5 is
    checked.
    """

    FAIL = []


    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            FAIL.append(msg)


    def extra_branch(kind, n, j, c, r, p, pp, q, hk, strict):
        """Expected payoffs (vector) in the extra branch for ordered pair (i, j)
        with challenger switch probability hk.  kind: 'inflate' or 'under'.
        q: dict of prices for l != j.  Returns list of expected utilities."""
        def outcome(offers):
            ok = all((offers[l] > c[l]) if strict else (offers[l] >= c[l]) for l in range(n))
            return [offers[l] - c[l] if ok else F(0) for l in range(n)]
        base = [q.get(l, None) for l in range(n)]
        u = [F(0)] * n
        if kind == 'inflate':
            if r[j] > p:
                offers = list(base)
                offers[j] = p
                o = outcome(offers)
                u = [hk * x for x in o]
            return u
        offers = list(base)
        offers[j] = p
        o0 = outcome(offers)
        if r[j] < p:
            offers2 = list(base)
            offers2[j] = pp
            o1 = outcome(offers2)
            return [(1 - hk) * a + hk * b for a, b in zip(o0, o1)]
        return o0


    def passage(kind, n, j, c, r, p, pp, q, hk, strict):
        """Probability of adoption in the extra branch."""
        def ok(offers):
            return all((offers[l] > c[l]) if strict else (offers[l] >= c[l]) for l in range(n))
        base = [q.get(l, None) for l in range(n)]
        if kind == 'inflate':
            if r[j] > p:
                offers = list(base)
                offers[j] = p
                return hk if ok(offers) else F(0)
            return F(0)
        offers = list(base)
        offers[j] = p
        p0 = F(1) if ok(offers) else F(0)
        if r[j] < p:
            offers2 = list(base)
            offers2[j] = pp
            p1 = F(1) if ok(offers2) else F(0)
            return (1 - hk) * p0 + hk * p1
        return p0


    def rand_frac(lo, hi, den=997):
        return lo + (hi - lo) * F(random.randint(1, den - 1), den)


    def random_profile(n, T):
        while True:
            c = [rand_frac(F(0), F(1)) for _ in range(n)]
            if sum(c) <= T:
                return c


    def h(k):
        return F(k, 1 + k)


    def main():
        random.seed(20261218)
        print("Theorem 9.5: the extra branch")
        for (n, s, t) in [(2, F(13, 20), F(4, 5)), (3, F(3, 5), F(7, 10)), (4, F(11, 20), F(3, 5))]:
            T, K = s * n, t * n
            ok1 = ok2 = ok3 = True
            nwit = 0
            for trial in range(600):
                c = random_profile(n, T)
                i, j = random.sample(range(n), 2)
                # a random draw in the open set 0<p<p', q_l>0, p'+sum q < K
                while True:
                    p = rand_frac(F(0), F(3, 2))
                    pp = p + rand_frac(F(0), F(1))
                    q = {l: rand_frac(F(0), F(3, 2)) for l in range(n) if l != j}
                    if pp + sum(q.values()) < K:
                        break
                for strict in (False, True):
                    for kind in ('inflate', 'under'):
                        # (1) truthful target
                        # passage and every payoff except the target's are unchanged
                        r = list(c)
                        for k in range(4):
                            a0 = extra_branch(kind, n, j, c, r, p, pp, q, h(k), strict)
                            a1 = extra_branch(kind, n, j, c, r, p, pp, q, h(k + 1), strict)
                            if any(a0[l] != a1[l] for l in range(n) if l != j):
                                ok1 = False
                            if passage(kind, n, j, c, r, p, pp, q, h(k), strict) != passage(kind, n, j, c, r, p, pp, q, h(k + 1), strict):
                                ok1 = False
                        # (2) arbitrary claims: challenger never loses
                        r = [rand_frac(F(0), F(1)) for _ in range(n)]
                        for k in range(4):
                            a0 = extra_branch(kind, n, j, c, r, p, pp, q, h(k), strict)
                            a1 = extra_branch(kind, n, j, c, r, p, pp, q, h(k + 1), strict)
                            if a1[i] < a0[i]:
                                ok2 = False
                # (3) witnesses for a lie of the target
                for kind in ('inflate', 'under'):
                    r = list(c)
                    if kind == 'inflate':
                        if c[j] >= 1:
                            continue
                        r[j] = rand_frac(c[j], F(1))
                        p = c[j] + min((r[j] - c[j]) / 2, (K - sum(c)) / (4 * n))
                        pp = p + (K - sum(c)) / (4 * n)
                    else:
                        if c[j] <= 0:
                            continue
                        r[j] = rand_frac(F(0), c[j])
                        p = (r[j] + c[j]) / 2
                        pp = c[j] + (K - sum(c)) / (4 * n)
                    slack = (K - sum(c)) / (4 * n)
                    q = {l: c[l] + slack for l in range(n) if l != j}
                    inside = 0 < p < pp and all(v > 0 for v in q.values()) and pp + sum(q.values()) < K
                    for strict in (False, True):
                        a0 = extra_branch(kind, n, j, c, r, p, pp, q, h(0), strict)
                        a1 = extra_branch(kind, n, j, c, r, p, pp, q, h(1), strict)
                        if not (inside and a1[i] > a0[i] and a1[i] > 0):
                            ok3 = False
                    nwit += 1
            check(ok1, f"n={n}, s={s}, t={t}: against a truthful target the integer changes no passage and no payoff except the target\'s (600 draws, both branches, both ties)")
            check(ok2, f"n={n}: raising the integer never lowers the challenger's payoff (arbitrary claims)")
            check(ok3, f"n={n}: {nwit} lies of the target, each with a rational witness draw giving a strict gain")
            check(K - T > 0, f"n={n}: K - T = {K - T} > 0 (open witness sets have positive volume)")

        # ------------------------------------------------ Theorem 7.4 example
        print("\nTwo-voter example (Theorem 7.4 numbers, used as rho_2 in Section 9)")
        s, t, gg = F(13, 20), F(4, 5), F(3, 2)
        L, K, G = 2 * s, 2 * t, 2 * gg

        def A(u):
            return u * u / 2 if u <= 1 else 1 - (2 - u) ** 2 / 2

        def Mm(u):
            return u ** 3 / 3 if u <= 1 else 1 - (2 - u) ** 2 + (2 - u) ** 3 / 3
        # cutoff: largest u <= L with 2M(u) <= K A(u); on [1, L] this is the cubic 5z^3-21z^2+24z-7=0
        poly = lambda z: 5 * z ** 3 - 21 * z ** 2 + 24 * z - 7
        lo, hi = F(1), L
        check(poly(lo) * poly(hi) < 0, "cubic changes sign on [1, 1.3]")
        for _ in range(80):
            mid = (lo + hi) / 2
            if (2 * Mm(mid) - K * A(mid) <= 0):
                lo = mid
            else:
                hi = mid
        z = lo
        check(abs(float(z) - 1.240701519262) < 1e-11, f"cutoff z = {float(z):.12f}")
        rho2 = (G * A(z) - Mm(z)) / (G * A(L) - Mm(L))
        check(abs(float(rho2) - 0.954375700242) < 1e-11, f"rho_2 = {float(rho2):.12f}")
        # cross-check: 2M(u) - K A(u) on (1,2) is a constant multiple of the stated cubic
        us = [F(11, 10), F(6, 5), F(5, 4), F(3, 2), F(17, 10)]
        ratios = set((2 * Mm(u) - K * A(u)) / poly(u) for u in us)
        check(len(ratios) == 1, f"2M(u) - K A(u) = {ratios.pop()} * (5u^3-21u^2+24u-7) on (1,2)")

        # ---- strict coverage on the two-voter formula (numerical, floats)
        zf = float(z)
        B = 2 * float(Mm(z)) / float(A(z))
        D = B - zf
        a = zf - 1

        def Hf(v):  # int_v^1 (z-w)(w-D) dw
            def prim(w):
                return -w ** 3 / 3 + (zf + D) * w ** 2 / 2 - zf * D * w
            return prim(1) - prim(v)

        def hf(v):
            return Hf(v) / (v * (zf - v) ** 2)

        def phi(v):
            if v <= a:
                return 0.0
            N = 4000
            xs = [a + (v - a) * k / N for k in range(N + 1)]
            return sum((hf(xs[k]) + hf(xs[k + 1])) / 2 * (xs[k + 1] - xs[k]) for k in range(N))
        grid = [k / 40 for k in range(41)]
        ph = {v: phi(v) for v in grid}
        worst = 1.0
        for v in grid:
            for y in grid:
                if v < 1 and v + y < zf - 1e-9:
                    pv = B / 2 + ph[v] - ph[y]
                    worst = min(worst, pv - v)
        check(worst > 1e-6, f"two-voter formula: p(v,y) - v > 0 on the grid inside D_z with v<1 (min {worst:.6f}; numerical)")

        # ------------------------------------------------ after Theorem 9.5: direct claims, T < n-1
        print("\nAfter Theorem 9.5: everyone claiming one blocks every unilateral report when T < n-1")
        for n, s in [(3, F(3, 5)), (4, F(11, 20)), (5, F(13, 20))]:
            T = s * n
            if T < n - 1:
                check(all((n - 1) + F(k, 10) > T for k in range(11)),
                      f"n={n}, T={T}: any unilateral claim in [0,1] with the others at 1 leaves the support")
        n, s = 2, F(13, 20)
        check(not (s * n < n - 1), "n=2: T < n-1 is impossible (T > 1), so the zero-welfare claim never applies at n=2")
        print()
        return bool(not FAIL)


    return main()


PARTS = [
    ('Theorems 9.1 to 9.3 and the binary examples', part_binary_equilibria),
    ('Theorem 9.4 and countable messages', part_auxiliary_messages),
    ('Theorem 9.5 and the remarks after it', part_continuous_lottery),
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
