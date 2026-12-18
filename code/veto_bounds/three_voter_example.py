"""Table 1 (introduction) of the text: three veto holders, losses 1 or 2 with equal
independent probabilities, public benefit 9.

We solve the mechanism-design linear program from first principles, in exact
rational arithmetic (own simplex with Bland's rule, Fractions only).

Model (private vetoes, no public chamber).  A profile is S, the set of voters
with high loss.  For each S the mechanism proposes with probability x_S a
constant offer; T_{S,i} = x_S * (offer to i) is the unconditional expected
payment.  Constant offers are without loss: replacing a lottery of passing
offers by its conditional mean keeps truthful payoffs and the budget and, by
convexity of the positive part, weakly lowers every deviation payoff.

  0 <= x_S <= 1
  T_{S,i} >= c_i(S) x_S              (every veto holder must accept)
  sum_i T_{S,i} <= K x_S             (each realised bill within capacity K)
  IC, for every i, S and the other report r:  with S' the reported profile,
     T_{S,i} - c x_S >= a(c,r) * [T_{S',i} - c x_{S'}]_+ ,
  where c is the true loss of i, a(low,high) = pass probability of an
  inflated claim, a(high,low) = 1.  The deviator is decisive (veto), hence
  the positive part.  The constraint is linear: LHS >= 0 and LHS >= a*arg.

Objective: sum_S P_S g_S x_S with g_S = 9 - 3 - |S|, P_S = 1/8.
Public losses: x_S = 1 iff cost of S <= K (no incentive constraints).
"""
from fractions import Fraction as F
from itertools import combinations, product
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


# ------------------------------------------------------------ the model
def veto_lp(n, low, high, K, a_inflate, prior, G, extra_rows=None, objective=None):
    """Variables: x_S (index sidx[S]) then T_{S,i}.
    prior: dict S->prob.  Returns (status, value, x-dict, T-dict, rows, idx)."""
    sets = [frozenset(c) for k in range(n + 1) for c in combinations(range(n), k)]
    sidx = {S: j for j, S in enumerate(sets)}
    nv = len(sets)
    tidx = {}
    for S in sets:
        for i in range(n):
            tidx[(S, i)] = nv
            nv += 1

    def cost(S, i):
        return high[i] if i in S else low[i]

    rows = []
    for S in sets:
        rows.append(({sidx[S]: 1}, '<=', 1))
        for i in range(n):
            rows.append(({tidx[(S, i)]: 1, sidx[S]: -cost(S, i)}, '>=', 0))
        bud = {tidx[(S, i)]: 1 for i in range(n)}
        bud[sidx[S]] = F(-K)
        rows.append((bud, '<=', 0))
    for S in sets:
        for i in range(n):
            c = cost(S, i)
            Sp = S - {i} if i in S else S | {i}
            a = F(1) if i in S else F(a_inflate)  # high claiming low always passes
            # LHS >= a*(T_{S',i} - c x_{S'})   (LHS >= 0 already implied)
            if a != 0:
                row = {tidx[(S, i)]: 1, sidx[S]: -c}
                row[tidx[(Sp, i)]] = row.get(tidx[(Sp, i)], 0) - a
                row[sidx[Sp]] = row.get(sidx[Sp], 0) + a * c
                rows.append((row, '>=', 0))
    if extra_rows:
        rows += extra_rows(sidx, tidx)
    if objective is None:
        obj = {}
        for S in sets:
            g = F(G) - sum(cost(S, i) for i in range(n))
            obj[sidx[S]] = prior[S] * g
    else:
        obj = objective(sidx, tidx)
    st, val, sol = lp_max(nv, obj, rows)
    if st != 'optimal':
        return st, None, None, None, sets, sidx
    xs = {S: sol[sidx[S]] for S in sets}
    Ts = {k: sol[j] for k, j in tidx.items()}
    return st, val, xs, Ts, sets, sidx


def layer_avg(xs, n):
    out = []
    for k in range(n + 1):
        L = [v for S, v in xs.items() if len(S) == k]
        out.append(sum(L) / len(L))
    return out


def recursion_X(n, b, a):
    """Theorem 5 recursion."""
    X = [F(1) if b >= 0 else F(0)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        elif a == 0:
            X.append(F(1))
        else:
            X.append(X[k] * min(F(1), F(b - k) / (a * (n - k))))
    return X


def main():
    ok = True
    n, G = 3, F(9)
    low, high = [F(1)] * 3, [F(2)] * 3
    sets = [frozenset(c) for k in range(n + 1) for c in combinations(range(n), k)]
    Q = {S: F(1, 8) for S in sets}
    g = [G - 3 - k for k in range(n + 1)]
    B = [F(1, 8) * (1 if k in (0, 3) else 3) for k in range(n + 1)]
    WG = sum(B[k] * g[k] for k in range(n + 1))
    print("first-best value W^G =", WG)
    ok &= WG == F(9, 2)

    printed = {
        "6, private losses (no checks)": (6, 1, [1, 1, 1, 1], F(0)),
        "5, publicly observed losses": (5, None, [1, 1, 1, 0], F(1, 12)),
        "5, half of inflated claims caught": (5, F(1, 2), [1, 1, 1, 0], F(1, 12)),
        "5, no checks on reports": (5, 1, [1, F(2, 3), F(1, 3), 0], F(4, 9)),
        "below 3 (K=29/10, no checks)": (F(29, 10), 1, [0, 0, 0, 0], F(1)),
        "below 3 (K=29/10, perfect checks a=0)": (F(29, 10), 0, [0, 0, 0, 0], F(1)),
        "6, perfect checks a=0": (6, 0, [1, 1, 1, 1], F(0)),
    }
    values = {}
    for name, (K, a, xprint, lossprint) in printed.items():
        K = F(K)
        if a is None:  # public losses: pass iff affordable
            xs = {S: F(1) if 3 + len(S) <= K else F(0) for S in sets}
            val = sum(Q[S] * (G - 3 - len(S)) * xs[S] for S in sets)
            lay = layer_avg(xs, n)
        else:
            st, val, xs, Ts, _, _ = veto_lp(n, low, high, K, a, Q, G)
            assert st == 'optimal', st
            lay = layer_avg(xs, n)
        loss = (WG - val) / WG
        values[name] = val
        b = K - 3
        Xrec = recursion_X(n, b, F(a) if a is not None else F(0))
        good = [F(v) for v in xprint] == lay and loss == lossprint
        if a is not None:
            good &= Xrec == lay
        ok &= good
        print(f"{name:42s} LP value {str(val):6s} layer averages {[str(v) for v in lay]} "
              f"loss share {loss}  recursion X {[str(v) for v in Xrec]}  {'OK' if good else 'MISMATCH'}")

    # uniqueness of the layer averages at the optimum (row: 5, no checks)
    K, a = F(5), F(1)
    opt = values["5, no checks on reports"]
    for k in range(n + 1):
        for sgn in (+1, -1):
            def extra(sidx, tidx, k=k):
                obj = {}
                for S in sets:
                    obj[sidx[S]] = Q[S] * (G - 3 - len(S))
                return [(obj, '>=', opt)]

            def objective(sidx, tidx, k=k, sgn=sgn):
                return {sidx[S]: sgn for S in sets if len(S) == k}
            st, val, xs, Ts, _, _ = veto_lp(n, low, high, K, a, Q, G, extra_rows=extra, objective=objective)
            ext = sgn * val / len([S for S in sets if len(S) == k])
            print(f"  among optimal mechanisms (K=5, no checks): {'max' if sgn > 0 else 'min'} layer-{k} average = {ext}")
            ok &= ext == [F(1), F(2, 3), F(1, 3), F(0)][k]

    # the four numbers in the text under the table
    v5 = values["5, no checks on reports"]
    lost_allhigh = B[3] * g[3]
    lost_affordable = sum(B[k] * g[k] * (1 - [F(1), F(2, 3), F(1, 3)][k]) for k in range(3))
    print("value with 5 units, no checks =", v5, "; first best =", WG,
          "; lost =", WG - v5, "; from all-high state =", lost_allhigh,
          "; from truthful reporting in affordable states =", lost_affordable)
    ok &= v5 == F(5, 2) and lost_allhigh == F(3, 8) and lost_affordable == F(13, 8) and WG - v5 == 2

    # explicit contract of Theorem 5 for K=5, no checks: check it is feasible
    # and attains 5/2 (payments: high 2, low 1 + a d X_{k+1}/X_k)
    X = recursion_X(3, F(2), F(1)) + [F(0)]
    for k in range(3):
        if X[k] > 0:
            lowpay = 1 + X[k + 1] / X[k]
            bill = (3 - k) * lowpay + 2 * k
            print(f"  contract k={k}: proposal prob {X[k]}, low offer {lowpay}, high offer 2, bill {bill}")
            ok &= bill <= 5

    # worst case over the prior class (4) with p = 1/2 for the optimal contract:
    # min over P of retained share of the anonymous contract X equals value at Q.
    for name, (K, a) in {"5, no checks": (F(5), F(1)), "5, a=1/2": (F(5), F(1, 2))}.items():
        Xc = recursion_X(3, K - 3, a)
        # LP in w = P/(P.g): minimise sum_S w_S g_S X_|S| s.t. sum w g = 1, w_{Si} <= w_S (p=1/2)
        idx = {S: j for j, S in enumerate(sets)}
        rows = [({idx[S]: G - 3 - len(S) for S in sets}, '==', 1)]
        for S in sets:
            for i in range(3):
                if i not in S:
                    rows.append(({idx[S | {i}]: 1, idx[S]: -1}, '<=', 0))
        obj = {idx[S]: -(G - 3 - len(S)) * Xc[len(S)] for S in sets}
        st, val, w = lp_max(len(sets), obj, rows)
        worst_retained = -val
        st2, valQ, _, _, _, _ = veto_lp(3, low, high, K, a, Q, G)
        print(f"  {name}: min over class (4) of retained share of contract X = {worst_retained}; "
              f"optimal retained share at independent prior = {valQ / WG}")
        ok &= worst_retained == valQ / WG
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
