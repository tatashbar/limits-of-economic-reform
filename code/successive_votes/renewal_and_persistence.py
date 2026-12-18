"""Section 12, successive votes: Proposition 12.2, Theorem 12.3, the table of fiscal histories, Proposition 12.4,
Theorems 12.7 to 12.10.

1. Renewal (exact, fractions and sympy): the official's choice, Proposition 12.2, Theorem 12.3 with the matching
   rule for 200 rational (p, y) and every deviation, the table of four fiscal histories, 0.658659, 17/4,
   Proposition 12.4; the upper bound by iterating the one-start linear program (floating point).
2. Theorem 12.7 under Markov costs: thresholds b0, b1, b2 on 63 parameter points, the attainment constructions as
   promise graphs with every deviation, the welfare numbers 11/16, 3/4, 65.8659 percent and b2(r) = 1 + 3/(4 - r)
   (exact).
3. Theorem 12.8: the identities (sympy), 1,008 exact stationary rules, and an independent linear feasibility check
   of optimality (floating point); the stationary share 3873/6023.
4. Theorem 12.9: the rule with one remembered claim at 245 parameter points, strict gain and closed form (exact).
5. Theorem 12.10: the promise-tree formulation against the known optima at r = 0 and r = 1 (floating point).
Needs numpy, scipy, sympy. About 80 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/successive_votes/renewal_and_persistence.py and ends with RESULT: PASS or RESULT: FAIL.
"""
import random
from fractions import Fraction as Fr
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json, sys


def part_renewal():
    """Checks for Section 12: Proposition 12.2, Theorem 12.3, the table of
    four fiscal histories, the history-blind threshold 17/4, and Proposition 12.4.

    Exact (fractions / sympy):
      * the official's choice: enumerating honour/default and the three agendas gives
        'honour exactly when b' <= C_j(d) = min{5, 6-d+2-m_j}' on a grid of bills;
      * Proposition 12.2: threshold E = 5 - C_j(d)/2; the fixed offers 2 + delta T_i^j
        split in common proportions are feasible and all reports/ballots optimal;
      * Theorem 12.3: F is continuous with the stated slopes, the contraction factor
        9/32, the fixed point y, the closed forms of W* and W^G; the matching
        stationary rule is checked exactly for 200 rational (p, y): nonnegative
        present payments, total E + delta C_j(d), continuation M*/2 per voter,
        every unilateral report and ballot deviation, welfare W*;
      * the table of four fiscal histories, the shares 0.658659 and 1/4, W* = 4/3, W^G = 16/3,
        the bound 1/30 and the veto at offer (1.1, 1.4);
      * the history-blind threshold 17/4 and its fixed offer;
      * Proposition 12.4: threshold 5 - C_j(d)/2 with retry, the repeated fixed offers.
    Numerical (LP, HiGHS): the upper bound of Theorem 12.3 by iterating the one-start
      linear program (ex post truth with vetoes, lotteries, per-draw cap z + 2 on
      effective compensation) to its fixed point, for random p and b; the value must
      equal F(y) and the welfare fixed point must equal W*.
    """


    ok_all = True


    def check(cond, msg):
        nonlocal ok_all
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            ok_all = False


    delta = Fr(1, 2)
    beta = delta ** 2
    TAX = {"A": (Fr(1), Fr(1)), "B": (Fr(0), Fr(2))}
    MJ = {"A": Fr(2), "B": Fr(4)}


    def C(j, d):
        return min(Fr(5), 6 - d + 2 - MJ[j])


    # --- the official's choice ------------------------------------------------
    count = 0
    for j in "AB":
        other = "B" if j == "A" else "A"
        for d in (Fr(0), Fr(2)):
            res = 6 - d + 2
            for k in range(0, 41):
                bill = Fr(k, 4)
                options = []
                for honour in (True, False):
                    for agenda in ("own", "other", "none"):
                        cost = (bill if honour else 0) + (MJ[j] if agenda == "own" else MJ[other] if agenda == "other" else 0)
                        if cost > res:
                            continue
                        pay = {"own": 20, "other": 8, "none": 0}[agenda] - (bill if honour else 5)
                        options.append((pay, honour, agenda))
                        count += 1
                best = max(o[0] for o in options)
                honours = any(o[1] for o in options if o[0] == best)   # ties favour honour
                if honours != (bill <= C(j, d)):
                    check(False, f"official {j}, d={d}, bill {bill}")
    check(True, f"official honours exactly when b' <= C_j(d) ({count} feasible options on the bill grid)")
    check([C("A", 0), C("A", 2), C("B", 0), C("B", 2)] == [5, 4, 4, 2], "C_j(d) column 5,4,4,2")

    # --- Proposition 12.2 -------------------------------------------------------
    for j in "AB":
        for d in (Fr(0), Fr(2)):
            Cj = C(j, d)
            thr = 5 - Cj / 2
            need = 4 + delta * sum(TAX[j])
            check(need == 5, f"two-high requirement 4 + delta sum T = {need}")
            E = thr
            offers = [2 + delta * TAX[j][i] for i in (0, 1)]
            tot = sum(offers)
            cur = [o * E / (E + delta * Cj) for o in offers]
            fut = [(o - c) / delta for o, c in zip(offers, cur)]
            ok = sum(cur) <= E and sum(fut) <= Cj and all(c >= 0 for c in cur + fut) and tot <= E + delta * Cj
            for i in (0, 1):
                for cost in (1, 2):
                    net = offers[i] - cost - delta * TAX[j][i]
                    ok = ok and net >= 0
            check(ok, f"Prop 12.2 office {j}, d={d}: threshold E = {thr} feasible with fixed offers")
            check(E + delta * Cj == 5, "   and E + delta C = 5 exactly at the threshold")


    # --- Theorem 12.3 ----------------------------------------------------------
    def pis(p):
        return [(1 - p) ** 2, 2 * p * (1 - p), p ** 2]


    def X(k, y):
        if k == 0:
            return Fr(1) if y >= 0 else Fr(0)
        if k == 1:
            return min(y / 2, Fr(1)) if y >= 1 else Fr(0)
        return Fr(1) if y >= 2 else Fr(0)


    def F(y, p):
        pi = pis(p)
        return sum(pi[k] * (y - k) * X(k, y) for k in range(3))


    def Wstar(y, p):
        pi = pis(p)
        g = [5, 4, 3]
        num = sum(pi[k] * g[k] * X(k, y) for k in range(3))
        den = 1 - beta * sum(pi[k] * X(k, y) for k in range(3))
        return num / den


    # continuity and slopes
    random.seed(11)
    for _ in range(20):
        p = Fr(random.randint(1, 99), 100)
        pi = pis(p)
        for brk in (0, 1, 2):
            e = Fr(1, 10 ** 9)
            if abs(F(Fr(brk) - e, p) - F(Fr(brk), p)) > Fr(1, 10 ** 8):
                check(False, f"continuity of F at {brk}")
        smax = max(Fr(1), pi[0] + Fr(3, 2) * pi[1])
        check(smax == max(Fr(1), 1 + p - 2 * p * p) and smax <= Fr(9, 8), f"p={p}: max slope {smax} <= 9/8")
    check(max(1 + Fr(k, 1000) - 2 * Fr(k, 1000) ** 2 for k in range(1001)) == Fr(9, 8), "max of 1+p-2p^2 is 9/8 at p = 1/4")


    def actual_rule(p, y):
        """Matching stationary rule. Returns dict profile -> (x, effective P)."""
        rule = {}
        for c in [(1, 1), (1, 2), (2, 1), (2, 2)]:
            k = sum(1 for ci in c if ci == 2)
            x = X(k, y)
            if y >= 2:
                P = ((2 + y) / 2, (2 + y) / 2)
            else:
                P = tuple(Fr(2) if ci == 2 else (2 + y - 2 * k) / (2 - k) if k < 2 else Fr(0) for ci in c)
            rule[c] = (x, P)
        return rule


    nchk = 0
    for trial in range(200):
        p = Fr(random.randint(1, 99), 100)
        y = Fr(random.randint(0, 250), 100)
        if y < 0:
            continue
        b = y - beta * F(y, p)
        if b > 2:
            continue
        for j in "AB":
            for d in (Fr(0), Fr(2)):
                Cj = C(j, d)
                E = b + 3 - Cj / 2
                if E < 0:
                    continue
                Mstar = F(y, p)
                rule = actual_rule(p, y)
                pi_prof = {(1, 1): (1 - p) ** 2, (1, 2): p * (1 - p), (2, 1): p * (1 - p), (2, 2): p ** 2}
                ok = True
                # present amounts
                for c, (x, P) in rule.items():
                    if x == 0:
                        continue
                    A = [P[i] + delta * TAX[j][i] - beta * Mstar / 2 for i in (0, 1)]
                    ok = ok and all(a >= 0 for a in A) and sum(A) == E + delta * Cj
                # continuation utilities: U_i = sum pi x (A_i - c_i - delta T_i + beta U_i)
                U = []
                for i in (0, 1):
                    num = sum(pi_prof[c] * x * (P[i] + delta * TAX[j][i] - beta * Mstar / 2 - c[i] - delta * TAX[j][i])
                              for c, (x, P) in rule.items())
                    den = 1 - beta * sum(pi_prof[c] * x for c, (x, P) in rule.items())
                    U.append(num / den)
                ok = ok and U[0] == Mstar / 2 and U[1] == Mstar / 2
                # incentives: payoff on passage = A_i - c_i - delta T_i + beta U_i ; refusal = 0 (closure)
                for c, (x, P) in rule.items():
                    for i in (0, 1):
                        def val(rep, ballot_opt=True):
                            prof = (rep, c[1]) if i == 0 else (c[0], rep)
                            xx, PP = rule[prof]
                            if xx == 0:
                                return Fr(0)
                            # other voter approves (truthful, sincere)?
                            o = 1 - i
                            net_o = PP[o] - c[o]
                            if net_o < 0:
                                return Fr(0)
                            net = PP[i] - c[i]
                            return xx * max(Fr(0), net)
                        truth_net = P[i] - c[i]
                        if x > 0:
                            ok = ok and truth_net >= 0
                        truth = x * truth_net if x > 0 else Fr(0)
                        for rep in (1, 2):
                            ok = ok and truth >= val(rep)
                            nchk += 1
                # welfare
                W = sum(pi_prof[c] * x * (5 - (sum(c) - 2)) for c, (x, P) in rule.items()) / \
                    (1 - beta * sum(pi_prof[c] * x for c, (x, P) in rule.items()))
                ok = ok and W == Wstar(y, p)
                if not ok:
                    check(False, f"matching rule p={p}, y={y}, office {j}, d={d}")
    check(True, f"matching rule: budget, nonnegativity, continuation M*/2, {nchk} deviation comparisons, welfare W*")

    # --- the table of four fiscal histories --------------------------------------------------
    p = Fr(1, 2)
    s10 = sp.sqrt(10)
    rows = []
    for (j, d) in [("A", Fr(0)), ("A", Fr(2)), ("B", Fr(0)), ("B", Fr(2))]:
        Cj = C(j, d)
        E = Fr(5, 2)
        b = E + Cj / 2 - 3
        one_pair = 5 - Cj / 2
        renewal = 3 + 2 - beta * (2 - 2 * p) - Cj / 2
        rows.append((j, d, Cj, b, one_pair, renewal))
    check([r[3] for r in rows] == [2, Fr(3, 2), Fr(3, 2), Fr(1, 2)], "b column 2, 3/2, 3/2, 1/2")
    check([r[4] for r in rows] == [Fr(5, 2), 3, 3, 4], "one-pair column 5/2, 3, 3, 4")
    check([r[5] for r in rows] == [Fr(9, 4), Fr(11, 4), Fr(11, 4), Fr(15, 4)], "renewal column 9/4, 11/4, 11/4, 15/4")
    ysym = sp.symbols("y")
    # middle rows: F(y) = y^2/4 on [1,2)
    Fmid = sp.Rational(1, 4) * ysym + sp.Rational(1, 2) * (ysym - 1) * ysym / 2
    check(sp.simplify(Fmid - ysym ** 2 / 4) == 0, "F(y) = y^2/4 on [1,2) at p = 1/2")
    ymid = [r for r in sp.solve(sp.Eq(ysym, sp.Rational(3, 2) + ysym ** 2 / 16), ysym) if 1 <= r < 2][0]
    check(sp.simplify(ymid - (8 - 2 * s10)) == 0, f"y = 8 - 2 sqrt 10 = {sp.N(ymid, 10)}")
    check(sp.simplify(ymid / 2 - (4 - s10)) == 0, "optimal X_1 = 4 - sqrt 10")
    X1 = 4 - s10
    Wm = (sp.Rational(5, 4) + sp.Rational(1, 2) * 4 * X1) / (1 - sp.Rational(1, 4) * (sp.Rational(1, 4) + sp.Rational(1, 2) * X1))
    WG = sp.Rational(4) / (1 - sp.Rational(1, 4))
    check(abs(sp.N(Wm / WG, 15) - sp.Float("0.658659", 15)) < 5e-7, f"middle rows share {sp.N(Wm/WG, 12)}")
    ylast = Fr(1, 2) / (1 - beta * Fr(1, 4))
    check(ylast == Fr(8, 15), "last row y = 8/15")
    check(Wstar(ylast, p) == Fr(4, 3) and Fr(4) / (1 - beta) == Fr(16, 3), "last row W* = 4/3, W^G = 16/3")
    check(Wstar(Fr(2) + Fr(1, 4), p) / (Fr(4) / (1 - beta)) == 1, "first row retains all gains")
    check(beta * F(Fr(8, 15), p) == Fr(1, 30), "beta F(8/15) = 1/30")
    check(Fr(14, 10) - 1 - delta * 2 + Fr(1, 30) < 0 and Fr(11, 10) + Fr(14, 10) == Fr(5, 2),
          "offer (1.1,1.4): second voter vetoes (0.4 - 1 + 1/30 < 0); total 5/2 = E")

    # history-blind schedules
    cap = min(C(j, d) for j in "AB" for d in (Fr(0), Fr(2)))
    check(cap == 2, "bill capacity common to all histories = 2")
    worst = [max(TAX[j][i] for j in "AB") for i in (0, 1)]
    check(worst == [1, 2], "worst levies 1 and 2")
    # rents >= 2*(1-p)*1 ; rents <= (E + delta*cap - delta*sum(worst) - 2(1+p)) / (1-beta)
    E_hb = 2 * (1 - p) * (1 - beta) + delta * sum(worst) + 2 * (1 + p) - delta * cap
    check(E_hb == Fr(17, 4), f"history-blind threshold {E_hb}")
    offers = [2 + delta * worst[i] - beta / 2 for i in (0, 1)]
    check(sum(offers) == E_hb + delta * cap, "fixed offers 2 + delta max T - beta/2 use exactly E + delta*2")
    Vc = (2 - beta / 2 - Fr(3, 2)) / (1 - beta)
    check(Vc == Fr(1, 2), "worst-tax continuation value 1/2")
    check(all(o - c - delta * worst[i] + beta * Vc >= 0 for i, o in enumerate(offers) for c in (1, 2)),
          "every type approves in its worst regime")
    check(Fr(15, 4) == max(r[5] for r in rows), "public-state conditioning threshold 15/4")

    # separate financing
    for j in "AB":
        for d in (Fr(0), Fr(2)):
            Cp = min(Fr(5), 6 - d + 2)
            check(0 <= Cp - C(j, d) <= MJ[j], f"separate financing {j}, d={d}: 0 <= C'-C = {Cp - C(j,d)} <= m_j")

    # --- Proposition 12.4 ------------------------------------------------------
    for pp in [Fr(1, 10), Fr(1, 2), Fr(9, 10)]:
        for j in "AB":
            for d in (Fr(0), Fr(2)):
                Cj = C(j, d)
                # lower: sum >= 2(1-p)/(1-beta); upper: (E + C/2 - 1 - 2(1+p))/(1-beta)
                Ethr = 2 * (1 - pp) + 1 + 2 * (1 + pp) - Cj / 2
                check(Ethr == 5 - Cj / 2, f"retry threshold p={pp}, {j}, d={d}: {Ethr}")
                # repeated fixed offers: per voter utility (1-p)/(1-beta), net on passage 2 - c >= 0
                u = sum(pr * (2 - c) for pr, c in [(1 - pp, 1), (pp, 2)]) / (1 - beta)
                check(u == (1 - pp) / (1 - beta), "   repeated fixed offers give each voter exactly (1-p)/(1-beta)")
    check(Fr(5, 2) - Fr(9, 4) == beta * (2 - 2 * Fr(1, 2)), "the extra quarter equals beta (2 - 2p)")


    # --- LP fixed point for the upper bound of Theorem 12.3 -------------------
    PROF = [(1, 1), (1, 2), (2, 1), (2, 2)]


    def one_start_lp(p, z, weights):
        """max sum_theta pi(theta)*obj(theta) subject to ex post IC with veto, cap (z+2)x.
        weights: 'utility' -> sum P - sum c x ;  else dict k -> welfare weight per adoption."""
        pi = {(1, 1): (1 - p) ** 2, (1, 2): p * (1 - p), (2, 1): p * (1 - p), (2, 2): p ** 2}
        idx = {}
        for c in PROF:
            idx[("x", c)] = len(idx)
            for i in (0, 1):
                idx[("m", c, i)] = len(idx)
        A, bb = [], []
        def row(d_, r_):
            A.append(d_); bb.append(r_)
        for c in PROF:
            row({idx[("m", c, 0)]: 1, idx[("m", c, 1)]: 1, idx[("x", c)]: -(z + 2)}, 0)
            for i in (0, 1):
                row({idx[("m", c, i)]: -1, idx[("x", c)]: c[i]}, 0)
        for c in PROF:
            for i in (0, 1):
                r = (3 - c[0], c[1]) if i == 0 else (c[0], 3 - c[1])
                s = len(idx); idx[("s", c, i)] = s
                row({idx[("m", r, i)]: 1, idx[("x", r)]: -c[i], s: -1}, 0)
                row({idx[("m", c, i)]: -1, idx[("x", c)]: c[i], s: 1}, 0)
        nv = len(idx)
        Am = np.zeros((len(A), nv))
        for k_, d_ in enumerate(A):
            for a_, v_ in d_.items():
                Am[k_, a_] += v_
        cost = np.zeros(nv)
        for c in PROF:
            if weights == "utility":
                cost[idx[("m", c, 0)]] -= pi[c]; cost[idx[("m", c, 1)]] -= pi[c]
                cost[idx[("x", c)]] += pi[c] * sum(c)
            else:
                k = sum(1 for ci in c if ci == 2)
                cost[idx[("x", c)]] -= pi[c] * weights[k]
        bounds = [(0, None)] * nv
        for c in PROF:
            bounds[idx[("x", c)]] = (0, 1)
        res = linprog(cost, A_ub=Am, b_ub=np.array(bb, float), bounds=bounds, method="highs")
        assert res.status == 0
        return -res.fun


    random.seed(21)
    for trial in range(12):
        p = random.uniform(0.05, 0.95)
        b = random.uniform(-0.3, 2.0)
        bet = 0.25
        Mv = 0.0
        for _ in range(200):
            Mv = one_start_lp(p, b + bet * Mv, "utility")
        # exact-ish y by iteration of the contraction
        def Ff(yv):
            pi = [(1 - p) ** 2, 2 * p * (1 - p), p ** 2]
            X0 = 1.0 if yv >= 0 else 0.0
            X1 = min(yv / 2, 1.0) if yv >= 1 else 0.0
            X2 = 1.0 if yv >= 2 else 0.0
            return pi[0] * yv * X0 + pi[1] * (yv - 1) * X1 + pi[2] * (yv - 2) * X2, (X0, X1, X2), pi
        yv = b
        for _ in range(400):
            yv = b + bet * Ff(yv)[0]
        Fy, Xs, pi = Ff(yv)
        check(abs(Mv - Fy) < 1e-7, f"p={p:.3f}, b={b:.3f}: LP fixed point M = {Mv:.8f}, F(y) = {Fy:.8f}")
        Wv = 0.0
        for _ in range(300):
            Wv = one_start_lp(p, yv, {0: 5 + bet * Wv, 1: 4 + bet * Wv, 2: 3 + bet * Wv})
        Ws = sum(pi[k] * (5 - k) * Xs[k] for k in range(3)) / (1 - bet * sum(pi[k] * Xs[k] for k in range(3)))
        check(abs(Wv - Ws) < 1e-7, f"   welfare fixed point {Wv:.8f} vs W* = {Ws:.8f}")

    return bool(ok_all)


def part_markov_thresholds():
    """Exact checks of Theorem 12.7 (entry thresholds b0, b1, b2 under Markov costs),
    of the attainment constructions after it, of the welfare numbers
    (11/16, 3/4, 65.8659 percent) and of the threshold curve b2(r) = 1 + 3/(4 - r).

    Model (two households, delta = 1/2, beta = 1/4): each pair a household's cost is
    1 + h with h in {0, 1}; next bit is high with probability p(1-r) + r h.
    b is the money per pair above taxes and two low costs, so the net-of-levy
    capacity per pair is 2 + b.  A failed pair closes the program.

    Everything is computed independently: the planner's stopping values by exact
    policy enumeration, and every construction by solving the value equations of a
    finite promise graph and checking every one-shot report and ballot deviation.
    """

    BETA = F(1, 4)
    PROFILES = tuple(product((0, 1), repeat=2))
    FAIL = []


    def check(cond, text):
        if not cond:
            FAIL.append(text)
            print("FAIL:", text)


    def kernel(p, r):
        def hi(h):
            return p * (1 - r) + r * h
        return {c: {d: (hi(c[0]) if d[0] else 1 - hi(c[0])) * (hi(c[1]) if d[1] else 1 - hi(c[1]))
                    for d in PROFILES} for c in PROFILES}


    def solve(A, y):
        """Exact Gauss-Jordan elimination over the rationals."""
        n = len(A)
        M = [list(map(F, row)) + [F(v)] for row, v in zip(A, y)]
        for col in range(n):
            piv = next(i for i in range(col, n) if M[i][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [v / pv for v in M[col]]
            for i in range(n):
                if i != col and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[col])]
        return [M[i][n] for i in range(n)]


    def evaluate(graph, p, r, b, tau=(F(1, 2), F(1, 2))):
        """graph: node -> {claimed profile: (prob, (price0, price1), next node)}.
        Prices are net of the levy; household flow on passage is price - (1 + h).
        Returns values V[node][true profile][i], welfare W[node][true profile],
        and the list of violated conditions (empty if the graph is a valid rule)."""
        P = kernel(p, r)
        nodes = list(graph)
        idx = {}
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):          # 2 = welfare
                    idx[n, c, i] = len(idx)
        A = [[F(0)] * len(idx) for _ in idx]
        y = [F(0)] * len(idx)
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):
                    row = idx[n, c, i]
                    A[row][row] += 1
                    if c not in graph[n]:
                        continue
                    x, prices, nxt = graph[n][c]
                    y[row] = x * ((5 - sum(c)) if i == 2 else prices[i] - 1 - c[i])
                    for d in PROFILES:
                        A[row][idx[nxt, d, i]] -= x * BETA * P[c][d]
        sol = solve(A, y)
        V = {n: {c: [sol[idx[n, c, i]] for i in (0, 1)] for c in PROFILES} for n in nodes}
        W = {n: {c: sol[idx[n, c, 2]] for c in PROFILES} for n in nodes}
        bad = []
        for n in nodes:
            for c, (x, prices, nxt) in graph[n].items():
                if not (0 <= x <= 1):
                    bad.append((n, c, "probability"))
                if x > 0:
                    if sum(prices) > 2 + b:
                        bad.append((n, c, "funding"))
                    if min(pr + t for pr, t in zip(prices, tau)) < 0:
                        bad.append((n, c, "gross payment negative"))
            for c in PROFILES:
                for i in (0, 1):
                    truth = V[n][c][i]
                    if c in graph[n] and graph[n][c][0] > 0:
                        x, prices, nxt = graph[n][c]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        if acc < 0:
                            bad.append((n, c, i, "participation"))
                    lie = list(c); lie[i] = 1 - lie[i]; lie = tuple(lie)
                    dev = F(0)
                    if lie in graph[n] and graph[n][lie][0] > 0:
                        x, prices, nxt = graph[n][lie]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        dev = x * max(F(0), acc)
                    if dev > truth:
                        bad.append((n, c, i, "report"))
        return V, W, bad


    def planner(p, r, b):
        """Planner stopping values M_k = max(0, b - k + beta (P M)_k) on counts, exact.
        Returns M and the continuation expressions E_k = b - k + beta (P M)_k."""
        P = kernel(p, r)
        rep = {0: (0, 0), 1: (1, 0), 2: (1, 1)}
        Q = {k: {j: sum(P[rep[k]][d] for d in PROFILES if sum(d) == j) for j in range(3)} for k in range(3)}
        for S in product((0, 1), repeat=3):
            A = [[(1 if k == j else 0) - (S[k] * BETA * Q[k][j]) for j in range(3)] for k in range(3)]
            y = [S[k] * (b - k) for k in range(3)]
            M = solve(A, y)
            E = [b - k + BETA * sum(Q[k][j] * M[j] for j in range(3)) for k in range(3)]
            if all(M[k] == max(F(0), E[k]) for k in range(3)):
                return M, E
        raise AssertionError("no fixed point")


    def thresholds(p, r):
        l, m = 1 - p + p * r, (1 - p) * (1 - r)
        a, d = l * l, l * m
        b1 = (1 - BETA * a) / (1 - BETA * (a - d))
        b2 = 2 * p + 2 * (1 - p) * (1 - BETA) / (1 - BETA * r)
        return l, m, a, d, b1, b2


    def main():
        grid = [(F(i, 8), F(j, 8)) for i in range(1, 8) for j in range(9)]
        eps = F(1, 10**9)
        ncon = 0
        for p, r in grid:
            l, m, a, d, b1, b2 = thresholds(p, r)
            check(0 < b1 <= 1 < b2 <= 2, "ordering b1 <= 1 < b2 <= 2 at %s %s" % (p, r))
            # Theorem 12.7, necessity: the planner expression vanishes exactly at b_k and is
            # negative just below it (it is strictly increasing in b).
            for k, bk in enumerate((F(0), b1, b2)):
                M, E = planner(p, r, bk)
                check(E[k] == 0, "E_%d(b_%d) = 0 at p=%s r=%s" % (k, k, p, r))
                M2, E2 = planner(p, r, bk - eps)
                check(E2[k] < 0, "E_%d below b_%d negative" % (k, k))
                for j in range(k + 1, 3):
                    check(E[j] < 0, "higher layer %d closed at b_%d" % (j, k))
            M, E = planner(p, r, b1)
            check(M == [1 / (1 - BETA * (a - d)), 0, 0], "M at b1")
            M, E = planner(p, r, b2)
            check(M == [(b2 - 2 * p) / (1 - BETA) - (k - 2 * p) / (1 - BETA * r) for k in range(3)], "M at b2")
            # Attainment at b2: net prices 1 + b2/2 forever, reports ignored.
            g = {"S": {c: (F(1), (1 + b2 / 2, 1 + b2 / 2), "S") for c in PROFILES}}
            V, W, bad = evaluate(g, p, r, b2)
            check(not bad, "two-high construction %s" % bad[:2])
            for c in PROFILES:
                for i in (0, 1):
                    check(V["S"][c][i] == (b2 / 2 - p) / (1 - BETA) - (c[i] - p) / (1 - BETA * r), "household value at b2")
            pi = {c: (p if c[0] else 1 - p) * (p if c[1] else 1 - p) for c in PROFILES}
            check(sum(pi[c] * W["S"][c] for c in PROFILES) == (5 - 2 * p) / (1 - BETA), "welfare at b2")
            # Two low costs, 0 <= b <= b1: fund only two lows at 1 + b/2.
            for bb in (F(0), b1 / 2, b1):
                g = {"L": {(0, 0): (F(1), (1 + bb / 2, 1 + bb / 2), "L")}}
                V, W, bad = evaluate(g, p, r, bb)
                check(not bad, "two-low construction b=%s: %s" % (bb, bad[:2]))
                check(V["L"][(0, 0)][0] == bb / (2 * (1 - BETA * a)), "two-low value")
                check(sum(pi[c] * W["L"][c] for c in PROFILES) == 5 * pi[(0, 0)] / (1 - BETA * a), "two-low welfare")
                # High understating against a low gets -1 + b/2 + beta d b/(2(1 - beta a)) <= -1/2.
                check(-1 + bb / 2 + BETA * d * bb / (2 * (1 - BETA * a)) <= F(-1, 2), "understatement bound")
            # One high cost at b1: singleton lottery in the first pair only.
            M0 = 1 / (1 - BETA * (a - d))
            q = (M0 / 2) / (1 + BETA * (a - d) * M0 / 2)
            cut = BETA * d * M0 / 2
            g = {"I": {(0, 0): (F(1), (1 + b1 / 2,) * 2, "L"),
                       (1, 0): (q, (2 - cut, 1 - cut), "L"),
                       (0, 1): (q, (1 - cut, 2 - cut), "L")},
                 "L": {(0, 0): (F(1), (1 + b1 / 2,) * 2, "L")}}
            V, W, bad = evaluate(g, p, r, b1)
            check(not bad, "singleton construction at b1: %s" % bad[:2])
            check(3 - 2 * cut == 2 + b1, "singleton lottery uses exactly 2 + b1")
            check(0 < q <= 1, "q in (0,1]")
            check(V["I"][(1, 0)] == [0, 0], "singleton values zero (indifferent)")
            check(sum(pi[c] * W["I"][c] for c in PROFILES) > 5 * pi[(0, 0)] / (1 - BETA * a), "strict gain at b1")
            ncon += 1
        # Strict monotonicity of b2 in persistence.
        for i in range(1, 8):
            p = F(i, 8)
            vals = [thresholds(p, F(j, 8))[5] for j in range(9)]
            check(all(x < y for x, y in zip(vals, vals[1:])), "b2 increasing in r")
        # Figure 5 numbers at p = 1/2.
        for j in range(9):
            r = F(j, 8)
            check(thresholds(F(1, 2), r)[5] == 1 + F(3) / (4 - r), "b2(r) = 1 + 3/(4-r)")
        check(thresholds(F(1, 2), F(4, 7))[5] == F(15, 8), "b2(4/7) = 15/8")
        check(thresholds(F(1, 2), F(0))[4] == F(15, 16) and thresholds(F(1, 2), F(1))[4] == 1, "b1 endpoints")
        # Welfare numbers, p = 1/2.
        pi1, pi0 = F(1, 2), F(1, 4)
        WG = F(4) / (1 - BETA)
        for b, share in ((F(3, 2), F(11, 16)), (F(7, 4), F(3, 4))):
            Wstar = (5 * pi0 + 4 * pi1 * b / 2) / (1 - BETA)
            check(Wstar / WG == share, "permanent-cost share at b=%s" % b)
            # The one-vote rule of the text at r = 1 (Theorem 12.6, expansion): draw passage
            # once, then repeat the same net prices forever and cancel a later claim that
            # exceeds its assigned price.
            g = {"I": {(0, 0): (F(1), (1 + b / 2,) * 2, "S"),
                       (1, 0): (b / 2, (F(2), b), "S1"), (0, 1): (b / 2, (b, F(2)), "S2")},
                 "S": {(0, 0): (F(1), (1 + b / 2,) * 2, "S")},
                 "S1": {(0, 0): (F(1), (F(2), b), "S1"), (1, 0): (F(1), (F(2), b), "S1")},
                 "S2": {(0, 0): (F(1), (b, F(2)), "S2"), (0, 1): (F(1), (b, F(2)), "S2")}}
            V, W, bad = evaluate(g, F(1, 2), F(1), b)
            check(not bad, "permanent-cost construction b=%s %s" % (b, bad[:2]))
            pi = {c: F(1, 4) for c in PROFILES}
            check(sum(pi[c] * W["I"][c] for c in PROFILES) == Wstar, "permanent-cost welfare as graph")
        # Fresh draws (r = 0), b = 3/2: Theorem 12.3 gives y = 8 - 2 sqrt 10; share 3(5/4+y)/(15-y).
        import math
        y = 8 - 2 * math.sqrt(10)
        s = 3 * (1.25 + y) / (15 - y)
        print("fresh-draw share at b = 3/2: %.7f" % s)
        check(abs(s - 0.658659) < 5e-7, "65.8659 percent")
        # fresh draws at b = 7/4 is the zero-loss boundary 2 - beta(2 - 2p) = 7/4
        check(2 - BETA * (2 - 2 * F(1, 2)) == F(7, 4), "zero loss at 7/4 for fresh draws")
        print("grid points", len(grid), "constructions checked", ncon)
        return bool(not FAIL)


    return main()


def part_stationary_rule():
    """Checks of Theorem 12.8 (best symmetric stationary rule in the middle region).

    1. Symbolic: the three identities of the construction, the identity for
       J(m) - w J(l), the binding upper-bound equation, and the endpoints
       b(0) = b1, b(1) = b2, q(1) = 1 (sympy, exact rational functions).
    2. Exact grid: the stationary rule as a one-node promise graph; values solved from
       the value equations; every report and ballot deviation checked; welfare = W(q*).
    3. Optimality, independent of the proof: for fixed passage (x0, q) the symmetric
       stationary rules form a linear feasibility problem; bisection on q (scipy HiGHS,
       floating point) recovers q* to 1e-7 at sample points.
    """

    BETA = F(1, 4)
    PROFILES = tuple(product((0, 1), repeat=2))
    FAIL = []


    def check(cond, text):
        if not cond:
            FAIL.append(text)
            print("FAIL:", text)


    def kernel(p, r):
        def hi(h):
            return p * (1 - r) + r * h
        return {c: {d: (hi(c[0]) if d[0] else 1 - hi(c[0])) * (hi(c[1]) if d[1] else 1 - hi(c[1]))
                    for d in PROFILES} for c in PROFILES}


    def solve(A, y):
        n = len(A)
        M = [list(map(F, row)) + [F(v)] for row, v in zip(A, y)]
        for col in range(n):
            piv = next(i for i in range(col, n) if M[i][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [v / pv for v in M[col]]
            for i in range(n):
                if i != col and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[col])]
        return [M[i][n] for i in range(n)]


    def evaluate(graph, p, r, b, tau=(F(1, 2), F(1, 2))):
        P = kernel(p, r)
        nodes = list(graph)
        idx = {}
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):
                    idx[n, c, i] = len(idx)
        A = [[F(0)] * len(idx) for _ in idx]
        y = [F(0)] * len(idx)
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):
                    row = idx[n, c, i]
                    A[row][row] += 1
                    if c not in graph[n]:
                        continue
                    x, prices, nxt = graph[n][c]
                    y[row] = x * ((5 - sum(c)) if i == 2 else prices[i] - 1 - c[i])
                    for d in PROFILES:
                        A[row][idx[nxt, d, i]] -= x * BETA * P[c][d]
        sol = solve(A, y)
        V = {n: {c: [sol[idx[n, c, i]] for i in (0, 1)] for c in PROFILES} for n in nodes}
        W = {n: {c: sol[idx[n, c, 2]] for c in PROFILES} for n in nodes}
        bad = []
        for n in nodes:
            for c, (x, prices, nxt) in graph[n].items():
                if not (0 <= x <= 1):
                    bad.append((n, c, "probability"))
                if x > 0:
                    if sum(prices) > 2 + b:
                        bad.append((n, c, "funding"))
                    if min(pr + t for pr, t in zip(prices, tau)) < 0:
                        bad.append((n, c, "gross payment negative"))
            for c in PROFILES:
                for i in (0, 1):
                    truth = V[n][c][i]
                    if c in graph[n] and graph[n][c][0] > 0:
                        x, prices, nxt = graph[n][c]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        if acc < 0:
                            bad.append((n, c, i, "participation"))
                    lie = list(c); lie[i] = 1 - lie[i]; lie = tuple(lie)
                    dev = F(0)
                    if lie in graph[n] and graph[n][lie][0] > 0:
                        x, prices, nxt = graph[n][lie]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        dev = x * max(F(0), acc)
                    if dev > truth:
                        bad.append((n, c, i, "report"))
        return V, W, bad


    def formulas(p, r, w, beta=BETA):
        l, m = 1 - p + p * r, (1 - p) * (1 - r)
        u = (1 + w) / (2 - beta * r * (2 * l + (1 - l) * w * (1 + w)))
        b = 2 * u * (1 - beta * l * (l + (1 - l) * w))
        q = (1 + w) / (2 - beta * r * l * (1 - w))
        return l, m, u, b, q


    def Wq(p, r, q):
        """W(q) = pi' (I - beta D_q P)^{-1} D_q (5,4,3) on counts, exact."""
        P = kernel(p, r)
        rep = {0: (0, 0), 1: (1, 0), 2: (1, 1)}
        Q = [[sum(P[rep[k]][d] for d in PROFILES if sum(d) == j) for j in range(3)] for k in range(3)]
        D = [F(1), q, F(0)]
        A = [[(1 if k == j else 0) - BETA * D[k] * Q[k][j] for j in range(3)] for k in range(3)]
        vals = solve(A, [D[k] * (5 - k) for k in range(3)])
        pi = [(1 - p) ** 2, 2 * p * (1 - p), p * p]
        return sum(a * v for a, v in zip(pi, vals))


    def symbolic():
        p, r, w, be = sp.symbols('p r w beta', positive=True)
        l, m = 1 - p + p * r, (1 - p) * (1 - r)
        u = (1 + w) / (2 - be * r * (2 * l + (1 - l) * w * (1 + w)))
        b = 2 * u * (1 - be * l * (l + (1 - l) * w))
        q = (1 + w) / (2 - be * r * l * (1 - w))
        v = w * u
        J = lambda x: x * u + (1 - x) * v
        d = l * m
        t = l + m - 2 * d
        z = lambda e: sp.simplify(sp.together(e)) == 0
        check(z(u - (b / 2 + be * l * J(l))), "identity u = b/2 + beta l J(l)")
        check(z(v - q * (b - 1 + be * (2 * d * u + t * v))), "identity v = q[b-1+beta(2du+tv)]")
        check(z(u - q * (1 + be * r * J(l))), "identity u = q[1 + beta r J(l)]")
        check(z(J(m) - w * J(l) - u * (1 - w) * (m + (1 - l) * w)), "identity J(m) - wJ(l)")
        check(z((1 - q * be * r * l) * b / 2 + be * (1 - l) * (l - q * r) * v - q * (1 - be * l * l)),
              "binding upper-bound equation at the construction")
        a = l * l
        b1 = (1 - be * a) / (1 - be * (a - d))
        b2 = 2 * p + 2 * (1 - p) * (1 - be) / (1 - be * r)
        check(z(b.subs(w, 0) - b1), "b(0) = b1")
        check(z(b.subs(w, 1) - b2), "b(1) = b2")
        check(z(q.subs(w, 1) - 1), "q(1) = 1")
        # derivative of the numerator of b: 2[1 - beta l^2 - beta l(1-l)(1+2w)]
        N = 2 * (1 + w) * (1 - be * l * (l + (1 - l) * w))
        check(z(sp.diff(N, w) - 2 * (1 - be * l * l - be * l * (1 - l) * (1 + 2 * w))), "numerator derivative")
        # dq/dw has the sign of 2 - 2 beta r l
        check(z(sp.numer(sp.together(sp.diff(q, w))) - (2 - 2 * be * r * l)), "dq/dw numerator")


    def lp_max_q(p, r, b, tol=1e-9):
        """Largest q for which a symmetric stationary rule with two-low passage x0 = 1 and
        singleton passage q exists (floating point LP feasibility + bisection)."""
        import numpy as np
        from scipy.optimize import linprog
        l, m = float(1 - p + p * r), float((1 - p) * (1 - r))
        be, bb = float(BETA), float(b)

        def feasible(x0, q):
            # variables: U, VL, H, y0, yH, yL  (scaled net prices y = passage * price)
            # continuation of i given (own, other) current bits
            def E(own, oth):
                lo_i = l if own == 0 else m
                lo_j = l if oth == 0 else m
                # coefficients on U, VL, H
                return np.array([lo_i * lo_j, lo_i * (1 - lo_j), (1 - lo_i) * lo_j, 0, 0, 0])
            Aeq, beq, Aub, bub = [], [], [], []
            e = lambda k: np.eye(6)[k]
            # values
            Aeq.append(e(0) - (e(3) - x0 * 0) - x0 * be * E(0, 0)); beq.append(-x0)      # U = y0 - x0 + x0 beta E
            Aeq.append(e(1) - e(5) - q * be * E(0, 1)); beq.append(-q)                     # VL = yL - q + q beta E
            Aeq.append(e(2) - e(4) - q * be * E(1, 0)); beq.append(-2 * q)                 # H = yH - 2q + q beta E
            # funding (net capacity 2 + b) and gross payments >= 0 (levy 1/2 each)
            Aub.append(2 * e(3)); bub.append(x0 * (2 + bb))
            Aub.append(e(4) + e(5)); bub.append(q * (2 + bb))
            for k in (3,):
                Aub.append(-e(k)); bub.append(0.5 * x0)
            for k in (4, 5):
                Aub.append(-e(k)); bub.append(0.5 * q)
            # IC: low at LL claiming high: U >= yH - q + q beta E(0,0)
            Aub.append(-e(0) + e(4) + q * be * E(0, 0)); bub.append(q)
            # high at singleton claiming low: H >= y0 - 2 x0 + x0 beta E(1,0)
            Aub.append(-e(2) + e(3) + x0 * be * E(1, 0)); bub.append(2 * x0)
            # high at two highs claiming low (value 0): yL - 2q + q beta E(1,1) <= 0
            Aub.append(e(5) + q * be * E(1, 1)); bub.append(2 * q)
            bounds = [(0, None)] * 3 + [(None, None)] * 3
            res = linprog(np.zeros(6), A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq,
                          bounds=bounds, method='highs')
            return res.status == 0

        best = 0.0
        for x0 in (1.0, 0.9, 0.5):
            lo, hi = 0.0, 1.0
            if not feasible(x0, lo):
                continue
            if feasible(x0, hi):
                best = max(best, 1.0); continue
            while hi - lo > tol:
                mid = (lo + hi) / 2
                if feasible(x0, mid):
                    lo = mid
                else:
                    hi = mid
            best = max(best, lo)
        return best


    def main():
        symbolic()
        n = 0
        for i in range(1, 8):
            p = F(i, 8)
            for j in range(9):
                r = F(j, 8)
                for k in range(0, 16):
                    w = F(k, 16)
                    l, m, u, b, q = formulas(p, r, w)
                    v = w * u
                    J = lambda x: x * u + (1 - x) * v
                    g = {"S": {(0, 0): (F(1), (1 + b / 2,) * 2, "S"),
                               (1, 0): (q, (2 - BETA * m * J(l), 1 + v / q - BETA * l * J(m)), "S"),
                               (0, 1): (q, (1 + v / q - BETA * l * J(m), 2 - BETA * m * J(l)), "S")}}
                    V, W, bad = evaluate(g, p, r, b)
                    check(not bad, "stationary rule p=%s r=%s w=%s: %s" % (p, r, w, bad[:2]))
                    check(sum(g["S"][(1, 0)][1]) == 2 + b, "singleton bill uses the full capacity")
                    check(V["S"][(0, 0)] == [u, u] and V["S"][(1, 0)] == [0, v] and V["S"][(1, 1)] == [0, 0],
                          "values u, v, 0")
                    pi = {c: (p if c[0] else 1 - p) * (p if c[1] else 1 - p) for c in PROFILES}
                    check(sum(pi[c] * W["S"][c] for c in PROFILES) == Wq(p, r, q), "welfare W(q*)")
                    check(u <= F(4, 3) and min(g["S"][(1, 0)][1]) > 0, "prices positive")
                    n += 1
        print("exact stationary rules checked:", n)
        # optimality of q* by an independent LP at sample points (floating point)
        worst = 0.0
        for p, r, w in [(F(1, 2), F(1, 2), F(1, 2)), (F(1, 4), F(3, 4), F(1, 3)), (F(3, 4), F(1, 4), F(2, 3)),
                        (F(1, 2), F(1, 8), F(1, 10)), (F(1, 3), F(7, 8), F(9, 10))]:
            l, m, u, b, q = formulas(p, r, w)
            qq = lp_max_q(p, r, b)
            worst = max(worst, abs(qq - float(q)))
            print("p=%s r=%s w=%s: q* = %.9f, LP maximum q = %.9f" % (p, r, w, float(q), qq))
        check(worst < 1e-6, "LP maximum equals q*")
        # the example after Theorem 12.10
        l, m, u, b, q = formulas(F(1, 2), F(1, 2), F(1, 2))
        check(b == F(321, 229) and q == F(96, 125) and u == F(192, 229), "b = 321/229, q = 96/125")
        share = Wq(F(1, 2), F(1, 2), q) / (F(4) / (1 - BETA))
        print("stationary share at p=r=w=1/2:", share, float(share))
        check(share == F(3873, 6023), "stationary share 3873/6023")
        return bool(not FAIL)


    return main()


def part_history_gain():
    """Exact check of Theorem 12.9: one remembered claim strictly improves on the best
    symmetric stationary rule for 0 < r < 1 in the middle region.

    The rule of the text is written as a four-node promise graph:
      I  initial pair: stationary prices at two lows; at a singleton with high household k
         propose with probability q' = u/(A + beta r D_l e) and move beta m D_l e of the
         price from the high to the low; continue to R_k.
      R_k next pair (k = remembered high claimant): at two lows k gets +e and the rival -e;
         at a singleton the probability is q + e/A if k is high, q - e/A if the rival is high;
         prices stationary; continue to S.
      S  the stationary rule of Theorem 12.8 forever.
    Values are solved exactly from the value equations; every one-shot report and ballot
    deviation is checked; welfare from the initial distribution is compared with W(q*).
    The theorem asks for "sufficiently small e": the program halves e from 1/16 until all
    checks pass and reports the e used.
    """

    BETA = F(1, 4)
    PROFILES = tuple(product((0, 1), repeat=2))
    FAIL = []


    def check(cond, text):
        if not cond:
            FAIL.append(text)
            print("FAIL:", text)


    def kernel(p, r):
        def hi(h):
            return p * (1 - r) + r * h
        return {c: {d: (hi(c[0]) if d[0] else 1 - hi(c[0])) * (hi(c[1]) if d[1] else 1 - hi(c[1]))
                    for d in PROFILES} for c in PROFILES}


    def solve(A, y):
        n = len(A)
        M = [list(map(F, row)) + [F(v)] for row, v in zip(A, y)]
        for col in range(n):
            piv = next(i for i in range(col, n) if M[i][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [v / pv for v in M[col]]
            for i in range(n):
                if i != col and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[col])]
        return [M[i][n] for i in range(n)]


    def evaluate(graph, p, r, b, tau=(F(1, 2), F(1, 2))):
        P = kernel(p, r)
        nodes = list(graph)
        idx = {}
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):
                    idx[n, c, i] = len(idx)
        A = [[F(0)] * len(idx) for _ in idx]
        y = [F(0)] * len(idx)
        for n in nodes:
            for c in PROFILES:
                for i in (0, 1, 2):
                    row = idx[n, c, i]
                    A[row][row] += 1
                    if c not in graph[n]:
                        continue
                    x, prices, nxt = graph[n][c]
                    y[row] = x * ((5 - sum(c)) if i == 2 else prices[i] - 1 - c[i])
                    for d in PROFILES:
                        A[row][idx[nxt, d, i]] -= x * BETA * P[c][d]
        sol = solve(A, y)
        V = {n: {c: [sol[idx[n, c, i]] for i in (0, 1)] for c in PROFILES} for n in nodes}
        W = {n: {c: sol[idx[n, c, 2]] for c in PROFILES} for n in nodes}
        bad = []
        for n in nodes:
            for c, (x, prices, nxt) in graph[n].items():
                if not (0 <= x <= 1):
                    bad.append((n, c, "probability"))
                if x > 0:
                    if sum(prices) > 2 + b:
                        bad.append((n, c, "funding"))
                    if min(pr + t for pr, t in zip(prices, tau)) < 0:
                        bad.append((n, c, "gross payment negative"))
            for c in PROFILES:
                for i in (0, 1):
                    truth = V[n][c][i]
                    if c in graph[n] and graph[n][c][0] > 0:
                        x, prices, nxt = graph[n][c]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        if acc < 0:
                            bad.append((n, c, i, "participation"))
                    lie = list(c); lie[i] = 1 - lie[i]; lie = tuple(lie)
                    dev = F(0)
                    if lie in graph[n] and graph[n][lie][0] > 0:
                        x, prices, nxt = graph[n][lie]
                        acc = prices[i] - 1 - c[i] + BETA * sum(P[c][d] * V[nxt][d][i] for d in PROFILES)
                        dev = x * max(F(0), acc)
                    if dev > truth:
                        bad.append((n, c, i, "report"))
        return V, W, bad


    def build(p, r, w, e):
        l, m = 1 - p + p * r, (1 - p) * (1 - r)
        u = (1 + w) / (2 - BETA * r * (2 * l + (1 - l) * w * (1 + w)))
        b = 2 * u * (1 - BETA * l * (l + (1 - l) * w))
        q = (1 + w) / (2 - BETA * r * l * (1 - w))
        v = w * u
        J = lambda x: x * u + (1 - x) * v
        A = u / q
        Dl = l - (1 - l) * w
        hi, lo = 2 - BETA * m * J(l), 1 + v / q - BETA * l * J(m)
        LL = (F(1), (1 + b / 2,) * 2, "S")
        S = {(0, 0): LL, (1, 0): (q, (hi, lo), "S"), (0, 1): (q, (lo, hi), "S")}
        qp = u / (A + BETA * r * Dl * e)
        sh = BETA * m * Dl * e
        I = {(0, 0): LL, (1, 0): (qp, (hi - sh, lo + sh), "R0"), (0, 1): (qp, (lo + sh, hi - sh), "R1")}
        R = {}
        for k in (0, 1):
            pr = [1 + b / 2 - e, 1 + b / 2 - e]
            pr[k] = 1 + b / 2 + e
            node = {(0, 0): (F(1), tuple(pr), "S")}
            khigh = (1, 0) if k == 0 else (0, 1)
            rhigh = (0, 1) if k == 0 else (1, 0)
            node[khigh] = (q + e / A, S[khigh][1], "S")
            node[rhigh] = (q - e / A, S[rhigh][1], "S")
            R["R%d" % k] = node
        g = {"I": I, "S": S, "R0": R["R0"], "R1": R["R1"]}
        return g, b, q, u, v, A, Dl


    def main():
        n = 0
        emin = F(1)
        for i in range(1, 8):
            p = F(i, 8)
            for j in range(1, 8):
                r = F(j, 8)
                for w in (F(0), F(1, 4), F(1, 2), F(3, 4), F(15, 16)):
                    e = F(1, 16)
                    while True:
                        g, b, q, u, v, A, Dl = build(p, r, w, e)
                        V, W, bad = evaluate(g, p, r, b)
                        if not bad:
                            break
                        e /= 2
                        if e < F(1, 2**40):
                            check(False, "no admissible e at p=%s r=%s w=%s: %s" % (p, r, w, bad[:2]))
                            break
                    emin = min(emin, e)
                    pi = {c: (p if c[0] else 1 - p) * (p if c[1] else 1 - p) for c in PROFILES}
                    base = sum(pi[c] * W["S"][c] for c in PROFILES)
                    new = sum(pi[c] * W["I"][c] for c in PROFILES)
                    check(new > base, "strict gain p=%s r=%s w=%s" % (p, r, w))
                    # the welfare formula of the text: singleton welfare q'B(1 + beta r e/A) versus qB
                    B = W["S"][(1, 0)] / q
                    qp = g["I"][(1, 0)][0]
                    check(W["I"][(1, 0)] == qp * B * (1 + BETA * r * e / A), "singleton welfare formula")
                    check(qp * B * (1 + BETA * r * e / A) == q * B * (A + BETA * r * e) / (A + BETA * r * Dl * e),
                          "closed form of the gain")
                    check(Dl < 1 and q < 1, "D_l < 1 and q < 1")
                    # utilities in the remembered pair as stated in the text
                    check(V["R0"][(0, 0)] == [u + e, u - e], "u+e, u-e at two lows")
                    check(V["R0"][(0, 1)][0] == v - w * e and V["R0"][(1, 0)][1] == v + w * e, "v -/+ we")
                    n += 1
        # the stated example: p = r = w = 1/2
        print("parameter points", n, "; smallest e needed", emin)
        return bool(not FAIL)


    return main()


def part_promise_tree():
    """Test of the promise-tree formulation of Theorem 12.10 on two cases with a known
    optimum (p = 1/2, b = 3/2, beta = 1/4):
      r = 0 (fresh draws): optimum share 3(5/4 + y)/(15 - y), y = 8 - 2 sqrt(10)
            (Theorem 12.3 with the numbers of the table of fiscal histories), about 0.6586587;
      r = 1 (permanent costs): optimum share 11/16 (Theorem 12.6).
    The lower tree (leaves = a valid stationary plan of Theorem 12.8 with b(w) <= b) must
    stay at or below the known value and the upper tree (planner leaves) at or above it.
    Floating point LPs (scipy HiGHS); tolerance 1e-8.
    """

    BETA = F(1, 4)
    PROFILES = tuple(product((0, 1), repeat=2))
    N = ((0, 0), (0, 1), (1, 0))
    TAU = F(1, 2)
    FAIL = []


    def check(cond, text):
        if not cond:
            FAIL.append(text)
            print("FAIL:", text)


    def kernel(p, r):
        def hi(h):
            return p * (1 - r) + r * h
        return {c: {d: (hi(c[0]) if d[0] else 1 - hi(c[0])) * (hi(c[1]) if d[1] else 1 - hi(c[1]))
                    for d in PROFILES} for c in PROFILES}


    def solve(A, y):
        n = len(A)
        M = [list(map(F, row)) + [F(v)] for row, v in zip(A, y)]
        for col in range(n):
            piv = next(i for i in range(col, n) if M[i][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [v / pv for v in M[col]]
            for i in range(n):
                if i != col and M[i][col] != 0:
                    f = M[i][col]
                    M[i] = [a - f * b for a, b in zip(M[i], M[col])]
        return [M[i][n] for i in range(n)]


    class Example:
        def __init__(self, p, r, w, b_total=None):
            self.p, self.r = p, r
            self.P = kernel(p, r)
            l, m = 1 - p + p * r, (1 - p) * (1 - r)
            self.l, self.m = l, m
            u = (1 + w) / (2 - BETA * r * (2 * l + (1 - l) * w * (1 + w)))
            self.b = 2 * u * (1 - BETA * l * (l + (1 - l) * w))
            self.q = (1 + w) / (2 - BETA * r * l * (1 - w))
            self.u, self.v = u, w * u
            if b_total is not None:
                assert self.b <= b_total
                self.b = b_total
            self.L = 3 + self.b
            self.pi = {c: (p if c[0] else 1 - p) * (p if c[1] else 1 - p) for c in PROFILES}
            self.WG = (5 - 2 * p) / (1 - BETA)
            # stationary values (Theorem 12.8): low u at two lows, v at a singleton, high 0
            self.stat_U = {c: [F(0) if c[i] else (u if sum(c) == 0 else self.v) for i in (0, 1)] for c in PROFILES}
            self.stat_W = self.welfare_rule(self.q)
            self.always_W = self.welfare_rule(F(1))
            self.planner = self.planner_bound()
            assert self.planner[2] == 0

        def welfare_rule(self, q):
            """welfare from each true profile when two lows pass, a singleton passes w.p. q,
            two highs close; failure closes."""
            P = self.P
            xs = {c: (F(1) if sum(c) == 0 else q if sum(c) == 1 else F(0)) for c in PROFILES}
            idx = {c: k for k, c in enumerate(PROFILES)}
            A = [[(1 if c == d else 0) - xs[c] * BETA * P[c][d] for d in PROFILES] for c in PROFILES]
            sol = solve(A, [xs[c] * (5 - sum(c)) for c in PROFILES])
            return {c: sol[idx[c]] for c in PROFILES}

        def planner_bound(self):
            """combined household value bound M_k = max(0, b - k + beta (P M)_k) by layer."""
            P, b = self.P, self.b
            rep = {0: (0, 0), 1: (1, 0), 2: (1, 1)}
            Q = {k: {j: sum(P[rep[k]][d] for d in PROFILES if sum(d) == j) for j in range(3)} for k in range(3)}
            for S in product((0, 1), repeat=3):
                A = [[(1 if k == j else 0) - S[k] * BETA * Q[k][j] for j in range(3)] for k in range(3)]
                M = solve(A, [S[k] * (b - k) for k in range(3)])
                E = [b - k + BETA * sum(Q[k][j] * M[j] for j in range(3)) for k in range(3)]
                if all(M[k] == max(F(0), E[k]) for k in range(3)):
                    return M
            raise AssertionError


    def build(ex, depth, upper):
        """Returns sparse LP: maximize obj.x subject to rows (<=) and eqs (=), x >= 0.
        Variable 0 is the constant 1 (fixed by an equality). Node structure is kept for
        later exact reconstruction. All coefficients are exact rationals."""
        P, L, b = ex.P, ex.L, ex.b
        nv = [1]
        rows, eqs, obj = [], [], {}
        nodes = []

        def new():
            nv[0] += 1
            return nv[0] - 1

        def node(h, s, wt):
            rec = {"h": h, "s": s, "U": {(c, i): new() for c in N for i in (0, 1)}, "wt": wt}
            nodes.append(rec)
            U = rec["U"]
            if h == 0:
                for c in N:
                    k = sum(c)
                    if upper:
                        rows.append(({U[c, 0]: 1, U[c, 1]: 1, s: -ex.planner[k]}, 0))
                        obj[s] = obj.get(s, 0) + wt[c] * ex.always_W[c]
                    else:
                        for i in (0, 1):
                            eqs.append(({U[c, i]: 1, s: -ex.stat_U[c][i]} if ex.stat_U[c][i] else {U[c, i]: 1}, 0))
                        obj[s] = obj.get(s, 0) + wt[c] * ex.stat_W[c]
                return rec
            rec["x"], rec["M"], rec["child"] = {}, {}, {}
            for c in N:
                x = new()
                rec["x"][c] = x
                rec["M"][c] = [new(), new()]
                obj[x] = obj.get(x, 0) + wt[c] * (5 - sum(c))
                rows.append(({x: 1, s: -1}, 0))
                rows.append(({rec["M"][c][0]: 1, rec["M"][c][1]: 1, x: -L}, 0))
                rec["child"][c] = node(h - 1, x, {d: BETA * wt[c] * P[c][d] for d in PROFILES})
            for c in N:
                x, ch = rec["x"][c], rec["child"][c]
                for i in (0, 1):
                    line = {U[c, i]: 1, rec["M"][c][i]: -1, x: 1 + c[i] + TAU}
                    for d in N:
                        line[ch["U"][d, i]] = line.get(ch["U"][d, i], 0) - BETA * P[c][d]
                    eqs.append((line, 0))
            for t in PROFILES:
                for i in (0, 1):
                    c = list(t); c[i] = 1 - c[i]; c = tuple(c)
                    if c not in N:
                        continue
                    x, ch = rec["x"][c], rec["child"][c]
                    line = {rec["M"][c][i]: 1, x: -(1 + t[i] + TAU)}
                    for d in N:
                        line[ch["U"][d, i]] = line.get(ch["U"][d, i], 0) + BETA * P[t][d]
                    if t in N:
                        line[U[t, i]] = line.get(U[t, i], 0) - 1
                    rows.append((line, 0))
            return rec

        node(depth, 0, dict(ex.pi))
        return nv[0], rows, eqs, obj, nodes


    def lp(nvar, rows, eqs, obj):
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        def mat(lines):
            r_, c_, v_ = [], [], []
            rhs = []
            for k, (line, d) in enumerate(lines):
                for j, a in line.items():
                    r_.append(k); c_.append(j); v_.append(float(a))
                rhs.append(float(d))
            return coo_matrix((v_, (r_, c_)), shape=(len(lines), nvar)).tocsr(), np.array(rhs)
        Aub, bub = mat(rows)
        Aeq, beq = mat(eqs + [({0: 1}, 1)])
        cvec = np.zeros(nvar)
        for j, a in obj.items():
            cvec[j] = -float(a)
        res = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs-ds',
                      options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
        assert res.status == 0, res.message
        return res



    def main():
        import math
        y = 8 - 2 * math.sqrt(10)
        cases = [(F(0), 3 * (1.25 + y) / (15 - y)), (F(1), 11 / 16)]
        for r, known in cases:
            # rational w with b(w) <= 3/2 for the stationary leaves
            lo, hi = F(0), F(1)
            for _ in range(40):
                mid = (lo + hi) / 2
                if Example(F(1, 2), r, mid).b <= F(3, 2):
                    lo = mid
                else:
                    hi = mid
            ex = Example(F(1, 2), r, lo, F(3, 2))
            stat = float(sum(ex.pi[c] * ex.stat_W[c] for c in PROFILES) / ex.WG)
            nvar, rows, eqs, obj, nodes = build(ex, 4, upper=False)
            low = -lp(nvar, rows, eqs, obj).fun / float(ex.WG)
            nvar, rows, eqs, obj, nodes = build(ex, 6, upper=True)
            up = -lp(nvar, rows, eqs, obj).fun / float(ex.WG)
            print("r = %s: stationary leaf share %.9f, lower tree %.9f, known optimum %.9f, upper tree %.9f"
                  % (r, stat, low, known, up))
            check(low <= known + 1e-8 and known <= up + 1e-8, "bracket contains the known optimum at r=%s" % r)
        return bool(not FAIL)


    return main()


PARTS = [
    ('Propositions 12.2 and 12.4, Theorem 12.3', part_renewal),
    ('Theorem 12.7', part_markov_thresholds),
    ('Theorem 12.8', part_stationary_rule),
    ('Theorem 12.9', part_history_gain),
    ('Theorem 12.10 on cases with known optimum', part_promise_tree),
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
