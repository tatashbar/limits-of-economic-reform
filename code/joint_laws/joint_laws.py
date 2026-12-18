"""Section 6, known joint laws of the losses: the priced formula of Theorem 6.1, the counterexample without
domination and the singular law.

1. The priced formula equals the primal joint-law program on 95 finite cost laws (floating-point linear programs,
   scipy HiGHS, tolerance 1e-7).
2. The counterexample without domination: finite complete binary trees (exact recursion with bisection in
   fractions, cross-checked by linear programs), values decreasing to (1 + eta/2)/2; the counting bound (1 + eta)/3
   on finite cubic graphs; the matching rule checked exactly.
3. The singular law: the two shares in closed form (sympy), both constructions checked exactly on a grid of labels,
   finite-label linear programs (floating point).
Needs numpy, scipy, sympy. About 15 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/joint_laws/joint_laws.py and ends with RESULT: PASS or RESULT: FAIL.
"""
import itertools
import random
import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
from fractions import Fraction as Fr
import sympy as sp


def part_priced_formula():
    """Check of the priced formula, Section 6, on finite cost laws.

    For a law mu with finite support on [0,1]^n, the joint-law program of Theorem 6.1
    is a finite linear program: adoption q(z), expected payments m_i(z), the bounds
    m_i >= z_i q, sum_i m_i <= K q, and for every tested block B, true block cost v and
    block report r the interim inequality

        sum_y kappa_v(y) [m_B(r,y) - s_B(v) q(r,y)]_+  <=  U_B(v),

    where profiles off the support are cancelled.  We solve this program (primal),
    and separately minimise the right side of the priced formula over nonnegative test measures
    (lambda, pi) with pi <= lambda * kappa (dual formula).  The two optimal values
    must agree.  Floating-point linear programming (HiGHS); tolerance 1e-7.
    """



    def build_instance(rng, n, grid, blocks):
        profiles = list(itertools.product(grid, repeat=n))
        k = rng.randint(max(3, len(profiles) // 3), len(profiles))
        supp = rng.sample(profiles, k)
        w = [rng.randint(1, 9) for _ in supp]
        tot = sum(w)
        mu = {z: wi / tot for z, wi in zip(supp, w)}
        K = rng.choice([0.6, 0.9, 1.2, 1.5, 2.0, 2.5])
        G = n + 0.5 + rng.random()  # g = G - S > 0 on the support
        return mu, K, G


    def proj(z, B):
        return tuple(z[i] for i in B)


    def others(z, B, n):
        return tuple(z[i] for i in range(n) if i not in B)


    def join(r, y, B, n):
        z = [None] * n
        it_r = iter(r)
        it_y = iter(y)
        for i in range(n):
            z[i] = next(it_r) if i in B else next(it_y)
        return tuple(z)


    def block_data(mu, B, n):
        muB = {}
        for z, p in mu.items():
            v = proj(z, B)
            muB[v] = muB.get(v, 0.0) + p
        kappa = {}
        for z, p in mu.items():
            v = proj(z, B)
            kappa.setdefault(v, {})[others(z, B, n)] = p / muB[v]
        return muB, kappa


    def primal(mu, K, G, n, blocks):
        Z = list(mu)
        idx = {}
        nv = 0
        for z in Z:
            idx[('q', z)] = nv; nv += 1
            for i in range(n):
                idx[('m', z, i)] = nv; nv += 1
        rows, rhs = [], []

        def add(coefs, b):
            rows.append(coefs); rhs.append(b)

        for z in Z:
            add({idx[('q', z)]: 1.0}, 1.0)
            for i in range(n):
                add({idx[('q', z)]: z[i], idx[('m', z, i)]: -1.0}, 0.0)
            c = {idx[('q', z)]: -K}
            for i in range(n):
                c[idx[('m', z, i)]] = 1.0
            add(c, 0.0)
        aux = []
        for B in blocks:
            muB, kappa = block_data(mu, B, n)
            reports = list(muB)
            for v in muB:
                sv = sum(v)
                for r in reports:
                    # sum_y kappa_v(y) p_y - U_B(v) <= 0
                    cons = {}
                    for y, ky in kappa[v].items():
                        zt = join(v, y, B, n)
                        for i in B:
                            cons[idx[('m', zt, i)]] = cons.get(idx[('m', zt, i)], 0.0) - ky
                        cons[idx[('q', zt)]] = cons.get(idx[('q', zt)], 0.0) + ky * sv
                        zr = join(r, y, B, n)
                        if zr in mu:
                            pid = nv; nv += 1; aux.append(pid)
                            cons[pid] = cons.get(pid, 0.0) + ky
                            # p >= m_B(zr) - sv q(zr)
                            c2 = {pid: -1.0, idx[('q', zr)]: -sv}
                            for i in B:
                                c2[idx[('m', zr, i)]] = c2.get(idx[('m', zr, i)], 0.0) + 1.0
                            add(c2, 0.0)
                    add(cons, 0.0)
        A = np.zeros((len(rows), nv))
        for k, c in enumerate(rows):
            for j, a in c.items():
                A[k, j] += a
        obj = np.zeros(nv)
        for z in Z:
            obj[idx[('q', z)]] = -mu[z] * (G - sum(z))
        res = linprog(obj, A_ub=A, b_ub=np.array(rhs), bounds=[(0, None)] * nv, method='highs')
        assert res.status == 0, res.message
        return -res.fun


    def dual_formula(mu, K, G, n, blocks):
        """Minimise the integral of the priced formula over finite lists of scaled tests."""
        Z = list(mu)
        nv = 0
        lam, pi = {}, {}
        binfo = {}
        for bi, B in enumerate(blocks):
            muB, kappa = block_data(mu, B, n)
            binfo[bi] = (muB, kappa)
            for v in muB:
                for r in muB:
                    lam[(bi, v, r)] = nv; nv += 1
                    for y in kappa[v]:
                        if join(r, y, B, n) in mu:
                            pi[(bi, v, r, y)] = nv; nv += 1
        tvar = {}
        for z in Z:
            if sum(z) <= K + 1e-12:
                tvar[z] = nv; nv += 1
        rows, rhs = [], []
        # pi <= lambda * kappa
        for (bi, v, r, y), j in pi.items():
            ky = binfo[bi][1][v][y]
            rows.append({j: 1.0, lam[(bi, v, r)]: -ky}); rhs.append(0.0)
        for z, tz in tvar.items():
            S = sum(z)
            g = G - S
            # base(z) = g + sum_B (d_B - b_B s_B(z_B)) as a linear form in pi
            base = {}
            Acoef = [dict() for _ in range(n)]
            for bi, B in enumerate(blocks):
                muB, kappa = binfo[bi]
                zB = proj(z, B)
                sz = sum(zB)
                y = others(z, B, n)
                # pi measures landing on profile z: pi[(bi, v, r=zB, y)]
                for v in muB:
                    key = (bi, v, zB, y)
                    if key in pi:
                        j = pi[key]
                        base[j] = base.get(j, 0.0) + (sum(v) - sz) / mu[z]
                        for i in B:
                            Acoef[i][j] = Acoef[i].get(j, 0.0) - 1.0 / mu[z]
                # a_B(z_B) = sum_r lambda(B, z_B, r) / mu_B(z_B)
                for r in muB:
                    j = lam[(bi, zB, r)]
                    for i in B:
                        Acoef[i][j] = Acoef[i].get(j, 0.0) + 1.0 / muB[zB]
            # t_z >= base + g  and  t_z >= base + g + (K - S) A_i
            c = {tz: -1.0}
            for j, a in base.items():
                c[j] = c.get(j, 0.0) + a
            rows.append(c); rhs.append(-g)
            for i in range(n):
                c = {tz: -1.0}
                for j, a in base.items():
                    c[j] = c.get(j, 0.0) + a
                for j, a in Acoef[i].items():
                    c[j] = c.get(j, 0.0) + (K - S) * a
                rows.append(c); rhs.append(-g)
        A = np.zeros((len(rows), nv))
        for k, c in enumerate(rows):
            for j, a in c.items():
                A[k, j] += a
        obj = np.zeros(nv)
        for z, tz in tvar.items():
            obj[tz] = mu[z]
        res = linprog(obj, A_ub=A, b_ub=np.array(rhs), bounds=[(0, None)] * nv, method='highs')
        assert res.status == 0, res.message
        return res.fun


    def main():
        rng = random.Random(20261218)
        cases = []
        for _ in range(60):
            cases.append((2, [0.0, 0.3, 0.7, 1.0], [(0,), (1,), (0, 1)]))
        for _ in range(25):
            cases.append((3, [0.0, 0.4, 1.0], [(0,), (1,), (2,), (0, 1)]))
        for _ in range(10):
            cases.append((3, [0.1, 0.6], [(0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)]))
        worst = 0.0
        nontrivial = 0
        for n, grid, blocks in cases:
            mu, K, G = build_instance(rng, n, grid, blocks)
            fb = sum(p * (G - sum(z)) for z, p in mu.items())
            P = primal(mu, K, G, n, blocks) / fb
            D = dual_formula(mu, K, G, n, blocks) / fb
            worst = max(worst, abs(P - D))
            if 1e-6 < P < 1 - 1e-6:
                nontrivial += 1
        print(f"instances: {len(cases)}; with retained share strictly between 0 and 1: {nontrivial}")
        print(f"largest |primal share - priced formula share| = {worst:.3e}")
        ok = worst < 1e-7 and nontrivial >= 30
        return bool(ok)


    return main()


def part_no_domination():
    """Checks of the counterexample without domination, Section 6.

    Reduced program (after the necessary conditions derived in the text): each vertex t
    of the colored graph carries numbers q_{t,i} in [0,1] for its incident edges of
    color i, with vertex sums sum_i q_{t,i} <= 1 + eta; each selected edge {t, tau_i t}
    needs (q_{t,i} + q_{tau_i t,i}) / 2 >= w.  Maximise w.

    1. Finite complete binary trees of depth k (finite subfamilies of the text):
       exact optimum by the bottom-up recursion of the text with Fraction bisection,
       cross-checked by a linear program; values decrease to (1 + eta/2)/2.
    2. Finite cubic graphs with a proper 3-edge-colouring (K4, the 3-cube): the
       counting argument that replaces invariance gives exactly (1 + eta)/3.
    3. The matching rule of the text: exact ex post incentive and budget checks in
       every state L_t, H_{t,i} for random Borel-type assignments on finitely many labels.
    """



    def binary_tree_feasible(r, k, eta):
        """Can every edge of the complete binary tree of depth k get sum >= r?"""
        one = F(1)
        M = one  # largest amount a leaf can give its parent edge
        for h in range(1, k + 1):
            need = max(F(0), r - M)  # each of two children edges needs this from the vertex
            if need > one:
                return False
            left = 1 + eta - 2 * need
            if left < 0:
                return False
            if h == k:
                return True  # root has no parent edge
            M = min(one, left)
        return True


    def binary_tree_opt(k, eta, iters=70):
        lo, hi = F(0), F(2)
        for _ in range(iters):
            mid = (lo + hi) / 2
            if binary_tree_feasible(mid, k, eta):
                lo = mid
            else:
                hi = mid
        return lo / 2  # w = r/2


    def lp_opt(vertices, edges, eta):
        """edges: list of (u, v, color). Variables q[(vertex, color)] and w."""
        keys = sorted({(u, c) for u, v, c in edges} | {(v, c) for u, v, c in edges})
        idx = {kk: j for j, kk in enumerate(keys)}
        nw = len(keys)
        nv = nw + 1
        A, b = [], []
        for t in vertices:
            row = np.zeros(nv)
            for (u, c), j in idx.items():
                if u == t:
                    row[j] = 1
            A.append(row); b.append(1 + float(eta))
        for u, v, c in edges:
            row = np.zeros(nv)
            row[idx[(u, c)]] -= 0.5
            row[idx[(v, c)]] -= 0.5
            row[nw] = 1
            A.append(row); b.append(0.0)
        obj = np.zeros(nv); obj[nw] = -1
        res = linprog(obj, A_ub=np.array(A), b_ub=np.array(b),
                      bounds=[(0, 1)] * nw + [(None, None)], method='highs')
        assert res.status == 0
        return -res.fun


    def complete_binary_tree(k):
        # vertices labelled by paths; root ''. Root's children colours 1,2; a vertex
        # entered by colour c has children with the two other colours.
        vertices, edges = [''], []
        frontier = [('', None)]
        for _ in range(k):
            nxt = []
            for v, cin in frontier:
                cols = [1, 2] if cin is None else [c for c in (1, 2, 3) if c != cin]
                for c in cols:
                    w = v + str(c)
                    vertices.append(w)
                    edges.append((v, w, c))
                    nxt.append((w, c))
            frontier = nxt
        return vertices, edges


    def main():
        ok = True
        for eta in (F(0), F(1, 5)):
            target_finite = (1 + eta / 2) / 2
            target_borel = (1 + eta) / 3
            print(f"eta = {eta}: Borel bound (1+eta)/3 = {target_borel}, "
                  f"finite limit (1+eta/2)/2 = {target_finite}")
            prev = None
            for k in range(1, 13):
                w = binary_tree_opt(k, eta)
                line = f"  depth {k:2d}: optimal guarantee ~ {float(w):.12f}"
                if k <= 7:
                    V, E = complete_binary_tree(k)
                    wl = lp_opt(V, E, eta)
                    line += f"   (LP {wl:.12f})"
                    ok &= abs(wl - float(w)) < 1e-8
                print(line)
                ok &= w >= target_finite - F(1, 10**15)
                if prev is not None:
                    ok &= w <= prev + F(1, 10**15)
                prev = w
            ok &= float(prev - target_finite) < 1e-3
            # r slightly above 1 + eta/2 fails at a finite depth
            r = 2 * target_finite + F(1, 1000)
            depth = next(k for k in range(1, 200) if not binary_tree_feasible(r, k, eta))
            print(f"  r = 2w = {r}: infeasible from depth {depth}")
            # construction of the text on a rooted tree (root with three children):
            # one to the parent edge, eta/2 to each child edge.
            V, E = complete_binary_tree(8)
            E = E + [('', '3', 3)] + [(('3' + p[0]), ('3' + p[0] + p[1]), int(p[1]))
                                       for p in ('12', '21')] + [('3', '31', 1), ('3', '32', 2)]
            E = list({(u, v, c) for u, v, c in E})
            V = sorted({u for u, v, c in E} | {v for u, v, c in E})
            qa = {}
            for u, v, c in E:  # u is the parent of v
                qa[(v, c)] = F(1)
                qa[(u, c)] = eta / 2
            sums_ok = all(sum(x for (t, c), x in qa.items() if t == s) <= 1 + eta for s in V)
            edge_vals = {(qa[(u, c)] + qa[(v, c)]) / 2 for u, v, c in E}
            ok &= sums_ok and edge_vals == {target_finite}
            print(f"  construction of the text on {len(V)} vertices: vertex sums fit = {sums_ok}, "
                  f"edge values = {sorted(edge_vals)}")
            # cubic graphs: counting gives exactly (1+eta)/3
            K4 = ([0, 1, 2, 3], [(0, 1, 1), (2, 3, 1), (0, 2, 2), (1, 3, 2), (0, 3, 3), (1, 2, 3)])
            cube_v = list(range(8))
            cube_e = []
            for x in cube_v:
                for c in range(3):
                    y = x ^ (1 << c)
                    if x < y:
                        cube_e.append((x, y, c + 1))
            for name, (V, E) in (("K4", K4), ("3-cube", (cube_v, cube_e))):
                wl = lp_opt(V, E, eta)
                print(f"  {name}: LP optimum {wl:.12f} vs (1+eta)/3 = {float(target_borel):.12f}")
                ok &= abs(wl - float(target_borel)) < 1e-9

        # 3. matching rule: exact ex post checks
        rng = random.Random(7)
        G = F(6)
        nchecks = 0
        for eta in (F(0), F(1, 5)):
            K = F(29, 10) + eta
            labels = [F(j, 200) for j in range(21)]  # t in [0, 1/10]
            q = {}
            for t in labels:
                raw = [F(rng.randint(0, 100), 100) for _ in range(3)]
                s = sum(raw)
                cap = 1 + eta
                if s > cap:
                    raw = [x * cap / s for x in raw]
                for i in range(3):
                    q[(t, i)] = raw[i]

            def profile_L(t):
                return (F(0), F(0), F(0), F(9, 10) + t, 1 - t)

            def profile_H(t, i):
                z = [F(0)] * 3
                z[i] = F(1)
                return tuple(z) + (F(9, 10) + t, 1 - t)

            rule = {}
            for t in labels:
                zL = profile_L(t)
                rule[zL] = (F(1), [q[(t, 0)], q[(t, 1)], q[(t, 2)], zL[3], zL[4]])
                for i in range(3):
                    zH = profile_H(t, i)
                    pay = [F(0)] * 3
                    pay[i] = F(1)
                    rule[zH] = (q[(t, i)], pay + [zH[3], zH[4]])  # offers (conditional on adoption)
            for z, (qq, off) in rule.items():
                ok &= sum(off) <= K and all(off[i] >= z[i] for i in range(5))
            report_values = {F(0), F(1)} | {F(9, 10) + t for t in labels} | {1 - t for t in labels}
            for z in rule:
                for i in range(5):
                    qq, off = rule[z]
                    truth = qq * (off[i] - z[i])
                    for rep in report_values:
                        zz = list(z); zz[i] = rep; zz = tuple(zz)
                        if zz == z:
                            continue
                        if zz in rule:
                            q2, off2 = rule[zz]
                            # others approve (offers cover their true = reported costs);
                            # i approves iff offer >= own true cost
                            dev = q2 * max(F(0), off2[i] - z[i])
                        else:
                            dev = F(0)
                        nchecks += 1
                        ok &= dev <= truth
        print(f"matching rule: {nchecks} exact unilateral deviation checks done")
        return bool(ok)


    return main()


def part_singular_law():
    """Checks of the singular-law example, Section 6.

    Label u uniform on [0,1/4]; L = u, H = 1-u; profiles LL, LH, HL with probability 1/3
    each; K = 1 + e, e = 1/10, G = 3, d = 1 - 2u.

    1. Exact shares (sympy): individual truth 19/27 + (16/135) log(9/4); with the pair
       contract 19/27 + (16/153) log 2, from the per-label optima of the text.
    2. Exact (Fraction) check of both constructions on a grid of labels: budgets, every
       unilateral report among all costs on the grid (plus off-support values), and for
       the second construction every joint report of the pair among all grid profiles.
    3. Linear programs on finite label sets (HiGHS): the optimum with individual truth
       and the optimum with individual and pair truth equal the per-label formulas
       (for finitely many labels the pair bound uses the largest d present).
    """


    E = Fr(1, 10)
    G = Fr(3)
    K = 1 + E


    def exact_shares():
        d = sp.symbols('d', positive=True)
        e = sp.Rational(1, 10)
        # welfare per label u with q0 = 1, q1 = q2 = x: ((3-2u) + 4x)/3; first best (7-2u)/3
        u = (1 - d) / 2
        x_ind = sp.Rational(1, 2) + e / (d - e)
        theta = e / (2 - 3 * e)
        x_joint = sp.Rational(1, 2) + 3 * theta / (2 * d)
        dens = 2  # d uniform on [1/2, 1]
        fb = sp.integrate(((7 - 2 * u)) * dens, (d, sp.Rational(1, 2), 1))
        s_ind = sp.simplify(sp.integrate(((3 - 2 * u) + 4 * x_ind) * dens, (d, sp.Rational(1, 2), 1)) / fb)
        s_joint = sp.simplify(sp.integrate(((3 - 2 * u) + 4 * x_joint) * dens, (d, sp.Rational(1, 2), 1)) / fb)
        claim_ind = sp.Rational(19, 27) + sp.Rational(16, 135) * sp.log(sp.Rational(9, 4))
        claim_joint = sp.Rational(19, 27) + sp.Rational(16, 153) * sp.log(2)
        ok1 = sp.simplify(sp.expand_log(s_ind - claim_ind, force=True)) == 0
        ok2 = sp.simplify(sp.expand_log(s_joint - claim_joint, force=True)) == 0
        print(f"theta = e/(2-3e) = {theta}")
        print(f"individual share = {sp.nsimplify(s_ind)} ~ {float(s_ind):.12f}; matches text: {ok1}")
        print(f"pair share       = {sp.nsimplify(s_joint)} ~ {float(s_joint):.12f}; matches text: {ok2}")
        print(f"individual bound x <= 1 on [1/2,1]: {float(x_ind.subs(d, sp.Rational(1, 2)))} <= 1")
        return ok1 and ok2 and float(s_joint) < float(s_ind)


    def construction(labels, joint):
        """Return rule: profile -> (q, offers conditional on adoption)."""
        theta = E / (2 - 3 * E)
        rule = {}
        for u in labels:
            Lc, Hc = u, 1 - u
            d = Hc - Lc
            if joint:
                x = Fr(1, 2) + 3 * theta / (2 * d)
                rule[(Lc, Lc)] = (Fr(1), ((1 + theta) / 2, (1 + theta) / 2))
                low = Lc + theta / x
            else:
                x = Fr(1, 2) + E / (d - E)
                rule[(Lc, Lc)] = (Fr(1), (K / 2, K / 2))
                low = Lc + E
            rule[(Lc, Hc)] = (x, (low, Hc))
            rule[(Hc, Lc)] = (x, (Hc, low))
        return rule


    def check_construction(labels, joint):
        rule = construction(labels, joint)
        ok = True
        for z, (q, off) in rule.items():
            ok &= 0 <= q <= 1 and sum(off) <= K and off[0] >= z[0] and off[1] >= z[1]
        support = list(rule)
        costs = sorted({c for z in support for c in z} | {Fr(1, 2), Fr(3, 10)})
        n_uni = n_pair = 0
        # conditional laws of the other cost given own cost
        def cond(i, c):
            pts = [z for z in support if z[i] == c]
            return [(z, Fr(1, len(pts))) for z in pts]
        for i in (0, 1):
            own = sorted({z[i] for z in support})
            for c in own:
                truth = sum(p * rule[z][0] * (rule[z][1][i] - c) for z, p in cond(i, c))
                for r in costs:
                    dev = Fr(0)
                    for z, p in cond(i, c):
                        zz = list(z); zz[i] = r; zz = tuple(zz)
                        if zz in rule:
                            q2, off2 = rule[zz]
                            dev += p * q2 * max(Fr(0), off2[i] - c)
                    n_uni += 1
                    ok &= dev <= truth
        if joint:
            for v in support:
                q, off = rule[v]
                truth = q * (sum(off) - sum(v))
                for r in support:
                    q2, off2 = rule[r]
                    dev = q2 * max(Fr(0), sum(off2) - sum(v))
                    n_pair += 1
                    ok &= dev <= truth
        return ok, n_uni, n_pair


    def lp_optimum(labels, weights, joint):
        prof = []
        for k, u in enumerate(labels):
            for z in ((u, u), (u, 1 - u), (1 - u, u)):
                prof.append((tuple(float(c) for c in z), float(weights[k]) / 3))
        P = {z: p for z, p in prof}
        Z = list(P)
        idx = {}
        nv = 0
        for z in Z:
            idx[('q', z)] = nv; nv += 1
            idx[('m', z, 0)] = nv; nv += 1
            idx[('m', z, 1)] = nv; nv += 1
        rows, rhs = [], []
        Kf = float(K)
        for z in Z:
            rows.append({idx[('q', z)]: 1}); rhs.append(1)
            for i in (0, 1):
                rows.append({idx[('q', z)]: z[i], idx[('m', z, i)]: -1}); rhs.append(0)
            rows.append({idx[('m', z, 0)]: 1, idx[('m', z, 1)]: 1, idx[('q', z)]: -Kf}); rhs.append(0)
        for i in (0, 1):
            own = sorted({z[i] for z in Z})
            for c in own:
                pts = [z for z in Z if z[i] == c]
                tot = sum(P[z] for z in pts)
                for r in own:
                    if r == c:
                        continue
                    cons = {}
                    for z in pts:
                        pz = P[z] / tot
                        cons[idx[('m', z, i)]] = cons.get(idx[('m', z, i)], 0) - pz
                        cons[idx[('q', z)]] = cons.get(idx[('q', z)], 0) + pz * c
                        zz = list(z); zz[i] = r; zz = tuple(zz)
                        if zz in P:
                            a = nv; nv += 1
                            cons[a] = pz
                            rows.append({a: -1, idx[('m', zz, i)]: 1, idx[('q', zz)]: -c}); rhs.append(0)
                    rows.append(cons); rhs.append(0)
        if joint:
            for v in Z:
                sv = v[0] + v[1]
                for r in Z:
                    if r == v:
                        continue
                    a = nv; nv += 1
                    rows.append({a: -1, idx[('m', r, 0)]: 1, idx[('m', r, 1)]: 1, idx[('q', r)]: -sv}); rhs.append(0)
                    rows.append({a: 1, idx[('m', v, 0)]: -1, idx[('m', v, 1)]: -1, idx[('q', v)]: sv}); rhs.append(0)
        A = np.zeros((len(rows), nv))
        for k, c in enumerate(rows):
            for j, a in c.items():
                A[k, j] += a
        obj = np.zeros(nv)
        for z in Z:
            obj[idx[('q', z)]] = -P[z] * (float(G) - z[0] - z[1])
        res = linprog(obj, A_ub=A, b_ub=np.array(rhs), bounds=[(0, None)] * nv, method='highs')
        assert res.status == 0, res.message
        return -res.fun


    def formula(labels, weights, joint):
        dmax = max(1 - 2 * u for u in labels)
        theta = E * dmax / (2 * dmax - 3 * E)
        tot = Fr(0)
        for u, w in zip(labels, weights):
            d = 1 - 2 * u
            x = Fr(1, 2) + (3 * theta / (2 * d) if joint else E / (d - E))
            x = min(x, Fr(1))
            tot += w * ((G - 2 * u) + 2 * (G - 1) * x) / 3
        return tot


    def main():
        ok = exact_shares()
        labels = [Fr(j, 64) for j in range(17)]  # u in [0, 1/4], d in [1/2, 1]
        for joint in (False, True):
            okc, nu, npair = check_construction(labels, joint)
            name = "pair contract" if joint else "individual truth"
            print(f"construction ({name}) on {len(labels)} labels: {nu} unilateral and {npair} pair "
                  f"comparisons, all hold: {okc}")
            ok &= okc
        worst = 0.0
        sets = [[Fr(0)], [Fr(1, 8)], [Fr(1, 4)], [Fr(0), Fr(1, 8), Fr(1, 4)],
                [Fr(1, 16), Fr(3, 16)], [Fr(j, 40) for j in range(11)]]
        for labs in sets:
            w = [Fr(1, len(labs))] * len(labs)
            for joint in (False, True):
                lp = lp_optimum(labs, w, joint)
                fm = float(formula(labs, w, joint))
                worst = max(worst, abs(lp - fm))
        print(f"finite-label linear programs vs per-label formulas: largest gap {worst:.2e}")
        ok &= worst < 1e-8
        return bool(ok)


    return main()


PARTS = [
    ('Theorem 6.1, the priced formula', part_priced_formula),
    ('Counterexample without domination', part_no_domination),
    ('The singular law', part_singular_law),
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
