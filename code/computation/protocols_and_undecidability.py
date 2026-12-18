"""Section 13, computation: the finite arithmetic of Theorems 13.2, 13.3 and 13.4.

Theorem 13.2: credible capacity 2 against 2 - 2^(2-T), the political gain solved as the linear program of
Theorem 2.2 at capacity 2 and just below (floating point, scipy HiGHS), the losses 2/3 and 1 separated at 5/6.
Theorem 13.3: the present value 9/4, the losses 0 and 1 against benchmark 3, the tail bound, and on 12 random
positive doubly stochastic rational 7 x 7 automata with six letters the Bellman value of default against the best
discounted return of a nonempty word (exact). Theorem 13.4: the tolerances (sympy).
Needs numpy, scipy, sympy. About 45 seconds (measured one program at a time).

Runs from the repository root with python3 -I -B code/computation/protocols_and_undecidability.py and ends with RESULT: PASS or RESULT: FAIL.
"""
from fractions import Fraction as F
import itertools
import random
import numpy as np
import sympy as sp
from scipy.optimize import linprog


def part_section_13():
    """Checks of the finite arithmetic in Section 13.

    1. Theorem 13.2: credible capacity 2 without halting, 2 - 2^(2-T) < 2 when the
       machine halts at step T; the best political gain for two veto holders with costs
       1 or 2 (equally likely, independent), benefit 6, no checks, solved as the linear
       program of Theorem 2.2 (unanimity, no tests) at capacity 2 and just below 2;
       loss fractions 2/3 and 1, separated at 5/6.
    2. Theorem 13.3: present value 9/4 of a promise 9/2 paid one date later at
       discount 1/2; loss 0 or 1 against benchmark 3; the tail bound on untested words;
       and the timing of the search option: on random positive doubly stochastic
       rational 7x7 matrices (six letters) the finite-horizon Bellman value of default,
       (1/2) max_a H(nu M_a), equals the best discounted return of a nonempty word
       (or zero), computed by brute force in exact arithmetic.
    3. Theorem 13.4: the tolerances e_jt and a_j (sympy).
    """



    def theorem22_lp(K):
        """Max expected gain, two veto voters, costs in {1,2}, benefit 6, no tests."""
        profiles = list(itertools.product([1, 2], repeat=2))
        # winning set: only {1,2}; D(A) = A, so deviation payoffs use positive parts.
        var = {}
        nv = 0
        for th in profiles:
            var[('m', th)] = nv; nv += 1
            for i in range(2):
                var[('y', th, i)] = nv; nv += 1
        A, b = [], []

        def row(d, rhs):
            r = np.zeros(nv_total[0])
            for k, v in d.items():
                r[k] += v
            A.append(r); b.append(rhs)
        # positive-part auxiliaries for deviation payoffs
        aux = {}
        for th in profiles:
            for i in range(2):
                for c in (1, 2):
                    aux[(th, i, c)] = nv; nv += 1
        nv_total = [nv]
        for th in profiles:
            row({var[('m', th)]: 1}, 1)
            row({var[('y', th, 0)]: 1, var[('y', th, 1)]: 1, var[('m', th)]: -K}, 0)
            for i in range(2):
                row({var[('m', th)]: th[i], var[('y', th, i)]: -1}, 0)
                for c in (1, 2):
                    # aux >= y - c m
                    row({aux[(th, i, c)]: -1, var[('y', th, i)]: 1, var[('m', th)]: -c}, 0)
        for th in profiles:
            for i in range(2):
                c = th[i]
                for r in (1, 2):
                    if r == c:
                        continue
                    th2 = list(th); th2[i] = r; th2 = tuple(th2)
                    # u_i(th) >= aux(th2, i, c)
                    row({var[('y', th, i)]: -1, var[('m', th)]: c, aux[(th2, i, c)]: 1}, 0)
        obj = np.zeros(nv)
        for th in profiles:
            obj[var[('m', th)]] = -0.25 * (6 - sum(th))
        res = linprog(obj, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * nv, method='highs')
        assert res.status == 0
        return -res.fun


    def random_doubly_stochastic(rng, n=7, terms=4):
        M = [[F(0)] * n for _ in range(n)]
        ws = [rng.randint(1, 9) for _ in range(terms + 1)]
        tot = sum(ws)
        perms = [list(range(n))] + [rng.sample(range(n), n) for _ in range(terms)]
        for w, p in zip(ws, perms):
            for i in range(n):
                M[i][p[i]] += F(w, tot)
        # make strictly positive: mix with the uniform matrix
        return [[F(9, 10) * M[i][j] + F(1, 10) / n for j in range(n)] for i in range(n)]


    def vecmat(v, M):
        n = len(v)
        return tuple(sum(v[i] * M[i][j] for i in range(n)) for j in range(n))


    def main():
        ok = True
        # ---- Theorem 13.2
        t = sp.symbols('t', integer=True, positive=True)
        T = sp.symbols('T', integer=True, positive=True)
        cap = sp.summation(2 * sp.Rational(1, 2) ** t, (t, 1, sp.oo))
        capT = sp.simplify(sp.summation(2 * sp.Rational(1, 2) ** t, (t, 1, T - 1)))
        print(f"13.2 capacity without halting = {cap}; halting at step T: {capT}")
        ok &= cap == 2 and sp.simplify(capT - (2 - 2 ** (2 - T))) == 0
        g2 = theorem22_lp(2.0)
        g_low = theorem22_lp(2.0 - 1e-6)
        fb = 3.0
        print(f"13.2 political gain at capacity 2: {g2:.9f} (loss {1 - g2 / fb:.9f}); "
              f"at capacity 2-1e-6: {g_low:.9f} (loss {1 - g_low / fb:.9f})")
        ok &= abs(g2 - 1) < 1e-9 and abs(g_low) < 1e-6
        ok &= F(2, 3) < F(5, 6) < 1 and F(5, 6) - F(2, 3) == F(1, 6)
        # ---- Theorem 13.3
        pv = F(9, 2) * F(1, 2)
        print(f"13.3 present value of 9/2 next date = {pv} > 2: {pv > 2}; budget 9 = 2 * 9/2")
        ok &= pv > 2
        for j in range(0, 30):
            for k in range(j + 1, j + 5):
                ok &= F(1, 2 ** k) * F(6, 7) <= F(1, 2 ** (j + 1))
        rng = random.Random(135)
        N = 4
        nsame = 0
        pos = 0
        for trial in range(12):
            Ms = [random_doubly_stochastic(rng) for _ in range(6)]
            for M in Ms:
                assert all(sum(r) == 1 for r in M) and all(sum(M[i][j] for i in range(7)) == 1 for j in range(7))
                assert all(x > 0 for r in M for x in r)
            raw = [rng.randint(0, 9) for _ in range(7)]
            raw[0] = rng.randint(0, 6) if trial % 2 == 0 else 0
            s = sum(raw)
            nu = tuple(F(x, s) for x in raw)
            if trial % 3 == 2:
                nu = tuple([F(1, 7)] * 7)  # uniform: every word gives exactly 1/7, so D = 0
            cut = F(1, 7)
            memo = {}

            def H(v, depth):
                key = (v, depth)
                if key in memo:
                    return memo[key]
                stop = v[0] - cut
                if depth == 0:
                    val = max(stop, F(0))  # stop now or never stop
                else:
                    val = max(stop, F(1, 2) * max(H(vecmat(v, M), depth - 1) for M in Ms), F(0))
                memo[key] = val
                return val
            D = F(1, 2) * max(H(vecmat(nu, M), N - 1) for M in Ms)
            best = F(0)
            for L in range(1, N + 1):
                for w in itertools.product(range(6), repeat=L):
                    v = nu
                    for a in w:
                        v = vecmat(v, Ms[a])
                    best = max(best, F(1, 2 ** L) * (v[0] - cut))
            nsame += D == best
            pos += best > 0
        print(f"13.3 Bellman value of default equals best nonempty-word return in {nsame}/12 "
              f"random automata (horizon {N}); positive in {pos}")
        ok &= nsame == 12
        # ---- Theorem 13.4
        M, dl, j, tt, s, jp = sp.symbols('M delta j t s jp', positive=True)
        tail = sp.summation(M * dl ** (s - tt), (s, j, sp.oo))
        tail = sp.piecewise_fold(tail)
        tail = tail.args[0][0] if isinstance(tail, sp.Piecewise) else tail
        ok &= sp.simplify(tail - M * dl ** (j - tt) / (1 - dl)) == 0
        a = lambda jj: M * dl ** jj / (1 - dl)
        ok &= sp.simplify(a(j) - a(j + 1) - M * dl ** j) == 0
        # earlier test C_{j'} passed by a truncated equilibrium at depth j > j'
        for (jj, jpp, t0) in [(5, 2, 0), (9, 4, 1), (12, 11, 3)]:
            part = sum(2 * M * dl ** (k - t0) for k in range(jpp, jj))
            ejt = 2 * M * dl ** (jpp - t0) / (1 - dl)
            val = sp.simplify((ejt - part).subs({M: 1, dl: sp.Rational(9, 10)}))
            ok &= val > 0
        print("13.4 tail bound M delta^(j-t)/(1-delta), a_j - a_{j+1} = M delta^j, earlier tests: checked")
        return bool(ok)


    return main()


PARTS = [
    ('Theorems 13.2 to 13.4', part_section_13),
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
