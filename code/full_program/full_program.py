"""The finite linear program of Theorem 2 for binary private losses.

Shared helper for the other check programs (not run on its own).
Voters 0..n-1 have loss low[i] (type 0) or high[i] (type 1). A profile is a tuple of 0/1.
Winning sets are given by a predicate on frozensets. A false high claim by a low type passes
its test with probability a (a = 1 means no checks); a false low claim always passes.
The budget per label is Kb (credible capacity net of a fixed public-coalition cost).
Variables: m[theta,A] >= 0, y[theta,A,i] >= 0 for all voters i, and w[theta,A,i] >= 0 for
decisive i (positive parts in (3)).
"""
from itertools import product, combinations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


class Prog:
    def __init__(self, n, low, high, Kb, winning, a=1.0, labels=None):
        self.n, self.low, self.high, self.Kb, self.a = n, low, high, Kb, a
        self.profiles = list(product([0, 1], repeat=n))
        allsets = [frozenset(c) for r in range(n + 1) for c in combinations(range(n), r)]
        W = [A for A in allsets if winning(A)]
        if labels is not None:
            W = [A for A in W if labels(A)]
        self.W = W
        self.D = {A: frozenset(i for i in A if not winning(A - {i})) for A in W}
        idx = {}
        for th in self.profiles:
            for A in W:
                idx[('m', th, A)] = len(idx)
                for i in range(n):
                    idx[('y', th, A, i)] = len(idx)
                for i in self.D[A]:
                    idx[('w', th, A, i)] = len(idx)
        self.idx = idx
        self.N = len(idx)

    def cost(self, i, t):
        return self.low[i] if t == 0 else self.high[i]

    def build(self, xfix=None):
        """Inequality rows A_ub v <= b_ub; equality rows for fixed x if xfix (dict profile->x)."""
        n, idx = self.n, self.idx
        rows, rhs = [], []
        eq_rows, eq_rhs = [], []

        def row():
            return {}

        for th in self.profiles:
            r = {idx[('m', th, A)]: 1.0 for A in self.W}
            if xfix is None or th not in xfix:
                rows.append(r); rhs.append(1.0)
            else:
                eq_rows.append(r); eq_rhs.append(float(xfix[th]))
            for A in self.W:
                mi = idx[('m', th, A)]
                r = {idx[('y', th, A, i)]: 1.0 for i in range(n)}
                r[mi] = -self.Kb
                rows.append(r); rhs.append(0.0)
                for i in A:
                    rows.append({mi: self.cost(i, th[i]), idx[('y', th, A, i)]: -1.0}); rhs.append(0.0)
                for i in self.D[A]:
                    # deviator's true type is the other type than reported at th
                    c = self.cost(i, 1 - th[i])
                    rows.append({idx[('y', th, A, i)]: 1.0, mi: -c, idx[('w', th, A, i)]: -1.0}); rhs.append(0.0)
        # incentive constraints (3)
        for th in self.profiles:
            for i in range(n):
                c = self.cost(i, th[i])
                thp = list(th); thp[i] = 1 - th[i]; thp = tuple(thp)
                aa = self.a if th[i] == 0 else 1.0
                r = {}
                for A in self.W:   # minus LHS
                    k1 = idx[('y', th, A, i)]; r[k1] = r.get(k1, 0) - 1.0
                    k2 = idx[('m', th, A)]; r[k2] = r.get(k2, 0) + c
                for A in self.W:   # plus aa * RHS
                    if i in self.D[A]:
                        k = idx[('w', thp, A, i)]; r[k] = r.get(k, 0) + aa
                    else:
                        k1 = idx[('y', thp, A, i)]; r[k1] = r.get(k1, 0) + aa
                        k2 = idx[('m', thp, A)]; r[k2] = r.get(k2, 0) - aa * c
                rows.append(r); rhs.append(0.0)
        return rows, rhs, eq_rows, eq_rhs

    def _mat(self, rows):
        M = lil_matrix((len(rows), self.N))
        for j, r in enumerate(rows):
            for k, v in r.items():
                if v != 0:
                    M[j, k] = v
        return M.tocsr()

    def solve(self, weights=None, xfix=None):
        """Maximize sum_theta weights[theta] * x_theta (or test feasibility of xfix)."""
        rows, rhs, eq_rows, eq_rhs = self.build(xfix)
        c = np.zeros(self.N)
        if weights is not None:
            for th in self.profiles:
                for A in self.W:
                    c[self.idx[('m', th, A)]] = -weights[th]
        res = linprog(c, A_ub=self._mat(rows), b_ub=np.array(rhs),
                      A_eq=self._mat(eq_rows) if eq_rows else None,
                      b_eq=np.array(eq_rhs) if eq_rows else None,
                      bounds=(0, None), method='highs')
        return res
