"""Section 15: the sequencing example and the exposure-to-reversal example.

Sequencing example: delta = 4/5; two veto voters lose 1 or 2 independently
with equal chances (so total loss L = 2, 3, 4 with probabilities 1/4, 1/2,
1/4); states s, t, g. In g the policy is permanent and yields 4 per period.
At s: direct reform to g (gross benefit 8, K = 1) or bridge to t (gross
benefit 1, K = 4). At t: final reform to g (gross benefit 8, K = 4).

The program checks, in exact arithmetic:
  1. local feasibility: with two vetoes and no checks, some passage needs
     K >= 2 (cheapest vote) and passage in every profile needs K >= 4
     (equation (6) with Q(l) = 2, Q(h) = 4);
  2. the flows: bridge -2 on average and negative in every profile, final
     reform 5 on average;
  3. with welfare-oriented controllers: by enumerating every deterministic
     passage rule at s and t (passage sets of profiles; mixtures are affine,
     so these vertices suffice) and solving each value system exactly, the
     optimal values are Z_g = 20, Z_t = 21, Z_s = 74/5, attained by passage
     in every profile, and no one-shot deviation gains (the Bellman margins);
     the most costly bridge realization margin -3 + (4/5)21 - (4/5)(74/5);
  4. with a direct route at K = 4 the value at s is 21;
  5. if party B (controller of t) gets -1 on passage and 0 otherwise, the
     only stationary choice of B is never to pass, and A then stays at s;
  6. exposure to reversal: capacities K = delta in both cases, the retention
     decisions, and the expected present value of the exposed low losses.
"""
from fractions import Fraction as F
from itertools import product

DELTA = F(4, 5)
PROFILES = [(F(1, 4), 2), (F(1, 2), 3), (F(1, 4), 4)]   # (probability, total loss), voters symmetric
PROFILES4 = [(F(1, 4), (1, 1)), (F(1, 4), (1, 2)), (F(1, 4), (2, 1)), (F(1, 4), (2, 2))]


def cheapest_vote(K):
    low_all, high_all = 2, 4
    return K >= low_all, K >= high_all


def solve2(a11, a12, b1, a21, a22, b2):
    det = a11 * a22 - a12 * a21
    return (b1 * a22 - a12 * b2) / det, (a11 * b2 - b1 * a21) / det


def values(pass_s, pass_t, gross_s=1, gross_t=8):
    """Z_s, Z_t for deterministic passage sets (subsets of the 4 profiles).
    From s, passage moves to t (bridge); from t, passage moves to g."""
    Zg = 4 / (1 - DELTA)
    ps = sum(pr for (pr, c), on in zip(PROFILES4, pass_s) if on)
    pt = sum(pr for (pr, c), on in zip(PROFILES4, pass_t) if on)
    fs = sum(pr * (gross_s - sum(c)) for (pr, c), on in zip(PROFILES4, pass_s) if on)
    ft = sum(pr * (gross_t - sum(c)) for (pr, c), on in zip(PROFILES4, pass_t) if on)
    # Z_t = ft + delta (pt Zg + (1-pt) Z_t);  Z_s = fs + delta (ps Z_t + (1-ps) Z_s)
    Zt = (ft + DELTA * pt * Zg) / (1 - DELTA * (1 - pt))
    Zs = (fs + DELTA * ps * Zt) / (1 - DELTA * (1 - ps))
    return Zs, Zt, Zg


def main():
    ok = True
    # 1. local feasibility
    some1, all1 = cheapest_vote(1)
    some4, all4 = cheapest_vote(4)
    print("K = 1: some passage possible:", some1, "; K = 4: passage in every profile possible:", all4)
    ok &= (not some1) and all4
    # 2. flows
    bridge = [1 - L for _, L in PROFILES]
    print("bridge flows by realization:", [str(v) for v in bridge],
          " mean", sum(p * (1 - L) for p, L in PROFILES),
          "; final reform mean", sum(p * (8 - L) for p, L in PROFILES))
    ok &= all(v < 0 for v in bridge) and sum(p * (1 - L) for p, L in PROFILES) == -2
    ok &= sum(p * (8 - L) for p, L in PROFILES) == 5
    # 3. welfare-oriented controllers
    best = None
    for ps in product((0, 1), repeat=4):
        for pt in product((0, 1), repeat=4):
            Zs, Zt, Zg = values(ps, pt)
            if best is None or (Zs, Zt) > best[0]:
                best = ((Zs, Zt), ps, pt)
    (Zs, Zt), ps, pt = best
    print(f"optimal values: Z_s = {Zs}, Z_t = {Zt}, Z_g = {4 / (1 - DELTA)}; passage sets {ps}, {pt}")
    ok &= Zs == F(74, 5) and Zt == 21 and ps == (1, 1, 1, 1) and pt == (1, 1, 1, 1)
    # one-shot margins at the all-pass policy
    margins_t = [8 - sum(c) + DELTA * 20 - DELTA * Zt for _, c in PROFILES4]
    margins_s = [1 - sum(c) + DELTA * Zt - DELTA * Zs for _, c in PROFILES4]
    print("Bellman margins (pass minus stay) at t:", [str(v) for v in margins_t],
          " at s:", [str(v) for v in margins_s])
    ok &= all(v > 0 for v in margins_t + margins_s)
    worst = -3 + DELTA * 21 - DELTA * F(74, 5)
    print("most costly bridge realization: -3 + (4/5)21 =", -3 + DELTA * 21,
          " versus (4/5)(74/5) =", DELTA * F(74, 5), " margin", worst)
    ok &= worst > 0 and worst == min(margins_s)
    # 4. direct route with K = 4
    direct = sum(p * (8 - L) for p, L in PROFILES) + DELTA * 20
    print("direct route at K = 4:", direct, "> 74/5:", direct > F(74, 5))
    ok &= direct == 21
    # 5. B controls t, gets -1 per unit of passage probability, 0 otherwise.
    # With passage probability pi at t, V_B(t) = -pi / (1 - (1 - pi) delta).
    # A stationary pi is a best response iff it maximizes -pi' + delta (1 - pi') V_B(t).
    eq = []
    for k in range(0, 101):
        pi = F(k, 100)
        V = -pi / (1 - (1 - pi) * DELTA)
        slope = -1 - DELTA * V                    # derivative of B's one-shot payoff in pi'
        br = {F(0)} if slope < 0 else ({F(1)} if slope > 0 else None)
        if br is None or pi in br:
            eq.append(pi)
    print("stationary passage probabilities of B at t consistent with best response (grid of 101):",
          [str(v) for v in eq])
    ok &= eq == [0]
    Zs_A = max(F(0), sum(p * (1 - L) for p, L in PROFILES) + DELTA * 0)
    print("then A's value at s:", Zs_A, "(staying)")
    ok &= Zs_A == 0
    # 6. exposure to reversal
    def H(R, D, B, Fc):
        return max(F(0), min(B, D, R + Fc))
    R, D, B = (F(5), F(-1)), (F(3), F(0)), (F(2), F(0))
    for Fc in (F(0), F(2)):
        K = sum(F(1, 2) * H(R[s], D[s], B[s], Fc) for s in range(2))
        # at a zero bill the successor retains iff R >= -F (honor and retention win ties)
        retain = [R[s] >= -Fc for s in range(2)]
        exposed = sum(F(1, 2) for s in range(2) if retain[s])     # per unit low loss, in units of delta
        print(f"F = {Fc}: K = {K} delta, retention by state {retain}, two low losses cost {2 * exposed} delta")
        if Fc == 0:
            ok &= K == 1 and retain == [True, False] and 2 * exposed == 1
        else:
            ok &= K == 1 and retain == [True, True] and 2 * exposed == 2
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
