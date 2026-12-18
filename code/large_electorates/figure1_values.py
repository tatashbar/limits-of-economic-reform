"""Figure 1 and the large-electorate limits (Sections 8 and 9 and Appendix C).

Growing economy of Section 8: n private vetoes, low loss 1, high loss 2,
gain 3 per district, so g_k = 2n - k; budget K = (1 + beta) n, so b = beta n;
independent high losses with probability p. Retained share (9):
    s(n, a) = sum_k B_k g_k X_k / sum_k B_k g_k.
Figure 1 uses p = 1/4, beta = 1/2, a in {1/5, 1/3, 2/5, 1} and
n in {20, 100, 500, 2000, 10000, 50000}.

The program
  1. computes s(n, a) exactly (fractions) for n <= 500 and with 50-digit
     floating arithmetic (mpmath, log scale) for all n; the two agree;
  2. computes the limits (13): a_* = 1/3 and the value at a = a_*,
     (1/2)(1 + sqrt((beta - p)/(beta(1 - p)))) = 0.90825; checks it equals
     1/2 + 1/(2 sqrt(1 + gamma sigma^2));
  3. checks the closed form of (14) obtained by completing the square,
        E exp[-(gamma/2)(sigma Z + c)_+^2]
          = Phi(-c/sigma) + exp(-gamma c^2 / (2(1+gamma sigma^2)))
            * Phi(c/(sigma sqrt(1+gamma sigma^2))) / sqrt(1+gamma sigma^2),
     c = u/(a_* gamma), against numerical integration;
  4. as a diagnostic, compares s(n, a_* + u/sqrt(n)) at large n with (14).
"""
from fractions import Fraction as F
from math import comb
import mpmath as mp

mp.mp.dps = 50
P, BETA = F(1, 4), F(1, 2)


def share_exact(n, a, p=P, beta=BETA):
    b = beta * n
    X = [F(1)]
    for k in range(n):
        if k + 1 > b:
            X.append(F(0))
        else:
            X.append(X[k] * min(F(1), (b - k) / (a * (n - k))))
    # B_k proportional to C(n,k) p^k (1-p)^(n-k); with p = 1/4 use C(n,k) 3^(n-k)
    num = den = F(0)
    for k in range(n + 1):
        Bk = comb(n, k) * p**k * (1 - p)**(n - k)
        num += Bk * (2 * n - k) * X[k]
        den += Bk * (2 * n - k)
    return num / den


def share_mp(n, a, p=P, beta=BETA):
    a = mp.mpf(a.numerator) / a.denominator if isinstance(a, F) else mp.mpf(a)
    p, b = mp.mpf(p.numerator) / p.denominator, mp.mpf(beta.numerator) / beta.denominator * n
    lodds = mp.log(p / (1 - p))
    logB = n * mp.log(1 - p)
    logX = mp.mpf(0)
    zero = False
    num = den = mp.mpf(0)
    for k in range(n + 1):
        if k > 0:
            if k > b:
                zero = True
            elif not zero:
                ratio = (b - (k - 1)) / (a * (n - (k - 1)))
                if ratio < 1:
                    logX += mp.log(ratio)
        if k > 0:
            logB += mp.log(mp.mpf(n - k + 1) / k) + lodds
        wk = mp.e**logB * (2 * n - k)
        den += wk
        if not zero:
            num += wk * mp.e**logX
    return num / den


def limit_closed_form(u, p=P, beta=BETA):
    p, beta = mp.mpf(p.numerator) / p.denominator, mp.mpf(beta.numerator) / beta.denominator
    astar = (beta - p) / (1 - p)
    sig = mp.sqrt(p * (1 - p))
    gam = (1 - beta) / ((beta - p) * (1 - p))
    c = u / (astar * gam)
    s2 = 1 + gam * sig**2
    return mp.ncdf(-c / sig) + mp.e**(-gam * c**2 / (2 * s2)) * mp.ncdf(c / (sig * mp.sqrt(s2))) / mp.sqrt(s2)


def limit_quadrature(u, p=P, beta=BETA):
    p, beta = mp.mpf(p.numerator) / p.denominator, mp.mpf(beta.numerator) / beta.denominator
    astar = (beta - p) / (1 - p)
    sig = mp.sqrt(p * (1 - p))
    gam = (1 - beta) / ((beta - p) * (1 - p))
    c = u / (astar * gam)
    z0 = -c / sig
    f = lambda z: mp.npdf(z) * mp.e**(-gam / 2 * (sig * z + c)**2)
    return mp.ncdf(z0) + mp.quad(f, [z0, z0 + 5, mp.inf])


def main():
    ok = True
    ns = [20, 100, 500, 2000, 10000, 50000]
    avals = [F(1, 5), F(1, 3), F(2, 5), F(1)]
    print("Figure 1 points, retained share s(n, a) (p = 1/4, beta = 1/2):")
    print("      n   " + "   ".join(f"a={str(a):>4}" for a in avals))
    for n in ns:
        row = []
        for a in avals:
            v = share_mp(n, a)
            if n <= 500:
                ex = share_exact(n, a)
                ok &= abs(mp.mpf(ex.numerator) / ex.denominator - v) < mp.mpf(10)**-30
            row.append(v)
        print(f"{n:>7}   " + "   ".join(f"{float(v):.6f}" for v in row))
    p, beta = P, BETA
    astar = (beta - p) / (1 - p)
    mpq = lambda v: mp.mpf(v.numerator) / v.denominator
    mid = (1 + mp.sqrt(mpq((beta - p) / (beta * (1 - p))))) / 2
    gam = (1 - beta) / ((beta - p) * (1 - p))
    alt = mp.mpf(1) / 2 + 1 / (2 * mp.sqrt(mpq(1 + gam * p * (1 - p))))
    print(f"a_* = {astar}; limit at a = a_*: {mp.nstr(mid, 12)} (other form {mp.nstr(alt, 12)})")
    ok &= astar == F(1, 3) and abs(mid - alt) < mp.mpf(10)**-40 and mp.nstr(mid, 4) == "0.9082"
    print("closed form of (14) against numerical integration:")
    for u in (-2, -1, -mp.mpf(1) / 2, 0, mp.mpf(1) / 2, 1, 2):
        cf, qd = limit_closed_form(mp.mpf(u)), limit_quadrature(mp.mpf(u))
        print(f"   u = {mp.nstr(u, 3):>5}: closed form {mp.nstr(cf, 15)}, quadrature {mp.nstr(qd, 15)}")
        ok &= abs(cf - qd) < mp.mpf(10)**-20
    ok &= abs(limit_closed_form(mp.mpf(0)) - mid) < mp.mpf(10)**-40
    print("diagnostic: s(n, a_* + u/sqrt(n)) at large n against (14):")
    for u in (-1, 0, 1):
        vals = []
        for n in (10000, 50000):
            a = mp.mpf(1) / 3 + mp.mpf(u) / mp.sqrt(n)
            vals.append(share_mp(n, a))
        print(f"   u = {u:>2}: n=10000 {float(vals[0]):.5f}, n=50000 {float(vals[1]):.5f}, limit {float(limit_closed_form(mp.mpf(u))):.5f}")
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
