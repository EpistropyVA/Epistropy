"""
Does the real-space anisotropy of the Z^n lattice Green's function grow with n?

Object: simple random walk on Z^n, lambda(k) = (1/n) sum_i cos k_i,
  G(x) = (2 pi)^-n Int d^n k  e^{i k.x} / (1 - lambda(k)),   n >= 3 (transient).
Reduction (Laplace transform, factorises over coordinates):
  G(x) = Int_0^inf  prod_i ive(x_i, t/n) dt ,   ive(v,z) = e^{-z} I_v(z).
  One-dimensional for every n.
Continuum comparison: 1 - lambda ~ |k|^2/(2n)  =>
  G_c(x) = 2n * Gamma(n/2 - 1) / (4 pi^{n/2}) * |x|^{2-n}   (n=3: 3/(2 pi |x|)).
Reading: D(x) := (G(x)/G_c(x) - 1) * |x|^2.  Isotropic lattice => D independent of direction.
  Anisotropy A(n) := D(axis) - D(body diagonal), read at the largest |x| computed.

== pre-registration (written before any readout) ==
Sentinel (pipeline, from the earlier 3-D quadrature script alpha_collar_watson_sieve.py):
  n=3, G(0) = W_SC = 1.516386059151978 to >= 1e-9 relative.  Different method, value seen.
Momentum-space expectation (derived in conversation, not a framework result): the quartic
  anisotropy of the dispersion is (1 - 1/n)/24, monotone increasing, bounded.
Claim under test: A(n) is monotone in n for n = 3..7 and |A(n)| stays bounded.
FAIL cells: (i) A(n) not monotone in n; (ii) A(n) not converged in |x| (last two radii
  differ by more than 10% of A) -- then the reading is reported as unconverged, no verdict;
  (iii) sign of A differs between n values.
Scope: axis points (k,0,...,0), k <= 24; diagonal points (m,...,m), |x| <= 24.
"""
import sys
import numpy as np
from math import gamma, pi, sqrt
from scipy.special import ive
from scipy.integrate import quad


def G(x, n):
    x = [abs(int(v)) for v in x] + [0] * (n - len(x))
    f = lambda t: float(np.prod([ive(v, t / n) for v in x]))
    r2 = sum(v * v for v in x)
    cuts = [0.0, 1.0, 10.0, max(20.0, 4.0 * r2), max(200.0, 40.0 * r2)]
    tot = 0.0
    for a, b in zip(cuts, cuts[1:]):
        if b > a:
            tot += quad(f, a, b, limit=400, epsabs=0, epsrel=1e-12)[0]
    tot += quad(f, cuts[-1], np.inf, limit=400, epsabs=0, epsrel=1e-11)[0]
    return tot


def Gc(r, n):
    return 2 * n * gamma(n / 2 - 1) / (4 * pi ** (n / 2)) * r ** (2 - n)


def main():
    out = []
    w = out.append
    w("Does the real-space anisotropy of the Z^n lattice Green's function grow with n?")
    w("== pre-registration: see docstring ==")
    g0 = G([0], 3)
    rel = abs(g0 / 1.516386059151978 - 1)
    w(f"sentinel n=3 G(0) = {g0:.15f}  rel.err {rel:.2e}  -> {'PASS' if rel < 1e-9 else 'FAIL'}")
    if rel >= 1e-9:
        w("pipeline sentinel failed; no readout")
        text = "\n".join(out) + "\n"
        open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8').write(text)
        sys.stdout.write(text)
        return
    w("")
    A = {}
    for n in range(3, 8):
        w(f"-- n = {n} --")
        ax = []
        for k in (4, 8, 12, 16, 20, 24):
            D = (G([k], n) / Gc(k, n) - 1) * k * k
            ax.append((k, D))
        dg = []
        mmax = int(24 / sqrt(n))
        ms = sorted({max(1, mmax // 3), max(1, (2 * mmax) // 3), mmax})
        for m in ms:
            r = m * sqrt(n)
            D = (G([m] * n, n) / Gc(r, n) - 1) * r * r
            dg.append((round(r, 3), D))
        w("  axis     |x|, D: " + "  ".join(f"({k},{D:+.5f})" for k, D in ax))
        w("  diagonal |x|, D: " + "  ".join(f"({r},{D:+.5f})" for r, D in dg))
        a_last = ax[-1][1] - dg[-1][1]
        a_prev = ax[-2][1] - dg[-2][1] if len(dg) > 1 else float('nan')
        conv = abs(a_last - a_prev) <= 0.1 * abs(a_last)
        A[n] = (a_last, conv)
        w(f"  A(n) = D_axis(24) - D_diag(last) = {a_last:+.5f}   (previous radii: {a_prev:+.5f})"
          f"  converged(10%): {conv}")
        w(f"  momentum-space factor (1-1/n)/24 = {(1-1/n)/24:.5f}   ratio A/(that) = {a_last/((1-1/n)/24):+.4f}")
    w("")
    vals = [A[n][0] for n in range(3, 8)]
    mono = all(b > a for a, b in zip(vals, vals[1:])) or all(b < a for a, b in zip(vals, vals[1:]))
    sign = len({np.sign(v) for v in vals}) == 1
    conv = all(A[n][1] for n in A)
    w("")
    w("== held-out arm (added after the readout above; formula fitted from the axis/diagonal limits) ==")
    w("  fitted: D -> n(n-2)/24 * ((n+2) w - 3),  w = sum x_i^4 / |x|^4  (axis w=1, diagonal w=1/n);")
    w("  n=3 reduces to the textbook -3/8 + 5/8 w.  Held-out direction: face diagonal (m,m,0..), w=1/2,")
    w("  prediction D -> n(n-2)(n-4)/48, exactly 0 at n=4.")
    w("  FAIL cells: n=4 value not trending to 0 (|D(last)| > 0.02); other n off by > 5% at the last radius.")
    for n in range(3, 8):
        pred = n * (n - 2) * (n - 4) / 48
        rows = []
        for m in (6, 11, 16):
            r = m * sqrt(2)
            D = (G([m, m], n) / Gc(r, n) - 1) * r * r
            rows.append((round(r, 3), D))
        last = rows[-1][1]
        if n == 4:
            ok = abs(last) <= 0.02
        else:
            ok = abs(last / pred - 1) <= 0.05
        w(f"  n={n} pred {pred:+.5f}  measured " + "  ".join(f"({r},{D:+.5f})" for r, D in rows)
          + f"  -> {'PASS' if ok else 'FAIL'}")
    w("")
    w(f"FAIL (i) non-monotone: {'TRIGGERED' if not mono else 'not triggered'}")
    w(f"FAIL (ii) unconverged: {'TRIGGERED' if not conv else 'not triggered'}")
    w(f"FAIL (iii) sign change: {'TRIGGERED' if not sign else 'not triggered'}")
    text = "\n".join(out) + "\n"
    with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.write(text)


if __name__ == '__main__':
    main()
