"""Does order alone (no continuity) pin a homomorphism (Q+, x) -> (R, +) to c * ln?

Claim under test: continuity is more than needed. A monotone homomorphism f has f(p^a) = a f(p),
and 2^a <= 3^b forces a f(2) <= b f(3). Every comparison 2^a vs 3^b with a, b <= N gives a
one-sided bound on r = f(3)/f(2); the two families squeeze r to log2(3) (two-sided pinch).
Exact integer comparisons only; the interval ends are rationals a/b.
Control (no order): homomorphisms (N_{>0}, x) -> (Z, +) are free on the primes -- f(2), f(3)
can be any pair, e.g. the 2-adic valuation (1, 0), the 3-adic (0, 1), big-Omega (1, 1).
FAIL cell: the interval does not shrink, or its limit is not log2(3).
Run: python <this>
"""
from fractions import Fraction
import math


def pinch(N):
    lo, hi = Fraction(0), None
    for b in range(1, N + 1):
        for a in range(1, 2 * N + 1):
            if 2 ** a <= 3 ** b:
                lo = max(lo, Fraction(a, b))
            else:
                hi = Fraction(a, b) if hi is None else min(hi, Fraction(a, b))
    return lo, hi


def main():
    target = math.log2(3)
    for N in (1, 2, 5, 12, 53, 306):
        lo, hi = pinch(N)
        print(f"N={N:4d}: {float(lo):.9f} <= f(3)/f(2) <= {float(hi):.9f} · width {float(hi - lo):.2e}"
              f" · contains log2(3)={target:.9f}: {lo <= Fraction(target) <= hi}")
    print("control (no order): homomorphisms N->Z are free on primes; (f(2), f(3)) examples:")
    for name, f2, f3 in (("v_2", 1, 0), ("v_3", 0, 1), ("Omega", 1, 1), ("any", 7, -2)):
        print(f"  {name:6s} f(2)={f2} f(3)={f3} ratio {'undefined' if f2 == 0 else Fraction(f3, f2)}")


if __name__ == "__main__":
    main()
