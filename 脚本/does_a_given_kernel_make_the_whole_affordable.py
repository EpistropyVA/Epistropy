"""Does a given kernel (collapsed S0 class) make the integrity declaration of F2^n affordable?

Object: affine structures on N = 2^n unlabeled points, T(n) = N! / |AGL(n,2)| (the 30 of spectral §8.3 at n = 3).
A k-dim kernel K (subspace) collapses each coset to a point: F2^n -> F2^n / K = F2^{n-k} (codimension k quotient).
Given the coset partition of K (2^{n-k} blocks of size 2^k) as already fixed, the remaining declaration is
  P_k(n) = T(n) * Gauss[n,k]_2 / Part(N, 2^k)
  Part(N, b) = N! / ((b!)^{N/b} (N/b)!)  (partitions of N points into blocks of size b; all such partitions are
  S_N-equivalent, so each coset partition of each structure is one of them, uniformly)
Budget: the origin gain 2^n - 2 (spectral §8.1), plus 1 bit orientation (det) owed.
Claims:
  K0 calibration: P_0(n) = T(n); T(3) = 30, T(4) = 64864800
  K1 hand check n = 4, k = 1: P_1(4) = 64864800 * 15 / 2027025 = 480 = 30 * 16
  K2 factorization: P_k(n) = T(n-k) * T_fib * L with T_fib = T(k)^{2^{n-k}}? -> reported, not asserted
  K3 table of log2 P_k(n) + 1 vs 2^n - 2 for n = 3..7, all k: which (n, k) become affordable
Falsification arm F: replace Gauss[n,k]_2 by 1 (forget that a structure has many parallel classes);
  then P_1(4) != 480 and K1 FAILs.
"""
import math
from math import factorial, log2


def agl(n):
    g = 1
    for i in range(n):
        g *= 2 ** n - 2 ** i
    return g * 2 ** n


def T(n):
    return factorial(2 ** n) // agl(n)


def gauss(n, k):
    num = den = 1
    for i in range(k):
        num *= 2 ** (n - i) - 1
        den *= 2 ** (i + 1) - 1
    return num // den


def part(N, b):
    return factorial(N) // (factorial(b) ** (N // b) * factorial(N // b))


def P(n, k, use_gauss=True):
    num = T(n) * (gauss(n, k) if use_gauss else 1)
    d = part(2 ** n, 2 ** k)
    return num / d if num % d else num // d


res = []
res.append(("K0 T(3) = 30, T(4) = 64864800, P_0 = T", T(3) == 30 and T(4) == 64864800 and P(4, 0) == T(4)))
res.append(("K1 P_1(4) = 480 = 30 * 16 (hand)", P(4, 1) == 480))

print("n k | log2 P_k(n) | +det | gain 2^n-2 | affordable | P_k / T(n-k)")
afford = {}
for n in range(3, 8):
    for k in range(0, n):
        p = P(n, k)
        cost = log2(p) + 1
        gain = 2 ** n - 2
        ratio = p / T(n - k)
        afford[(n, k)] = cost <= gain
        print(f"{n} {k} | {log2(p):10.3f} | {cost:8.3f} | {gain:4d} | {str(cost <= gain):5s} | {ratio:.6g}")
# K2 (replaces a decorative 'table printed' row): lift count for k = 1 equals 2^(2^(n-1) - n).
# Mechanism: label each fibre S0 as sheet 0/1 (2^(2^(n-1)) labelings); two labelings give the same affine structure
# iff they differ by an affine function on the quotient (2^n of them) -> sections modulo affine shears.
res.append(("K2 P_1(n) / T(n-1) = 2^(2^(n-1) - n) exactly, n = 3..7",
            all(P(n, 1) == T(n - 1) * 2 ** (2 ** (n - 1) - n) for n in range(3, 8))))
res.append(("K3 lift + det <= origin gain for every n = 3..7 (recursive build: quotient already paid)",
            all((2 ** (n - 1) - n) + 1 <= 2 ** n - 2 for n in range(3, 8))))

res.append(("F  without Gauss[n,k] the hand check P_1(4) = 480 fails (falsification arm)", P(4, 1, use_gauss=False) != 480))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}")
