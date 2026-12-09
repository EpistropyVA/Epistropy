"""Fibre midpoints of the kernel quotient 𝔽₂ⁿ → 𝔽₂ⁿ/⟨v⟩ land in ℤⁿ + ½v (`谱序列 ⟦锚:空间币即核给定代表点⟧`).
Claim: ½(a + a⊕v) = a − (a∧v) + ½v for all a ∈ {0,1}ⁿ, v ≠ 0 (proof: a⊕v = a + v − 2(a∧v)); checked n = 2..5, counted per (v, a) pair
(each fibre twice). Control arm: a wrong partner must miss ℤⁿ + ½v (at least one hit expected to FAIL). Exact rationals."""
import itertools
from fractions import Fraction as Fr
tot = ok = 0
for n in (2, 3, 4, 5):
    c = t = 0
    for v in itertools.product((0, 1), repeat=n):
        if not any(v): continue
        for a in itertools.product((0, 1), repeat=n):
            b = tuple(x ^ y for x, y in zip(a, v))
            m = [Fr(x + y, 2) for x, y in zip(a, b)]
            t += 1
            c += all((mi - Fr(vi, 2)).denominator == 1 for mi, vi in zip(m, v))
            assert all(mi == ai - (ai & vi) + Fr(vi, 2) for mi, ai, vi in zip(m, a, v))
    print(f"n={n}: (v,a) pairs in Z^n + v/2: {c}/{t}")
    tot += t; ok += c
print(f"total {ok}/{tot} (fibres {tot // 2}, each counted twice)")
a, v, wrong = (1, 0, 0), (1, 1, 0), (0, 0, 1)
miss = any((Fr(x + y, 2) - Fr(z, 2)).denominator != 1 for x, y, z in zip(a, wrong, v))
print("control (wrong partner misses Z^n + v/2):", "PASS" if miss else "FAIL")
