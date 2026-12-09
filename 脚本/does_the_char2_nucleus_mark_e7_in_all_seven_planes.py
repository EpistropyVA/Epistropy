"""Char-2 non-bilinear upstream: a quadratic form Q on F2^4; mark in each plane W ∋ P0 the nucleus of the conic Q|W
= radical of the polar alternating form B|W (odd dimension ⟹ radical ≠ 0). Depends only on B (64 alternating forms).
Pre-registered: nondegenerate B (28 forms) ⟹ marks are the 7 points of the plane P0^⊥ (null polarity):
  7 distinct, one of them P0 itself, 3 on pi_inf, exactly 3 "valid" (affine, ≠ P0). Degenerate B ⟹ fewer valid.
FAIL cells: a nondegenerate B with valid != 3, or any B reaching 7 valid.
"""
from itertools import combinations, product

def span(vs):
    S = {0}
    for v in vs:
        S |= {s ^ v for s in S}
    return S

bit = lambda x, i: (x >> i) & 1
pi_inf = span([1, 2, 4]); P0 = 8
lines = {frozenset(span([a, b]) - {0}) for a, b in combinations(range(1, 8), 2)}
planes = [span([P0, *sorted(L)[:2]]) for L in lines]
pairs = list(combinations(range(4), 2))

def make_B(coef):
    def B(x, y):
        return sum(c * (bit(x, i) * bit(y, j) ^ bit(x, j) * bit(y, i)) for c, (i, j) in zip(coef, pairs)) % 2
    return B

nondeg_count, rows = 0, []
for coef in product((0, 1), repeat=6):
    B = make_B(coef)
    rad_all = [x for x in range(1, 16) if all(B(x, y) == 0 for y in range(16))]
    nondeg = not rad_all
    marks, valid = [], 0
    for W in planes:
        rad = [x for x in W - {0} if all(B(x, y) == 0 for y in W)]
        if len(rad) == 1:
            r = rad[0]; marks.append(r)
            valid += (r not in pi_inf) and r != P0
    distinct = len(set(marks))
    if nondeg:
        nondeg_count += 1
        Pperp = {x for x in range(1, 16) if B(x, P0) == 0}
        rows.append((valid, distinct, set(marks) == Pperp))
    else:
        rows.append((valid, distinct, None))

nd = [r for r in rows if r[2] is not None]
print("nondegenerate B:", nondeg_count, " valid counts:", sorted({r[0] for r in nd}),
      " distinct:", sorted({r[1] for r in nd}), " marks == P0^perp:", all(r[2] for r in nd))
print("all B: max valid =", max(r[0] for r in rows))
gates = [
    ("28 nondegenerate alternating forms", nondeg_count == 28),
    ("nondegenerate: 7 distinct marks = points of P0^perp", all(r[1] == 7 and r[2] for r in nd)),
    ("nondegenerate: exactly 3 valid (affine, != P0)", all(r[0] == 3 for r in nd)),
    ("no B reaches 7 valid", max(r[0] for r in rows) < 7),
]
for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
