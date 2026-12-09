"""Do the metric-layer closures of the regular n-simplex bridge to (a) the lattice sandwich A_n ⊂ L ⊂ A_n*
and (b) the binary simplex code / PG(k-1,2)?

(a) For n+1 = m^2: L = A_n + <glue[m]> (A_n*/A_n = Z/(n+1), glue[i] = coset with all coords ≡ i/(n+1) mod 1,
    sum 0, in R^{n+1}). Predictions (pre-registered):
      det L = (n+1)/m^2 = 1  (unimodular, self-dual intermediate lattice; unique since Z/m^2 has one subgroup of order m)
      parity: glue[m] norm = m(n+1-m)/(n+1) = n+1-m ... even for n=8,24 ; odd for n=3,15
      n=3: L has exactly 6 norm-1 vectors (L ≅ Z^3 = SC)          <- FAIL cell for the "SC" reading
      n=8: L has exactly 240 norm-2 vectors (L ≅ E_8)              <- FAIL cell for the "E_8" reading
(b) Simplex code S_k = dual of Hamming, length 2^k-1, dim k: all 2^k codewords pairwise Hamming distance 2^{k-1}
    ⟹ regular (2^k-1)-simplex with integer coordinates. k=3: nonzero codewords = complements of the 7 Fano lines.
    k=4 (n=15) must also close  <- if it does, the C/H/O reading is demoted (sedenions are not a division algebra).
"""
from fractions import Fraction as F
from itertools import combinations, product


# ---------- (a) lattice sandwich ----------
def glue_norm(n, i):
    return F(i * (n + 1 - i), n + 1)


def coset_vectors_of_norm(n, i, target, span=2):
    """vectors in R^{n+1}, coords ≡ i/(n+1) mod 1, sum 0, squared norm == target (enumeration in a box)."""
    base = F(i, n + 1)
    vals = [base + k for k in range(-span, span + 1)]
    vals = [v for v in vals if v * v <= target]
    out = 0
    def rec(pos, s, nrm):
        nonlocal out
        if nrm > target:
            return
        if pos == n + 1:
            if s == 0 and nrm == target:
                out += 1
            return
        for v in vals:
            rec(pos + 1, s + v, nrm + v * v)
    rec(0, F(0), F(0))
    return out


gates = []
for n, m, parity in [(3, 2, "odd"), (8, 3, "even"), (15, 4, "odd"), (24, 5, "even")]:
    det = F(n + 1, m * m)
    gn = glue_norm(n, m)
    par = "even" if gn.denominator == 1 and gn.numerator % 2 == 0 else ("odd" if gn.denominator == 1 else "frac")
    # all glue multiples m*k must be integral norm for integrality
    integral = all(glue_norm(n, m * k).denominator == 1 for k in range(1, m))
    print(f"n={n:<2} m={m} det L={det} glue[m] norm={gn} parity={par} integral={integral}")
    gates.append((f"(a) n={n} unimodular & integral", det == 1 and integral))
    if n in (3, 8):
        gates.append((f"(a) n={n} parity {parity}", par == parity))

# n=3: norm-1 vectors of L = A_3 ∪ (A_3+[2]) ; A_3 has no norm-1 vectors, coset [2] has coords ±1/2
n1 = coset_vectors_of_norm(3, 0, 1) + coset_vectors_of_norm(3, 2, 1)
print("n=3 norm-1 vectors in L:", n1)
gates.append(("(a) n=3 L has 6 unit vectors (≅ Z^3 = SC)", n1 == 6))
# n=8: norm-2 vectors of L = A_8 ∪ [3] ∪ [6]
r0 = coset_vectors_of_norm(8, 0, 2, span=1)
r3 = coset_vectors_of_norm(8, 3, 2, span=1)
r6 = coset_vectors_of_norm(8, 6, 2, span=1)
print(f"n=8 norm-2 vectors: A_8 {r0} + [3] {r3} + [6] {r6} = {r0 + r3 + r6}")
gates.append(("(a) n=8 roots 72+84+84 = 240 (≅ E_8)", (r0, r3, r6) == (72, 84, 84)))

# ---------- (b) simplex code ----------
def simplex_code(k):
    pts = [p for p in product((0, 1), repeat=k) if any(p)]          # PG(k-1,2) points = coordinates
    words = []
    for msg in product((0, 1), repeat=k):
        words.append(tuple(sum(a * b for a, b in zip(msg, p)) % 2 for p in pts))
    return pts, words


for k in (1, 2, 3, 4):
    pts, W = simplex_code(k)
    d = {sum(a != b for a, b in zip(u, v)) for u, v in combinations(W, 2)}
    print(f"k={k} n={len(pts)} codewords={len(W)} pairwise distances={d}")
    gates.append((f"(b) k={k}: {len(W)} codewords form regular {len(pts)}-simplex in Z^{len(pts)}",
                  len(W) == len(pts) + 1 and d == {2 ** (k - 1)}))

pts, W = simplex_code(3)
idx = {p: i for i, p in enumerate(pts)}
lines = set()
for x, y in combinations(pts, 2):
    z = tuple((a + b) % 2 for a, b in zip(x, y))
    lines.add(frozenset((idx[x], idx[y], idx[z])))
complements = {frozenset(range(7)) - L for L in lines}
supports = {frozenset(i for i, c in enumerate(w) if c) for w in W if any(w)}
print("Fano lines:", len(lines), " nonzero codeword supports == line complements:", supports == complements)
gates.append(("(b) k=3 nonzero codewords = complements of the 7 Fano lines", len(lines) == 7 and supports == complements))

for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
