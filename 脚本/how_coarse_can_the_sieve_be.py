"""Minimal sieve: smallest set F of nonzero functionals on F_2^m such that
    (barycenter of S has all denominators | 2 under every a in F)  <=>  S is an affine flat,   for all nonempty S.
Affine flats pass every functional, so F works iff F hits the exposer set of every non-affine S
(exposer set = functionals under which S's barycenter needs a denominator > 2; nonempty for all non-affine S by P4).
=> minimum hitting set over the distinct exposer masks. Exhaustive over all F for m=3 (2^7) and m=4 (2^15).
Reports: minimum size, number of minimum sieves, their orbit structure under GL(m,2) acting on functionals,
and whether a minimum sieve is closed under + / is a hyperplane complement / contains a basis.
Pre-registered FAIL cell (calibration): m=3, F = 3 coordinate functionals must NOT work (the 4 e7 fakes).
"""
from fractions import Fraction as F
from itertools import product, combinations

def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)

def rank(vs, m):
    rows = [int(''.join(map(str, v)), 2) for v in vs]
    r = 0
    for bit in reversed(range(m)):
        piv = next((x for x in rows if x >> bit & 1), None)
        if piv is None: continue
        rows = [x ^ piv if x >> bit & 1 else x for x in rows if x != piv]
        r += 1
    return r

for m in (2, 3, 4):
    pts = vecs(m); n = len(pts)
    nz = [a for a in pts if any(a)]
    masks = set()
    for mask in range(1, 1 << n):
        S = [pts[i] for i in range(n) if mask >> i & 1]
        if is_affine(S):
            continue
        k = len(S)
        em = 0
        for j, a in enumerate(nz):
            if F(sum(dot(a, v) for v in S), k).denominator > 2:
                em |= 1 << j
        assert em, "P4 violated"
        masks.add(em)
    # remove supersets (keep minimal masks) for speed
    ms = sorted(masks, key=lambda x: bin(x).count('1'))
    minimal = []
    for x in ms:
        if not any((y & x) == y for y in minimal):
            minimal.append(x)
    works = lambda Fm: all(Fm & x for x in minimal)
    coord_mask = sum(1 << nz.index(tuple(1 if j == i else 0 for j in range(m))) for i in range(m))
    if m == 3:
        assert not works(coord_mask), "FAIL calibration: coordinate sieve should be fooled"
    best = None; sols = []
    for size in range(1, len(nz) + 1):
        for comb in combinations(range(len(nz)), size):
            Fm = sum(1 << j for j in comb)
            if works(Fm):
                sols.append(comb)
        if sols:
            best = size; break
    print(f"m={m}: distinct exposer masks {len(masks)} (minimal {len(minimal)}); coordinate sieve works: {works(coord_mask)}")
    print(f"   minimum sieve size {best} of {len(nz)}; number of minimum sieves {len(sols)}")
    for comb in sols[:3]:
        Fs = [nz[j] for j in comb]
        closed = all(add(a, b) in Fs or add(a, b) == tuple([0] * m) for a, b in combinations(Fs, 2))
        comp = [a for a in nz if a not in Fs]
        comp_is_subspace = all(add(a, b) in comp for a, b in combinations(comp, 2))
        print(f"   e.g. {Fs}  rank {rank(Fs, m)}  closed under + {closed}  complement is a subspace minus 0: {comp_is_subspace} (|comp|={len(comp)})")
    allcomp = sum(1 for comb in sols if all(add(a, b) in [x for x in nz if nz.index(x) not in comb]
                                            for a, b in combinations([x for x in nz if nz.index(x) not in comb], 2)))
    print(f"   minimum sieves whose complement is a (punctured) subspace: {allcomp}/{len(sols)}")

# --- appended: structure of the complements of all minimum sieves ---
print("--- complements of minimum sieves ---")
for m in (2, 3, 4):
    pts = vecs(m); n = len(pts); nz = [a for a in pts if any(a)]
    masks = set()
    for mask in range(1, 1 << n):
        S = [pts[i] for i in range(n) if mask >> i & 1]
        if is_affine(S): continue
        k = len(S); em = 0
        for j, a in enumerate(nz):
            if F(sum(dot(a, v) for v in S), k).denominator > 2: em |= 1 << j
        masks.add(em)
    minimal = []
    for x in sorted(masks, key=lambda x: bin(x).count('1')):
        if not any((y & x) == y for y in minimal): minimal.append(x)
    print(f"m={m}: minimal exposer masks by size:", sorted(bin(x).count('1') for x in minimal))
    best = min(s for s in range(1, len(nz) + 1) if any(all(sum(1 << j for j in c) & x for x in minimal) for c in combinations(range(len(nz)), s)))
    sols = [c for c in combinations(range(len(nz)), best) if all(sum(1 << j for j in c) & x for x in minimal)]
    kinds = []
    for c in sols:
        comp = [nz[j] for j in range(len(nz)) if j not in c]
        r = rank(comp, m)
        frame = len(comp) == m + 1 and all(rank(list(s), m) == m for s in combinations(comp, m))
        basis = len(comp) == m and r == m
        kinds.append(("frame" if frame else "basis" if basis else f"other(rank {r})", len(comp)))
    from collections import Counter
    print(f"   complement kinds: {dict(Counter(kinds))}")
