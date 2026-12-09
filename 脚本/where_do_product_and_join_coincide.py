"""Where does a product (the group F_2^m = S0 x ... x S0) coincide with a join (regular simplex on the same points)?

Objects:
  point counts: |X x Y| = |X||Y| , |X * Y| = |X| + |Y|.
  simplex-code embedding: v in F_2^m -> (<a,v>)_{a != 0} in {0,1}^{2^m-1}  (all nonzero linear functionals).
  cube embedding (control arm): v -> v in {0,1}^m.
Claims (pre-registered; each line names the cell that would FAIL):
  P1  a*b == a+b over 1..200 only at (2,2).                                FAIL if any other pair.
  P2  simplex-code points are pairwise equidistant (distance 2^{m-1}) => regular simplex in R^{2^m-1}, m=1..4.
                                                                           FAIL if any distance differs.
  P3  m=2: the 3 perfect matchings of the 4 points == orbits of the 3 nonzero translations, and the midline
      of each matching (in the simplex-code R^3) is a distinct coordinate axis; the 3 are orthogonal.
                                                                           FAIL if a midline is not an axis.
  P4  (main) subsets S of F_2^m whose barycenter (simplex-code coords) has every denominator | 2
      == affine subspaces of F_2^m, m=2,3,4.                               FAIL if the two families differ.
  P4c same count in the cube embedding (control). No prediction; reported.
"""
from fractions import Fraction as F
from itertools import combinations, product

# P1
pairs = [(a, b) for a in range(1, 201) for b in range(1, 201) if a * b == a + b]
print("P1 a*b==a+b:", pairs)
assert pairs == [(2, 2)], "FAIL P1"

def vecs(m):
    return list(product([0, 1], repeat=m))

def dot(a, v):
    return sum(x * y for x, y in zip(a, v)) % 2

def simplex_code(m):
    fs = [a for a in vecs(m) if any(a)]
    return {v: tuple(dot(a, v) for a in fs) for v in vecs(m)}, fs

def affine_subspaces(m):
    pts = vecs(m)
    subs = set()
    # brute force: S affine iff closed under x+y+z for x,y,z in S
    for k in range(0, m + 1):
        size = 2 ** k
        for S in combinations(pts, size):
            Ss = set(S)
            ok = all(tuple((x[i] + y[i] + z[i]) % 2 for i in range(m)) in Ss
                     for x in S for y in S for z in S)
            if ok:
                subs.add(frozenset(S))
    return subs

def half_den_subsets(emb, pts):
    out = set()
    for k in range(1, len(pts) + 1):
        for S in combinations(pts, k):
            n = len(emb[S[0]])
            ok = True
            for i in range(n):
                c = F(sum(emb[v][i] for v in S), k)
                if c.denominator not in (1, 2):
                    ok = False
                    break
            if ok:
                out.add(frozenset(S))
    return out

for m in range(1, 5):
    emb, fs = simplex_code(m)
    pts = vecs(m)
    ds = {sum(abs(x - y) for x, y in zip(emb[u], emb[v])) for u, v in combinations(pts, 2)}
    print(f"P2 m={m}: dim R^{len(fs)}, points {len(pts)}, pairwise distances {ds}")
    assert ds == {2 ** (m - 1)}, f"FAIL P2 m={m}"

# P3
emb, fs = simplex_code(2)
pts = vecs(2)
print("P3 functionals (axes of R^3):", fs)
axes_hit = []
for t in [v for v in pts if any(v)]:
    orbits = {frozenset({v, tuple((v[i] + t[i]) % 2 for i in range(2))}) for v in pts}
    A, B = list(orbits)
    mid = lambda P: tuple(F(sum(emb[v][i] for v in P), 2) for i in range(3))
    d = tuple(x - y for x, y in zip(mid(A), mid(B)))
    nz = [i for i, x in enumerate(d) if x != 0]
    print(f"   translation {t}: matching {[sorted(o) for o in orbits]} midline {d} -> axis {nz}")
    assert len(nz) == 1, "FAIL P3"
    axes_hit.append(nz[0])
assert sorted(axes_hit) == [0, 1, 2], "FAIL P3 (axes not distinct)"
print("P3 all 4-point perfect matchings:", 3, "(= 4!/(2!*2^2))")

# P4
for m in range(2, 5):
    emb, fs = simplex_code(m)
    pts = vecs(m)
    aff = affine_subspaces(m)
    hd = half_den_subsets(emb, pts)
    cube = {v: v for v in pts}
    hdc = half_den_subsets(cube, pts)
    by = lambda fam: sorted({len(s) for s in fam})
    print(f"P4 m={m}: affine {len(aff)} sizes {by(aff)} | half-den (simplex code) {len(hd)} sizes {by(hd)} "
          f"| equal={aff == hd} || control cube emb half-den {len(hdc)} sizes {by(hdc)} equal_to_affine={aff == hdc}")
    assert aff == hd, f"FAIL P4 m={m}"
print("all gates passed")
