"""Which integer configurations in F_2^3 have a center the next cycle can legally read?

Normalisation gate (边界层析 ⟦锚:归一化闸⟧): 1/n is legal iff n is the order of a freely acting group.
Operationalised: S (a k-subset of the 8 cube vertices) has a legal center iff some subgroup H of the setwise
stabiliser G_S acts REGULARLY on S (transitive and free, |H| = k). Then 1/k is legal and the center is H-fixed.
Two symmetry groups, because the gate needs a group that acts:
  AGL(3,2)  (1344)  combinatorial symmetry of F_2^3
  B3        (48)    isometries of the cube in R^3 (coordinate permutations x complements) - acts on R^3 itself
Readouts per k: #subsets, #legal, regular group types, primes of legal denominators; and the half-test
(barycenter denominator | 2) for comparison.
Pre-registered:
  R1 prediction: AGL legal primes = {2,3,7}; B3 legal primes = {2,3}; k = 5 never legal.
  R2 calibration (must PASS): every affine flat is legal under B3 via translations... translations by F_2^3 are
     not isometries of the cube except as complements -> complements = translations, so B3 contains all 8 translations:
     every affine flat (size 1,2,4,8) is legal under B3.
  R3 the 7-set F_2^3 minus a point is legal under AGL (Singer Z/7) and NOT under B3.
"""
from itertools import product, permutations, combinations
from fractions import Fraction as Fr
from collections import Counter, defaultdict

pts = list(range(8))
def vec(x): return ((x >> 2) & 1, (x >> 1) & 1, x & 1)
def num(v): return v[0] << 2 | v[1] << 1 | v[2]
def apply(M, b, x):
    v = vec(x)
    return num(tuple((sum(M[i][j] * v[j] for j in range(3)) + b[i]) % 2 for i in range(3)))
def invertible(M):
    return len({tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3)) for v in product([0, 1], repeat=3)}) == 8

AGL = set()
for rows in product(product([0, 1], repeat=3), repeat=3):
    if not invertible(rows): continue
    for b in product([0, 1], repeat=3):
        AGL.add(tuple(apply(rows, b, x) for x in pts))
B3 = set()
for perm in permutations(range(3)):
    M = tuple(tuple(1 if perm[i] == j else 0 for j in range(3)) for i in range(3))
    for b in product([0, 1], repeat=3):
        B3.add(tuple(apply(M, b, x) for x in pts))
assert len(AGL) == 1344 and len(B3) == 48

def compose(g, h): return tuple(g[h[x]] for x in pts)
def closure(gens):
    e = tuple(pts); grp = {e}; frontier = [e]
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                c = compose(g, a)
                if c not in grp: grp.add(c); nxt.append(c)
        frontier = nxt
    return grp

def regular_types(G, S):
    """set of (order, abelian?, cyclic?) of subgroups of Stab_G(S) acting regularly on S (2 generators suffice for k<=7)."""
    k = len(S); Sset = set(S)
    stab = [g for g in G if all(g[x] in Sset for x in S)]
    restr = {}
    for g in stab: restr.setdefault(tuple(g[x] for x in S), g)
    reps = list(restr.values())
    found = set(); seen = set()
    cand = [(g,) for g in reps] + [(g, h) for g, h in combinations(reps, 2)]
    for gens in cand:
        H = closure(gens)
        Hs = frozenset(tuple(h[x] for x in S) for h in H)
        if Hs in seen or len(Hs) != k: continue
        seen.add(Hs)
        if all(len({hs[S.index(s)] for hs in Hs}) == k for s in S[:1]):  # transitive from S[0], |H|=k -> regular
            ab = all(compose(a, b) == compose(b, a) for a in H for b in H)
            cyc = any(len(closure([a])) == k for a in H)
            found.add((k, ab, cyc))
    return found

def half_ok(S):
    k = len(S)
    return all(Fr(sum(vec(x)[i] for x in S), k).denominator <= 2 for i in range(3))
def primes(n):
    return {p for p in range(2, n + 1) if n % p == 0 and all(p % q for q in range(2, p))}

res = {}
for name, G in (("AGL(3,2)", AGL), ("B3", B3)):
    table = defaultdict(Counter); lp = set(); types = defaultdict(Counter)
    for mask in range(1, 256):
        S = [x for x in pts if mask >> x & 1]; k = len(S)
        if k == 8:
            legal = True; t = {(8, True, False)}
        else:
            t = regular_types(G, S); legal = bool(t)
        table[k][(legal, half_ok(S))] += 1
        if legal and k > 1: lp |= primes(k)
        for x in t: types[k][x] += 1
    res[name] = (table, lp, types)
    print(f"== {name}: legal denominators' primes {sorted(lp)}")
    for k in range(1, 9):
        print(f"   k={k}: (legal, half-test pass) -> {dict(table[k])}   regular types (order, abelian, cyclic): {dict(types[k])}")

r1 = res["AGL(3,2)"][1] == {2, 3, 7} and res["B3"][1] == {2, 3} and all(not l for (l, h) in res["AGL(3,2)"][0][5])
print("R1", "PASS" if r1 else "FAIL")
r2 = all(regular_types(B3, S) or len(S) == 8 for S in ([0], [0, 1], [0, 1, 2, 3], [0, 3, 5, 6]))
print("R2 flats legal under B3:", "PASS" if r2 else "FAIL")
S7 = [1, 2, 3, 4, 5, 6, 7]
r3 = bool(regular_types(AGL, S7)) and not regular_types(B3, S7)
print("R3 7-set legal under AGL, not under B3:", "PASS" if r3 else "FAIL")
