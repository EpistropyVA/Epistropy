"""What does the regular tetrahedron stand on? (the n=2^k-1 simplex family read inside the cube)

P1  At n=3 the two closure mechanisms are ONE map: Construction A of the even-weight code [3,2]
    (= ker of the parity functional x·(1,1,1) mod 2) gives D_3 = A_3 (index 2 in Z^3, 12 minimal vectors of norm 2).
P2  The 8 cube vertices = AG(3,2). Its 14 affine planes (4-point affine subspaces) form ONE AGL(3,2)-orbit
    (|AGL(3,2)| = 1344), but split under the metric group O_h (48) into orbits {6 faces, 6 diagonal rectangles,
    2 regular tetrahedra}. Tetrahedron vertex sets = the two cosets of ker(parity); the even one = a Fano line ∪ {0}.
    Stab_{O_h}(tetrahedron) = 24 (index 2 = one bit: which of the two).
P3  n=7: 3-dim subspaces of F_2^7 with every nonzero word of weight 4 (regular 7-simplices on the 7-cube through 0)
    number 7!/168 = 30 (= Fano labellings), and A_7 splits them 15 + 15.
FAIL cells: O_h orbit sizes != [2,6,6]; P3 count != 30; A_7 split != 15+15.
"""
from itertools import combinations, permutations, product

V = list(product((0, 1), repeat=3))


def add(a, b):
    return tuple((x + y) % 2 for x, y in zip(a, b))


gates = []

# ---- P1 ----
even = {v for v in V if sum(v) % 2 == 0}
# Construction A in a box: x in Z^3 with x mod 2 in even code  <=> coordinate sum even
box = [x for x in product(range(-2, 3), repeat=3) if tuple(c % 2 for c in x) in even]
minimal = [x for x in box if sum(c * c for c in x) == 2]
d3 = all(sum(x) % 2 == 0 for x in box)
gates.append(("P1 Construction A(even code) = D_3: sum-even, 12 min vectors norm 2", d3 and len(minimal) == 12))

# ---- P2 ----
planes = set()
for a, b, c in combinations(V, 3):
    planes.add(frozenset((a, b, c, add(add(a, b), c))))
planes = {p for p in planes if len(p) == 4}

def aff_maps():
    # AGL(3,2): x -> Ax + t, A invertible over F2
    mats = []
    for cols in product(V, repeat=3):
        # det over F2 != 0  <=> columns independent
        span = {tuple(0 for _ in range(3))}
        for col in cols:
            span |= {add(s, col) for s in span}
        if len(span) == 8:
            mats.append(cols)
    maps = []
    for A in mats:
        for t in V:
            def f(x, A=A, t=t):
                y = (0, 0, 0)
                for xi, col in zip(x, A):
                    if xi:
                        y = add(y, col)
                return add(y, t)
            maps.append(f)
    return maps

AGL = aff_maps()
orbit_agl = {frozenset(f(v) for v in next(iter(planes))) for f in AGL}
gates.append((f"P2 |AGL(3,2)|=1344, 14 planes one orbit", len(AGL) == 1344 and len(planes) == 14 and orbit_agl == planes))

def oh():
    G = []
    for perm in permutations(range(3)):
        for fl in V:
            G.append(lambda x, perm=perm, fl=fl: tuple(x[perm[k]] ^ fl[k] for k in range(3)))
    return G

OH = oh()
seen, orbits = set(), []
for p in planes:
    if p in seen:
        continue
    orb = {frozenset(g(v) for v in p) for g in OH}
    seen |= orb
    orbits.append(orb)
sizes = sorted(len(o) for o in orbits)

def kind(p):
    d2 = sorted(sum((x - y) ** 2 for x, y in zip(a, b)) for a, b in combinations(p, 2))
    return {"[1, 1, 1, 1, 2, 2]": "face", "[1, 1, 2, 2, 3, 3]": "diagonal rectangle", "[2, 2, 2, 2, 2, 2]": "regular tetrahedron"}[str(d2)]

for o in orbits:
    print(f"O_h orbit size {len(o)}: {kind(next(iter(o)))}")
tet = [o for o in orbits if kind(next(iter(o))) == "regular tetrahedron"][0]
gates.append(("P2 O_h orbits {6,6,2}, the 2 = regular tetrahedra", sizes == [2, 6, 6] and len(tet) == 2))
odd = frozenset(set(V) - even)
gates.append(("P2 tetrahedra = the two cosets of ker(parity)", tet == {frozenset(even), odd}))
fano_line = frozenset(even) - {(0, 0, 0)}
is_line = all(add(a, b) in fano_line for a, b in combinations(fano_line, 2))
gates.append(("P2 even tetrahedron = Fano line {110,101,011} ∪ {0}", len(fano_line) == 3 and is_line))
stab = sum(1 for g in OH if frozenset(g(v) for v in even) == frozenset(even))
gates.append((f"P2 Stab_Oh(tetrahedron) = 24 (got {stab})", stab == 24))

# ---- P3 ----
W4 = [w for w in product((0, 1), repeat=7) if sum(w) == 4]
codes = set()
for a, b in combinations(W4, 2):
    c = tuple((x + y) % 2 for x, y in zip(a, b))
    if sum(c) != 4:
        continue
    for d in W4:
        S = {(0,) * 7}
        for g in (a, b, d):
            S |= {tuple((x + y) % 2 for x, y in zip(s, g)) for s in S}
        if len(S) == 8 and all(sum(w) == 4 for w in S if any(w)):
            codes.add(frozenset(S))
print("equidistant 3-dim subspaces of F2^7:", len(codes))
gates.append(("P3 regular 7-simplices through 0 on the 7-cube = 30 = 7!/168", len(codes) == 30))

def sign(p):
    s, seen_ = 1, set()
    for i in range(len(p)):
        if i in seen_:
            continue
        j, L = i, 0
        while j not in seen_:
            seen_.add(j); j = p[j]; L += 1
        s *= (-1) ** (L - 1)
    return s

codes = list(codes)
start = codes[0]
orb = {frozenset(frozenset(tuple(w[p[i]] for i in range(7)) for w in start))
       for p in permutations(range(7)) if sign(p) == 1}
gates.append((f"P3 A_7 orbit of one simplex code = 15 (got {len(orb)})", len(orb) == 15))

for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
