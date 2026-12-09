"""m=4: the 192 fake-half sets with no putting-in vector (two B4-orbits of 96, sizes 6 and 10; 10-set = complement of 6-set).
Task: stabilizer in B4 (|B4|=384) and the reading inside the 24-cell after v -> v - 1/2*1 (S lands in {+-1/2}^4).
All arithmetic exact (int / Fraction). Points are stored doubled: u = 2v - 1 in {+-1}^4 (so 24-cell half-int vertex = u/2).

Pre-registered FAIL cells:
  P1 every one of the 192 has |Stab_B4| = 4
  P2 all 192 stabilizers have the same isomorphism type
  P3 every 6-set and its complement 10-set have the same stabilizer
  P4 hand example S = {0000,0001,0110,1010,1101,1111} is among the 192
  P5 generated W(F4) has order 1152 and preserves the 24 vertices
  P6 all 192 stabilizers have the same fixed-subspace dimension in R^4
"""
from fractions import Fraction as F
from itertools import combinations, product, permutations
from collections import Counter

m = 4
OUT = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)
def check(name, ok):
    say(f"[{'PASS' if ok else 'FAIL'}] {name}")

# ---------- recover the 192 (same definition as what_is_the_half_of_the_192.py) ----------
def dot2(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add2(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add2(add2(x, y), z) in Ss for x in S for y in S for z in S)
def half_ok(S, fs):
    return all(F(sum(dot2(a, v) for v in S), len(S)).denominator in (1, 2) for a in fs)
pts = list(product([0, 1], repeat=m))
coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
nz = [a for a in pts if any(a)]
sets = []
for k in range(1, 17):
    for S in combinations(pts, k):
        if not half_ok(S, coord) or is_affine(S):
            continue
        E = [a for a in nz if not half_ok(S, [a])]
        if not [w for w in nz if all(dot2(a, w) == 0 for a in E)]:
            sets.append(frozenset(S))
say("number of no-putting-in-vector fake-half sets:", len(sets), Counter(len(S) for S in sets))
S0 = frozenset([(0,0,0,0),(0,0,0,1),(0,1,1,0),(1,0,1,0),(1,1,0,1),(1,1,1,1)])
check("P4 hand example S in the 192", S0 in sets)

# ---------- matrices (exact) ----------
def mat_mul(A, B): return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(m)) for j in range(m)) for i in range(m))
def mat_vec(A, v): return tuple(sum(A[i][k] * v[k] for k in range(m)) for i in range(m))
I4 = tuple(tuple(F(int(i == j)) for j in range(m)) for i in range(m))
def signed_perm(p, s):  # (g u)_i = s_i * u_{p_i}
    return tuple(tuple(F(s[i]) if j == p[i] else F(0) for j in range(m)) for i in range(m))
def label(A):  # signed-permutation label, e.g. "x1->-x3" listed as image of each coordinate
    out = []
    for i in range(m):
        j = next(j for j in range(m) if A[i][j] != 0)
        out.append(("-" if A[i][j] < 0 else "+") + f"u{j+1}")
    return "(" + ",".join(out) + ")"
B4 = [signed_perm(p, s) for p in permutations(range(m)) for s in product([1, -1], repeat=m)]
assert len(set(B4)) == 384
def to_u(v): return tuple(F(2 * x - 1) for x in v)          # doubled centered coords
def setU(S): return frozenset(to_u(v) for v in S)
def act(A, U): return frozenset(mat_vec(A, u) for u in U)
def order(A):
    k, P = 1, A
    while P != I4: P, k = mat_mul(P, A), k + 1
    return k
def rank(rows):
    rows = [list(r) for r in rows]; r = 0; ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r
def nullspace(rows):
    """basis of {x : rows x = 0}, exact."""
    rows = [list(r) for r in rows]; piv_cols = []; r = 0
    for c in range(m):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        rows[r] = [a / rows[r][c] for a in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]; rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        piv_cols.append(c); r += 1
    free = [c for c in range(m) if c not in piv_cols]
    basis = []
    for fc in free:
        x = [F(0)] * m; x[fc] = F(1)
        for i, pc in enumerate(piv_cols): x[pc] = -rows[i][fc]
        basis.append(tuple(x))
    return basis
def fixed_space(H):
    rows = []
    for A in H:
        for i in range(m): rows.append([A[i][j] - I4[i][j] for j in range(m)])
    return nullspace(rows)
def iso_type(H):
    ords = sorted(order(A) for A in H)
    if len(H) == 4: return "Z/4" if 4 in ords else "(Z/2)^2"
    return f"order {len(H)}, element orders {ords}"
def inv(A):  # orthogonal matrices here
    return tuple(tuple(A[j][i] for j in range(m)) for i in range(m))

# ---------- 1. stabilizers in B4 ----------
stab = {}
for S in sets:
    U = setU(S)
    stab[S] = frozenset(A for A in B4 if act(A, U) == U)
check("P1 |Stab_B4(S)| = 4 for all 192", all(len(H) == 4 for H in stab.values()))
types = Counter(iso_type(H) for H in stab.values())
say("isomorphism types:", dict(types))
check("P2 one isomorphism type across the 192", len(types) == 1)
comp_ok = all(stab[S] == stab[frozenset(set(pts) - S)] for S in sets if len(S) == 6)
check("P3 6-set and complement 10-set share the stabilizer", comp_ok)

H0 = stab[S0]
say("\nStab_B4(S0), S0 =", sorted(S0))
say("  doubled centered points u = 2v-1:", [tuple(int(x) for x in to_u(v)) for v in sorted(S0)])
def det(A):
    M = [list(r) for r in A]; d = F(1)
    for c in range(m):
        piv = next((i for i in range(c, m) if M[i][c] != 0), None)
        if piv is None: return F(0)
        if piv != c: M[c], M[piv] = M[piv], M[c]; d = -d
        d *= M[c][c]
        for i in range(c + 1, m):
            f = M[i][c] / M[c][c]; M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return d
def fmt(v): return "(" + ",".join(str(x) for x in v) + ")"
for A in sorted(H0, key=lambda A: (order(A), label(A))):
    fs = fixed_space([A])
    say(f"  {label(A)}  order {order(A)}  det {det(A)}  dim Fix {len(fs)}  Fix basis {[fmt(b) for b in fs]}")
say("  iso type:", iso_type(H0))
fix0 = fixed_space(H0)
say("  Fix(Stab) dim:", len(fix0), "basis:", [fmt(b) for b in fix0])
fixdims = Counter(len(fixed_space(H)) for H in stab.values())
say("Fix(Stab) dims over the 192:", dict(fixdims))
check("P6 one fixed-subspace dimension across the 192", len(fixdims) == 1)
# fixed subspace relative to coordinate frame: which kind of vector spans it
def fix_kind(H):
    fs = fixed_space(H)
    if len(fs) != 1: return f"dim {len(fs)}"
    b = fs[0]; nzc = sum(1 for x in b if x != 0)
    absvals = sorted(set(abs(x) for x in b if x != 0))
    return f"line, {nzc} nonzero coords, |entries| {absvals}"
say("Fix(Stab) kind over the 192:", dict(Counter(fix_kind(H) for H in stab.values())))
# eigen-structure of the generator(s): -1 eigenspace / rotation planes
for A in H0:
    if A == I4: continue
    neg = nullspace([[A[i][j] + I4[i][j] for j in range(m)] for i in range(m)])
    say(f"  {label(A)}: (-1)-eigenspace dim {len(neg)} basis {[fmt(b) for b in neg]}")

# conjugacy class of H0 in B4
def conj(g, H): gi = inv(g); return frozenset(mat_mul(mat_mul(g, A), gi) for A in H)
conjs_B4 = {conj(g, H0) for g in B4}
N_B4 = [g for g in B4 if conj(g, H0) == H0]
say(f"\nconjugates of Stab(S0) in B4: {len(conjs_B4)}  |N_B4(Stab)| = {len(N_B4)}")
distinct_stabs = Counter(stab.values())
say("distinct stabilizer subgroups among the 192:", len(distinct_stabs),
    " sets per subgroup:", dict(Counter(distinct_stabs.values())))
say("  all 192 stabilizers in the B4-class of Stab(S0):", set(distinct_stabs) <= conjs_B4)
# per subgroup: which sets (sizes)
per = {}
for S, H in stab.items(): per.setdefault(H, []).append(len(S))
say("  (set-size profile per subgroup):", dict(Counter(tuple(sorted(v)) for v in per.values())))
# all order-4 subgroups of B4 of the same iso type with this fixed-dim: how many classes exist
def subgroups_order4():
    subs = set()
    for a in B4:
        for b in B4:
            H = {I4}
            frontier = [a, b]
            H |= set(frontier)
            changed = True
            while changed and len(H) <= 4:
                changed = False
                for x in list(H):
                    for y in list(H):
                        z = mat_mul(x, y)
                        if z not in H: H.add(z); changed = True
            if len(H) == 4: subs.add(frozenset(H))
    return subs
subs4 = subgroups_order4()
classes = []
seen = set()
for H in subs4:
    if H in seen: continue
    c = {conj(g, H) for g in B4}; seen |= c; classes.append(c)
say(f"order-4 subgroups of B4: {len(subs4)} in {len(classes)} conjugacy classes")
for c in sorted(classes, key=lambda c: (iso_type(next(iter(c))), len(c), len(fixed_space(next(iter(c)))))):
    H = next(iter(c)); mark = "  <== stabilizers of the 192" if H0 in c else ""
    say(f"  class size {len(c):3d}  {iso_type(H):8s}  dim Fix {len(fixed_space(H))}  "
        f"orders {sorted(order(A) for A in H)}  dets {sorted(int(det(A)) for A in H)}{mark}")

# ---------- 2. 24-cell reading ----------
say("\n--- 24-cell (doubled coords: half-int vertex = u in {+-1}^4, unit vertex = +-2 e_i) ---")
V24 = [tuple(F(x) for x in u) for u in product([1, -1], repeat=m)] + \
      [tuple(F(2 * s if j == i else 0) for j in range(m)) for i in range(m) for s in (1, -1)]
assert len(V24) == 24 and all(sum(x * x for x in v) == 4 for v in V24)
U0 = setU(S0)
Ul = sorted(U0)
def d2(a, b): return sum((x - y) ** 2 for x, y in zip(a, b))
say("S0 doubled:", [tuple(int(x) for x in u) for u in Ul])
say("pairwise |u-u'|^2 (doubled; true distance^2 = /4):", dict(Counter(int(d2(a, b)) for a, b in combinations(Ul, 2))))
say("pairwise inner products <u,u'> (doubled^2):", dict(Counter(int(sum(x*y for x,y in zip(a,b))) for a, b in combinations(Ul, 2))))
say("centroid of S0 (doubled):", fmt(tuple(sum(u[i] for u in Ul) / len(Ul) for i in range(m))))
say("linear rank of S0 (= affine-hull dim since centroid = 0):", rank(Ul))
say("affine rank of S0:", rank([tuple(a - b for a, b in zip(u, Ul[0])) for u in Ul[1:]]))
# distance graph: which pairs are 24-cell edges (true dist 1 <=> doubled d2 = 4)
edges = [(a, b) for a, b in combinations(Ul, 2) if d2(a, b) == 4]
say("24-cell edges inside S0:", len(edges))
deg = Counter()
for a, b in edges: deg[a] += 1; deg[b] += 1
say("  degree sequence:", sorted(deg[u] for u in Ul))
antip = [(a, b) for a, b in combinations(Ul, 2) if all(x == -y for x, y in zip(a, b))]
say("antipodal pairs inside S0:", [(tuple(int(x) for x in a), tuple(int(x) for x in b)) for a, b in antip])
# graph structure of d2 classes
for dd in sorted(set(int(d2(a, b)) for a, b in combinations(Ul, 2))):
    g = Counter()
    for a, b in combinations(Ul, 2):
        if d2(a, b) == dd: g[a] += 1; g[b] += 1
    say(f"  d2={dd}: degree seq {sorted(g[u] for u in Ul)}")
# 16-cells (D4 triality: 3 sixteen-cells)
def sixteen(u):
    if any(abs(x) == 2 for x in u): return "C0 (+-e_i)"
    return "C+ (even #minus)" if sum(1 for x in u if x < 0) % 2 == 0 else "C- (odd #minus)"
say("16-cell membership:", dict(Counter(sixteen(u) for u in Ul)))
# octahedral cells: facets of 24-cell = argmax of <v,c> for c in perms of (+-1,+-1,0,0)
cells = []
for i, j in combinations(range(m), 2):
    for si, sj in product([1, -1], repeat=2):
        c = [0] * m; c[i] = si; c[j] = sj
        mx = max(sum(x * y for x, y in zip(v, c)) for v in V24)
        cells.append(frozenset(v for v in V24 if sum(x * y for x, y in zip(v, c)) == mx))
assert len(cells) == 24 and all(len(c) == 6 for c in cells)
say("octahedral cells: 24, each 6 vertices = 2 unit + 4 half-int:",
    all(sum(1 for v in c if any(abs(x) == 2 for x in v)) == 2 for c in cells))
say("|S0 ∩ cell| distribution over 24 cells:", dict(Counter(len(c & U0) for c in cells)))
say("|S0 ∩ (half-int part of cell)| == 4 for some cell (S0 contains a full half-int square of a cell):",
    any(len(c & U0) == 4 for c in cells))
# tesseract cubic cells u_i = +-1
say("|S0 ∩ tesseract cube-cell (u_i=s)| over 8 cells:",
    dict(Counter(sum(1 for u in Ul if u[i] == s) for i in range(m) for s in (1, -1))))
# triangles of the 24-cell (true edge length 1) inside S0
tri = [t for t in combinations(Ul, 3) if all(d2(a, b) == 4 for a, b in combinations(t, 2))]
say("24-cell triangles inside S0:", len(tri))
# complement inside 16 half-int vertices (= 10-set) quick stats
Uc = sorted(set(V24[:16]) - U0)
say("10-set (complement in the 16 half-int vertices): edges", sum(1 for a, b in combinations(Uc, 2) if d2(a, b) == 4),
    " antipodal pairs", sum(1 for a, b in combinations(Uc, 2) if all(x == -y for x, y in zip(a, b))),
    " linear rank", rank(Uc))

# Fix(Stab) inside the 24-cell
f = fix0[0] if len(fix0) == 1 else None
if f is not None:
    say("\nFix(Stab(S0)) direction:", fmt(f))
    on = [v for v in V24 if rank([v, f]) == 1]
    say("  24-cell vertices on the fixed line:", [fmt(v) for v in on])
    say("  inner products <u, f> over S0:", [str(sum(x * y for x, y in zip(u, f))) for u in Ul])
    say("  <v,f> profile over 24 vertices:", dict(Counter(str(sum(x * y for x, y in zip(v, f))) for v in V24)))
    # dual 24-cell vertices (perms of (+-1,+-1,0,0)) = octahedral-cell centers
    dual = [tuple(F(x) for x in c) for c in set(tuple(c) for c in
            [[(si if k == i else sj if k == j else 0) for k in range(m)] for i, j in combinations(range(m), 2) for si, sj in product([1,-1], repeat=2)])]
    say("  dual-24-cell vertices (octahedral cell centers) on the fixed line:", [fmt(v) for v in dual if rank([v, f]) == 1])

# ---------- W(F4) ----------
r = tuple(F(1, 2) for _ in range(m))  # root (1/2,1/2,1/2,1/2) (undoubled coords; matrices same in doubled)
refl = tuple(tuple(I4[i][j] - 2 * r[i] * r[j] for j in range(m)) for i in range(m))
gens = [signed_perm((1, 0, 2, 3), (1, 1, 1, 1)), signed_perm((1, 2, 3, 0), (1, 1, 1, 1)),
        signed_perm((0, 1, 2, 3), (-1, 1, 1, 1)), refl]
W = {I4}; frontier = [I4]
while frontier:
    nf = []
    for A in frontier:
        for g in gens:
            B = mat_mul(g, A)
            if B not in W: W.add(B); nf.append(B)
    frontier = nf
V24s = set(V24)
check("P5 |W(F4)| = 1152 and preserves the 24 vertices", len(W) == 1152 and all(act(A, V24s) == V24s for A in W))
N_W = [g for g in W if conj(g, H0) == H0]
C_W = [g for g in W if all(mat_mul(g, A) == mat_mul(A, g) for A in H0)]
say(f"|N_W(F4)(Stab)| = {len(N_W)}   |C_W(F4)(Stab)| = {len(C_W)}   |N_B4(Stab)| = {len(N_B4)}")
conjs_W = {conj(g, H0) for g in W}
say(f"W(F4)-conjugates of Stab(S0): {len(conjs_W)} (of which inside B4: {sum(1 for H in conjs_W if H <= set(B4))})")
stabW = [A for A in W if act(A, U0) == U0]
say(f"setwise stabilizer of S0 in W(F4): order {len(stabW)}  (vs 4 in B4)")
orbW = {act(A, U0) for A in W}
say(f"W(F4)-orbit of S0: {len(orbW)} six-point sets; inside the 16 half-int vertices: "
    f"{sum(1 for X in orbW if all(all(abs(x) == 1 for x in u) for u in X))}; "
    f"of those in the 192 (doubled): {sum(1 for X in orbW if X in {setU(S) for S in sets})}")
say("  profile of orbit sets by #unit vertices (+-2e_i) they contain:",
    dict(Counter(sum(1 for u in X if any(abs(x) == 2 for x in u)) for X in orbW)))
# does any W(F4) element outside B4 normalize Stab? which 16-cell permutation does N_W induce
def cell_perm(g):
    labels = {}
    for u in V24:
        labels.setdefault(sixteen(u), set()).add(u)
    out = []
    for name, Cset in sorted(labels.items()):
        img = act(g, frozenset(Cset)); tgt = next(n for n, C2 in labels.items() if frozenset(C2) == img)
        out.append(f"{name[:2]}->{tgt[:2]}")
    return ",".join(out)
say("16-cell permutations induced by N_W(Stab):", dict(Counter(cell_perm(g) for g in N_W)))
say("16-cell permutations induced by setwise Stab_W(S0):", dict(Counter(cell_perm(g) for g in stabW)))

# ---------- supplementary: roots, axes, S0 layered along the fixed axis ----------
say("")
say("--- supplementary ---")
def refl_of(rv):
    n = sum(x * x for x in rv)
    return tuple(tuple(I4[i][j] - 2 * rv[i] * rv[j] / n for j in range(m)) for i in range(m))
negI = tuple(tuple(-I4[i][j] for j in range(m)) for i in range(m))
sa, sb = refl_of((F(1), F(-1), F(0), F(0))), refl_of((F(0), F(0), F(1), F(-1)))
named = {I4: "1", sa: "s(e1-e2)", mat_mul(negI, sb): "-s(e3-e4)", mat_mul(negI, mat_mul(sa, sb)): "-s(e1-e2)s(e3-e4)"}
check("S1 Stab(S0) = {1, s(e1-e2), -s(e3-e4), -s(e1-e2)s(e3-e4)}", set(named) == set(H0))
check("S1b -1, s(e1-e2), s(e3-e4) all in W(F4)", negI in W and sa in W and sb in W)
def axis(H):
    b = fixed_space(H)[0]; k = next(x for x in b if x != 0); return tuple(x / k for x in b)
ax = Counter(axis(H) for H in distinct_stabs)
say("fixed axes of the 24 stabilizer subgroups:", len(ax), "distinct axes; subgroups per axis:", dict(Counter(ax.values())))
say("  axes are long-root lines +-(e_i +- e_j):", all(sorted(abs(x) for x in a) == [0, 0, 1, 1] for a in ax))
same = [H for H in distinct_stabs if axis(H) == axis(H0)]
for H in same:
    refls = [A for A in H if order(A) == 2 and len(fixed_space([A])) == 3]
    say("  subgroup on axis", fmt(axis(H)), ": reflection root line(s)",
        [fmt(nullspace([[A[i][j] + I4[i][j] for j in range(m)] for i in range(m)])[0]) for A in refls],
        " #sets with this stabilizer:", per and len(per[H]))
splitB = []
seenH = set()
for H in conjs_W:
    if H in seenH: continue
    c = {conj(g, H) for g in B4}; seenH |= c
    splitB.append((len(c), "contains the 192-stabilizers" if H0 in c else "other", fmt(axis(H))))
say("W(F4)-class (36) splits into B4-classes:", sorted(splitB))
f = axis(H0)
lay = {}
for u in Ul: lay.setdefault(sum(x * y for x, y in zip(u, f)), []).append(u)
for h in sorted(lay): say(f"  layer <u,f>={h}: {[tuple(int(x) for x in u) for u in lay[h]]}")
def ip(a, b): return sum(x * y for x, y in zip(a, b))
mxf = max(ip(w, f) for w in V24)
cf = [c for c in cells if all(ip(v, f) == mxf for v in c)]
cmf = [c for c in cells if all(ip(v, f) == -mxf for v in c)]
say("  cell centered on +f: |S0 ∩| =", len(cf[0] & U0), " cell on -f: |S0 ∩| =", len(cmf[0] & U0))
eq = [v for v in V24 if ip(v, f) == 0]
say("  equator {<v,f>=0}:", len(eq), "vertices; S0 ∩ equator:", [tuple(int(x) for x in u) for u in Ul if u in eq])
for name, c in (("+f", cf[0]), ("-f", cmf[0])):
    pr = sorted(c & U0); say(f"  {name}-cell pair d2 = {int(d2(*pr))} (8 = diagonal of the half-int square, 4 = side)")
anti_f = frozenset(tuple(-x for x in u) for u in cf[0] & U0)
say("  -f pair is the antipode of +f pair:", anti_f == (cmf[0] & U0), "(False = the other diagonal)")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
