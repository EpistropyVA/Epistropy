"""Does adding axes break 'image equals kernel' at every degree?

Scope.  F2 coefficients throughout.  Two algebraic carriers and one geometric
carrier, all read degree by degree rather than by total homology dimension.

Context.  '互洽（二） §1b.27' records the two ways of building an interface:
    WIDE  = F2[x_1..x_j]/(x_i^2),  d = multiplication by sigma = sum_i x_i
    THICK = F2[x]/(x^N),           d = multiplication by x
and the table there reads: WIDE for j = 1..5 gives d^2 = 0, homology defined,
dim H = 0; THICK gives dim H = 1 at N = 1, 0 at N = 2, and for N >= 3 the
relation im d subset ker d fails so ker/im is not a quotient.

'谱序列 §3' records, on the Fano carrier with augmentation, that image and
kernel coincide at the point layer and at the augmentation layer, and part
company only at the edge layer, where the hole is 8.

'同名登记 §12' lists 'im d = ker d' as one of the images of the root 1,
alongside 'the witness of exists'.

CLAIM under test (raised in conversation).  Adding axes does not break the
kernel-image identity; what breaks it is attaching.  Formally: on WIDE the
identity im d_{n-1} = ker d_n should hold at every degree n and every j, while
a carrier whose two-cells are attached along a commutator should break it.

GATE G1 (control, must reproduce §1b.27).  WIDE with j = 1..5 must give
d^2 = 0 and total dim H = 0; THICK must give dim H = 1 at N = 1, 0 at N = 2,
and must fail im d subset ker d at N >= 3.

GATE G2 (search).  WIDE for j = 1..9, degree by degree: dim C_n, dim im d_{n-1},
dim ker d_n, and whether they are equal.  The arm can report equality at every
degree, equality at some degrees, or nowhere.

GATE G3 (control, MUST BREAK).  The 7-vertex minimal triangulation of the torus
(K7 on the torus, 14 triangles) is run through the same degree-by-degree reader.
Its F2 Betti numbers are (1, 2, 1), so image and kernel must differ at the edge
layer.  If this arm reports equality everywhere, the reader is broken.

GATE G4 (search).  The same reader is applied to the Fano carrier with an
augmentation row, to check the recorded 21/15/7 and hole 8 of '谱序列 §3'.
"""

import itertools


def rank_f2(rows, ncols):
    rows = [r for r in rows if r]
    rank = 0
    for col in range(ncols):
        bit = 1 << col
        pivot = None
        for i, r in enumerate(rows):
            if r & bit:
                pivot = i
                break
        if pivot is None:
            continue
        p = rows.pop(pivot)
        rows = [r ^ p if (r & bit) else r for r in rows]
        rank += 1
    return rank


def analyse(dims, maps):
    """dims[n] = dim C_n.  maps[n] = list of column bitmasks of d_n : C_n -> C_{n+1}.

    Returns per-degree records (dim C, dim im into this degree, dim ker here).
    """
    ranks = {}
    for n, cols in maps.items():
        ranks[n] = rank_f2(list(cols), dims.get(n + 1, 0))
    out = []
    for n in sorted(dims):
        dim_c = dims[n]
        dim_im = ranks.get(n - 1, 0)
        dim_ker = dim_c - ranks.get(n, 0)
        out.append((n, dim_c, dim_im, dim_ker, dim_ker - dim_im))
    return out


def show(records, label):
    print("  %s" % label)
    print("    %-6s %8s %8s %8s %8s %s" % ("deg", "dim C", "dim im", "dim ker", "H", "im=ker?"))
    for n, dc, di, dk, h in records:
        print("    %-6d %8d %8d %8d %8d %s" % (n, dc, di, dk, h, di == dk))
    return all(di == dk for _, _, di, dk, _ in records)


def d2_is_zero(dims, maps):
    """Check d_{n+1} . d_n = 0 for all n."""
    for n in sorted(maps):
        if n + 1 not in maps:
            continue
        nxt = maps[n + 1]
        for col in maps[n]:
            acc = 0
            for i in range(dims.get(n + 1, 0)):
                if col >> i & 1:
                    acc ^= nxt[i]
            if acc:
                return False
    return True


def im_inside_ker(dims, maps):
    return d2_is_zero(dims, maps)


# ------------------------------------------------------------------- WIDE
def wide(j):
    """F2[x_1..x_j]/(x_i^2), d = multiplication by sum_i x_i."""
    by_deg = {}
    for n in range(j + 1):
        by_deg[n] = list(itertools.combinations(range(j), n))
    index = {n: {s: i for i, s in enumerate(by_deg[n])} for n in by_deg}
    dims = {n: len(by_deg[n]) for n in by_deg}
    maps = {}
    for n in range(j):
        cols = []
        for s in by_deg[n]:
            acc = 0
            for i in range(j):
                if i in s:
                    continue
                t = tuple(sorted(s + (i,)))
                acc ^= 1 << index[n + 1][t]
            cols.append(acc)
        maps[n] = cols
    return dims, maps


# ------------------------------------------------------------------ THICK
def thick(N):
    """F2[x]/(x^N), d = multiplication by x.  Basis 1, x, ..., x^{N-1}."""
    dims = {n: 1 for n in range(N)}
    maps = {}
    for n in range(N - 1):
        maps[n] = [1]  # x^n -> x^{n+1}
    return dims, maps


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("ADDING AXES DOES NOT BREAK IMAGE = KERNEL -- DEGREE BY DEGREE")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce 互洽（二） §1b.27)")

ok = True
for j in range(1, 6):
    dims, maps = wide(j)
    recs = analyse(dims, maps)
    totH = sum(h for _, _, _, _, h in recs)
    z = d2_is_zero(dims, maps)
    print("  WIDE  j=%d : d^2=0 %-5s  total dim H = %d  (recorded 0)" % (j, z, totH))
    ok = ok and z and totH == 0

for N in range(1, 5):
    dims, maps = thick(N)
    z = d2_is_zero(dims, maps)
    if z:
        recs = analyse(dims, maps)
        totH = sum(h for _, _, _, _, h in recs)
        print("  THICK N=%d : d^2=0 True   total dim H = %d" % (N, totH))
        if N == 1:
            ok = ok and totH == 1
        if N == 2:
            ok = ok and totH == 0
    else:
        print("  THICK N=%d : d^2=0 False  -> im d not inside ker d, ker/im is not a quotient" % N)
        ok = ok and N >= 3
print("G1:", "PASS" if ok else "FAIL")
G1 = ok

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): WIDE j = 1..9, degree by degree")

G2 = True
for j in range(1, 10):
    dims, maps = wide(j)
    recs = analyse(dims, maps)
    allsame = all(di == dk for _, _, di, dk, _ in recs)
    print("  j=%d  dims %-34s  im=ker at every degree: %s"
          % (j, str([dims[n] for n in sorted(dims)]), allsame))
    G2 = G2 and allsame
print()
show(analyse(*wide(4)), "detail, j = 4:")
print("G2:", "PASS" if G2 else "FAIL")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (control, MUST BREAK): 7-vertex torus, attached along a commutator")

faces = sorted({tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)} |
               {tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)})
edges = sorted({tuple(sorted(p)) for f in faces for p in itertools.combinations(f, 2)})
verts = list(range(7))
print("  V=%d  E=%d  F=%d  chi=%d" % (len(verts), len(edges), len(faces),
                                      len(verts) - len(edges) + len(faces)))
mult = {}
for f in faces:
    for p in itertools.combinations(f, 2):
        e = tuple(sorted(p))
        mult[e] = mult.get(e, 0) + 1
print("  edge multiplicities:", sorted(set(mult.values())), "(closed surface iff [2])")

eidx = {e: i for i, e in enumerate(edges)}
dims_t = {0: len(verts), 1: len(edges), 2: len(faces)}
d1 = [(1 << a) | (1 << b) for (a, b) in edges]          # C_1 -> C_0
d2 = []
for f in faces:
    acc = 0
    for p in itertools.combinations(f, 2):
        acc ^= 1 << eidx[tuple(sorted(p))]
    d2.append(acc)

r1 = rank_f2(list(d1), len(verts))
r2 = rank_f2(list(d2), len(edges))
b0 = len(verts) - r1
b1 = len(edges) - r1 - r2
b2 = len(faces) - r2
print("  F2 Betti = (%d, %d, %d)   (recorded (1, 2, 1))" % (b0, b1, b2))
print("  edge layer: dim ker d_1 = %d, dim im d_2 = %d, hole = %d"
      % (len(edges) - r1, r2, b1))
G3 = (b0, b1, b2) == (1, 2, 1) and b1 != 0
print("  im = ker at the edge layer?", b1 == 0, " (must be False)")
print("G3 (arm did its job):", "PASS" if G3 else "FAIL")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): Fano carrier with augmentation -- 谱序列 §3 recheck")

pts = list(range(1, 8))
lines = [tuple(sorted(t)) for t in itertools.combinations(pts, 3)
         if t[0] ^ t[1] ^ t[2] == 0]
k7edges = sorted(itertools.combinations(pts, 2))
eix = {e: i for i, e in enumerate(k7edges)}
pix = {p: i for i, p in enumerate(pts)}

dA = [1]                                                      # C_0 -> C_{-1}
d1f = [(1 << pix[a]) | (1 << pix[b]) for (a, b) in k7edges]
d2f = []
for L in lines:
    acc = 0
    for p in itertools.combinations(L, 2):
        acc ^= 1 << eix[tuple(sorted(p))]
    d2f.append(acc)

rA = rank_f2([1] * len(pts), 1)
r1f = rank_f2(list(d1f), len(pts))
r2f = rank_f2(list(d2f), len(k7edges))
print("  %-10s %8s %8s %8s %8s" % ("layer", "dim C", "rank out", "ker", "im in"))
print("  %-10s %8d %8d %8d %8d" % ("face", len(lines), r2f, len(lines) - r2f, 0))
print("  %-10s %8d %8d %8d %8d" % ("edge", len(k7edges), r1f, len(k7edges) - r1f, r2f))
print("  %-10s %8d %8d %8d %8d" % ("point", len(pts), rA, len(pts) - rA, r1f))
print("  %-10s %8d %8d %8d %8d" % ("augment", 1, 0, 1, rA))
hole = (len(k7edges) - r1f) - r2f
print()
print("  edge-layer hole = %d   (recorded 8)" % hole)
print("  point layer im = ker ?", r1f == len(pts) - rA)
print("  augmentation layer im = ker ?", rA == 1)
G4 = hole == 8 and r1f == len(pts) - rA and rA == 1
print("G4:", "PASS" if G4 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G3", G3), ("G4", G4)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
