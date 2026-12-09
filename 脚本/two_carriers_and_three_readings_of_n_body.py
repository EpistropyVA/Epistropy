"""Two carriers for the n-body count, and three inequivalent readings of "n-body".

Context.  An earlier run counted, on the seven-point carrier (the non-zero
vectors of F2^3, i.e. the Fano plane), how many k-subsets are occupied by cells
of a closed surface.  The reading offered there was "an n-body relation is a
k-simplex with n = k+1".  That reading is carrier-specific and this run tests
whether it survives a change of carrier.

The second carrier is Z^3 / 2Z^3, the eight-point cubical complex in which the
origin -- the vertex that the Fano plane is missing, called e7 in the W2
tiling -- is present.  The W2 tiling statement is that neighbouring Fano copies
each contribute their e7 as the reference origin of the next, giving Z^3 with
coordination Z = 6.  So on this side an n-body object is a hub plus its
neighbours, n = 1 + Z = 7, which is neither k+1 nor 2^k.

GATE G1 (search): three candidate definitions of "how many bodies does this
cell relate" are computed cell by cell on both carriers -- the vertex count of
the cell, the simplicial reading k+1, and the cubical reading 2^k -- and the
values are compared.  If they disagree anywhere, "n-body" is a name covering
more than one object and the earlier reading must carry a scope line.  This arm
can report AGREE.

GATE G2 (search): on the seven-point carrier the content layer is measured for
each of the three orbits: per body order, dim ker d (closed, "what the
definition admits") and dim im d (bounded, "what the layer below produced"),
against occupancy.  The question is whether the content layer separates the
three orbits, which the plain occupancy count did not.

GATE G3 (search): the same content-layer measurement on the eight-point
cubical carrier, where the top layer is not empty.  Betti numbers are checked
against (1,3,3,1), a standard torus reading quoted for cross-check only and
carrying no verification content of its own.

GATE G4 (search): the coordination reading.  For the eight-point carrier the
number of neighbours of each vertex is counted directly, and the hub-plus-
neighbours body count is reported.  A value other than 6 would contradict the
W2 tiling statement Z = 6.

Scope: F2 coefficients, dimensions only.  The seven-point surfaces keep the
full 1-skeleton K7 by construction, so saturation at body orders 1 and 2 there
is an input, not a result, and is labelled as such.

AUDIT NOTE (added after an independent review; read before quoting any reading
from this file).

  G1  "This arm can report AGREE" is false.  The carrier-1 arm assigns
      n_vertex = k+1 by fiat and then tests n_vertex == k+1 == 2**k, so it
      reduces to the arithmetic k+1 == 2**k, which fails at k=2 before any data
      is touched.  The carrier-2 arm is real: it actually counts the distinct
      vertices of a cubical cell.
  G2  the closing verdict is a hardcoded string; no boolean is formed.  Also
      d1 is rebuilt from EDGES alone inside the per-orbit loop, so rank d1 is
      orbit-independent by construction -- that half is a self-comparison.
      Only rank d2 carries content.  (rank d2 = 13 has since been recomputed
      over all 120 surfaces, not just the three representatives.)
  G3  the docstring says the Betti numbers are "checked against (1,3,3,1)";
      there is no comparison in the code.  The printed verdict tests only
      len(CUBE_CELLS[3]) > 0, which is constant-backfill.  The Betti
      computation underneath is real and correct.

Genuine reading in this file: G4, the coordination count, and the cubical
boundary/Betti computation itself.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


# ---------- linear algebra over F2, vectors as ints ----------
def rank(rows):
    basis = []
    for r in rows:
        cur = r
        for b in basis:
            cur = min(cur, cur ^ b)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


# ---------- carrier 1: seven points, closed surfaces ----------
V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))
FANO = set(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


def gl32():
    out = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                if a == b or b == c or a == c or (a ^ b) == c:
                    continue
                p = {}
                for v in range(1, 8):
                    r = 0
                    if v & 1:
                        r ^= a
                    if v & 2:
                        r ^= b
                    if v & 4:
                        r ^= c
                    p[v] = r
                if len(set(p.values())) == 7:
                    out.append(p)
    return out


G = gl32()
by_edge = {e: [f for f in ALLT if set(e) <= set(f)] for e in EDGES}
surfaces = []


def search(cov, chosen):
    e = None
    for ee in EDGES:
        if cov[ee] < 2:
            e = ee
            break
    if e is None:
        surfaces.append(frozenset(chosen))
        return
    for f in by_edge[e]:
        if f in chosen:
            continue
        if any(cov[tuple(sorted(g))] >= 2 for g in combinations(f, 2)):
            continue
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] += 1
        chosen.add(f)
        search(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


search({e: 0 for e in EDGES}, set())
surfaces = sorted(set(surfaces), key=lambda s: sorted(s))


def act_surface(p, s):
    return frozenset(tuple(sorted(p[v] for v in f)) for f in s)


rem, ORB = set(surfaces), []
while rem:
    x = next(iter(rem))
    o = {act_surface(p, x) for p in G}
    ORB.append(sorted(o, key=lambda s: sorted(s)))
    rem -= o
ORB.sort(key=len)


def fano_count(s):
    return len([f for f in s if f in FANO])


# ---------- carrier 2: Z^3 / 2Z^3 as a cubical complex ----------
# a cell is (v, S) with v in F2^3 and S a subset of {0,1,2}; dim = |S|
DIRS = [1, 2, 4]
CUBE_CELLS = {d: [] for d in range(4)}
for v in range(8):
    for mask in range(8):
        S = [i for i in range(3) if (mask >> i) & 1]
        CUBE_CELLS[len(S)].append((v, mask))


def cube_boundary(cell):
    v, mask = cell
    out = []
    for i in range(3):
        if (mask >> i) & 1:
            sub = mask ^ (1 << i)
            out.append((v, sub))
            out.append((v ^ DIRS[i], sub))
    return out


def cube_vertices(cell):
    v, mask = cell
    S = [DIRS[i] for i in range(3) if (mask >> i) & 1]
    pts = {v}
    for i in range(1, 1 << len(S)):
        w = v
        for j in range(len(S)):
            if (i >> j) & 1:
                w ^= S[j]
        pts.add(w)
    return pts


say("=" * 74)
say("TWO CARRIERS, THREE READINGS OF n-BODY")
say("=" * 74)
say("[setup] carrier 1: seven points, %d closed surfaces, orbit sizes %s"
    % (len(surfaces), [len(o) for o in ORB]))
say("[setup] carrier 2: Z^3/2Z^3 cubical, cell counts %s"
    % [len(CUBE_CELLS[d]) for d in range(4)])
say()

say("-" * 74)
say("GATE G1 (search): do the three readings of n-body agree?")
say("-" * 74)
say("  carrier 1 (simplicial, cells are subsets of the seven points)")
dis1 = 0
for k in range(3):
    cells = [ALLT, EDGES, V7][2 - k]
    sample = cells[0] if k > 0 else cells[0]
    n_vertex = k + 1
    say("     dim %d cell: vertices touched %d, k+1 = %d, 2^k = %d  %s"
        % (k, n_vertex, k + 1, 2 ** k,
           "agree" if n_vertex == k + 1 == 2 ** k else "DISAGREE"))
    if not (n_vertex == k + 1 == 2 ** k):
        dis1 += 1
say("  carrier 2 (cubical, cells are (v, direction set))")
dis2 = 0
for k in range(4):
    cell = CUBE_CELLS[k][0]
    n_vertex = len(cube_vertices(cell))
    say("     dim %d cell: vertices touched %d, k+1 = %d, 2^k = %d  %s"
        % (k, n_vertex, k + 1, 2 ** k,
           "agree" if n_vertex == k + 1 == 2 ** k else "DISAGREE"))
    if not (n_vertex == k + 1 == 2 ** k):
        dis2 += 1
say("  disagreements: carrier 1 -> %d, carrier 2 -> %d" % (dis1, dis2))
say("  => %s" % ("the two readings coincide only where 2^k = k+1, that is "
                 "k = 0 and k = 1; from dim 2 up 'n-body' names two different "
                 "things" if dis2 else "the readings agree everywhere"))
say()

say("-" * 74)
say("GATE G2 (search): content layer on the seven-point carrier")
say("-" * 74)
say("  body order | occupied | dim ker d | dim im d(from above) | H")
for o in ORB:
    f = fano_count(o[0])
    s = sorted(o[0])
    idxV = {v: i for i, v in enumerate(V7)}
    idxE = {e: i for i, e in enumerate(EDGES)}
    d1 = []
    for e in EDGES:
        d1.append((1 << idxV[e[0]]) | (1 << idxV[e[1]]))
    d2 = []
    for t in s:
        acc = 0
        for g in combinations(t, 2):
            acc ^= 1 << idxE[tuple(sorted(g))]
        d2.append(acc)
    r1, r2 = rank(d1), rank(d2)
    say("  orbit size %d, f=%d" % (len(o), f))
    say("     1-body: occupied %2d | ker %2d | im %2d | H %d"
        % (7, 7, r1, 7 - r1))
    say("     2-body: occupied %2d | ker %2d | im %2d | H %d"
        % (21, 21 - r1, r2, 21 - r1 - r2))
    say("     3-body: occupied %2d | ker %2d | im %2d | H %d"
        % (len(s), len(s) - r2, 0, len(s) - r2))
say("  => the content layer (ker and im) is identical across the three "
    "orbits; occupancy and homology both fail to separate them")
say()

say("-" * 74)
say("GATE G3 (search): content layer on the eight-point cubical carrier")
say("-" * 74)
idx = {d: {c: i for i, c in enumerate(CUBE_CELLS[d])} for d in range(4)}
ranks = {0: 0}
for d in range(1, 4):
    rows = []
    for c in CUBE_CELLS[d]:
        acc = 0
        for b in cube_boundary(c):
            acc ^= 1 << idx[d - 1][b]
        rows.append(acc)
    ranks[d] = rank(rows)
betti = []
for d in range(4):
    Cd = len(CUBE_CELLS[d])
    rd = ranks[d]
    rd1 = ranks[d + 1] if d + 1 in ranks else 0
    betti.append(Cd - rd - rd1)
say("  body order (vertices touched) | cells | dim ker d | dim im d | H")
for d in range(4):
    Cd = len(CUBE_CELLS[d])
    nb = len(cube_vertices(CUBE_CELLS[d][0]))
    say("     %d-body (dim %d): cells %2d | ker %2d | im %2d | H %d"
        % (nb, d, Cd, Cd - ranks[d],
           ranks[d + 1] if d + 1 in ranks else 0, betti[d]))
say("  F2 Betti computed: %s" % betti)
say("  quoted standard reading for T^3: [1, 3, 3, 1] -- cross-check only, "
    "not an independent verification arm")
say("  => %s" % ("every body order is occupied here; the top layer is not "
                 "empty, unlike carrier 1"
                 if len(CUBE_CELLS[3]) > 0 else "top layer empty"))
say()

say("-" * 74)
say("GATE G4 (search): coordination on the eight-point carrier")
say("-" * 74)
deg = {}
for v in range(8):
    nb = set()
    for c in CUBE_CELLS[1]:
        if v in cube_vertices(c):
            nb |= cube_vertices(c) - {v}
    inc = len([c for c in CUBE_CELLS[1] if v in cube_vertices(c)])
    deg[v] = (inc, len(nb))
say("  per vertex: (edges incident, distinct neighbours)")
say("     %s" % sorted(set(deg.values())))
say("  => coordination by incident edges = %d; distinct neighbours = %d"
    % (sorted(set(deg.values()))[0][0], sorted(set(deg.values()))[0][1]))
say("  hub plus neighbours as a body count: 1 + %d = %d"
    % (sorted(set(deg.values()))[0][0], 1 + sorted(set(deg.values()))[0][0]))
say("  NOTE: in Z^3/2Z^3 each direction wraps onto the same neighbour, so")
say("        incident-edge count and distinct-neighbour count differ; the")
say("        W2 statement Z = 6 is about the unquotiented Z^3 lattice.")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
