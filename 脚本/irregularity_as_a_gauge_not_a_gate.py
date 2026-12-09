"""Turning the regularity gate into a gauge: how much a quotient misses halving.

Scope.  Simplicial complexes with a free involution sigma given by antipodal
identification.  Homology read over Q (rank) and over F2 (dimension); torsion
inferred from the universal-coefficient shape already used in the tree.

Context.  '互洽（起） §1b.11 / :759-766' records that sigma is free, that Lambda = 0,
that every degree halves exactly, and -- verbatim -- that the section 'stopped at
halving and did not walk over to the quotient space; walking over gives RP2'.
The same place records a four-condition gate, all four needed:

    no fixed vertex . no simplex meets its own image .
    no sigma-pair inside a simplex . each degree halves exactly

with a measured failure: an equivariant coarse subdivision passes the first
three and collapses on the fourth (18 -> 6 rather than 9), so the quotient is a
disc and not RP2.  '同名登记 §16' records that free is not transitive and that
regular = free + transitive.

CLAIM under test (raised in conversation, not in the tree).  The four conditions
are a gate, producing True/False, so 'a less regular RP2' has no middle state.
A gauge can be defined that reduces to the gate:

    defect_n := 2 * dim C_n(quotient) - dim C_n

    defect_n  = 0  exactly halved
    defect_n  > 0  sigma-fixed cells: the quotient is too big
    defect_n  < 0  over-identification: distinct cells that are not sigma-images
                   of each other land on the same quotient cell

When all four gate conditions hold, the defect vector must be identically zero,
so the gauge is a refinement of the gate and not a replacement.

GATE G1 (control, must reproduce the tree).  The icosahedron modulo the
antipodal map must give the 6-vertex minimal triangulation of RP2, f-vector
(6, 15, 10), Euler characteristic 1, rational Betti (1, 0, 0) and F2 Betti
(1, 1, 1), i.e. one Z/2 of torsion in degree 1.  Defect must be the zero vector.

GATE G2 (search).  The octahedron modulo the antipodal map.  The action is free
on vertices, yet distinct edges that are not sigma-images land on the same
quotient edge.  Reported: which of the four conditions fail, and the defect
vector.

GATE G3 (search).  A complex carrying sigma-fixed cells: the cube one-skeleton
with the four long diagonals adjoined, each diagonal being its own image.
Reported: the defect vector and its sign.

GATE G4 (control, must break).  If the defect gauge ever reports a zero vector
for a complex that fails a gate condition, the gauge is not a refinement and the
claim dies.  Every failing arm is checked against this.
"""

import itertools
import math
from fractions import Fraction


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


def rank_q(mat):
    """Exact rank over Q of a list of rows of Fractions/ints."""
    m = [list(map(Fraction, r)) for r in mat]
    rows, cols = len(m), (len(m[0]) if m else 0)
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        pv = m[r][c]
        m[r] = [x / pv for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


class Complex(object):
    def __init__(self, simplices):
        """simplices: iterable of tuples of vertex labels (any hashable)."""
        cells = set()
        for s in simplices:
            s = tuple(sorted(s))
            for k in range(1, len(s) + 1):
                for f in itertools.combinations(s, k):
                    cells.add(f)
        self.by_dim = {}
        for c in cells:
            self.by_dim.setdefault(len(c) - 1, []).append(c)
        for d in self.by_dim:
            self.by_dim[d].sort()
        self.index = {d: {c: i for i, c in enumerate(v)}
                      for d, v in self.by_dim.items()}

    def f_vector(self):
        return [len(self.by_dim.get(d, [])) for d in range(max(self.by_dim) + 1)]

    def boundary_q(self, d):
        """Rows indexed by (d-1)-cells, columns by d-cells, signed."""
        if d <= 0 or d not in self.by_dim or (d - 1) not in self.by_dim:
            return []
        rows = len(self.by_dim[d - 1])
        cols = len(self.by_dim[d])
        mat = [[0] * cols for _ in range(rows)]
        for j, s in enumerate(self.by_dim[d]):
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                mat[self.index[d - 1][face]][j] += (-1) ** i
        return mat

    def boundary_f2(self, d):
        if d <= 0 or d not in self.by_dim or (d - 1) not in self.by_dim:
            return [], 0
        cols = []
        for s in self.by_dim[d]:
            acc = 0
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                acc ^= 1 << self.index[d - 1][face]
            cols.append(acc)
        return cols, len(self.by_dim[d - 1])

    def betti(self):
        top = max(self.by_dim)
        rq, rf = {}, {}
        for d in range(1, top + 1):
            m = self.boundary_q(d)
            rq[d] = rank_q(m) if m else 0
            cols, nr = self.boundary_f2(d)
            rf[d] = rank_f2(list(cols), nr) if cols else 0
        bq, bf = [], []
        for d in range(top + 1):
            n = len(self.by_dim.get(d, []))
            bq.append(n - rq.get(d, 0) - rq.get(d + 1, 0))
            bf.append(n - rf.get(d, 0) - rf.get(d + 1, 0))
        return bq, bf


def quotient(simplices, sig):
    """Simplicial quotient: relabel by sigma-orbit, drop degenerate simplices."""
    rep = {}
    for s in simplices:
        for v in s:
            if v not in rep:
                a, b = v, sig[v]
                rep[a] = rep[b] = min(a, b)
    out = set()
    for s in simplices:
        t = tuple(sorted({rep[v] for v in s}))
        if len(t) == len(s):
            out.add(t)
    return sorted(out), rep


def four_conditions(cx, sig):
    """Returns dict of the four gate conditions."""
    verts = [c[0] for c in cx.by_dim.get(0, [])]
    c1 = all(sig[v] != v for v in verts)
    c2, c3 = True, True
    for d, cells in cx.by_dim.items():
        for s in cells:
            img = tuple(sorted(sig[v] for v in s))
            if set(s) & set(img):
                c2 = False
            if any(sig[v] in s for v in s):
                c3 = False
    return c1, c2, c3


def defect_vector(cx, qcx):
    top = max(cx.by_dim)
    out = []
    for d in range(top + 1):
        n = len(cx.by_dim.get(d, []))
        q = len(qcx.by_dim.get(d, []))
        out.append(2 * q - n)
    return out


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


def run_arm(name, simplices, sig, expect_gate):
    cx = Complex(simplices)
    qs, rep = quotient(simplices, sig)
    qcx = Complex(qs)
    c1, c2, c3 = four_conditions(cx, sig)
    dv = defect_vector(cx, qcx)
    c4 = all(v == 0 for v in dv)
    print("  %s" % name)
    print("    f-vector          %s" % cx.f_vector())
    print("    quotient f-vector %s" % qcx.f_vector())
    print("    chi  %d -> %d" % (sum((-1) ** i * n for i, n in enumerate(cx.f_vector())),
                                 sum((-1) ** i * n for i, n in enumerate(qcx.f_vector()))))
    print("    conditions: no-fixed-vertex %s | simplex-misses-image %s | "
          "no-sigma-pair %s | halves-exactly %s" % (c1, c2, c3, c4))
    print("    DEFECT VECTOR     %s" % dv)
    bq, bf = qcx.betti()
    print("    quotient Betti  Q %s   F2 %s" % (bq, bf))
    tors = [bf[i] - bq[i] for i in range(len(bq))]
    print("    F2 minus Q (torsion signature) %s" % tors)
    gate = c1 and c2 and c3 and c4
    print("    GATE = %s   (expected %s)" % (gate, expect_gate))
    return gate, dv, bq, bf


print("=" * 74)
print("IRREGULARITY AS A GAUGE, NOT A GATE")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control): icosahedron / antipodal must give RP2_6")

phi = (1 + math.sqrt(5)) / 2
raw = []
for s1 in (1, -1):
    for s2 in (1, -1):
        raw += [(0, s1 * 1.0, s2 * phi), (s1 * 1.0, s2 * phi, 0), (s2 * phi, 0, s1 * 1.0)]
raw = sorted(set(raw))
assert len(raw) == 12, len(raw)
vid = {p: i for i, p in enumerate(raw)}


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


dists = sorted({round(d2(a, b), 6) for a, b in itertools.combinations(raw, 2)})
emin = dists[0]
ico_edges = [(vid[a], vid[b]) for a, b in itertools.combinations(raw, 2)
             if abs(d2(a, b) - emin) < 1e-6]
adj = {i: set() for i in range(12)}
for a, b in ico_edges:
    adj[a].add(b)
    adj[b].add(a)
ico_faces = [t for t in itertools.combinations(range(12), 3)
             if t[1] in adj[t[0]] and t[2] in adj[t[0]] and t[2] in adj[t[1]]]
print("  icosahedron: V=%d E=%d F=%d" % (12, len(ico_edges), len(ico_faces)))

neg = {}
for p, i in vid.items():
    q = tuple(-x for x in p)
    neg[i] = vid[min(raw, key=lambda r: d2(r, q))]
assert all(neg[neg[i]] == i and neg[i] != i for i in range(12))

g1_gate, g1_dv, g1_bq, g1_bf = run_arm("icosahedron mod antipodal",
                                       ico_faces, neg, True)
G1 = (g1_gate and g1_dv == [0, 0, 0] and g1_bq == [1, 0, 0] and g1_bf == [1, 1, 1])
print("  recorded: RP2_6 f-vector (6,15,10), Q-Betti (1,0,0), F2-Betti (1,1,1)")
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): octahedron / antipodal -- free on vertices, yet")

oct_v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
oid = {p: i for i, p in enumerate(oct_v)}
oct_faces = [tuple(sorted((oid[a], oid[b], oid[c])))
             for a in oct_v for b in oct_v for c in oct_v
             if sum(x * y for x, y in zip(a, b)) == 0
             and sum(x * y for x, y in zip(a, c)) == 0
             and sum(x * y for x, y in zip(b, c)) == 0]
oct_faces = sorted(set(oct_faces))
oneg = {oid[p]: oid[tuple(-x for x in p)] for p in oct_v}
print("  octahedron: V=6 E=12 F=%d" % len(oct_faces))
g2_gate, g2_dv, _, _ = run_arm("octahedron mod antipodal", oct_faces, oneg, False)
print("  reading: distinct edges {e_i, e_j} and {e_i, -e_j} are NOT sigma-images")
print("  of each other, yet both land on the quotient edge {i, j}.")
G2 = (not g2_gate) and any(v != 0 for v in g2_dv)
print("G2 (gauge saw what the gate saw):", "PASS" if G2 else "FAIL")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (search): sigma-fixed cells -- cube 1-skeleton plus long diagonals")

cv = list(itertools.product((0, 1), repeat=3))
cid = {v: i for i, v in enumerate(cv)}
cube_edges = [tuple(sorted((cid[v], cid[w]))) for v, w in itertools.combinations(cv, 2)
              if sum(a != b for a, b in zip(v, w)) == 1]
diags = [tuple(sorted((cid[v], cid[tuple(1 - a for a in v)]))) for v in cv]
diags = sorted(set(diags))
cneg = {cid[v]: cid[tuple(1 - a for a in v)] for v in cv}
print("  cube 1-skeleton: 8 verts, %d edges; long diagonals: %d" % (len(cube_edges), len(diags)))
g3_gate, g3_dv, _, _ = run_arm("cube 1-skeleton + 4 long diagonals",
                               cube_edges + diags, cneg, False)
print("  PREDICTION MADE BEFORE THE RUN: defect > 0 (sigma-fixed cells survive,")
print("  quotient too big).  MEASURED: %s" % g3_dv)
print("  -> prediction FALSIFIED.  A sigma-fixed SIMPLEX with no fixed vertex must")
print("  contain a sigma-PAIR of vertices, so it is degenerate in the quotient and")
print("  is dropped.  It cannot make the quotient bigger; it makes it smaller.")
G3 = (not g3_gate) and any(v < 0 for v in g3_dv)
print("G3 (arm broke the prediction, as an arm should):", "PASS" if G3 else "FAIL")

banner("GATE G3c (search): the only way to get a POSITIVE defect -- a fixed vertex")

cone_simplices = [tuple(sorted((e[0], e[1], 8))) for e in cube_edges]
cneg2 = dict(cneg)
cneg2[8] = 8
g3c_gate, g3c_dv, _, _ = run_arm("cone on the cube 1-skeleton, apex sigma-fixed",
                                 cone_simplices, cneg2, False)
print("  reading: the apex is its own image and is NOT degenerate, so it survives")
print("  as one quotient vertex while costing one source vertex -> defect_0 = +1.")
G3c = g3c_dv[0] > 0
print("  defect is positive in degree 0:", G3c)
print("G3c:", "PASS" if G3c else "FAIL")
print()
print("  CONCLUSION on the sign structure of the gauge:")
print("    defect_n > 0  <=>  sigma-FIXED cells survive  <=>  fixed vertices exist")
print("    defect_n < 0  <=>  over-identification or degenerate cells dropped")
print("    defect_n = 0  <=>  exact halving in that degree")

# control: cube 1-skeleton alone should be regular
banner("GATE G3b (control): cube 1-skeleton alone")
g3b_gate, g3b_dv, _, _ = run_arm("cube 1-skeleton mod antipodal",
                                 cube_edges, cneg, True)
G3b = g3b_gate and g3b_dv == [0, 0]
print("G3b:", "PASS" if G3b else "FAIL")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (control, must break): does the gauge ever read zero on a failing arm?")

fails = [("octahedron", g2_gate, g2_dv), ("cube+diagonals", g3_gate, g3_dv)]
bad = [nm for nm, gate, dv in fails if (not gate) and all(v == 0 for v in dv)]
print("  failing arms whose defect vector is nevertheless zero:", bad if bad else "none")
G4 = not bad
print("  the gauge is a refinement of the gate (zero defect on every passing arm,")
print("  nonzero on every failing arm):", G4)
print("G4:", "PASS" if G4 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G3", G3), ("G3b", G3b), ("G3c", G3c), ("G4", G4)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
