"""Is char 2 the reason the chain complex cannot separate the three orbits?

Context.  On the seven-point carrier (the non-zero vectors of F2^3) there are
120 closed surfaces, falling into three GL(3,2)-orbits of sizes 8/56/56.  An
earlier run measured, with F2 coefficients, occupancy / dim ker d / dim im d /
F2 homology for the three orbits and found all four readings identical: the
chain complex does not separate them.  The filtration (E_2 page) does.

That result has been read as "char 2 loses the sign, so the chain complex is
blind here".  That reading names the coefficient ring as the culprit.  This run
tests the naming.  If integral homology also fails to separate the three
orbits, the coefficient ring is not the culprit and the difference simply does
not live in the homology of the chain complex at all -- it lives in the group
action, which is where the filtration gets it from.

GATE G1 (search).  Integral homology of all 120 surfaces is computed by Smith
normal form of the integral boundary matrices, with each triangle oriented by
its sorted vertex order.  The 120 resulting invariants are grouped into classes
and the resulting partition is compared with the orbit partition.  The search
is over the 120 surfaces for a pair lying in different orbits and carrying
different integral homology.  This arm can report SEPARATES (such a pair is
found) or DOES-NOT-SEPARATE (no such pair exists); both outcomes are reachable
from the code, and which one occurs is not fixed by the construction.

GATE G2 (search).  Orientability is read off H_2: an orientable closed surface
has H_2 = Z, a non-orientable one has H_2 = 0 with a Z/2 in H_1.  The search is
over the 120 surfaces for both values of H_2.  If both occur, the 120 are not
all of one topological type; if only one occurs, they are.

GATE G3 (control, must break).  The same integral machinery is fed a pair whose
integral homology is known to differ -- a triangulated torus and a triangulated
Klein bottle, both built here from scratch.  If the machinery reports these two
as carrying the same integral homology, it has no discriminating power and the
G1 verdict carries no information.  This arm must report DIFFER.

GATE G4 (search).  For each orbit the F2 homology is recomputed here, so that
the comparison "Z separates / F2 does not" is made against a locally computed
F2 reading rather than a quoted one.

Scope.  Seven-point carrier, closed surfaces only, dimensions and torsion
coefficients; cup products are not computed here and are a separate patch.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


# ---------- Smith normal form over Z ----------
def smith(mat):
    """Return the list of elementary divisors found and the rank."""
    m = [row[:] for row in mat]
    rows = len(m)
    cols = len(m[0]) if rows else 0
    divisors = []
    r = c = 0
    while r < rows and c < cols:
        piv = None
        best = None
        for i in range(r, rows):
            for j in range(c, cols):
                if m[i][j]:
                    v = abs(m[i][j])
                    if best is None or v < best:
                        best, piv = v, (i, j)
        if piv is None:
            break
        pi, pj = piv
        m[r], m[pi] = m[pi], m[r]
        for row in m:
            row[c], row[pj] = row[pj], row[c]
        again = True
        while again:
            again = False
            for i in range(r + 1, rows):
                if m[i][c]:
                    q = m[i][c] // m[r][c]
                    for j in range(c, cols):
                        m[i][j] -= q * m[r][j]
                    if m[i][c]:
                        m[r], m[i] = m[i], m[r]
                        again = True
            for j in range(c + 1, cols):
                if m[r][j]:
                    q = m[r][j] // m[r][c]
                    for i in range(r, rows):
                        m[i][j] -= q * m[i][c]
                    if m[r][j]:
                        for row in m:
                            row[c], row[j] = row[j], row[c]
                        again = True
        divisors.append(abs(m[r][c]))
        r += 1
        c += 1
    return divisors, r


def homology(cells2, cells1, cells0):
    """Integral homology of a 2-complex given as ordered-vertex tuples."""
    idx1 = {e: i for i, e in enumerate(cells1)}
    idx0 = {v: i for i, v in enumerate(cells0)}
    d2 = [[0] * len(cells2) for _ in cells1]
    for k, f in enumerate(cells2):
        a, b, c = f
        for sign, e in ((1, (b, c)), (-1, (a, c)), (1, (a, b))):
            d2[idx1[e]][k] += sign
    d1 = [[0] * len(cells1) for _ in cells0]
    for k, e in enumerate(cells1):
        a, b = e
        d1[idx0[b]][k] += 1
        d1[idx0[a]][k] -= 1
    div2, r2 = smith(d2) if (cells1 and cells2) else ([], 0)
    div1, r1 = smith(d1) if (cells0 and cells1) else ([], 0)
    h2_free = len(cells2) - r2
    h1_free = len(cells1) - r1 - r2
    h1_tors = tuple(sorted(d for d in div2 if d > 1))
    h0_free = len(cells0) - r1
    return (h0_free, h1_free, h1_tors, h2_free)


def f2_betti(cells2, cells1, cells0):
    def rank2(rows):
        basis = []
        for row in rows:
            cur = row
            for b in basis:
                cur = min(cur, cur ^ b)
            if cur:
                basis.append(cur)
                basis.sort(reverse=True)
        return len(basis)

    idx1 = {e: i for i, e in enumerate(cells1)}
    idx0 = {v: i for i, v in enumerate(cells0)}
    cols2 = []
    for f in cells2:
        col = 0
        for e in combinations(f, 2):
            col ^= 1 << idx1[e]
        cols2.append(col)
    cols1 = []
    for e in cells1:
        col = 0
        for v in e:
            col ^= 1 << idx0[v]
        cols1.append(col)
    r2 = rank2(cols2)
    r1 = rank2(cols1)
    return (len(cells0) - r1, len(cells1) - r1 - r2, len(cells2) - r2)


# ---------- carrier: seven points, closed surfaces ----------
V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))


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


def build(cov, chosen):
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
        build(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


build({e: 0 for e in EDGES}, set())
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

say("=" * 74)
say("IS char 2 THE CULPRIT")
say("=" * 74)
say("[setup] %d closed surfaces on seven points, orbit sizes %s"
    % (len(surfaces), [len(o) for o in ORB]))
say()

say("-" * 74)
say("GATE G1 (search): integral homology of all 120, grouped, vs the orbits")
say("-" * 74)
inv = {}
for oi, o in enumerate(ORB):
    for s in o:
        h = homology(sorted(s), EDGES, V7)
        inv.setdefault(h, []).append(oi)
classes = sorted(inv.items(), key=lambda kv: str(kv[0]))
for h, owners in classes:
    counts = [owners.count(i) for i in range(len(ORB))]
    say("  H_* (b0, b1, torsion, b2) = %-26s members per orbit: %s"
        % (str(h), counts))
mixed = [h for h, owners in classes if len(set(owners)) > 1]
say("  classes found: %d ; classes containing more than one orbit: %d"
    % (len(classes), len(mixed)))
if len(classes) == 1:
    say("  => DOES-NOT-SEPARATE : integral homology is constant on all 120")
elif not mixed:
    say("  => SEPARATES : the homology classes refine into the orbits")
else:
    say("  => PARTIAL : some class mixes orbits, some does not")
say()

say("-" * 74)
say("GATE G2 (search): does H_2 take both values across the 120?")
say("-" * 74)
h2vals = sorted({h[3] for h in inv})
say("  H_2 free rank values observed: %s" % h2vals)
say("  => %s"
    % ("both orientable and non-orientable present" if len(h2vals) > 1
       else "all 120 are of one orientability type"))
say()

say("-" * 74)
say("GATE G3 (control, must break): grid torus vs grid Klein bottle")
say("-" * 74)


def rect_surface(twist):
    n = 4

    def vid(i, j):
        return (i % n) * n + (j % n)

    tris = set()
    for i in range(n):
        for j in range(n):
            if twist and i == n - 1:
                a, b = vid(i, j), vid(i, j + 1)
                c, d = vid(0, (n - 1 - j) % n), vid(0, (n - 2 - j) % n)
            else:
                a, b = vid(i, j), vid(i, j + 1)
                c, d = vid(i + 1, j), vid(i + 1, j + 1)
            for tri in ({a, b, c}, {b, c, d}):
                if len(tri) == 3:
                    tris.add(tuple(sorted(tri)))
    tris = sorted(tris)
    verts = sorted({v for t in tris for v in t})
    edges = sorted({tuple(sorted(e)) for t in tris for e in combinations(t, 2)})
    return tris, edges, verts


hT = homology(*rect_surface(0))
hK = homology(*rect_surface(1))
say("  grid, no twist   H_* = %s" % str(hT))
say("  grid, with twist H_* = %s" % str(hK))
say("  => %s" % ("DIFFER : the machinery has discriminating power"
                 if hT != hK else
                 "SAME : CONTROL BROKEN, the G1 verdict carries no information"))
say()

say("-" * 74)
say("GATE G4 (search): F2 Betti numbers recomputed here, per orbit")
say("-" * 74)
f2set = {}
for oi, o in enumerate(ORB):
    for s in o:
        b = f2_betti(sorted(s), EDGES, V7)
        f2set.setdefault(b, []).append(oi)
for b, owners in sorted(f2set.items()):
    say("  F2 Betti %-12s members per orbit: %s"
        % (str(b), [owners.count(i) for i in range(len(ORB))]))
say("  distinct F2 readings: %d" % len(f2set))
say()

say("=" * 74)
say("READING")
say("=" * 74)
say("  integral homology classes : %d" % len(classes))
say("  F2 homology classes       : %d" % len(f2set))
say("  orbits                    : %d" % len(ORB))
if len(classes) == len(f2set) == 1:
    say("  => the coefficient ring is NOT the culprit.  Z sees exactly as much")
    say("     as F2 here, namely nothing.  The difference between the orbits")
    say("     does not live in the homology of the chain complex at all.")
else:
    say("  => the coefficient ring DOES matter here; the char-2 reading stands.")

with open("is_char2_the_culprit_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
