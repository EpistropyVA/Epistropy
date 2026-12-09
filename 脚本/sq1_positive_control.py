# -*- coding: utf-8 -*-
"""
sq1_positive_control.py

A detector that never fires and a world with nothing to detect give the same
reading. The companion script sq1_across_2d_objects.py reported Sq^1 = 0 on
every object it tried, including 300 random 2-complexes. Before that reading
is used, the same cup-square code is run on an object whose Sq^1 is known to
be nonzero.

Positive control: the minimal 6-vertex triangulation of RP^2
    10 triangles, 15 edges, 6 vertices, chi = 1, H_1 = Z/2
PRE-REGISTERED: Sq^1 must come out NONZERO here. If it does not, the
detector is broken and every zero it reported is uninformative.

Negative controls alongside, expected zero:
  * 7-vertex Moebius torus (orientable closed surface, H^1 = (Z/2)^2, H^2 = Z/2):
    the informative one -- classes exist and H^2 is nonzero, yet x^2 = w_1 x = 0.
  * octahedron boundary S^2 (H^1 = 0) and the 7-line Fano complex (H^2 = 0):
    vacuous -- Sq^1 : H^1 -> H^2 has nothing to act on or nowhere to land.
    Kept as sanity rows, not counted in the verdict.

Edges are taken from the triangles. Earlier versions used every vertex pair,
which put 3 antipodal edges into the octahedron (E = 15, chi = -1, not S^2);
RP^2_6 is 2-neighbourly and the Fano lines cover every pair, so those two
were unaffected.
"""

from itertools import combinations


def build(nv, tris):
    verts = list(range(1, nv + 1))
    tris = sorted(set(tuple(sorted(t)) for t in tris))
    edges = sorted({tuple(sorted(e)) for t in tris for e in combinations(t, 2)})
    return verts, edges, tris


def f2_rref(rows, ncols):
    basis = []
    for v in rows:
        cur = list(v)
        for b in basis:
            p = next((i for i, x in enumerate(b) if x), None)
            if p is not None and cur[p]:
                cur = [(cur[i] + b[i]) % 2 for i in range(ncols)]
        if any(cur):
            basis.append(cur)
    return basis


def f2_in_span(v, basis, ncols):
    cur = list(v)
    for b in basis:
        p = next((i for i, x in enumerate(b) if x), None)
        if p is not None and cur[p]:
            cur = [(cur[i] + b[i]) % 2 for i in range(ncols)]
    return not any(cur)


def f2_kernel(M, rows, cols):
    A = [[x % 2 for x in row] for row in M]
    piv = {}
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(rows):
            if i != r and A[i][c]:
                A[i] = [(A[i][j] + A[r][j]) % 2 for j in range(cols)]
        piv[c] = r
        r += 1
    ker = []
    for fc in [c for c in range(cols) if c not in piv]:
        v = [0] * cols
        v[fc] = 1
        for c, rr in piv.items():
            v[c] = A[rr][fc] % 2
        ker.append(v)
    return ker


def analyse(nv, tris, label):
    verts, edges, tris = build(nv, tris)
    EIDX = {e: i for i, e in enumerate(edges)}
    VIDX = {v: i for i, v in enumerate(verts)}
    TIDX = {t: i for i, t in enumerate(tris)}
    nV, nE, nT = len(verts), len(edges), len(tris)

    d1 = [[0] * nE for _ in verts]
    for e, j in EIDX.items():
        a, b = e
        d1[VIDX[a]][j] -= 1
        d1[VIDX[b]][j] += 1
    d2 = [[0] * nT for _ in edges]
    for t, j in TIDX.items():
        a, b, c = t
        for s, e in ((1, (b, c)), (-1, (a, c)), (1, (a, b))):
            d2[EIDX[e]][j] += s

    delta0 = [[d1[i][j] % 2 for i in range(nV)] for j in range(nE)]
    delta1 = [[d2[i][j] % 2 for i in range(nE)] for j in range(nT)]

    ker1 = f2_kernel(delta1, nT, nE)
    im0 = f2_rref([[delta0[e][v] for e in range(nE)] for v in range(nV)], nE)
    reps, span = [], [b[:] for b in im0]
    for k in ker1:
        if not f2_in_span(k, span, nE):
            reps.append(k)
            span = f2_rref(span + [k], nE)
    im1 = f2_rref([[delta1[t][e] for t in range(nT)] for e in range(nE)], nT)

    def cup_sq(x):
        out = [0] * nT
        for t, j in TIDX.items():
            v0, v1, v2 = t
            out[j] = (x[EIDX[(v0, v1)]] * x[EIDX[(v1, v2)]]) % 2
        return out

    n = len(reps)
    nz = 0
    for mask in range(1, 2 ** n):
        x = [0] * nE
        for i in range(n):
            if (mask >> i) & 1:
                x = [(x[j] + reps[i][j]) % 2 for j in range(nE)]
        if not f2_in_span(cup_sq(x), im1, nT):
            nz += 1
    print("  %-22s V=%d E=%d F=%d  chi=%+d  dimH^1=%d dimH^2=%d  "
          "Sq^1 nonzero on %d of %d classes"
          % (label, nV, nE, nT, nV - nE + nT, n, nT - len(im1),
             nz, 2 ** n - 1))
    return nz > 0


RP2_6 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]

OCTA = [(1, 3, 5), (1, 5, 4), (1, 4, 6), (1, 6, 3),
        (2, 3, 5), (2, 5, 4), (2, 4, 6), (2, 6, 3)]


def torus7():
    """Moebius 7-vertex torus: {i, i+1, i+3} and {i, i+2, i+3} mod 7 (vertices 1..7)."""
    T = []
    for i in range(7):
        T.append(tuple(sorted(((i) % 7 + 1, (i + 1) % 7 + 1, (i + 3) % 7 + 1))))
        T.append(tuple(sorted(((i) % 7 + 1, (i + 2) % 7 + 1, (i + 3) % 7 + 1))))
    return T


def fano():
    L = []
    for a in range(1, 8):
        for b in range(a + 1, 8):
            c = a ^ b
            if c > b:
                L.append((a, b, c))
    return L


def main():
    print(__doc__)
    print("=" * 74)
    print("POSITIVE CONTROL (must fire)")
    print("=" * 74)
    pos = analyse(6, RP2_6, "RP^2, 6 vertices")
    print("")
    print("=" * 74)
    print("NEGATIVE CONTROLS (must not fire)")
    print("=" * 74)
    n0 = analyse(7, torus7(), "torus, 7 vertices")
    print("  -- vacuous rows (no class, or no H^2 to land in):")
    n1 = analyse(6, OCTA, "S^2 octahedron")
    n2 = analyse(7, fano(), "Fano, 7 vertices")
    print("")
    print("=" * 74)
    print("VERDICT")
    print("=" * 74)
    print("  positive control fired : %s" % pos)
    print("  informative negative control (torus) quiet: %s" % (not n0))
    print("  vacuous rows quiet (sanity): %s" % (not n1 and not n2))
    if pos and not n0:
        print("  => the detector works. Zeros reported elsewhere are")
        print("     measurements, not silence.")
    elif not pos:
        print("  => THE DETECTOR IS BROKEN. Every zero it reported is")
        print("     uninformative and must be withdrawn until fixed.")


if __name__ == "__main__":
    main()
