# -*- coding: utf-8 -*-
"""
quotient_resolution_axis.py

The (S^2 x S^2)/diagonal-antipodal quotient failed: 96 of 384 codim-1 faces
carried 4 top simplices instead of 2. The reading taken at the time put this
on a freeness ladder -- element-free, action-free, quotient-triangulable --
as a third rung.

Competing reading (V): it is not a third rung on that axis. The constraint
sits on a different axis, resolution, and the failure is the intersection of
the two. The octahedron is built as S^0 * S^0 * S^0 -- three orthogonal
axes, two endpoints each -- and the antipodal map is exactly the simultaneous
flip of all three S^0. The involution is not applied to S^2 from outside; S^2
is built out of it. So the octahedron carries zero slack, and the collision
should already be visible in the FACTOR, one dimension down, before any
product is taken.

The two readings differ in what they predict:

  ladder reading    -- the problem is the quotient operation; a finer
                      triangulation changes nothing in kind.
  resolution reading -- the problem is the octahedron's own minimality;
                      replacing it with a triangulation that has slack
                      (icosahedron: 12 vertices, antipodal-free, quotient
                      is the 6-vertex RP^2 the corpus names as minimal)
                      should make the collisions vanish.

PRE-REGISTERED:
  T1  octahedron / antipodal  is NOT a simplicial complex (3 vertices,
      edges collapse). Failure already present at 2D, in the factor.
  T2  icosahedron / antipodal IS a simplicial complex: 6 vertices, 15
      edges, 10 triangles, chi = 1 -- the minimal RP^2 the corpus cites.
  T3  (octa x octa) / diagonal : 96 bad faces        [already measured]
  T4  (icosa x icosa) / diagonal : if the resolution reading is right this
      is 0 bad faces and the object is a closed 4-manifold. If it is
      nonzero the resolution reading is wrong and the ladder reading
      survives.

The icosahedron is CONSTRUCTED here from (0,+-1,+-phi) and its cyclic
permutations, not recalled from a stored face list.
"""

import sys
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------------- solids

def octahedron():
    verts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    return verts, faces_by_min_distance(verts)


def icosahedron():
    phi = (1 + 5 ** 0.5) / 2
    verts = []
    for a in (1, -1):
        for b in (phi, -phi):
            verts += [(0, a, b), (a, b, 0), (b, 0, a)]
    verts = sorted(set(verts))
    return verts, faces_by_min_distance(verts)


def faces_by_min_distance(verts):
    """edges = pairs at the minimal distance; faces = triangles of edges"""
    def d2(u, v):
        return sum((u[i] - v[i]) ** 2 for i in range(3))
    ds = sorted({round(d2(u, v), 9) for u, v in combinations(verts, 2)})
    e = ds[0]
    idx = {v: i + 1 for i, v in enumerate(verts)}
    edges = {tuple(sorted((idx[u], idx[v])))
             for u, v in combinations(verts, 2) if round(d2(u, v), 9) == e}
    faces = []
    for t in combinations(sorted(idx.values()), 3):
        if all(tuple(sorted(p)) in edges for p in combinations(t, 2)):
            faces.append(t)
    return sorted(faces)


def antipodal_map(verts):
    idx = {v: i + 1 for i, v in enumerate(verts)}
    return {idx[v]: idx[tuple(-x for x in v)] for v in verts}


# ---------------------------------------------------------------- machinery

def simplicial_product(topA, topB):
    top = []
    for sa in topA:
        sa = tuple(sorted(sa))
        for sb in topB:
            sb = tuple(sorted(sb))
            p, q = len(sa) - 1, len(sb) - 1
            for asteps in combinations(range(p + q), p):
                i = j = 0
                path = [(sa[0], sb[0])]
                aset = set(asteps)
                for k in range(p + q):
                    if k in aset:
                        i += 1
                    else:
                        j += 1
                    path.append((sa[i], sb[j]))
                top.append(tuple(path))
    return top


def quotient(top, inv):
    reps = {}
    for s in top:
        for v in s:
            reps[v] = min(v, inv(v))
    out = sorted({tuple(sorted({reps[v] for v in s})) for s in top})
    degenerate = sum(1 for s in top if len({reps[v] for v in s}) != len(s))
    return out, degenerate


def face_report(top, dim):
    """multiplicity census of codim-1 faces"""
    face = {}
    for s in top:
        s = tuple(sorted(s))
        for i in range(len(s)):
            face.setdefault(s[:i] + s[i + 1:], []).append(s)
    mult = {}
    for f, lst in face.items():
        mult[len(lst)] = mult.get(len(lst), 0) + 1
    bad = sum(v for k, v in mult.items() if k != 2)
    return mult, bad, len(face)


def euler(top):
    seen = set()
    cnt = {}
    for s in top:
        s = tuple(sorted(s))
        for k in range(1, len(s) + 1):
            for f in combinations(s, k):
                if f not in seen:
                    seen.add(f)
                    cnt[k - 1] = cnt.get(k - 1, 0) + 1
    return sum((-1) ** d * n for d, n in cnt.items()), cnt


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    print("Pre-registration in the module docstring.")

    ov, of = octahedron()
    iv, iff = icosahedron()
    oa, ia = antipodal_map(ov), antipodal_map(iv)
    print("")
    print("octahedron  : %d vertices, %d faces   (expect 6, 8)" % (len(ov), len(of)))
    print("icosahedron : %d vertices, %d faces   (expect 12, 20)" % (len(iv), len(iff)))

    print("")
    print("=" * 74)
    print("  T1 / T2 :  the factor, one dimension down")
    print("=" * 74)
    for nm, faces, ant in (("octahedron", of, oa), ("icosahedron", iff, ia)):
        q, degen = quotient(faces, lambda v, a=ant: a[v])
        chi, cnt = euler(q)
        mult, bad, nf = face_report(q, 2)
        nv = len({v for s in q for v in s})
        print("  %-12s / antipodal : %2d vertices, %2d triangles, chi = %d"
              % (nm, nv, len(q), chi))
        print("       degenerate simplices : %d   edge multiplicities : %s"
              % (degen, mult))
        print("       simplicial complex   : %s"
              % ("YES" if (degen == 0 and bad == 0) else "*** NO ***"))

    print("")
    print("=" * 74)
    print("  T3 / T4 :  the product, quotiented by the diagonal")
    print("=" * 74)
    for nm, faces, ant in (("octa x octa", of, oa), ("icosa x icosa", iff, ia)):
        prod = simplicial_product(faces, faces)
        q, degen = quotient(prod, lambda uv, a=ant: (a[uv[0]], a[uv[1]]))
        mult, bad, nf = face_report(q, 4)
        chi, cnt = euler(q)
        nv = len({v for s in q for v in s})
        print("  %-14s/ diagonal : %d vertices, %d top simplices, chi = %d"
              % (nm, nv, len(q), chi))
        print("       codim-1 multiplicities : %s" % mult)
        print("       faces with mult != 2   : %d / %d" % (bad, nf))
        print("       closed 4-manifold shape: %s"
              % ("YES" if (degen == 0 and bad == 0) else "*** NO ***"))

    print("")
    print("=" * 74)
    print("VERDICT")
    print("=" * 74)
    print("  T1 decides where the failure lives: if the octahedron quotient")
    print("  already fails at 2D, the product never had a chance and the")
    print("  constraint is the factor's resolution, not the quotient step.")
    print("  T4 decides whether more resolution removes it in kind.")
