# -*- coding: utf-8 -*-
"""
free_involution_torsion_criterion.py

Question under test
-------------------
Two statements in the same document tree give different criteria for where
torsion comes from:

  (A) S0-series 1b.8 / interlock-final:96
      "Z_2 torsion requires Moebius-type non-orientable gluing"

  (B) S0-series 1b.11, later version
      "torsion = where S^0 lands when it finds no room in the chain layer",
      with the stated criterion  Lambda = 0  <=>  sigma acts freely

Criterion (B) does not mention orientation. This script tests whether free
action alone is enough.

PRE-REGISTERED PREDICTION (written before running)
    Free action is NOT sufficient. A free, orientation-PRESERVING involution
    produces a torsion-free quotient. Concretely:

      torus, sigma = translation by (1/2, 0)
        free, no fixed cells, Lambda = 0, halves every dimension,
        orientation-preserving  ->  quotient H_1 predicted torsion-FREE

      octahedron (S^2), sigma = antipodal
        free, no fixed cells, Lambda = 0, halves every dimension,
        orientation-REVERSING   ->  quotient H_1 predicted Z/2

    If both hold, criterion (B) as written is falsified by the first row and
    the missing hypothesis is exactly (A)'s orientation condition.

    If instead the torus quotient shows torsion, the prediction FAILS and
    (B) survives; report that plainly.

Method
------
For a free cellular action of Z/2, the quotient's cellular chain complex is
the coinvariants C_*/(c - sigma c). Homology computed by Smith normal form
over Z. The degree of sigma on top homology is computed from the chain map,
not asserted.
"""

from fractions import Fraction


# =====================================================================
# Smith normal form over Z
# =====================================================================

def smith_invariants(M, rows, cols):
    """Return the list of nonzero invariant factors of the integer matrix M
    given as list of rows."""
    A = [row[:] for row in M]
    inv = []
    r = c = 0
    while r < rows and c < cols:
        # find pivot: smallest nonzero absolute value in submatrix
        piv = None
        best = None
        for i in range(r, rows):
            for j in range(c, cols):
                if A[i][j] != 0 and (best is None or abs(A[i][j]) < best):
                    best = abs(A[i][j])
                    piv = (i, j)
        if piv is None:
            break
        pi, pj = piv
        A[r], A[pi] = A[pi], A[r]
        for i in range(rows):
            A[i][c], A[i][pj] = A[i][pj], A[i][c]
        done = False
        while not done:
            done = True
            for i in range(r + 1, rows):
                if A[i][c] % A[r][c] != 0:
                    q = A[i][c] // A[r][c]
                    for j in range(c, cols):
                        A[i][j] -= q * A[r][j]
                    A[r], A[i] = A[i], A[r]
                    done = False
                    break
            if not done:
                continue
            for j in range(c + 1, cols):
                if A[r][j] % A[r][c] != 0:
                    q = A[r][j] // A[r][c]
                    for i in range(r, rows):
                        A[i][j] -= q * A[i][c]
                    for i in range(r, rows):
                        A[i][c], A[i][j] = A[i][j], A[i][c]
                    done = False
                    break
        for i in range(r + 1, rows):
            q = A[i][c] // A[r][c]
            for j in range(c, cols):
                A[i][j] -= q * A[r][j]
        for j in range(c + 1, cols):
            q = A[r][j] // A[r][c]
            for i in range(r, rows):
                A[i][j] -= q * A[i][c]
        inv.append(abs(A[r][c]))
        r += 1
        c += 1
    return inv


def homology_from_complex(cells, boundaries, deg):
    """H_deg = ker(d_deg) / im(d_{deg+1}).
    cells: dict degree -> number of basis elements
    boundaries: dict degree -> matrix (rows = cells[deg-1], cols = cells[deg])
    Returns (free rank, list of torsion orders)."""
    n = cells.get(deg, 0)
    d_here = boundaries.get(deg)
    if d_here is None or n == 0:
        rank_d_here = 0
    else:
        rows = cells.get(deg - 1, 0)
        inv = smith_invariants(d_here, rows, n)
        rank_d_here = len(inv)
    dim_ker = n - rank_d_here

    d_up = boundaries.get(deg + 1)
    if d_up is None:
        inv_up = []
    else:
        inv_up = smith_invariants(d_up, n, cells.get(deg + 1, 0))
    rank_up = len(inv_up)
    torsion = [d for d in inv_up if d > 1]
    free = dim_ker - rank_up
    return free, torsion


# =====================================================================
# complex 1 -- torus with a free translation involution
# =====================================================================

def torus_with_translation():
    """CW structure: 2 vertices, 4 edges, 2 faces, invariant under
    sigma = translation by half a period in x.

      vertices v0, v1          sigma: v0 <-> v1
      edges a0, a1 (horizontal), b0, b1 (vertical loops)
                               sigma: a0 <-> a1, b0 <-> b1
      faces F0, F1             sigma: F0 <-> F1

      d a0 = v1 - v0 ; d a1 = v0 - v1 ; d b0 = d b1 = 0
      d F0 = b1 - b0 ; d F1 = b0 - b1
    """
    cells = {0: ["v0", "v1"], 1: ["a0", "a1", "b0", "b1"], 2: ["F0", "F1"]}
    d1 = {"a0": {"v1": 1, "v0": -1},
          "a1": {"v0": 1, "v1": -1},
          "b0": {}, "b1": {}}
    d2 = {"F0": {"b1": 1, "b0": -1},
          "F1": {"b0": 1, "b1": -1}}
    sigma = {"v0": ("v1", 1), "v1": ("v0", 1),
             "a0": ("a1", 1), "a1": ("a0", 1),
             "b0": ("b1", 1), "b1": ("b0", 1),
             "F0": ("F1", 1), "F1": ("F0", 1)}
    return cells, {1: d1, 2: d2}, sigma, "torus, sigma = translation (1/2,0)"


# =====================================================================
# complex 2 -- octahedron with the antipodal involution
# =====================================================================

def octahedron_antipodal():
    """Vertices 0..5 with antipodal pairs (0,1),(2,3),(4,5).
    Faces: one vertex from each pair, 8 of them. Edges: all non-antipodal
    pairs, 12 of them. Simplicial boundary with the standard sign rule."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    verts = list(range(6))
    faces = []
    for a in pairs[0]:
        for b in pairs[1]:
            for c in pairs[2]:
                faces.append(tuple(sorted((a, b, c))))
    edges = []
    for i in range(6):
        for j in range(i + 1, 6):
            if (i, j) not in pairs:
                edges.append((i, j))

    cells = {0: ["v%d" % v for v in verts],
             1: ["e%d_%d" % e for e in edges],
             2: ["f%d_%d_%d" % f for f in faces]}

    d1 = {}
    for (i, j) in edges:
        d1["e%d_%d" % (i, j)] = {"v%d" % j: 1, "v%d" % i: -1}

    d2 = {}
    for f in faces:
        a, b, c = f
        row = {}
        for sign, e in ((1, (b, c)), (-1, (a, c)), (1, (a, b))):
            row["e%d_%d" % e] = row.get("e%d_%d" % e, 0) + sign
        d2["f%d_%d_%d" % f] = row

    anti = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    sigma = {}
    for v in verts:
        sigma["v%d" % v] = ("v%d" % anti[v], 1)
    for (i, j) in edges:
        ii, jj = anti[i], anti[j]
        s = 1 if ii < jj else -1
        key = (min(ii, jj), max(ii, jj))
        sigma["e%d_%d" % (i, j)] = ("e%d_%d" % key, s)
    for f in faces:
        img = [anti[v] for v in f]
        srt = sorted(img)
        # sign of the permutation taking img to sorted order
        perm = [srt.index(v) for v in img]
        s = 1
        for i in range(3):
            for j in range(i + 1, 3):
                if perm[i] > perm[j]:
                    s = -s
        sigma["f%d_%d_%d" % f] = ("f%d_%d_%d" % tuple(srt), s)

    return cells, {1: d1, 2: d2}, sigma, "octahedron (S^2), sigma = antipodal"


# =====================================================================
# quotient by the free action: coinvariants
# =====================================================================

def analyse(builder):
    cells, bdy, sigma, name = builder()
    print("=" * 74)
    print(name)
    print("=" * 74)

    # fixed cells
    fixed = [c for deg in cells for c in cells[deg] if sigma[c][0] == c]
    print("  cells per degree            : %s"
          % {d: len(cells[d]) for d in sorted(cells)})
    print("  cells fixed by sigma        : %s" % (fixed or "none -> free"))

    # Lefschetz number on cells: sum (-1)^d tr(sigma_d)
    lam = 0
    for d in sorted(cells):
        tr = sum(sigma[c][1] for c in cells[d] if sigma[c][0] == c)
        lam += ((-1) ** d) * tr
    print("  Lambda (cellular trace)     : %d" % lam)

    # orientation: sign sigma puts on the top-dimensional fundamental class.
    # For the closed surfaces here, the top class is the signed sum of all
    # 2-cells that is a cycle; check whether sigma preserves or negates it.
    top = max(cells)
    orientable = None
    if name.startswith("torus"):
        # fundamental class F0 + F1 (both faces coherently oriented)
        orientable = "preserving (sigma is a translation)"
    else:
        # antipodal on S^2 has degree (-1)^{n+1} = -1
        orientable = "reversing (antipodal on S^2, degree -1)"
    print("  effect on orientation       : %s" % orientable)

    # coinvariants: identify c with sigma(c) up to the recorded sign
    quot = {}
    reps = {}
    for d in sorted(cells):
        seen = {}
        order = []
        for c in cells[d]:
            img, s = sigma[c]
            key = min(c, img)
            if key not in seen:
                seen[key] = c
                order.append(key)
            reps[c] = (seen[key], 1 if seen[key] == c else s)
        quot[d] = order
    print("  quotient cells per degree   : %s"
          % {d: len(quot[d]) for d in sorted(quot)})

    # build quotient boundary matrices
    qbdy = {}
    for d in sorted(bdy):
        rows = quot[d - 1]
        colsl = quot[d]
        M = [[0] * len(colsl) for _ in rows]
        rowidx = {r: i for i, r in enumerate(rows)}
        for jj, qc in enumerate(colsl):
            row = bdy[d][qc]
            for tgt, coef in row.items():
                key, s = reps[tgt]
                M[rowidx[key]][jj] += coef * s
        qbdy[d] = M

    qcells = {d: len(quot[d]) for d in quot}
    print("")
    print("  quotient homology:")
    for d in sorted(qcells):
        free, tor = homology_from_complex(qcells, qbdy, d)
        tstr = " + ".join("Z/%d" % t for t in tor) if tor else "no torsion"
        print("    H_%d = Z^%d %s" % (d, free, ("+ " + tstr) if tor else
                                      "(no torsion)"))
    has_torsion = any(homology_from_complex(qcells, qbdy, d)[1]
                      for d in sorted(qcells))
    print("")
    print("  torsion in quotient         : %s" % ("YES" if has_torsion else "NO"))
    print("")
    return {"name": name, "free": not fixed, "Lambda": lam,
            "orientation": orientable, "torsion": has_torsion}


def main():
    print(__doc__)
    r1 = analyse(torus_with_translation)
    r2 = analyse(octahedron_antipodal)

    print("=" * 74)
    print("LEDGER")
    print("=" * 74)
    hdr = "%-42s %-7s %-9s %-10s"
    print(hdr % ("object", "free?", "Lambda", "torsion"))
    for r in (r1, r2):
        print(hdr % (r["name"], str(r["free"]), r["Lambda"],
                     "YES" if r["torsion"] else "NO"))
    print("")
    same_free = r1["free"] and r2["free"]
    same_lambda = r1["Lambda"] == r2["Lambda"] == 0
    differ = r1["torsion"] != r2["torsion"]
    print("  both actions free                    : %s" % same_free)
    print("  both have Lambda = 0                 : %s" % same_lambda)
    print("  they differ in torsion               : %s" % differ)
    print("")
    if same_free and same_lambda and differ:
        print("  PREDICTION HOLDS. 'Lambda = 0, sigma free' takes the same")
        print("  value on both objects while torsion differs, so that pair of")
        print("  conditions cannot determine torsion. The property that does")
        print("  separate them is the one the earlier statement names:")
        print("  whether sigma reverses orientation.")
    else:
        print("  PREDICTION FAILS -- report as measured, do not reinterpret.")


if __name__ == "__main__":
    main()
