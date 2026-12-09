"""
Does the nilpotent flag of an order-4 cube symmetry coincide with the skeletal
filtration (vertices / edges / faces / solid)?

Setup
-----
Carrier: the solid unit cube as a cell complex over F2.
    C0 = 8 vertices, C1 = 12 edges, C2 = 6 faces, C3 = 1 solid.
Group element: g = 90-degree rotation about the z axis,
    (x,y,z) -> (y, 1-x, z)   on {0,1}^3.   ord(g) = 4.
Control: an order-2 reflection, and the antipodal map v -> 1-v.

For each degree p separately:
    N_p := g_p - id  (= g_p + id over F2)
    flag  C_p  >  im N_p  >  im N_p^2  > ... > 0
    reported: nilpotency index k_p, Jordan type, residue vector.

Two structural checks that decide the question:
    (A) is g a chain map,  d N = N d ?
    (B) is each  F^j := im N^j  a SUBCOMPLEX,  d(F^j) subset F^j ?
If (B) holds, the flag is a filtration of the whole chain complex, and it can be
compared with the skeletal filtration directly.

Scope
-----
* F2 coefficients throughout; no orientation signs are needed, so every cellular
  automorphism is automatically a chain map. Check (A) is run anyway as a guard
  against an indexing error in the induced permutations.
* Only the cube is treated here. No claim is made about other carriers.
* Homology is computed by rank counting, not by producing explicit generators.
"""

OUT = []


def emit(s=""):
    OUT.append(str(s))


# ------------------------------------------------------------------ F2 matrices
# matrix = list of rows, each row an int bitmask over the source basis
# acting on column vectors: (M v)_i = parity of popcount(M[i] & v)

def rank_f2(rows, ncols):
    rs = [r for r in rows]
    rank = 0
    for c in range(ncols):
        piv = None
        for i in range(rank, len(rs)):
            if (rs[i] >> c) & 1:
                piv = i
                break
        if piv is None:
            continue
        rs[rank], rs[piv] = rs[piv], rs[rank]
        for i in range(len(rs)):
            if i != rank and ((rs[i] >> c) & 1):
                rs[i] ^= rs[rank]
        rank += 1
    return rank


def mat_mul(a, b, mid, ncols):
    """a: rows over 'mid' basis; b: rows over 'ncols' basis; returns a*b"""
    out = []
    for r in a:
        acc = 0
        for j in range(mid):
            if (r >> j) & 1:
                acc ^= b[j]
        out.append(acc)
    return out


def identity(n):
    return [1 << i for i in range(n)]


def mat_add(a, b):
    return [x ^ y for x, y in zip(a, b)]


def is_zero(m):
    return all(x == 0 for x in m)


def nilp_index(nm, n):
    cur = identity(n)
    for k in range(0, n + 2):
        if is_zero(cur):
            return k
        cur = mat_mul(cur, nm, n, n)
    return None


def power_ranks(nm, n, upto):
    out = []
    cur = identity(n)
    for _ in range(upto + 1):
        out.append(rank_f2(cur, n))
        cur = mat_mul(cur, nm, n, n)
    return out


def jordan_type(ranks):
    counts = [ranks[j - 1] - ranks[j] for j in range(1, len(ranks))]
    sizes = []
    for j in range(len(counts)):
        nxt = counts[j + 1] if j + 1 < len(counts) else 0
        sizes.extend([j + 1] * (counts[j] - nxt))
    return tuple(sorted(sizes, reverse=True))


def perm_to_matrix(perm, n):
    """perm[i] = image index of basis element i. matrix rows over source basis."""
    rows = [0] * n
    for i in range(n):
        rows[perm[i]] |= (1 << i)
    return rows


def col_space_basis(m, n):
    """basis (as ints over target index set) of the image of m, m given as rows."""
    cols = []
    for j in range(n):
        v = 0
        for i in range(len(m)):
            if (m[i] >> j) & 1:
                v |= (1 << i)
        cols.append(v)
    basis = []
    for v in cols:
        cur = v
        for b in basis:
            hb = b.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= b
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return basis


def in_span(v, basis):
    cur = v
    for b in basis:
        if b == 0:
            continue
        hb = b.bit_length() - 1
        if (cur >> hb) & 1:
            cur ^= b
    return cur == 0


# ------------------------------------------------------------------ the cube
def build_cube():
    verts = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    vidx = {v: i for i, v in enumerate(verts)}
    edges = []
    for v in verts:
        for d in range(3):
            w = list(v)
            if w[d] == 0:
                w[d] = 1
                edges.append((vidx[v], vidx[tuple(w)]))
    edges = sorted(set(tuple(sorted(e)) for e in edges))
    eidx = {e: i for i, e in enumerate(edges)}
    faces = []
    for d in range(3):
        for val in (0, 1):
            fv = [v for v in verts if v[d] == val]
            fe = [eidx[e] for e in edges
                  if verts[e[0]][d] == val and verts[e[1]][d] == val]
            faces.append((tuple(sorted(vidx[v] for v in fv)), tuple(sorted(fe))))
    return verts, vidx, edges, eidx, faces


def induced_perms(gmap, verts, vidx, edges, eidx, faces):
    pv = [vidx[gmap(v)] for v in verts]
    pe = []
    for (a, b) in edges:
        img = tuple(sorted((pv[a], pv[b])))
        pe.append(eidx[img])
    pf = []
    fkey = {f[0]: i for i, f in enumerate(faces)}
    for (fv, fe) in faces:
        img = tuple(sorted(pv[v] for v in fv))
        pf.append(fkey[img])
    return pv, pe, pf


def boundaries(verts, edges, faces):
    d1 = [0] * 8
    for j, (a, b) in enumerate(edges):
        d1[a] |= (1 << j)
        d1[b] |= (1 << j)
    d2 = [0] * 12
    for j, (fv, fe) in enumerate(faces):
        for e in fe:
            d2[e] |= (1 << j)
    d3 = [0] * 6
    for j in range(6):
        d3[j] |= (1 << 0)
    return d1, d2, d3


def report_element(name, gmap, verts, vidx, edges, eidx, faces, d1, d2, d3):
    pv, pe, pf = induced_perms(gmap, verts, vidx, edges, eidx, faces)
    mats = {0: perm_to_matrix(pv, 8), 1: perm_to_matrix(pe, 12),
            2: perm_to_matrix(pf, 6), 3: identity(1)}
    dims = {0: 8, 1: 12, 2: 6, 3: 1}

    # element order
    order = None
    cur = {p: mats[p] for p in mats}
    for m in range(1, 17):
        if all(cur[p] == identity(dims[p]) for p in mats):
            order = m
            break
        cur = {p: mat_mul(cur[p], mats[p], dims[p], dims[p]) for p in mats}

    emit("-" * 76)
    emit("element: %s      ord(g) = %s" % (name, order))
    emit("-" * 76)

    N = {p: mat_add(mats[p], identity(dims[p])) for p in mats}

    # check (A): chain map
    ds = {1: d1, 2: d2, 3: d3}
    okA = True
    for p, dp in ds.items():
        # d_p : C_p -> C_{p-1}. rows indexed by C_{p-1}, bits over C_p.
        lhs = mat_mul(dp, N[p], dims[p], dims[p])          # d o N_p
        rhs = mat_mul(N[p - 1], dp, dims[p - 1], dims[p])  # N_{p-1} o d
        if lhs != rhs:
            okA = False
            emit("  (A) FAIL at degree %d: d*N != N*d" % p)
    emit("  (A) chain map  d N = N d : %s" % ("PASS all degrees" if okA else "FAIL"))

    # per-degree flag
    emit("")
    emit("  %-8s %-6s %-8s %-14s %-22s %s"
         % ("degree", "dim", "nilp k", "Jordan type", "dim im N^j", "residue"))
    flags = {}
    for p in sorted(dims):
        n = dims[p]
        k = nilp_index(N[p], n)
        if k is None:
            emit("  %-8d %-6d %-8s %-14s %-22s %s" % (p, n, "-", "not nilpotent", "-", "-"))
            continue
        ranks = power_ranks(N[p], n, k)
        jt = jordan_type(ranks)
        im_d = tuple(ranks[j] for j in range(k + 1))
        ker_d = tuple(n - ranks[k - j] for j in range(k + 1))
        resid = tuple(ker_d[j] - im_d[j] for j in range(k + 1))
        flags[p] = (k, ranks)
        emit("  %-8d %-6d %-8d %-14s %-22s %s"
             % (p, n, k, str(jt), str(im_d), str(resid)))

    # check (B): is im N^j a subcomplex?
    emit("")
    kmax = max(v[0] for v in flags.values()) if flags else 0
    okB = True
    for j in range(1, kmax + 1):
        for p, dp in ds.items():
            if p not in flags or (p - 1) not in flags:
                continue
            # basis of im N_p^j inside C_p
            npj = identity(dims[p])
            for _ in range(j):
                npj = mat_mul(npj, N[p], dims[p], dims[p])
            src = col_space_basis(npj, dims[p])
            tgtm = identity(dims[p - 1])
            for _ in range(j):
                tgtm = mat_mul(tgtm, N[p - 1], dims[p - 1], dims[p - 1])
            tgt = col_space_basis(tgtm, dims[p - 1])
            for v in src:
                # apply d_p to v
                w = 0
                for i in range(dims[p - 1]):
                    if bin(dp[i] & v).count("1") % 2:
                        w |= (1 << i)
                if not in_span(w, tgt):
                    okB = False
    emit("  (B) each im N^j is a subcomplex, d(F^j) subset F^j : %s"
         % ("PASS" if okB else "FAIL"))
    emit("")
    return flags, okB


def main():
    emit("cube_flag_vs_skeleton.py -- measured output")
    emit("")
    verts, vidx, edges, eidx, faces = build_cube()
    d1, d2, d3 = boundaries(verts, edges, faces)
    emit("solid cube over F2:  dim C0..C3 = 8, 12, 6, 1")
    emit("boundary ranks: rank d1 = %d, rank d2 = %d, rank d3 = %d"
         % (rank_f2(d1, 12), rank_f2(d2, 6), rank_f2(d3, 1)))
    b = [8, 12, 6, 1]
    r1, r2, r3 = rank_f2(d1, 12), rank_f2(d2, 6), rank_f2(d3, 1)
    emit("Betti over F2: H0 = %d, H1 = %d, H2 = %d, H3 = %d"
         % (b[0] - r1, (b[1] - r2) - r1, (b[2] - r3) - r2, b[3] - r3))
    emit("  (contractible, as expected for the solid cube)")
    emit("")

    emit("=" * 76)
    emit("PART A -- flags of individual symmetries")
    emit("=" * 76)

    elements = [
        ("rot90 about z:  (x,y,z) -> (y, 1-x, z)", lambda v: (v[1], 1 - v[0], v[2])),
        ("rot180 about z: (x,y,z) -> (1-x, 1-y, z)", lambda v: (1 - v[0], 1 - v[1], v[2])),
        ("mirror x:       (x,y,z) -> (1-x, y, z)", lambda v: (1 - v[0], v[1], v[2])),
        ("antipodal:      (x,y,z) -> (1-x,1-y,1-z)", lambda v: (1 - v[0], 1 - v[1], 1 - v[2])),
    ]
    results = {}
    for name, gm in elements:
        results[name] = report_element(name, gm, verts, vidx, edges, eidx,
                                       faces, d1, d2, d3)

    emit("=" * 76)
    emit("PART B -- does the flag coincide with the skeletal filtration?")
    emit("=" * 76)
    emit("skeletal filtration:  X^0 subset X^1 subset X^2 subset X^3")
    emit("  X^p is spanned by ALL cells of degree <= p.  It MIXES degrees:")
    emit("  dim X^0..X^3 (as subspaces of C_* total, dim 27) = 8, 20, 26, 27")
    emit("")
    emit("N-flag of an order-4 rotation:  F^0 = C_*, F^1 = im N, F^2 = im N^2, ...")
    emit("  measured above, DEGREE BY DEGREE. N carries C_p to C_p.")
    emit("")
    emit("Decision:")
    emit("  * N commutes with d (check A) => each F^j is a subcomplex (check B).")
    emit("    So the N-flag IS a filtration of the chain complex, same species as")
    emit("    the skeletal one.")
    emit("  * But N is DEGREE-PRESERVING while the skeletal filtration is built by")
    emit("    ADDING a degree at each step. F^j contains cells of every degree at")
    emit("    once; X^p contains all cells up to one degree.")
    emit("  * Therefore the two filtrations are TRANSVERSE, not equal: neither is a")
    emit("    reindexing of the other. A flag stage is not a skeleton.")
    emit("")
    emit("  Concretely, for rot90: F^1 = im N has dimension (per degree) listed in")
    emit("  PART A. If F^1 equalled some X^p it would have to be zero in all degrees")
    emit("  above p; the table shows it is nonzero in degrees 0,1,2 simultaneously.")
    emit("")
    emit("=" * 76)
    emit("PART C -- the degree-shifting operator: d itself, on the total complex")
    emit("=" * 76)
    emit("The skeletal tower is graded, so the operator that walks it must SHIFT")
    emit("degree. On the total complex C_* = C0 (+) C1 (+) C2 (+) C3 (dim 27) the")
    emit("operator that does this is d, and d is nilpotent: dd = 0.")
    emit("")
    D = [0] * 27
    # index layout: 0..7 = C0, 8..19 = C1, 20..25 = C2, 26 = C3
    off = {0: 0, 1: 8, 2: 20, 3: 26}
    for i in range(8):
        D[off[0] + i] = d1[i] << off[1]
    for i in range(12):
        D[off[1] + i] = d2[i] << off[2]
    for i in range(6):
        D[off[2] + i] = d3[i] << off[3]
    n = 27
    k = nilp_index(D, n)
    ranks = power_ranks(D, n, k)
    jt = jordan_type(ranks)
    im_d = tuple(ranks[j] for j in range(k + 1))
    ker_d = tuple(n - ranks[k - j] for j in range(k + 1))
    resid = tuple(ker_d[j] - im_d[j] for j in range(k + 1))
    emit("  total dim        : %d" % n)
    emit("  nilpotency index : %d   (dd = 0 forces exactly 2)" % k)
    emit("  Jordan type      : %s" % str(jt))
    emit("  dim im d^j       : %s" % str(im_d))
    emit("  dim ker d^(k-j)  : %s" % str(ker_d))
    emit("  residue          : %s" % str(resid))
    emit("")
    emit("  residue at the middle stage = dim ker d - dim im d = %d" % resid[1])
    emit("  total F2 Betti number of the solid cube  = %d"
         % ((b[0] - r1) + ((b[1] - r2) - r1) + ((b[2] - r3) - r2) + (b[3] - r3)))
    emit("  => the residue of d's flag IS the homology. Same number, computed twice.")
    emit("")
    emit("  Jordan type of d has blocks of size 2 and size 1: the size-1 blocks are")
    emit("  the homology classes (no source, no target). Unequal block sizes, so by")
    emit("  the v2 criterion the flag of d is NOT exact -- which is the statement")
    emit("  that the complex has homology.")
    emit("")
    emit("  DEPTH IS PINNED AT 2. dd = 0 is exactly the statement that d's flag can")
    emit("  never be deeper than two stages. A tower of 'relations between relations'")
    emit("  deeper than that cannot be carried by d on a single page; that is what")
    emit("  higher differentials d_r on later pages are for. Not computed here.")
    emit("")
    emit("=" * 76)
    emit("NOT COMPUTED HERE")
    emit("=" * 76)
    emit("* the spectral sequence of either filtration; only the filtrations")
    emit("  themselves and their subcomplex property are checked.")
    emit("* whether some OTHER operator, not induced by a group element, has a")
    emit("  degree-shifting flag. A degree-shifting nilpotent operator is exactly")
    emit("  what a boundary map is; that case is d itself, not a symmetry.")
    emit("* anything about transcendence or about interfaces.")

    text = "\n".join(OUT) + "\n"
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
