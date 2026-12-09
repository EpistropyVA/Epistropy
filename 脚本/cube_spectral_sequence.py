"""
Spectral sequence of the nilpotent-flag filtration on the cube, plus two
supporting counts (axis cost of the skeletal degree, and block splitting
against ambient dimension).

Why this file exists
--------------------
cube_flag_vs_skeleton.py established that for a symmetry g of the cube,
N = g - id commutes with d, hence F^s := im N^s is a filtration of the chain
complex by SUBCOMPLEXES. A filtration by subcomplexes has a spectral sequence.
This file computes it, over F2, to the point of degeneration.

Indexing (decreasing filtration, d lowers homological degree):
    F^0 = C_* superset F^1 superset ... superset F^k = 0
    Z_r^{s,n} = { x in F^s cap C_n : d x in F^{s+r} cap C_{n-1} }
    convention  Z_{-1}^{s,n} = F^s cap C_n
    E_r^{s,n} = Z_r^{s,n} / ( Z_{r-1}^{s+1,n} + d Z_{r-1}^{s-r+1,n+1} )

Self-check (falsification arm)
------------------------------
If the implementation is correct the sequence must converge to the homology:
    sum over s of dim E_inf^{s,n}  ==  dim H_n(C_*; F2)   for every n.
The solid cube is contractible, so the target is H_0 = 1 and H_n = 0 otherwise.
A mismatch means the code is wrong, and is reported as FAIL rather than
explained away.

Scope
-----
* F2 coefficients. Solid cube only. One filtration only (the one induced by a
  single group element).
* Nothing here concerns transcendence or interfaces.
"""

OUT = []


def emit(s=""):
    OUT.append(str(s))


# ------------------------------------------------------------------ F2 subspaces
# a vector is an int (bitmask over a basis); a subspace is a list of pivot-reduced ints

def reduce_vec(v, basis):
    cur = v
    for b in basis:
        if b == 0:
            continue
        hb = b.bit_length() - 1
        if (cur >> hb) & 1:
            cur ^= b
    return cur


def span(vectors):
    basis = []
    for v in vectors:
        cur = reduce_vec(v, basis)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return basis


def subspace_sum(a, b):
    return span(list(a) + list(b))


def kernel_of_map(vectors, apply_fn, target_basis):
    """vectors: list of spanning vectors v_j of a subspace U.
    apply_fn: linear map. target_basis: subspace W of the codomain.
    returns a spanning set of { x in U : apply_fn(x) in W }, expressed as vectors."""
    pivots = []   # list of (value, combo_vector)
    kernel = []
    for v in vectors:
        cur = reduce_vec(apply_fn(v), target_basis)
        combo = v
        for pv, pc in pivots:
            hb = pv.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= pv
                combo ^= pc
        if cur == 0:
            if combo:
                kernel.append(combo)
        else:
            pivots.append((cur, combo))
            pivots.sort(key=lambda t: -t[0])
    return span(kernel)


# ------------------------------------------------------------------ cube
def build_cube():
    verts = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    vidx = {v: i for i, v in enumerate(verts)}
    es = set()
    for v in verts:
        for d in range(3):
            if v[d] == 0:
                w = list(v)
                w[d] = 1
                es.add(tuple(sorted((vidx[v], vidx[tuple(w)]))))
    edges = sorted(es)
    eidx = {e: i for i, e in enumerate(edges)}
    faces = []
    for d in range(3):
        for val in (0, 1):
            fv = tuple(sorted(vidx[v] for v in verts if v[d] == val))
            fe = tuple(sorted(eidx[e] for e in edges
                              if verts[e[0]][d] == val and verts[e[1]][d] == val))
            faces.append((fv, fe))
    return verts, vidx, edges, eidx, faces


def make_d(verts, edges, faces):
    """d[n] : C_n -> C_{n-1}, as a python function on int vectors."""
    def d1(v):
        out = 0
        for j, (a, b) in enumerate(edges):
            if (v >> j) & 1:
                out ^= (1 << a) ^ (1 << b)
        return out

    def d2(v):
        out = 0
        for j, (fv, fe) in enumerate(faces):
            if (v >> j) & 1:
                for e in fe:
                    out ^= (1 << e)
        return out

    def d3(v):
        out = 0
        if v & 1:
            for j in range(6):
                out ^= (1 << j)
        return out

    return {1: d1, 2: d2, 3: d3}


def perm_apply(perm, v, n):
    out = 0
    for i in range(n):
        if (v >> i) & 1:
            out ^= (1 << perm[i])
    return out


def main():
    emit("cube_spectral_sequence.py -- measured output")
    emit("")
    verts, vidx, edges, eidx, faces = build_cube()
    dmap = make_d(verts, edges, faces)
    dims = {0: 8, 1: 12, 2: 6, 3: 1}

    # ---------------------------------------------------------------- section 1
    emit("=" * 74)
    emit("SECTION 1 -- what the skeletal degree costs, counted in axes")
    emit("=" * 74)
    emit("A p-cell of the n-cube is: choose p coordinates to be FREE (an interval),")
    emit("fix the remaining n-p to 0 or 1. So the count is C(n,p) * 2^(n-p).")
    emit("")
    emit("%-4s %-28s %s" % ("n", "cell counts by degree", "check: sum = 3^n"))
    emit("-" * 66)
    from math import comb
    for n in range(1, 7):
        counts = [comb(n, p) * 2 ** (n - p) for p in range(n + 1)]
        emit("%-4d %-28s %d  (3^%d = %d)  %s"
             % (n, str(counts), sum(counts), n, 3 ** n,
                "ok" if sum(counts) == 3 ** n else "MISMATCH"))
    emit("")
    emit("Reading: the homological degree p is exactly the number of axes spent.")
    emit("  Each unspent axis still carries a 2-element choice (an S^0), which is")
    emit("  where the factor 2^(n-p) comes from. The total 3^n is the count of")
    emit("  'per axis: 0, 1, or free'.")
    emit("  So the skeletal degree is a COUNT OF AXES, not a depth along one axis.")
    emit("")

    # ---------------------------------------------------------------- section 2
    emit("=" * 74)
    emit("SECTION 2 -- does the flag depth live on one axis, and does the ambient")
    emit("             dimension split the blocks?")
    emit("=" * 74)
    emit("Same rotation of the (x,y) plane, embedded in squares/cubes of growing")
    emit("dimension: the extra axes are untouched by the rotation.")
    emit("")

    def flag_of(nax, gfun):
        """returns per-degree (k, jordan type) for the n-cube under gfun"""
        cells = {}
        allv = [tuple((i >> b) & 1 for b in range(nax)) for i in range(2 ** nax)]
        # cell = (free_set, fixed_values_dict) encoded canonically
        for p in range(nax + 1):
            lst = []
            for mask in range(2 ** nax):
                if bin(mask).count("1") != p:
                    continue
                for base in allv:
                    key = tuple(-1 if (mask >> b) & 1 else base[b] for b in range(nax))
                    if key not in lst:
                        lst.append(key)
            cells[p] = lst
        out = {}
        for p in range(nax + 1):
            idx = {c: i for i, c in enumerate(cells[p])}
            perm = []
            for c in cells[p]:
                img = gfun(c)
                perm.append(idx[img])
            m = len(cells[p])
            # N = g - id acting on the cell basis; compute rank of N^j
            def applyN(v):
                return perm_apply(perm, v, m) ^ v
            ranks = []
            cur = [1 << i for i in range(m)]
            for _ in range(m + 2):
                ranks.append(len(span(cur)))
                cur = [applyN(x) for x in cur]
                if all(x == 0 for x in cur):
                    ranks.append(0)
                    break
            k = len(ranks) - 1
            counts = [ranks[j - 1] - ranks[j] for j in range(1, len(ranks))]
            sizes = []
            for j in range(len(counts)):
                nxt = counts[j + 1] if j + 1 < len(counts) else 0
                sizes.extend([j + 1] * (counts[j] - nxt))
            out[p] = (k, tuple(sorted(sizes, reverse=True)), ranks)
        return out

    def rot_xy(c):
        # (x,y,...) -> (y, 1-x, ...) with -1 meaning 'free', which is preserved
        x, y = c[0], c[1]
        nx = y
        ny = -1 if x == -1 else 1 - x
        return (nx, ny) + tuple(c[2:])

    emit("%-6s %-8s %-8s %-18s %s" % ("ambient", "degree", "nilp k", "Jordan type", "dim"))
    emit("-" * 62)
    for nax in (2, 3, 4):
        fl = flag_of(nax, rot_xy)
        for p in sorted(fl):
            k, jt, ranks = fl[p]
            emit("%-6d %-8d %-8d %-18s %d" % (nax, p, k, str(jt), ranks[0]))
        emit("")
    emit("Reading: the rotation touches two axes only. The flag DEPTH k stays the")
    emit("  same as the ambient dimension grows; what grows is the NUMBER of blocks.")
    emit("  Untouched axes multiply the blocks, they do not deepen the flag.")
    emit("  => depth is a property of the axes the operator acts on; block count is")
    emit("     a property of the ambient. The 'splitting by background' is countable")
    emit("     and it is a splitting into MORE blocks of the SAME size.")
    emit("")

    # ---------------------------------------------------------------- section 3
    emit("=" * 74)
    emit("SECTION 3 -- the spectral sequence of the flag filtration (solid cube)")
    emit("=" * 74)

    def gmap(v):
        return (v[1], 1 - v[0], v[2])

    pv = [vidx[gmap(v)] for v in verts]
    pe = [eidx[tuple(sorted((pv[a], pv[b])))] for (a, b) in edges]
    fkey = {f[0]: i for i, f in enumerate(faces)}
    pf = [fkey[tuple(sorted(pv[v] for v in fv))] for (fv, fe) in faces]
    perms = {0: pv, 1: pe, 2: pf, 3: [0]}

    def N(n, v):
        return perm_apply(perms[n], v, dims[n]) ^ v

    # F^s in each degree
    K = 5
    F = {}
    for n in dims:
        cur = [1 << i for i in range(dims[n])]
        for s in range(K + 1):
            F[(s, n)] = span(cur)
            cur = [N(n, x) for x in cur]
    emit("filtration dims  F^s cap C_n   (rows s = 0..%d, cols n = 0..3)" % K)
    emit("  %-4s %s" % ("s", "  ".join("n=%d" % n for n in range(4))))
    for s in range(K + 1):
        emit("  %-4d %s" % (s, "  ".join("%3d" % len(F[(s, n)]) for n in range(4))))
    emit("")

    def dd(n, v):
        if n == 0:
            return 0
        return dmap[n](v)

    def Fb(s, n):
        if n < 0 or n > 3:
            return []
        s = max(s, 0)
        if s > K:
            return []
        return F[(s, n)]

    def Zr(r, s, n):
        """{ x in F^s cap C_n : d x in F^{s+r} cap C_{n-1} }"""
        if n < 0 or n > 3:
            return []
        base = Fb(s, n)
        if not base:
            return []
        if r < 0:
            return base
        return kernel_of_map(base, lambda x: dd(n, x), Fb(s + r, n - 1))

    emit("E_r pages: dim E_r^{s,n}. Blank = 0.")
    emit("")
    conv = None
    for r in range(0, 5):
        emit("  --- page r = %d ---" % r)
        emit("  %-4s %s" % ("s", "  ".join("n=%d" % n for n in range(4))))
        totals = {n: 0 for n in range(4)}
        for s in range(0, K + 1):
            row = []
            for n in range(4):
                num = Zr(r, s, n)
                den1 = Zr(r - 1, s + 1, n)
                den2raw = Zr(r - 1, s - r + 1, n + 1)
                den2 = span([dd(n + 1, x) for x in den2raw]) if den2raw else []
                den = subspace_sum(den1, den2)
                # dim(num / (num cap den)) = dim num - dim(num cap den)
                #                          = dim(num + den) - dim den
                dim = len(subspace_sum(num, den)) - len(den)
                totals[n] += dim
                row.append("%3d" % dim if dim else "  .")
            emit("  %-4d %s" % (s, "  ".join(row)))
        emit("  tot  %s" % "  ".join("%3d" % totals[n] for n in range(4)))
        conv = totals
        emit("")

    emit("  target homology of the SOLID cube over F2: H0=1, H1=0, H2=0, H3=0")
    ok = (conv[0] == 1 and conv[1] == 0 and conv[2] == 0 and conv[3] == 0)
    emit("  convergence check on last page computed: %s"
         % ("PASS" if ok else "FAIL -- implementation is wrong, not the theory"))
    emit("")
    emit("  Any page r >= 2 whose totals differ from page r-1 means a nonzero d_r")
    emit("  actually fired. Compare the 'tot' rows above.")
    emit("")
    emit("=" * 74)
    emit("NOT COMPUTED HERE")
    emit("=" * 74)
    emit("* the differentials themselves as maps; only the page dimensions.")
    emit("* any filtration other than the one induced by this single rotation.")
    emit("* anything about transcendence.")

    text = "\n".join(OUT) + "\n"
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
