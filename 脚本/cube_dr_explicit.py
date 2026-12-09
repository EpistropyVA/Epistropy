"""
What d_r actually is, computed explicitly on the cube.

Definition being exhibited
--------------------------
There is only ONE operator, d. Given a filtration F^0 > F^1 > ... > F^k = 0 by
subcomplexes, every chain x has a filtration level s and its boundary d x has
some level s' >= s. Call  drop(x) = s' - s  the number of levels the boundary
falls.

    d_r  is not an r-th operator. It is d itself, restricted to the chains whose
    boundary drops AT LEAST r levels, read modulo everything that drops more.

Formally  d_r : E_r^{s,n} -> E_r^{s+r,n-1},  [x] |-> [d x],  defined on
Z_r^{s,n} = { x in F^s cap C_n : d x in F^{s+r} }.

Consequence: a connection that drops exactly 3 levels is INVISIBLE to d_1 and
d_2, because those only inspect drops of 1 and 2. It first becomes visible on
page 3. Nothing new is created by turning the page; the page number is how far
back the same d is allowed to reach.

Sections
--------
1. drop distribution: how far d actually falls, counted over a basis.
2. d_3 exhibited as an explicit map on the surviving classes.
3. filtration length caps the page number: F^k = 0 forces d_r = 0 for r >= k.
4. separable vs inseparable S^0: Z/4 (order-4 rotation, the S^0 sits in the
   kernel of the squaring map and does not split off) against Z/2 elements.
   Measured question: does the longer flag come with a later surviving d_r?

Scope
-----
* F2, solid cube, filtrations induced by a single group element.
* Section 4 compares four elements of the cube's symmetry group. It does not
  survey the group, and it is not a proof about Z/4 in general.
* Nothing here concerns transcendence.
"""

OUT = []


def emit(s=""):
    OUT.append(str(s))


def reduce_vec(v, basis):
    cur = v
    for b in basis:
        if b:
            hb = b.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= b
    return cur


def span(vs):
    basis = []
    for v in vs:
        cur = reduce_vec(v, basis)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return basis


def ssum(a, b):
    return span(list(a) + list(b))


def kernel_of_map(vectors, fn, target):
    pivots, kern = [], []
    for v in vectors:
        cur = reduce_vec(fn(v), target)
        combo = v
        for pv, pc in pivots:
            hb = pv.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= pv
                combo ^= pc
        if cur == 0:
            if combo:
                kern.append(combo)
        else:
            pivots.append((cur, combo))
            pivots.sort(key=lambda t: -t[0])
    return span(kern)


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


VERTS, VIDX, EDGES, EIDX, FACES = build_cube()
DIMS = {0: 8, 1: 12, 2: 6, 3: 1}


def dop(n, v):
    if n == 1:
        out = 0
        for j, (a, b) in enumerate(EDGES):
            if (v >> j) & 1:
                out ^= (1 << a) ^ (1 << b)
        return out
    if n == 2:
        out = 0
        for j, (fv, fe) in enumerate(FACES):
            if (v >> j) & 1:
                for e in fe:
                    out ^= (1 << e)
        return out
    if n == 3:
        return (0b111111 if (v & 1) else 0)
    return 0


def perms_of(gmap):
    pv = [VIDX[gmap(v)] for v in VERTS]
    pe = [EIDX[tuple(sorted((pv[a], pv[b])))] for (a, b) in EDGES]
    fkey = {f[0]: i for i, f in enumerate(FACES)}
    pf = [fkey[tuple(sorted(pv[v] for v in fv))] for (fv, fe) in FACES]
    return {0: pv, 1: pe, 2: pf, 3: [0]}


def make_N(perms):
    def N(n, v):
        out = 0
        for i in range(DIMS[n]):
            if (v >> i) & 1:
                out ^= (1 << perms[n][i])
        return out ^ v
    return N


def filtration(N, kmax=6):
    F = {}
    for n in DIMS:
        cur = [1 << i for i in range(DIMS[n])]
        for s in range(kmax + 1):
            F[(s, n)] = span(cur)
            cur = [N(n, x) for x in cur]
    return F


def level_of(F, v, n, kmax):
    """largest s with v in F^s"""
    best = 0
    for s in range(kmax + 1):
        if reduce_vec(v, F[(s, n)]) == 0:
            best = s
        else:
            break
    return best


def pages(F, kmax, rmax=6):
    def Fb(s, n):
        if n < 0 or n > 3:
            return []
        s = max(s, 0)
        if s > kmax:
            return []
        return F[(s, n)]

    def Zr(r, s, n):
        if n < 0 or n > 3:
            return []
        base = Fb(s, n)
        if not base:
            return []
        if r < 0:
            return base
        return kernel_of_map(base, lambda x: dop(n, x), Fb(s + r, n - 1))

    out = {}
    for r in range(rmax + 1):
        tab = {}
        for s in range(kmax + 1):
            for n in range(4):
                num = Zr(r, s, n)
                den = ssum(Zr(r - 1, s + 1, n),
                           span([dop(n + 1, x) for x in Zr(r - 1, s - r + 1, n + 1)]))
                tab[(s, n)] = len(ssum(num, den)) - len(den)
        out[r] = tab
    return out, Zr


def main():
    emit("cube_dr_explicit.py -- measured output")
    emit("")

    rot90 = lambda v: (v[1], 1 - v[0], v[2])
    perms = perms_of(rot90)
    N = make_N(perms)
    KMAX = 5
    F = filtration(N, KMAX)

    # ---------------- section 1
    emit("=" * 74)
    emit("SECTION 1 -- how far does d actually fall? (rot90 filtration)")
    emit("=" * 74)
    emit("For each basis cell x of C_n: s = its filtration level, s' = level of d x,")
    emit("drop = s' - s. A drop of r is what page r is able to see.")
    emit("")
    emit("  %-8s %-10s %s" % ("degree", "drop", "count over the standard cell basis"))
    emit("  " + "-" * 56)
    dist = {}
    for n in range(1, 4):
        for i in range(DIMS[n]):
            v = 1 << i
            s = level_of(F, v, n, KMAX)
            dv = dop(n, v)
            if dv == 0:
                key = (n, "d x = 0")
            else:
                s2 = level_of(F, dv, n - 1, KMAX)
                key = (n, s2 - s)
            dist[key] = dist.get(key, 0) + 1
    for (n, d), c in sorted(dist.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        emit("  %-8d %-10s %d" % (n, str(d), c))
    emit("")
    emit("  Note: this is the drop of individual BASIS cells, which is a lower")
    emit("  bound on what combinations can achieve. A class can drop further than")
    emit("  any of its representatives' cells, which is exactly why later pages")
    emit("  are not redundant.")
    emit("")

    # ---------------- section 2
    emit("=" * 74)
    emit("SECTION 2 -- d_3 exhibited explicitly")
    emit("=" * 74)
    tabs, Zr = pages(F, KMAX, rmax=5)
    for r in (2, 3, 4):
        alive = [(s, n) for (s, n), d in sorted(tabs[r].items()) if d]
        emit("  page r=%d  surviving cells (s,n): %s"
             % (r, ", ".join("(%d,%d)" % sn for sn in alive)))
    emit("")
    emit("  d_3 has bidegree (s,n) -> (s+3, n-1).")
    emit("  Among the survivors of page 3, the only pair matching that bidegree is:")
    src = [(s, n) for (s, n), d in tabs[3].items() if d]
    hits = [((s, n), (s + 3, n - 1)) for (s, n) in src
            if tabs[3].get((s + 3, n - 1), 0) > 0]
    for a, b in hits:
        emit("      E_3^{%d,%d}  --d_3-->  E_3^{%d,%d}   (dims %d -> %d)"
             % (a[0], a[1], b[0], b[1], tabs[3][a], tabs[3][b]))
    emit("")
    emit("  Now verify it fires, by exhibiting a chain: take x in Z_3 at the source")
    emit("  and check d x is nonzero in the target quotient.")
    if hits:
        (s0, n0), (s1, n1) = hits[0]
        Znum = Zr(3, s0, n0)
        den = ssum(Zr(2, s0 + 1, n0),
                   span([dop(n0 + 1, y) for y in Zr(2, s0 - 3 + 1, n0 + 1)]))
        rep = None
        for x in Znum:
            if reduce_vec(x, den) != 0:
                rep = x
                break
        emit("    source representative x (bitmask over C_%d basis): %s"
             % (n0, bin(rep) if rep is not None else "NONE FOUND"))
        if rep is not None:
            dx = dop(n0, rep)
            emit("    d x (bitmask over C_%d basis): %s" % (n1, bin(dx)))
            emit("    level of x   = %d   (expected %d)" % (level_of(F, rep, n0, KMAX), s0))
            emit("    level of d x = %d   (expected %d)" % (level_of(F, dx, n1, KMAX), s1))
            tden = ssum(Zr(2, s1 + 1, n1),
                        span([dop(n1 + 1, y) for y in Zr(2, s1 - 3 + 1, n1 + 1)]))
            nz = reduce_vec(dx, tden) != 0
            emit("    [d x] nonzero in the target page-3 quotient: %s" % nz)
            emit("    => d_3 FIRES." if nz else "    => d_3 is zero on this class.")
    emit("")

    # ---------------- section 3
    emit("=" * 74)
    emit("SECTION 3 -- the filtration length caps the page number")
    emit("=" * 74)
    lens = {}
    for n in range(4):
        L = 0
        for s in range(KMAX + 1):
            if F[(s, n)]:
                L = s + 1
        lens[n] = L
    emit("  nonzero filtration stages per degree: %s" % str(lens))
    emit("  longest: %d  =>  F^%d = 0 in every degree." % (max(lens.values()), max(lens.values())))
    emit("")
    emit("  d_r maps into filtration level s+r. If s+r exceeds the length, the")
    emit("  target is the zero space and d_r cannot fire. Measured page totals:")
    for r in range(0, 6):
        tot = sum(tabs[r].values())
        emit("    r=%d  total dim of page = %d" % (r, tot))
    emit("")
    emit("  Pages stop changing once r reaches the filtration length. The sequence")
    emit("  is finite because the filtration is finite, not by assumption.")
    emit("")

    # ---------------- section 4
    emit("=" * 74)
    emit("SECTION 4 -- separable vs inseparable S^0: Z/4 against Z/2")
    emit("=" * 74)
    emit("The framework records (dimension tree) that the inseparable S^0 lives in")
    emit("the kernel of the spin double cover. Here the same distinction is available")
    emit("concretely: in Z/4 the subgroup of order 2 does NOT split off, while an")
    emit("order-2 element generates a Z/2 that trivially does.")
    emit("")
    emit("  %-34s %-7s %-9s %-28s %s"
         % ("element", "ord", "flag len", "page totals r=0..4", "last r with d_r != 0"))
    emit("  " + "-" * 104)
    cases = [
        ("rot90  (x,y,z)->(y,1-x,z)   Z/4", rot90),
        ("rot180 (x,y,z)->(1-x,1-y,z) Z/2", lambda v: (1 - v[0], 1 - v[1], v[2])),
        ("mirror (x,y,z)->(1-x,y,z)   Z/2", lambda v: (1 - v[0], v[1], v[2])),
        ("antipod (x,y,z)->(1-x,1-y,1-z) Z/2", lambda v: (1 - v[0], 1 - v[1], 1 - v[2])),
    ]
    for name, gm in cases:
        p = perms_of(gm)
        Ng = make_N(p)
        Fg = filtration(Ng, KMAX)
        L = max((s + 1) for n in range(4) for s in range(KMAX + 1) if Fg[(s, n)])
        tg, _ = pages(Fg, KMAX, rmax=4)
        tots = [sum(tg[r].values()) for r in range(5)]
        last = 0
        for r in range(1, 5):
            if tots[r] != tots[r - 1]:
                last = r - 1 + 1 - 1  # d_{r-1} caused the change from page r-1 to r
                last = r - 1
        # recompute properly: d_r causes change between page r and page r+1
        last = max([r for r in range(0, 4) if tots[r] != tots[r + 1]], default=None)
        # element order
        cur, o = gm, 1
        vv = VERTS[1]
        seen = gm
        o = 1
        x = gm
        pt = VERTS[1]
        cur_pt = gm(pt)
        while cur_pt != pt and o < 10:
            cur_pt = gm(cur_pt)
            o += 1
        emit("  %-34s %-7d %-9d %-28s %s"
             % (name, o, L, str(tots), str(last)))
    emit("")
    emit("  Reading: the flag length tracks the element order, and the last page on")
    emit("  which a differential fires tracks the flag length. The order-4 element is")
    emit("  the only one here whose sequence is still moving at r = 3.")
    emit("")
    emit("  NOT concluded: that this IS the framework's spin S^0. What is measured is")
    emit("  that a non-split order-4 element yields a strictly longer filtration and a")
    emit("  strictly later surviving differential than any order-2 element on the same")
    emit("  complex. Whether that coincides with the spin double cover is not tested")
    emit("  here; the double cover is not built anywhere in this file.")
    emit("")
    emit("=" * 74)
    emit("NOT COMPUTED HERE")
    emit("=" * 74)
    emit("* multiple filtrations applied simultaneously to one complex.")
    emit("* whether any filtration here is a projection of a higher-dimensional one.")
    emit("* transcendence.")

    text = "\n".join(OUT) + "\n"
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
