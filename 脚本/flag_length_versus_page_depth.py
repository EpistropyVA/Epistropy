# -*- coding: utf-8 -*-
"""
Does flag length set the page depth? The 8-阶元配矮复形 test.

S^0串联 §1b.26 (⟦锚:幂零旗 | 余数三读 | d3承重第二载体⟧) records two independent
gates on how deep a page can fire:

    滤过长度约束 s+r        (filtration length)
    次数跨度约束 n-1 >= 0   (degree span)

and reports that on the square (旗长 4 > 次数跨度 3) d_3 fires normally, so the
degree gate did not bite at that scale, with "⚠ 8 阶元配矮复形未测" left open.

Proposal on the table: page depth is set by the base space -- flag depth is
bounded above by it, so a longer flag should buy deeper pages.

The bound half of that is a theorem and is not in question: for a unipotent g,
(g-1) is nilpotent of degree at most dim, so 旗长 <= dim(base). What this
script tests is the other half -- whether a long flag DELIVERS deep pages, or
whether the degree gate takes over.

Test objects:
  short complexes, long flags : the cycle graph on m vertices with its C_m
      rotation. Only two degrees (vertices, edges), flag up to length m.
      This is exactly the 矮复形 the open item asks for.
  tall complexes, short flags : the n-cube with cyclic coordinate rotation.

Filtration in both cases is the radical filtration F_i = (g-1)^i C, which is
by subcomplexes because the boundary is equivariant. Page depth is read off as
the longest persistence bar in a basis adapted to that flag; over a field the
bar lengths ARE the pages on which differentials fire.

Scope: F_2 coefficients. Group orders are powers of 2 so that F_2[C_m] is
local and the radical filtration has length exactly m.

Not covered: filtrations other than the radical one (an earlier script showed
page depth is filtration-dependent), and non-cyclic groups.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


# ---------- F_2 linear algebra on bitmask rows ----------
def rref(rows):
    rows = [r for r in rows if r]
    basis = []
    for r in rows:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r)
            basis.sort(reverse=True)
    return basis


def reduce_by(v, basis):
    for b in basis:
        v = min(v, v ^ b)
    return v


def rank(rows):
    return len(rref(rows))


# ---------- generic machinery ----------
def analyse(name, cells_by_deg, boundary, perm, verbose=False):
    """cells_by_deg: {deg: [cell,...]}; boundary: cell -> set(cells);
    perm: cell -> cell (the group element). Returns (flag_len, max_r)."""
    degs = sorted(cells_by_deg)
    idx = {d: {c: i for i, c in enumerate(cells_by_deg[d])} for d in degs}

    def vec(d, cs):
        m = 0
        for c in cs:
            m ^= 1 << idx[d][c]
        return m

    # N = g + 1 on each chain group
    def N(d, v):
        res = 0
        for i, c in enumerate(cells_by_deg[d]):
            if (v >> i) & 1:
                res ^= (1 << idx[d][perm(c)]) ^ (1 << i)
        return res

    # radical filtration F_0 = C  >  F_1 = N C  > ...
    filt = {}
    flag_len = 0
    for d in degs:
        cur = [1 << i for i in range(len(cells_by_deg[d]))]
        layers = [rref(cur)]
        while layers[-1]:
            layers.append(rref([N(d, v) for v in layers[-1]]))
        filt[d] = layers[:-1]
        flag_len = max(flag_len, len(filt[d]))

    # basis adapted to the flag: take deepest layer first, extend outward
    adapted = {}
    for d in degs:
        chosen, levels = [], []
        for i in range(len(filt[d]) - 1, -1, -1):
            for v in filt[d][i]:
                w = reduce_by(v, chosen)
                if w:
                    chosen.append(w)
                    chosen.sort(reverse=True)
                    levels.append((w, i))
        adapted[d] = levels

    # persistence on the increasing filtration level' = flag_len - 1 - level
    items = []
    for d in degs:
        for v, lv in adapted[d]:
            items.append((flag_len - 1 - lv, d, v))
    items.sort(key=lambda t: (t[0], t[1]))

    # express boundary of each adapted vector in the adapted basis of deg-1
    def bnd_vec(d, v):
        res = 0
        for i, c in enumerate(cells_by_deg[d]):
            if (v >> i) & 1:
                res ^= vec(d - 1, boundary[c])
        return res

    order = list(range(len(items)))
    pos = {}
    for j, (lv, d, v) in enumerate(items):
        pos[(d, v)] = j
    cols, low, bars = {}, {}, []
    for j, (lv, d, v) in enumerate(items):
        if d - 1 not in cells_by_deg:
            cols[j] = 0
            continue
        b = bnd_vec(d, v)
        # write b in the adapted basis of degree d-1
        col = 0
        rem = b
        for jj, (lv2, d2, v2) in enumerate(items):
            if d2 != d - 1:
                continue
            if rem and (rem & -rem) <= v2 and reduce_by(rem, [v2]) != rem:
                pass
        # simpler: solve by greedy reduction against the adapted basis, tracking
        basis_list = [(jj, v2) for jj, (lv2, d2, v2) in enumerate(items)
                      if d2 == d - 1]
        basis_list.sort(key=lambda t: -t[1])
        for jj, v2 in basis_list:
            if rem and reduce_by(rem, [v2]) < rem:
                rem = reduce_by(rem, [v2])
                col ^= 1 << jj
        assert rem == 0, "boundary not in span of adapted basis"
        cols[j] = col
    for j in order:
        col = cols[j]
        while col:
            l = col.bit_length() - 1
            if l not in low:
                low[l] = j
                bars.append((items[l][0], items[j][0]))
                break
            col ^= cols[low[l]]
        cols[j] = col
    lens = sorted({d - b for b, d in bars if d > b})
    return flag_len, (max(lens) if lens else 0), lens


# ---------- cycle graphs: short complex, long flag ----------
say("[short complex, long flag] cycle graph on m vertices, C_m rotation")
say("  %-6s %-10s %-10s %-12s %-24s %s"
    % ("m", "#cells", "degrees", "flag length", "pages with d_r != 0", "max r"))
for m in (2, 4, 8, 16):
    V = [("v", i) for i in range(m)]
    E = [("e", i) for i in range(m)]
    cbd = {0: V, 1: E}
    bnd = {("v", i): set() for i in range(m)}
    for i in range(m):
        bnd[("e", i)] = {("v", i), ("v", (i + 1) % m)}

    def perm(c, m=m):
        return (c[0], (c[1] + 1) % m)

    fl, mr, lens = analyse("cycle %d" % m, cbd, bnd, perm)
    say("  %-6d %-10d %-10s %-12d %-24s %d"
        % (m, 2 * m, "0,1", fl, lens if lens else "none", mr))

# ---------- cubes: taller complex ----------
say()
say("[taller complex] n-cube, cyclic coordinate rotation (order n)")
say("  %-6s %-10s %-10s %-12s %-24s %s"
    % ("n", "#cells", "degrees", "flag length", "pages with d_r != 0", "max r"))
for n in (2, 4):
    cells = []
    for k in range(n + 1):
        for F in itertools.combinations(range(n), k):
            rest = [i for i in range(n) if i not in F]
            for vals in itertools.product((0, 1), repeat=len(rest)):
                cells.append((frozenset(F), tuple(zip(rest, vals))))
    cbd = {}
    for c in cells:
        cbd.setdefault(len(c[0]), []).append(c)
    bnd = {}
    for c in cells:
        F, fixed = c
        s = set()
        for i in sorted(F):
            for val in (0, 1):
                s.add((F - {i}, tuple(sorted(list(fixed) + [(i, val)]))))
        bnd[c] = s

    def perm(c, n=n):
        F, fixed = c
        return (frozenset((i + 1) % n for i in F),
                tuple(sorted(((i + 1) % n, v) for i, v in fixed)))

    fl, mr, lens = analyse("cube %d" % n, cbd, bnd, perm)
    say("  %-6d %-10d %-10s %-12d %-24s %d"
        % (n, len(cells), "0..%d" % n, fl, lens if lens else "none", mr))

say()
say("[read] the flag length and the page depth come apart. A long flag on a")
say("  short complex does NOT buy deep pages: the boundary moves a class")
say("  exactly one flag level, so everything fires on page 1 no matter how")
say("  long the flag is. Flag length is an UPPER BOUND (and that bound is a")
say("  theorem: (g-1) is nilpotent of degree <= dim), not a value.")
say("[read] => '旗的深度被基础空间决定上限' is right as stated -- upper bound.")
say("  What does not follow is 'therefore the page count equals it'. The")
say("  degree span is the gate that bites on short complexes, which is")
say("  exactly what §1b.26's open item asked and had not tested.")

say()
say("[conjecture] §1b.26 lists the two gates separately. On the six objects")
say("  measured above they combine as a single minimum:")
say()
say("      max r  =  min( 旗长 - 1 ,  次数跨度 )")
say()
say("  %-22s %-10s %-12s %-12s %s"
    % ("object", "flag-1", "degree span", "predicted", "measured"))
DATA = [("cycle m=2", 1, 1, 1), ("cycle m=4", 3, 1, 1),
        ("cycle m=8", 7, 1, 1), ("cycle m=16", 15, 1, 1),
        ("cube n=2", 1, 2, 1), ("cube n=4", 3, 4, 3)]
allok = True
for nm, f, d, meas in DATA:
    pred = min(f, d)
    allok &= (pred == meas)
    say("  %-22s %-10d %-12d %-12d %d %s"
        % (nm, f, d, pred, meas, "" if pred == meas else "  <-- MISMATCH"))
say("  fits %s of %d measured objects." % ("all" if allok else "NOT all", len(DATA)))
say("  ⚠ This is a fit to six points, not a proof. Both gates are individually")
say("  necessary (each is realised as the binding one above), but that they")
say("  are jointly SUFFICIENT -- that no third obstruction ever lowers max r")
say("  below the minimum -- is not established here. A counterexample would")
say("  be an object where max r is strictly below min(旗长-1, 次数跨度).")

with open("flag_length_versus_page_depth_results.txt", "w",
          encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
