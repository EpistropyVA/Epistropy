# -*- coding: utf-8 -*-
"""
Is "at most 3 pages" a theorem, or a property of these particular complexes?

S^0串联 §1b.26 records:
  ":1587  d_r 非第 r 个算子，是同一个 ∂ 按落差切出的第 r 片"
  ":1589  页码 ＝ 该页够得着多远的滤过跨度"
  ":1591  两个独立闸：滤过长度约束 s+r；次数跨度约束 n-1>=0.
          正方形（旗长 4 > 次数跨度 3）上 d_3 照常开火 ... ⚠ 8 阶元配矮复形未测"

and the measured page dimensions there top out at d_3. The proposal on the
table is that this "at most 2 pages back" is what stops the surplus ladder
(surplus s = n-4 lines up with r-1).

Before that can carry weight, one question has to be answered: is r <= 3 a
structural bound at all? Two parts.

  Part 1: a general filtered complex over F_2 with d_5 != 0, built by hand.
          If one exists, "3 pages" is not a theorem and any bound must come
          from a property of the specific complexes.
  Part 2: cube complexes -- the framework's own objects -- swept over n and
          over two subcomplex filtrations, reporting the largest r with
          d_r != 0.

Method for part 2: over a field, the page at which a differential fires is the
LENGTH OF A PERSISTENCE BAR. A pair (birth at filtration level b, death at
level d) contributes exactly one nonzero d_{d-b}. So max_r {d_r != 0} =
max bar length, computable by standard boundary-matrix reduction. No spectral
sequence machinery is needed and none is written here.

Scope: F_2 coefficients; cubes up to n = 5 (243 cells at n = 5); two
filtrations, both verified to be filtrations by subcomplexes before use.

Not covered: the framework's OWN filtration (by flag depth under a group
element) is not reproduced here -- these are different filtrations of the same
complexes. So this bounds what CAN happen on cubes, not what happens in
§1b.26's specific setup. The 8-阶元配矮复形 item is NOT closed by this.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


# ---------- persistence over F_2 ----------
def persistence(cells, boundary, filt):
    """cells: list ordered by (filt, dim). boundary: dict cell -> set(cells).
    Returns list of (birth_filt, death_filt) pairs."""
    idx = {c: i for i, c in enumerate(cells)}
    cols = {}
    for j, c in enumerate(cells):
        cols[j] = set(idx[b] for b in boundary[c])
    low = {}
    pairs = []
    for j in range(len(cells)):
        col = cols[j]
        while col:
            l = max(col)
            if l not in low:
                low[l] = j
                pairs.append((filt[cells[l]], filt[cells[j]]))
                break
            col = col ^ cols[low[l]]
        cols[j] = col
    return pairs


# ---------- part 1: a hand-built complex with d_5 != 0 ----------
say("[part 1] a filtered complex over F_2 with a differential on page 5")
# two cells: a 1-cell 'e' at filtration level 5 whose boundary is a 0-cell 'v'
# at filtration level 0. The pair (0, 5) is a bar of length 5 => d_5 != 0.
cells = ["v", "e"]
filt = {"v": 0, "e": 5}
boundary = {"v": set(), "e": {"v"}}
order = sorted(cells, key=lambda c: (filt[c], 0 if c == "v" else 1))
pr = persistence(order, boundary, filt)
say("  cells: v at level 0, e at level 5, de = v")
say("  persistence pairs (birth, death): %s" % pr)
say("  bar lengths => pages with a nonzero differential: %s"
    % sorted({d - b for b, d in pr if d > b}))
say("  => d_5 != 0. 'At most 3 pages' is NOT a theorem about filtered")
say("     complexes. Any bound has to come from the complexes at hand.")

# ---------- part 2: cube complexes ----------
say()
say("[part 2] n-cube complexes, two subcomplex filtrations")


def cube_cells(n):
    """cells of the n-cube: (free set, values on the rest)"""
    cs = []
    for k in range(n + 1):
        for F in itertools.combinations(range(n), k):
            rest = [i for i in range(n) if i not in F]
            for vals in itertools.product((0, 1), repeat=len(rest)):
                cs.append((frozenset(F), tuple(zip(rest, vals))))
    return cs


def cube_boundary(c):
    F, fixed = c
    res = set()
    for i in sorted(F):
        F2 = F - {i}
        for val in (0, 1):
            res.add((F2, tuple(sorted(list(fixed) + [(i, val)]))))
    return res


def verts(c):
    F, fixed = c
    n_free = sorted(F)
    base = dict(fixed)
    vs = []
    for bits in itertools.product((0, 1), repeat=len(n_free)):
        d = dict(base)
        for i, b in zip(n_free, bits):
            d[i] = b
        vs.append(tuple(d[i] for i in sorted(d)))
    return vs


FILTS = {
    "max free coordinate": lambda c, n: (max(c[0]) + 1) if c[0] else 0,
    "max vertex weight": lambda c, n: max(sum(v) for v in verts(c)),
}

say()
say("  %-24s %-4s %-8s %-10s %-28s %s"
    % ("filtration", "n", "#cells", "flag len", "pages with d_r != 0", "max r"))
for fname, ffun in FILTS.items():
    for n in (2, 3, 4, 5):
        cs = cube_cells(n)
        filt = {c: ffun(c, n) for c in cs}
        # check it really is a filtration by subcomplexes
        ok = all(filt[b] <= filt[c] for c in cs for b in cube_boundary(c))
        assert ok, (fname, n)
        order = sorted(cs, key=lambda c: (filt[c], len(c[0])))
        bnd = {c: cube_boundary(c) for c in cs}
        pr = persistence(order, bnd, filt)
        lens = sorted({d - b for b, d in pr if d > b})
        say("  %-24s %-4d %-8d %-10d %-28s %s"
            % (fname, n, len(cs), max(filt.values()) + 1,
               lens if lens else "none (all d_r = 0)",
               max(lens) if lens else 0))

say()
say("[read] under 'max free coordinate' the deepest firing page is r = n, so it")
say("  GROWS LINEARLY with the cube's dimension: d_4 fires at n = 4, d_5 at")
say("  n = 5. Under 'max vertex weight' every differential vanishes.")
say("  Same complexes, two filtrations, page depths n and 0. So on cube")
say("  complexes the page depth is a property of the FILTRATION, not of the")
say("  cube, and there is no cube-level gate at 3.")
say("  In particular d_4 and d_5 DO fire on cubes -- which the framework's")
say("  measured examples (topping out at d_3) had not shown either way.")
say()
say("[consequence for the proposal] the surplus ladder s = n-4 does not stop")
say("  at 2 (surplus 3 exists at n = 7 and grows), and the page count does not")
say("  stop at 3 either, once the filtration is allowed to be long. So 'the")
say("  page gate is what stops the ladder' cannot be sustained by a general")
say("  bound. It could still hold for the framework's SPECIFIC filtration --")
say("  that is exactly the 8-阶元配矮复形 item, still open, and this script")
say("  does not touch it.")
say()
say("[what would settle it] a filtration natural to the pair-of-2-subspaces")
say("  setup whose flag length is forced to be <= 3. Then s <= 2 would follow")
say("  rather than be observed. Nothing here supplies one.")

with open("is_the_page_gate_structural_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
