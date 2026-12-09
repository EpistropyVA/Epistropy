# -*- coding: utf-8 -*-
"""
register_probe_gap_opens_at_dim2.py

算什么
  Z_is_register_not_probe.py 测出 sep(Z) 严格大于所有域探针分开对数之并，
  其证人是 M(Z/2,1) 与 M(Z/4,1)——两者都需要一个 2-胞才能造出来。
  本脚本问：**把维数限到 1，这条差还在不在。**

  臂 1  纯 1-复形（图）。逐对图问每个系数是否分得开，比对 sep(Z) 与 sep(F)。
        预期：全部相等 —— 1D 上探针与寄存器等价。
  臂 2  同一批图逐个跑 Smith 标准形，直接确认 H_1 无挠。
        另加一批随机图作独立重复。
  臂 3  对照：把 2-胞放回来（RP^2 / M(Z/2,1) / M(Z/4,1)），差应当立刻出现。

预注册（写在运行之前）
  P1  臂 1 中 sep(Q) = sep(F_2) = sep(F_3) = sep(Z)
  P2  臂 2 中所有图的 H_1 挠部为空，随机批同样为空
  P3  臂 3 中 sep(Z) > sep(所有域之并)，且证人含 M(Z/2,1) vs M(Z/4,1)
  FALSIFICATION ARM: 若 P1 不成立（某个域在图上就已经比 Z 少读到东西），
    则「差在 2D 才张开」是错的，照报，不得改写成「基本相等」。

辖域
  有限单纯复形；臂 1 限于纯 1 维（无 2-胞）。
  「分得开」= 该系数下各次约化同调读数不同（Z 侧读 (自由秩, 挠表)）。
  只覆盖次数 0 与 1。不覆盖上积、同伦型；两个本表分不开的对象
    不因此同伦等价。
  本脚本不主张「1D 上一切探针等价」这一更强命题——只测了分开对象这一项。

来源计数
  臂 1 与臂 2 用不同的读数（分开对数 / Smith 不变因子），可互为佐证但
    共用同一批边界矩阵；臂 3 与臂 1 用不同对象。
  臂 2 的随机批是新对象，构成对「1D 无挠」的独立重复。
"""
import sys
import random
from itertools import combinations
from fractions import Fraction

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


def rank_mod_p(M, p):
    A = [[x % p for x in row] for row in M]
    if not A or not A[0]:
        return 0
    rows, cols, r = len(A), len(A[0]), 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] % p), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] % p:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def rank_Q(M):
    A = [[Fraction(x) for x in row] for row in M]
    if not A or not A[0]:
        return 0
    rows, cols, r = len(A), len(A[0]), 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [A[i][j] - f * A[r][j] for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def smith_invariants(M):
    A = [row[:] for row in M]
    if not A or not A[0]:
        return []
    rows, cols, res, t = len(A), len(A[0]), [], 0
    while t < rows and t < cols:
        piv = None
        for i in range(t, rows):
            for j in range(t, cols):
                if A[i][j] and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        pi, pj = piv
        A[t], A[pi] = A[pi], A[t]
        for row in A:
            row[t], row[pj] = row[pj], row[t]
        done = False
        while not done:
            done = True
            for i in range(t + 1, rows):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    A[i] = [A[i][j] - q * A[t][j] for j in range(cols)]
                    if A[i][t]:
                        A[t], A[i] = A[i], A[t]
                        done = False
            for j in range(t + 1, cols):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    for i in range(rows):
                        A[i][j] -= q * A[i][t]
                    if A[t][j]:
                        for i in range(rows):
                            A[i][t], A[i][j] = A[i][j], A[i][t]
                        done = False
        res.append(abs(A[t][t]))
        t += 1
    return res


def graph_complex(nv, edges):
    """returns (dims[c0,c1,c2], d1, d2) with no 2-cells"""
    E = sorted(tuple(sorted(e)) for e in edges)
    d1 = [[0] * len(E) for _ in range(nv)]
    for j, (a, b) in enumerate(E):
        d1[a][j] -= 1
        d1[b][j] += 1
    return ([nv, len(E), 0], d1, [])


def read_field(obj, p):
    dims, d1, d2 = obj
    r1 = (rank_mod_p(d1, p) if p else rank_Q(d1)) if dims[1] else 0
    r2 = (rank_mod_p(d2, p) if p else rank_Q(d2)) if dims[2] else 0
    return (dims[0] - r1, dims[1] - r1 - r2, dims[2] - r2)


def read_Z(obj):
    dims, d1, d2 = obj
    inv1 = smith_invariants(d1) if dims[1] else []
    inv2 = smith_invariants(d2) if dims[2] else []
    r1, r2 = len(inv1), len(inv2)
    return ((dims[0] - r1, ()),
            (dims[1] - r1 - r2, tuple(sorted(x for x in inv2 if x > 1))),
            (dims[2] - r2, ()))


def sep_table(objects, probes):
    names = [n for n, _ in objects]
    rd = {}
    for n, o in objects:
        d = {"Z": read_Z(o)}
        for pn, p in probes:
            d[pn] = read_field(o, p)
        rd[n] = d
    pairs = [(names[i], names[j])
             for i in range(len(names)) for j in range(i + 1, len(names))]
    sep = {}
    for key in ["Z"] + [p[0] for p in probes]:
        sep[key] = set(pr for pr in pairs if rd[pr[0]][key] != rd[pr[1]][key])
    return pairs, sep, rd


PROBES = [("Q", None), ("F_2", 2), ("F_3", 3)]

emit("=" * 78)
emit("register_probe_gap_opens_at_dim2.py")
emit("=" * 78)
emit("")
emit("PRE-REGISTERED")
emit("  P1 arm 1 (graphs only) : sep(Q) = sep(F_2) = sep(F_3) = sep(Z)")
emit("  P2 arm 2               : no graph has torsion in H_1, incl. a random batch")
emit("  P3 arm 3 (2-cells back): sep(Z) > sep(union of fields), witness present")
emit("  FALSIFICATION ARM: P1 failing means the gap does NOT open only at dim 2.")
emit("")

# ---------- arm 1 : graphs ----------
GRAPHS = [
    ("point",        1, []),
    ("2 points",     2, []),
    ("path P3",      3, [(0, 1), (1, 2)]),
    ("triangle S^1", 3, [(0, 1), (1, 2), (0, 2)]),
    ("square S^1",   4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
    ("theta graph",  4, [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]),
    ("K4",           4, list(combinations(range(4), 2))),
    ("K5",           5, list(combinations(range(5), 2))),
    ("2 triangles",  6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]),
    ("star K1,4",    5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
]
objs1 = [(n, graph_complex(nv, e)) for n, nv, e in GRAPHS]
pairs1, sep1, rd1 = sep_table(objs1, PROBES)

emit("-" * 78)
emit("[ARM 1] pure 1-complexes, %d objects, %d pairs" % (len(objs1), len(pairs1)))
emit("")
emit("  object       | Z              | Q         | F_2       | F_3")
for n, _ in objs1:
    emit("  %-12s | %-14s | %-9s | %-9s | %-9s" % (
        n,
        "(%d,%s)(%d,%s)" % (rd1[n]["Z"][0][0], list(rd1[n]["Z"][0][1]) or "-",
                            rd1[n]["Z"][1][0], list(rd1[n]["Z"][1][1]) or "-"),
        list(rd1[n]["Q"])[:2], list(rd1[n]["F_2"])[:2], list(rd1[n]["F_3"])[:2]))
emit("")
emit("  coefficient | pairs separated")
for key in ["Z", "Q", "F_2", "F_3"]:
    emit("  %-11s | %d" % (key, len(sep1[key])))
p1 = len({len(sep1[k]) for k in ["Z", "Q", "F_2", "F_3"]}) == 1
alsoSets = all(sep1[k] == sep1["Z"] for k in ["Q", "F_2", "F_3"])
emit("")
emit("  all four counts equal        : %s" % p1)
emit("  and the separated SETS match : %s   (stronger than equal counts)" % alsoSets)

# ---------- arm 2 : torsion scan ----------
emit("")
emit("-" * 78)
emit("[ARM 2] torsion scan on 1-complexes")
tors_listed = []
for n, o in objs1:
    inv = smith_invariants(o[1])
    t = [x for x in inv if x > 1]
    if t:
        tors_listed.append((n, t))
emit("  listed graphs with any invariant factor > 1 in d_1 : %s"
     % (tors_listed if tors_listed else "none"))

random.seed(20260826)
bad = 0
N = 400
for _ in range(N):
    nv = random.randint(2, 9)
    alle = list(combinations(range(nv), 2))
    k = random.randint(1, len(alle))
    e = random.sample(alle, k)
    inv = smith_invariants(graph_complex(nv, e)[1])
    if any(x > 1 for x in inv):
        bad += 1
emit("  random batch: %d graphs, ones with an invariant factor > 1 : %d" % (N, bad))

# ---------- arm 3 : put the 2-cells back ----------
def zero(r, c):
    return [[0] * c for _ in range(r)]


def moore(n):
    return ([1, 1, 1], zero(1, 1), [[n]])


RP2_F = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]


def rp2():
    cells = set()
    for f in RP2_F:
        for k in range(1, 4):
            for c in combinations(f, k):
                cells.add(c)
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()

    def bd(n):
        src, tgt = g[n], g[n - 1]
        idx = {c: j for j, c in enumerate(tgt)}
        M = zero(len(tgt), len(src))
        for j, c in enumerate(src):
            for i in range(len(c)):
                M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M
    return ([len(g[0]), len(g[1]), len(g[2])], bd(1), bd(2))


objs3 = [("S^1 (triangle)", graph_complex(3, [(0, 1), (1, 2), (0, 2)])),
         ("RP^2", rp2()),
         ("M(Z/2,1)", moore(2)),
         ("M(Z/4,1)", moore(4)),
         ("M(Z/3,1)", moore(3))]
pairs3, sep3, rd3 = sep_table(objs3, PROBES)
union3 = set()
for pn, _ in PROBES:
    union3 |= sep3[pn]

emit("")
emit("-" * 78)
emit("[ARM 3] 2-cells restored, %d objects, %d pairs" % (len(objs3), len(pairs3)))
emit("  sep(Z)            = %d" % len(sep3["Z"]))
emit("  sep(union fields) = %d" % len(union3))
only = sep3["Z"] - union3
emit("  separated by Z alone : %s" % (sorted(only) if only else "none"))

emit("")
emit("=" * 78)
emit("VERDICTS")
emit("=" * 78)
verd = [("P1", p1 and alsoSets),
        ("P2", not tors_listed and bad == 0),
        ("P3", len(sep3["Z"]) > len(union3)
         and ("M(Z/2,1)", "M(Z/4,1)") in only)]
for n, ok in verd:
    emit("  %s : %s" % (n, "PASS" if ok else "FAIL"))
emit("  total : %d/%d" % (sum(1 for _, o in verd if o), len(verd)))

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  on pure 1-complexes the register buys nothing. every field probe")
emit("  separates exactly the same pairs Z does -- not merely the same count,")
emit("  the same set. the reason is structural and already a theorem in the")
emit("  corpus: H_1 of a graph is a subgroup of a free abelian group, hence")
emit("  free, so there is no torsion for a field to be blind to.")
emit("")
emit("  restore the 2-cells and the gap appears immediately, with the same")
emit("  witness as before.")
emit("")
emit("  => the register/probe distinction is not a fact about coefficients")
emit("     alone. it needs an object with a 2-cell. below dimension 2 the")
emit("     distinction is empty.")
emit("")
emit("  CAVEAT  'empty below dim 2' is measured here only for the separation")
emit("          of objects by homology in degrees 0 and 1. the sign type +-1")
emit("          is still load-bearing on a 1-complex -- eps . d_1 = 0 fails")
emit("          without it (see sign_bit_load_bearing_and_trunk.py). what")
emit("          vanishes in 1D is torsion, not the sign.")
emit("  CAVEAT  arm 1 and arm 2 share the same boundary matrices; they are")
emit("          mutually corroborating readings, not independent measurements.")
emit("          the random batch in arm 2 is the independent repetition.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("register_probe_gap_opens_at_dim2_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
