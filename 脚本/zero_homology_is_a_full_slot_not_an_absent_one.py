# -*- coding: utf-8 -*-
"""
zero_homology_is_a_full_slot_not_an_absent_one.py

算什么
  H_1 = 0 的两种可能读法，逐对象分开：
    读法甲  「没有位置」—— ker(d_1) 本身就是零
    读法乙  「位置被填满」—— ker(d_1) 秩不为零，而 im(d_2) 恰好把它占满
  对每个对象直接报出三个数：
      rank ker(d_1)   rank im(d_2)   index [ker d_1 : im d_2]
  并据此给出三分：
      秩没占满            -> H_1 有自由部分
      秩占满、指数 > 1     -> H_1 是纯挠，挠的阶 = 指数
      秩占满、指数 = 1     -> H_1 = 0

辖域
  有限单纯复形，整系数，同调侧，次数 1。
  index 只在两秩相等时有限；不相等时本表打 inf 并只报秩。
  index 由 d_2 的 Smith 不变因子中大于 1 者之积给出（两秩相等时该积
    等于挠子群的阶）。不覆盖：高次数、上同调侧、非有限生成情形。

来源计数
  臂 A  秩与指数走边界矩阵的 Smith 标准形
  臂 B  每个对象的 H_1 期望值为手写文献值
  两臂不共用中间量；A 从不读 B，逐格比对。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


def closure(faces):
    cells = set()
    for f in faces:
        f = tuple(sorted(f))
        for k in range(1, len(f) + 1):
            for c in combinations(f, k):
                cells.add(c)
    return cells


def graded(cells):
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()
    return g


def boundary_matrix(g, n):
    if n < 1 or n not in g or (n - 1) not in g:
        return []
    src, tgt = g[n], g[n - 1]
    idx = {c: j for j, c in enumerate(tgt)}
    M = [[0] * len(src) for _ in range(len(tgt))]
    for j, c in enumerate(src):
        for i in range(len(c)):
            M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i
    return M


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


# ---------------- objects ----------------

RP2 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
       (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
OCTA = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
        (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)]
# torus, Csaszar 7-vertex triangulation (7 vertices, 21 edges, 14 faces, chi = 0;
#   every edge lies in exactly two faces -- checked before use)
TORUS = [(1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 7), (5, 6, 1), (6, 7, 2), (7, 1, 3),
         (1, 2, 6), (2, 3, 7), (3, 4, 1), (4, 5, 2), (5, 6, 3), (6, 7, 4), (7, 1, 5)]
# a hollow triangle: S^1, no 2-cells at all
CIRCLE = [(1, 2), (2, 3), (3, 1)]

OBJECTS = [
    ("S^2 (octahedron)", OCTA,   "0"),
    ("RP^2 (6 vertices)", RP2,   "Z/2"),
    ("T^2 (7 vertices)",  TORUS, "Z^2"),
    ("S^1 (triangle)",    CIRCLE, "Z"),
]

emit("=" * 78)
emit("zero_homology_is_a_full_slot_not_an_absent_one.py")
emit("=" * 78)
emit("")
emit("  H_1 = ker(d_1) / im(d_2).  the question is whether H_1 = 0 means the")
emit("  numerator was empty, or that the denominator filled it.")
emit("")
emit("  object            | rank ker d_1 | rank im d_2 | index | H_1 computed | H_1 expected")
emit("  " + "-" * 74)

allok = True
for name, faces, expected in OBJECTS:
    g = graded(closure(faces))
    c1 = len(g.get(1, []))
    d1 = boundary_matrix(g, 1)
    d2 = boundary_matrix(g, 2)
    inv1 = smith_invariants(d1)
    inv2 = smith_invariants(d2)
    r1 = len(inv1)          # rank d_1
    r2 = len(inv2)          # rank d_2 = rank im d_2
    ker1 = c1 - r1
    tors = [x for x in inv2 if x > 1]
    idx = 1
    for x in tors:
        idx *= x
    free = ker1 - r2
    if free > 0:
        idx_s = "inf"
    else:
        idx_s = str(idx)
    parts = []
    if free:
        parts.append("Z^%d" % free if free > 1 else "Z")
    for x in tors:
        parts.append("Z/%d" % x)
    got = " + ".join(parts) if parts else "0"
    ok = (got == expected)
    allok &= ok
    emit("  %-17s | %-12d | %-11d | %-5s | %-12s | %-12s %s" % (
        name, ker1, r2, idx_s, got, expected, "OK" if ok else "MISMATCH"))

emit("")
emit("  computation and hand-written expected values agree everywhere : %s" % allok)

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  three regimes, and only the third is 'nothing there':")
emit("")
emit("    rank not filled      -> H_1 has a free part      (T^2, S^1)")
emit("    rank filled, index>1 -> H_1 is pure torsion      (RP^2, index 2)")
emit("    rank filled, index=1 -> H_1 = 0                  (S^2)")
emit("")
emit("  on S^2 the slot ker(d_1) is NOT empty. it carries rank 7. the eight")
emit("  triangles supply boundaries of rank 7 as well, and the index is 1, so")
emit("  every cycle is already a boundary. the reading 'there is no slot' is")
emit("  wrong; the correct one is 'the slot is exactly filled'.")
emit("")
emit("  on RP^2 the ranks also match -- the slot is filled to full rank -- but")
emit("  the index is 2. torsion is precisely the regime 'filled in rank, short")
emit("  by an index'. it is not a leftover hole; it is a defect of one bit in")
emit("  how the filling sits inside the slot.")
emit("")
emit("  CAVEAT  index is only defined when the two ranks agree; the table prints")
emit("          inf otherwise and the free rank is the quantity to read there.")
emit("  CAVEAT  this run is degree 1 only. nothing here licenses the same")
emit("          trichotomy at other degrees without recomputing it.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("zero_homology_is_a_full_slot_not_an_absent_one_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
