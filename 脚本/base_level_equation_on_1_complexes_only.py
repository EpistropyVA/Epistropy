# -*- coding: utf-8 -*-
"""
base_level_equation_on_1_complexes_only.py

算什么
  把 d.d = 0 的最低一格搬到纯 1-复形上，全程不使用任何 2-胞。

  增广链复形  C_1 --d_1--> C_0 --eps--> Z(度数 -1) --> 0
  其中 eps 即 d_0。于是
      eps . d_1 = 0     就是     d.d = 0 在 (1, 0, -1) 那一格。
  本脚本在图上逐项测这一格，并把 Turn-3 在 2D 上测到的两条路径结构
  在低一度重现：每条边到度数 -1 的槽恰有两条路（两个端点各一条），
  两条路的符号为 {+1, -1}。

  只用图 => 结论不借用任何 2 维对象。

预注册（写在运行之前）
  Q1  对每个图：signed eps . d_1 = 0
  Q2  对每个图：unsigned eps . d_1 的非零项数 = 边数，且每项恰为 2
  Q3  对每条边：到度数 -1 的路径恰 2 条，符号集合恰 {+1, -1}
  Q4  1D 上三个候选「1」的在场情况：
        eps 的 1        = 度数 -1 那个 Z 的生成元   -> 在场
        符号型 +-1      = Z^x                       -> 在场，且承重（由 Q2 证）
        计数型 Z/2（挠）                            -> 不在场（H_1 恒自由）
      故基层只有两个「1」，且两者同住 Z。
  Q5  1D 挠扫描：列出的图与一批随机图，d_1 的 Smith 不变因子无一大于 1
  FALSIFICATION ARM: Q2 若给出 2 以外的值，或 Q3 若出现路径数不为 2 的边，
    则「那个 2 是两次命中」这一读法在基层不成立，照报。

辖域
  纯 1-复形（图），整系数，增广链复形。
  本脚本刻意不构造、不引用任何 2-胞；凡涉及挠的陈述在此只作否定形式
    （「不在场」），不得反向读成「挠不存在于任何维数」。
  Q4 中「同住 Z」只覆盖列出的两个 1；不主张框架内其余带 1 的对象同住。

来源计数
  臂 A  eps . d_1 的矩阵积（只看合成结果）
  臂 B  路径枚举（只看组合结构，不做矩阵乘法）
  两臂对同一现象给出两个互不经过对方的读数：A 给数值，B 给重数与符号。
  Q5 的随机批为独立重复。
"""
import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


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


def d1_matrix(nv, E, signed=True):
    """C_1 -> C_0 ; rows = vertices, cols = edges"""
    M = [[0] * len(E) for _ in range(nv)]
    for j, e in enumerate(E):
        for i, v in enumerate(e):          # e = (a,b), i = 0,1
            M[v][j] += ((-1) ** i) if signed else 1
    return M


def eps_row(nv):
    """eps = d_0 : C_0 -> Z ; the single row of all ones"""
    return [[1] * nv]


def matmul(A, B):
    if not A or not B:
        return []
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]


GRAPHS = [
    ("single edge", 2, [(0, 1)]),
    ("path P3",     3, [(0, 1), (1, 2)]),
    ("triangle",    3, [(0, 1), (1, 2), (0, 2)]),
    ("square",      4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
    ("theta",       4, [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]),
    ("K4",          4, list(combinations(range(4), 2))),
    ("K6 (= 1-skeleton of RP^2_6, taken as a graph)", 6,
     list(combinations(range(6), 2))),
    ("star K1,4",   5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
]

emit("=" * 78)
emit("base_level_equation_on_1_complexes_only.py")
emit("=" * 78)
emit("")
emit("PRE-REGISTERED")
emit("  Q1 signed   eps . d_1 = 0 on every graph")
emit("  Q2 unsigned eps . d_1 : nonzero count = |E|, every entry exactly 2")
emit("  Q3 每条边到度数 -1 恰 2 条路，符号 {+1,-1}")
emit("  Q4 基层只有两个 1（eps 的 1 与符号型），第三个（挠）不在场")
emit("  Q5 no graph has an invariant factor > 1 in d_1")
emit("  FALSIFICATION ARM: Q2 giving a value other than 2, or Q3 finding an")
emit("  edge with path count != 2, refutes 'the 2 is a hit multiplicity' at")
emit("  base level. report it.")
emit("")
emit("  NOTE  no 2-cell is constructed anywhere in this file. K6 below is used")
emit("        as a graph in its own right, not as a skeleton of anything.")
emit("")
emit("-" * 78)
emit("[ARM A] matrix product")
emit("")
emit("  graph                     | |V| | |E| | signed | unsigned nonzeros | values")
q1 = q2 = True
for name, nv, E in GRAPHS:
    E = [tuple(sorted(e)) for e in E]
    cs = matmul(eps_row(nv), d1_matrix(nv, E, True))
    cu = matmul(eps_row(nv), d1_matrix(nv, E, False))
    s_ok = all(x == 0 for x in cs[0])
    nz = [x for x in cu[0] if x]
    vals = sorted(set(nz))
    q1 &= s_ok
    q2 &= (len(nz) == len(E) and vals == [2])
    emit("  %-25s | %-3d | %-3d | %-6s | %-17d | %s" % (
        name[:25], nv, len(E), "0" if s_ok else "NONZERO", len(nz), vals))

emit("")
emit("-" * 78)
emit("[ARM B] path enumeration (no matrix multiplication used here)")
emit("")
emit("  for each edge (a,b): the paths edge -> vertex -> (degree -1 slot)")
q3 = True
sample_shown = False
for name, nv, E in GRAPHS:
    E = [tuple(sorted(e)) for e in E]
    counts = {}
    signs_ok = True
    for e in E:
        paths = []
        for i, v in enumerate(e):
            s1 = (-1) ** i          # sign of v inside d_1(e)
            s2 = 1                  # eps sends every vertex to +1
            paths.append((v, s1 * s2))
        counts[len(paths)] = counts.get(len(paths), 0) + 1
        if sorted(s for _, s in paths) != [-1, 1]:
            signs_ok = False
        if not sample_shown:
            emit("  sample, edge %s of %s:" % (str(e), name))
            for v, s in paths:
                emit("    via vertex %d : sign %+d" % (v, s))
            emit("    signed sum   = %+d" % sum(s for _, s in paths))
            emit("    unsigned sum = %+d" % len(paths))
            emit("")
            sample_shown = True
    ok = (list(counts) == [2]) and signs_ok
    q3 &= ok
    emit("  %-25s | path-count histogram %s | signs {+1,-1} : %s" % (
        name[:25], counts, signs_ok))

emit("")
emit("-" * 78)
emit("[Q5] torsion scan, 1-complexes only")
listed_bad = [n for n, nv, E in GRAPHS
              if any(x > 1 for x in smith_invariants(
                  d1_matrix(nv, [tuple(sorted(e)) for e in E], True)))]
random.seed(20260826)
N, bad = 500, 0
for _ in range(N):
    nv = random.randint(2, 10)
    alle = list(combinations(range(nv), 2))
    e = random.sample(alle, random.randint(1, len(alle)))
    if any(x > 1 for x in smith_invariants(d1_matrix(nv, e, True))):
        bad += 1
emit("  listed graphs with an invariant factor > 1 : %s"
     % (listed_bad if listed_bad else "none"))
emit("  random batch of %d graphs, same test         : %d" % (N, bad))
q5 = (not listed_bad) and bad == 0

emit("")
emit("=" * 78)
emit("VERDICTS")
emit("=" * 78)
for n, ok in [("Q1", q1), ("Q2", q2), ("Q3", q3), ("Q5", q5)]:
    emit("  %s : %s" % (n, "PASS" if ok else "FAIL"))
emit("  Q4 : see reading below (a statement about which objects are present,")
emit("       read off Q2 and Q5; not a separate measurement)")

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  eps is d_0. the identity eps . d_1 = 0 is therefore d.d = 0 at its")
emit("  lowest rung, and that rung needs only edges and vertices.")
emit("")
emit("  the mechanism there is the same one measured two degrees up: every")
emit("  target is reached by exactly two paths, and the only thing that")
emit("  distinguishes them is the sign. drop the sign and each entry reads 2,")
emit("  never anything else.")
emit("")
emit("  the three candidate 1s, evaluated WITHOUT leaving dimension 1:")
emit("    eps 的 1     generator of the degree -1 copy of Z   PRESENT")
emit("    符号型 +-1   Z^x = {+1,-1}                          PRESENT, load-bearing")
emit("    计数型 Z/2   torsion                                ABSENT (Q5)")
emit("  => at base level there are only TWO, and both live in Z: one is its")
emit("     generator, the other is its unit group. they are the same ring.")
emit("     the third is not a third 1 -- it is a 2-dimensional object and does")
emit("     not exist here at all.")
emit("")
emit("  CAVEAT  'absent' is a statement about dimension 1 only. it is the")
emit("          corpus theorem 'H_1 of a graph is free' restated, plus a fresh")
emit("          random batch. it says nothing about dimension 2, where the")
emit("          counting type does appear and is NOT in Z.")
emit("  CAVEAT  ARM A and ARM B share the same graphs but not the same")
emit("          computation: A multiplies matrices, B enumerates paths and")
emit("          never forms a product. agreement between them is the content.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("base_level_equation_on_1_complexes_only_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
