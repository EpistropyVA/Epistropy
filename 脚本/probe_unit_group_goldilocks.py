# -*- coding: utf-8 -*-
"""
probe_unit_group_goldilocks.py

算什么
  两组量，接 sign_bit_load_bearing_and_trunk.py。

  组 IV  d.d = 0 的抵消机制：每个余维 2 的面被命中几次
    对 RP^2 的六点极小三角剖分，枚举所有路径 face -> edge -> vertex，
    对每个 (face, vertex) 对记录路径条数与各自的符号。
    读数回答：那个 2 是「一个大小为 2 的量」还是「两次命中」。

  组 V   探针环的分辨率 vs 单位群
    分辨率定义为一个探针环 R 能分开的三条特征的条数：
      T2    某对象的 Z/2 挠是否仍可见     判据 2 在 R 中不可逆
      T3    某对象的 Z/3 挠是否仍可见     判据 3 在 R 中不可逆
      SGN   符号型 +-1 是否仍可分辨       判据 -1 != 1 在 R 中
    与 |R^x|（单位群大小）并排。
    两个测试对象：RP^2（带 Z/2 挠）与 Moore 空间 M(Z/3,1)（带 Z/3 挠，
    以链复形 C_2 --[3]--> C_1 --0--> C_0 直接给出）。

辖域
  有限生成交换环；探针集合为 ℤ 的局部化与商各若干。
  T2/T3/SGN 的判据是代数判据（可逆性、特征），
  对可作为域计算的探针另行独立计算同调维数作为核对臂。
  不覆盖：非交换环、拓扑环、层系数。

来源计数
  组 V 有两条独立臂：
    臂 A  代数判据（2/3 是否可逆、-1 是否等于 1）—— 只看环
    臂 B  在素域 F_2, F_3, Q 上实算两个对象的同调维数 —— 只看复形
  两臂不共用假设：A 不碰边界矩阵，B 不碰可逆性。凡 A 与 B 都能表态的格子
  逐格比对；A 独有的格子（非域探针）在读数中标为「仅臂 A」。

读数
  见同名 _results.txt。
"""
import sys
from itertools import combinations
from fractions import Fraction

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


RP2_FACES = [
    (1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
    (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6),
]


def closure(top_faces):
    cells = set()
    for f in top_faces:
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


def boundary_matrix(g, n, signed=True):
    if n < 1:
        return []
    src, tgt = g.get(n, []), g.get(n - 1, [])
    idx = {c: j for j, c in enumerate(tgt)}
    M = [[0] * len(src) for _ in range(len(tgt))]
    for j, c in enumerate(src):
        for i in range(len(c)):
            M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i if signed else 1
    return M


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


# ================= GROUP IV =================

emit("=" * 76)
emit("probe_unit_group_goldilocks.py")
emit("=" * 76)
emit("")
emit("GROUP IV  --  how many times is each codim-2 face hit by d.d ?")
emit("=" * 76)
emit("")

g = graded(closure(RP2_FACES))
faces, edges, verts = g[2], g[1], g[0]

hit = {}
for f in faces:
    for i in range(3):
        e = f[:i] + f[i + 1:]
        s1 = (-1) ** i
        for j in range(2):
            v = e[:j] + e[j + 1:]
            s2 = (-1) ** j
            hit.setdefault((f, v), []).append((e, s1, s2, s1 * s2))

counts = {}
for k, paths in hit.items():
    counts[len(paths)] = counts.get(len(paths), 0) + 1

emit("  (face, vertex) pairs reachable by some path face -> edge -> vertex")
emit("  number of distinct paths per pair : %s" % counts)
emit("  total pairs                       : %d" % len(hit))
emit("")

sig_ok = all(sorted(p[3] for p in paths) == [-1, 1]
             for paths in hit.values() if len(paths) == 2)
uns_ok = all(len(paths) == 2 for paths in hit.values())
emit("  every reachable pair has EXACTLY 2 paths      : %s" % uns_ok)
emit("  the 2 path signs are always {+1, -1}          : %s" % sig_ok)
emit("")
emit("  => unsigned : 1 + 1 = 2      (this is the 2 measured in the sibling script)")
emit("  => signed   : 1 + (-1) = 0")
emit("  => the 2 is NOT a magnitude. it is the multiplicity of hits.")
emit("     the sign type +-1 is what makes the two hits differ; nothing else in")
emit("     the construction distinguishes them.")
emit("")

sample = list(hit.items())[0]
emit("  worked example, pair (face=%s, vertex=%s):" % sample[0])
for e, s1, s2, s in sample[1]:
    emit("    via edge %-9s : sign %+d  x  %+d  =  %+d" % (str(e), s1, s2, s))
emit("    sum signed   = %+d" % sum(p[3] for p in sample[1]))
emit("    sum unsigned = %+d" % len(sample[1]))
emit("")
emit("  cross-check against sibling script:")
emit("    pairs with 2 paths x ... = nonzero entries of unsigned d1.d2")
emit("    %d pairs, each entry 2   (sibling script measured {2: 30})"
     % len([1 for p in hit.values() if len(p) == 2]))

# ================= GROUP V =================

emit("")
emit("=" * 76)
emit("GROUP V  --  probe resolution vs unit group")
emit("=" * 76)
emit("")

# ring spec: name, is_2_invertible, is_3_invertible, minus_one_ne_one, |R^x|, initial?
INF = float('inf')
PROBES = [
    ("Q",       True,  True,  True,  INF, False, "localize at every prime"),
    ("Z[1/2]",  True,  False, True,  INF, False, "invert 2 only"),
    ("Z[1/3]",  False, True,  True,  INF, False, "invert 3 only"),
    ("Z_(2)",   False, True,  True,  INF, False, "invert every odd prime"),
    ("Z",       False, False, True,  2,   True,  "the trunk: free on one gen"),
    ("Z/6",     False, False, True,  2,   False, "close at 6"),
    ("Z/4",     False, True,  True,  2,   False, "close at 4"),
    ("F_2",     False, True,  False, 1,   False, "close at 2 (minimal field)"),
    ("F_3",     True,  False, True,  2,   False, "close at 3"),
    ("F_4",     False, True,  False, 3,   False, "minimal char-2 extension"),
]

emit("  arm A -- algebraic criterion only (never touches a boundary matrix)")
emit("")
emit("  probe   | |R^x| | T2  | T3  | SGN | score | note")
emit("  " + "-" * 70)
scores = {}
for name, i2, i3, mne, u, init, note in PROBES:
    t2 = not i2
    t3 = not i3
    sc = int(t2) + int(t3) + int(mne)
    scores[name] = sc
    emit("  %-7s | %-5s | %-3s | %-3s | %-3s |   %d   | %s%s" % (
        name, "inf" if u == INF else u,
        "yes" if t2 else "NO", "yes" if t3 else "NO", "yes" if mne else "NO",
        sc, note, "   <== INITIAL" if init else ""))

best = max(scores.values())
peak = [n for n, s in scores.items() if s == best]
emit("")
emit("  max score = %d, attained by : %s" % (best, peak))

# --- arm B : independent numeric computation on the two objects ---
emit("")
emit("  arm B -- computed homology dims (never touches invertibility)")
emit("")

# object 1 : RP^2
d1 = boundary_matrix(g, 1)
d2 = boundary_matrix(g, 2)


def dims_RP2(p):
    c = [len(verts), len(edges), len(faces)]
    r1 = rank_mod_p(d1, p) if p else rank_Q(d1)
    r2 = rank_mod_p(d2, p) if p else rank_Q(d2)
    return [c[0] - r1, c[1] - r1 - r2, c[2] - r2]


# object 2 : Moore space M(Z/3,1), chain complex  C2 --[3]--> C1 --0--> C0
M3_d1 = [[0]]
M3_d2 = [[3]]


def dims_M3(p):
    r1 = rank_mod_p(M3_d1, p) if p else rank_Q(M3_d1)
    r2 = rank_mod_p(M3_d2, p) if p else rank_Q(M3_d2)
    return [1 - r1, 1 - r1 - r2, 1 - r2]


emit("  field | dim H_*(RP^2)   | dim H_*(M(Z/3,1)) | reads 2-tors | reads 3-tors")
emit("  " + "-" * 70)
free_ref_rp2 = [1, 0, 0]     # rational (torsion-free) reference
free_ref_m3 = [1, 0, 0]
armB = {}
for label, p in (("Q", None), ("F_2", 2), ("F_3", 3)):
    a = dims_RP2(p)
    b = dims_M3(p)
    sees2 = (a != free_ref_rp2)
    sees3 = (b != free_ref_m3)
    armB[label] = (sees2, sees3)
    emit("  %-5s | %-15s | %-17s | %-12s | %s" % (
        label, a, b, "yes" if sees2 else "NO", "yes" if sees3 else "NO"))

emit("")
emit("  arm A vs arm B, on the three probes where both can speak:")
emit("  probe | A says T2 | B says T2 | A says T3 | B says T3 | agree")
agree_all = True
for label in ("Q", "F_2", "F_3"):
    spec = next(s for s in PROBES if s[0] == label)
    a2, a3 = (not spec[1]), (not spec[2])
    b2, b3 = armB[label]
    ok = (a2 == b2) and (a3 == b3)
    agree_all &= ok
    emit("  %-5s | %-9s | %-9s | %-9s | %-9s | %s" % (
        label, a2, b2, a3, b3, "OK" if ok else "MISMATCH"))
emit("")
emit("  two independent arms agree on all shared cells : %s" % agree_all)
emit("  the remaining probes (Z, Z/4, Z/6, Z_(2), Z[1/n], F_4) are arm-A only")
emit("  -- their entries are NOT independently measured.")

emit("")
emit("=" * 76)
emit("READING")
emit("=" * 76)
emit("")
emit("  resolution is not monotone in the size of the probe.")
emit("    Q  strictly contains Z  and scores strictly lower (%d vs %d)."
     % (scores["Q"], scores["Z"]))
emit("    F_2 is strictly smaller than Z and scores strictly lower (%d vs %d)."
     % (scores["F_2"], scores["Z"]))
emit("")
emit("  the axis that does track resolution is the unit group:")
emit("    |R^x| = inf  -> something has been inverted -> that torsion is gone")
emit("    |R^x| = 1    -> -1 = 1 -> the sign type is gone")
emit("    |R^x| = 2    -> exactly {+1,-1} -> both survive")
emit("")
emit("  among the probes with |R^x| = 2, the score-%d ones are: %s" % (
    best, [n for n, s in scores.items() if s == best]))
emit("  and of those, exactly one is initial (every other probe in the whole")
emit("  table receives a unique ring hom from it): Z.")
emit("")
emit("  => the unit group of the optimal probe is {+1,-1}, i.e. S^0.")
emit("     'probe of the right size' is a statement about R^x, not about R.")
emit("")
emit("  CAVEAT  the feature set {T2, T3, SGN} is chosen, not derived. a probe set")
emit("          enlarged with p-torsion for p > 3 would push the peak toward rings")
emit("          in which no prime is inverted -- which is again Z, but the present")
emit("          run does not measure that and must not be cited as if it did.")
emit("")
emit("=" * 76)
emit("END")
emit("=" * 76)

with open("probe_unit_group_goldilocks_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
