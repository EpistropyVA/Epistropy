# -*- coding: utf-8 -*-
"""
f2_versus_z4_what_the_four_segments_carry.py

算什么
  两个问题，一条线索：
    Q1  1D 与 2D 的界面上传的不变量是什么？它在各个系数环上还剩什么？
    Q2  F_2 怎么与 Z/4 作用？Z 的 4 段在传递什么信息给什么目标？

  线索：base_level_equation_on_1_complexes_only.py 已实测 —— eps*d_1 = 0 的
  unsigned 命中重数**恒 2，八个图无例外**；同机制在 2D 侧给 {2: 30}。
  那个 2 是 1D 原生对象（无挠、无 2-胞），而它在 F_2 上恰好 = 0。

  三条臂：

  臂 1  界面 · 「2」在各环上的读数
        1D: eps*d_1 = 0 的 signed 和 unsigned；2D: d_1*d_2 = 0 的同两栏。
        对每个环 R 判三件事：2 是否 = 0 · 2 是否可逆 · -1 是否 != +1。
        这三件事决定「两条路相消」这个机制在 R 上还看不看得见。

  臂 2  探针列扩到 Z/4（§1b.11b 的 sep 实验重跑）
        对象集**逐条照抄** Z_is_register_not_probe.py 的九个，36 对。
        系数扩到 {Q, F_2, F_3, F_5, F_7, Z/4, Z/8, Z/9, Z}。
        ⚠ H_*(X; Z/m) **直接在 Z/m 上算**（格子商），不经 UCT ——
          经 UCT 就是拿 Z 的读数推 Z/m 的读数，那是同源自证。

  臂 3  F_2 与 Z/4 的作用 · Z 的 4 段
        短正合列 0 -> F_2 --x2--> Z/4 --mod2--> F_2 -> 0。
        实算 ker(x2) 与 im(x2) 在 Z/4 中，判是否相等（周期性的根）。
        实算该列在 RP^2 上的连接同态 delta: H^1(;F_2) -> H^2(;F_2)，
        与 r(beta~) 比对（beta~ 走 0 -> Z --x2--> Z -> F_2 -> 0）。

预注册（写在运行之前）
  P1  1D: signed = 0 且 unsigned 每边恒 2（复现既有读数）；2D: 同形，{2: 30}。
  P2  三判据表：F_2 是唯一使「2 = 0」的环；Q 是唯一使「2 可逆」的环；
      Z 与 Z/4 都满足「2 != 0 且 2 不可逆 且 -1 != +1」。
      ==> 1D 界面上传的那个 2，只有 Z 与 Z/4 接得住。
  P3  Z/4 分开 M(Z/2,1) 与 M(Z/4,1) —— 即五个域全部读成同一个的那一对。
  P4  sep(Z/4) < sep(Z) = 35 —— Z/4 不是寄存器，是另一个盲区的探针。
      须指名一对：Z 分得开而 Z/4 分不开。
  P5  ker(x2) = im(x2) = {0,2} 在 Z/4 中。==> x2 分解为 Z/4 ->pi F_2 ->iota Z/4，
      源与靶是同一个 F_2。这就是 Ext^i_{Z/4}(Z/2,Z/2) 周期的根。
  P6  RP^2 上 delta（走 Z/4 列）非零，且与 r(beta~)（走 Z 列）逐格相同。
      ==> Sq^1 = Z/4 扩张列的连接同态；「F_2 与 Z/4 的作用」就是这个算子。

  FALSIFICATION ARM
    F1  若 sep(Z/4) = 35 = sep(Z)，则 Z/4 与 Z 在本对象集上不可分辨，
        §1b.11b「Z 是唯一三条全占的」须重判，照报。
    F2  若 Z/4 分不开 M(Z/2,1) 与 M(Z/4,1)，P3 死，本条线索作废，照报。
    F3  若 RP^2 上 delta 与 r(beta~) 不同，P6 死，两个算子不是一个，照报。
    预期至少一条断言会失败；FAIL 照报，不模糊。

辖域
  有限生成自由 Z-链复形，次数 0..2。只算加法结构，不碰上积（Sq^1 在本脚本里
  是**连接同态**的意思，不是杯平方；两者相等是 §1b.15 的另一条陈述，本脚本不验）。
  臂 1 的 1D 部分不含任何 2-胞；2D 部分只用 RP^2 一个对象。
  Z/8、Z/9 入表只为给 Z/4 一个同族对照，不单独下判定。
  本脚本不主张「高阶 Bockstein 能否补齐 Ext」——beta_r (r>=2) 不在辖域内。

来源计数
  臂 2 的每个环各自独立算一遍格子商；**没有任何一个环的读数由另一个环推出**。
  臂 1 与臂 2 共用对象集但不共用代码路径（臂 1 只看矩阵乘积，不算同调）。
  臂 3 的 delta 与 beta~ 走两条不同的系数列，构造分开写，不互相调用。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


# ==================================================== 整数线性代数（自带 SNF+变换）

def mat_mul(A, B):
    n, k, m = len(A), len(B), len(B[0]) if B else 0
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def snf_with_transform(A0):
    """返回 (D, U, V, Uinv, Vinv) 使 D = U A V，U V 幺模。A0 不被修改。"""
    A = [row[:] for row in A0]
    rows = len(A)
    cols = len(A[0]) if rows else 0
    U, V = identity(rows), identity(cols)
    Ui, Vi = identity(rows), identity(cols)

    def swap_rows(a, b):
        A[a], A[b] = A[b], A[a]
        U[a], U[b] = U[b], U[a]
        for k in range(rows):
            Ui[k][a], Ui[k][b] = Ui[k][b], Ui[k][a]

    def swap_cols(a, b):
        for r in A:
            r[a], r[b] = r[b], r[a]
        for r in V:
            r[a], r[b] = r[b], r[a]
        Vi[a], Vi[b] = Vi[b], Vi[a]

    def addrow(dst, src, q):      # row dst -= q * row src
        A[dst] = [A[dst][j] - q * A[src][j] for j in range(cols)]
        U[dst] = [U[dst][j] - q * U[src][j] for j in range(rows)]
        for k in range(rows):
            Ui[k][src] += q * Ui[k][dst]

    def addcol(dst, src, q):      # col dst -= q * col src
        for i in range(rows):
            A[i][dst] -= q * A[i][src]
        for i in range(cols):
            V[i][dst] -= q * V[i][src]
        for j in range(cols):
            Vi[src][j] += q * Vi[dst][j]

    t = 0
    while t < min(rows, cols):
        piv = None
        for i in range(t, rows):
            for j in range(t, cols):
                if A[i][j] and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        swap_rows(t, piv[0])
        swap_cols(t, piv[1])
        done = False
        while not done:
            done = True
            for i in range(t + 1, rows):
                if A[i][t]:
                    addrow(i, t, A[i][t] // A[t][t])
                    if A[i][t]:
                        swap_rows(t, i)
                        done = False
            for j in range(t + 1, cols):
                if A[t][j]:
                    addcol(j, t, A[t][j] // A[t][t])
                    if A[t][j]:
                        swap_cols(t, j)
                        done = False
        if A[t][t] < 0:
            addrow(t, t, 2)     # row t -= 2*row t  ==> 取负
        t += 1
    return A, U, V, Ui, Vi


def invariant_factors_int(A):
    if not A or not A[0]:
        return []
    D, _, _, _, _ = snf_with_transform(A)
    out = []
    for i in range(min(len(D), len(D[0]))):
        if D[i][i]:
            out.append(abs(D[i][i]))
    return out


def quotient_group(gens, n):
    """
    Z^n / <gens 的列>。gens 为 n x q 整数矩阵（列表的列表，行数 n）。
    返回 (free_rank, torsion_list)。
    """
    if n == 0:
        return 0, []
    if not gens or not gens[0]:
        return n, []
    facs = invariant_factors_int(gens)
    tors = [f for f in facs if f > 1]
    return n - len(facs), tors


def group_str(free_rank, tors):
    parts = []
    if free_rank == 1:
        parts.append("Z")
    elif free_rank > 1:
        parts.append("Z^%d" % free_rank)
    parts += ["Z/%d" % t for t in tors]
    return "+".join(parts) if parts else "0"


# ==================================================== 对象集（照抄既有九个）

def zero(r, c):
    return [[0] * c for _ in range(r)]


def moore(n):
    return ([1, 1, 1], zero(1, 1), [[n]])


def rp2_complex():
    faces = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    cells = set()
    for f in faces:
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


OBJECTS = [
    ("point",             ([1, 0, 0], zero(1, 0), zero(0, 0))),
    ("S^2",               ([1, 0, 1], zero(1, 0), zero(0, 1))),
    ("S^1 v S^2",         ([1, 1, 1], zero(1, 1), zero(1, 1))),
    ("RP^2 (triang.)",    rp2_complex()),
    ("M(Z/2,1)",          moore(2)),
    ("M(Z/3,1)",          moore(3)),
    ("M(Z/4,1)",          moore(4)),
    ("M(Z/6,1)",          moore(6)),
    ("M(Z/2,1) v M(Z/2,1)", ([1, 2, 2], zero(1, 2), [[2, 0], [0, 2]])),
]


# ==================================================== 在 Z/m 上直接算同调

def kernel_mod_m(A, n, m):
    """
    K = {v in Z^n : A v = 0 mod m}，返回 n x n 整数矩阵（列 = K 的一组基）。
    K 恒含 m Z^n，故满秩。
    """
    if n == 0:
        return []
    if not A or not A[0]:
        return identity(n)
    D, U, V, Ui, Vi = snf_with_transform(A)
    # A = Ui D Vi ; 令 w = Vi v，则 A v = 0 mod m  <=>  D w = 0 mod m
    cs = []
    r = min(len(D), len(D[0]))
    for i in range(n):
        d = D[i][i] if i < r else 0
        cs.append(m // gcd(d, m) if d else 1)
    # v = V w，K 的基 = V 的列各乘 c_i
    K = [[V[i][j] * cs[j] for j in range(n)] for i in range(n)]
    return K


def solve_int(K, b):
    """解 K x = b（K 为 n x n 满秩整数方阵），返回整数解列表；不整除则报错。"""
    n = len(K)
    D, U, V, Ui, Vi = snf_with_transform(K)
    # K = Ui D Vi ; K x = b  =>  D (Vi x) = U b
    Ub = [sum(U[i][k] * b[k] for k in range(n)) for i in range(n)]
    y = []
    for i in range(n):
        d = D[i][i]
        assert d != 0, "K 非满秩"
        assert Ub[i] % d == 0, "非整数解 —— im 未含于 ker"
        y.append(Ub[i] // d)
    x = [sum(V[i][k] * y[k] for k in range(n)) for i in range(n)]
    return x


def homology_mod_m(obj, deg, m):
    """H_deg(X; Z/m) 作为阿贝尔群，直接在 Z/m 上算格子商。不经 UCT。"""
    dims, d1, d2 = obj
    n = dims[deg]
    if n == 0:
        return 0, []
    d_out = {0: zero(0, dims[0]), 1: d1, 2: d2}[deg]
    d_in = {0: d1, 1: d2, 2: zero(dims[2], 0)}[deg]

    K = kernel_mod_m(d_out if (d_out and d_out[0]) else [], n, m)
    # I = colspan([d_in | m I_n])
    Icols = []
    if d_in and d_in[0]:
        q = len(d_in[0])
        for j in range(q):
            Icols.append([d_in[i][j] for i in range(n)])
    for j in range(n):
        Icols.append([m if i == j else 0 for i in range(n)])
    # 把 I 的生成元换到 K 的坐标
    X = []
    for col in Icols:
        X.append(solve_int(K, col))
    Xmat = [[X[j][i] for j in range(len(X))] for i in range(n)]
    return quotient_group(Xmat, n)


def homology_Z(obj, deg):
    dims, d1, d2 = obj
    n = dims[deg]
    if n == 0:
        return 0, []
    d_out = {0: zero(0, dims[0]), 1: d1, 2: d2}[deg]
    d_in = {0: d1, 1: d2, 2: zero(dims[2], 0)}[deg]
    rank_out = len(invariant_factors_int(d_out)) if (d_out and d_out[0]) else 0
    facs_in = invariant_factors_int(d_in) if (d_in and d_in[0]) else []
    tors = [f for f in facs_in if f > 1]
    free = (n - rank_out) - len(facs_in)
    return free, tors


def read_ring(obj, ring):
    kind, val = ring
    if kind == "Z":
        return tuple(group_str(*homology_Z(obj, d)) for d in (0, 1, 2))
    if kind == "Q":
        # 有理数：只剩 Betti 数
        dims, d1, d2 = obj
        r1 = len(invariant_factors_int(d1)) if (d1 and d1[0]) else 0
        r2 = len(invariant_factors_int(d2)) if (d2 and d2[0]) else 0
        return ("Q^%d" % (dims[0] - r1), "Q^%d" % (dims[1] - r1 - r2),
                "Q^%d" % (dims[2] - r2))
    return tuple(group_str(*homology_mod_m(obj, d, val)) for d in (0, 1, 2))


# ==================================================== 臂 1

GRAPHS = {
    "single edge": (2, [(0, 1)]),
    "P_3":         (3, [(0, 1), (1, 2)]),
    "triangle":    (3, [(0, 1), (1, 2), (0, 2)]),
    "square":      (4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
    "theta":       (4, [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3)]),
    "K_4":         (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    "K_6":         (6, [(i, j) for i in range(6) for j in range(i + 1, 6)]),
    "K_{1,4}":     (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
}

RINGS = [("Z", None), ("Q", None), ("m", 2), ("m", 3), ("m", 4), ("m", 5),
         ("m", 7), ("m", 8), ("m", 9)]
RING_NAMES = {("Z", None): "Z", ("Q", None): "Q", ("m", 2): "F_2", ("m", 3): "F_3",
              ("m", 4): "Z/4", ("m", 5): "F_5", ("m", 7): "F_7",
              ("m", 8): "Z/8", ("m", 9): "Z/9"}


def arm_1():
    emit("=" * 84)
    emit("臂 1 · 1D∩2D 界面 ·「2」这个不变量在各环上还剩什么")
    emit("=" * 84)
    emit("")
    emit("1D：eps * d_1 = 0，eps = 增广（每顶点 -> 1）。八个图，零个 2-胞。")
    hdr = "%-14s %-8s %-10s %-16s %-16s" % ("图", "|E|", "signed", "unsigned 非零项", "unsigned 值集")
    emit(hdr)
    emit("-" * len(hdr))
    ok_signed, ok_unsigned = True, True
    for name, (nv, edges) in GRAPHS.items():
        d1 = zero(nv, len(edges))
        for j, (a, b) in enumerate(edges):
            d1[a][j] = -1
            d1[b][j] = +1
        eps = [[1] * nv]
        signed = mat_mul(eps, d1)[0]
        unsigned = mat_mul([[1] * nv], [[abs(x) for x in row] for row in d1])[0]
        nz = [x for x in unsigned if x]
        ok_signed &= all(x == 0 for x in signed)
        ok_unsigned &= (len(nz) == len(edges) and set(nz) == {2})
        emit("%-14s %-8d %-10s %-16s %-16s" % (
            name, len(edges), set(signed), len(nz), set(nz)))

    emit("")
    emit("2D：d_1 * d_2 = 0，RP^2（六点）。")
    dims, d1r, d2r = rp2_complex()
    prod = mat_mul(d1r, d2r)
    prod_abs = mat_mul([[abs(x) for x in row] for row in d1r],
                       [[abs(x) for x in row] for row in d2r])
    signed_ok = all(all(x == 0 for x in row) for row in prod)
    hist = {}
    for row in prod_abs:
        for x in row:
            if x:
                hist[x] = hist.get(x, 0) + 1
    emit("  signed d_1 d_2 全零: %s   |   unsigned 值直方图: %s" % (signed_ok, hist))
    emit("")
    gate("P1  1D signed=0 且 unsigned 每边恒 2；2D 同形 {2: 30}",
         ok_signed and ok_unsigned and signed_ok and hist == {2: 30},
         "复现既有读数")

    emit("")
    emit("那个 2 在各环上的三判据：")
    hdr2 = "%-8s %-12s %-14s %-14s %-24s" % ("环", "2 = 0 ?", "2 可逆 ?", "-1 != +1 ?", "「两条路相消」")
    emit(hdr2)
    emit("-" * len(hdr2))
    verdicts = {}
    for r in RINGS:
        kind, m = r
        nm = RING_NAMES[r]
        if kind == "Z":
            is_zero, inv, signed_alive = False, False, True
        elif kind == "Q":
            is_zero, inv, signed_alive = False, True, True
        else:
            is_zero = (2 % m == 0)
            inv = (gcd(2, m) == 1)
            signed_alive = ((-1) % m != 1 % m)
        if is_zero:
            v = "不可辨（2=0，塌）"
        elif inv:
            v = "可见但 2 被求逆"
        elif signed_alive:
            v = "**可见且 2 保住**"
        else:
            v = "符号死"
        verdicts[nm] = (is_zero, inv, signed_alive, v)
        emit("%-8s %-12s %-14s %-14s %-24s" % (
            nm, "是" if is_zero else "否", "是" if inv else "否",
            "是" if signed_alive else "否", v))

    keeps = [nm for nm, t in verdicts.items() if t[3].startswith("**")]
    emit("")
    gate("P2  只有 F_2 使 2=0；只有 Q 使 2 可逆；接得住那个 2 的环 = %s" % keeps,
         verdicts["F_2"][0] and verdicts["Q"][1]
         and set(keeps) == {"Z", "Z/4", "Z/8"},
         "Z/9 的 2 可逆（9 奇），F_3/F_5/F_7 同")
    return verdicts


# ==================================================== 臂 2

def arm_2():
    emit("")
    emit("=" * 84)
    emit("臂 2 · 探针列扩到 Z/4 · sep 实验（对象集照抄既有九个，36 对）")
    emit("=" * 84)
    emit("")
    readings = {}
    for name, obj in OBJECTS:
        for r in RINGS:
            readings[(name, r)] = read_ring(obj, r)

    names = [n for n, _ in OBJECTS]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    hdr = "%-8s %-8s %-58s" % ("环", "sep", "分不开的对（Z 分得开者）")
    emit(hdr)
    emit("-" * len(hdr))
    sep = {}
    missed = {}
    z_sep = set()
    for r in RINGS:
        nm = RING_NAMES[r]
        s = set()
        for a, b in pairs:
            if readings[(a, r)] != readings[(b, r)]:
                s.add((a, b))
        sep[nm] = s
        if nm == "Z":
            z_sep = s
    for r in RINGS:
        nm = RING_NAMES[r]
        miss = sorted(z_sep - sep[nm])
        missed[nm] = miss
        show = "; ".join("%s / %s" % p for p in miss[:2])
        if len(miss) > 2:
            show += "  ...(共 %d)" % len(miss)
        emit("%-8s %-8d %-58s" % (nm, len(sep[nm]), show if miss else "—"))

    union_fields = set()
    for r in [("Q", None), ("m", 2), ("m", 3), ("m", 5), ("m", 7)]:
        union_fields |= sep[RING_NAMES[r]]

    emit("")
    emit("  sep(Z) = %d    ∪(五个域) = %d    违例（域分开而 Z 分不开）= %d"
         % (len(sep["Z"]), len(union_fields), len(union_fields - sep["Z"])))
    emit("")

    key = ("M(Z/2,1)", "M(Z/4,1)")
    in_z4 = key in sep["Z/4"]
    in_fields = key in union_fields
    emit("  证人对 M(Z/2,1) / M(Z/4,1) 的逐环读数（H_0, H_1, H_2）：")
    hdr3 = "%-8s %-26s %-26s %-8s" % ("环", "M(Z/2,1)", "M(Z/4,1)", "分开?")
    emit(hdr3)
    emit("-" * len(hdr3))
    for r in RINGS:
        nm = RING_NAMES[r]
        a, b = readings[(key[0], r)], readings[(key[1], r)]
        emit("%-8s %-26s %-26s %-8s" % (nm, str(a), str(b), "是" if a != b else "否"))
    emit("")

    gate("P3  Z/4 分开 M(Z/2,1) / M(Z/4,1)（五个域全塌的那一对）",
         in_z4 and not in_fields,
         "五个域并集%s含这一对" % ("仍不" if not in_fields else "竟"))
    gate("P4  sep(Z/4) < sep(Z)：Z/4 是另一个盲区的探针，不是寄存器",
         len(sep["Z/4"]) < len(sep["Z"]) and len(missed["Z/4"]) > 0,
         "Z/4 漏掉 %d 对，例：%s" % (len(missed["Z/4"]),
                                  "%s / %s" % missed["Z/4"][0] if missed["Z/4"] else "—"))
    gate("F1  Z/4 未与 Z 重合", len(sep["Z/4"]) != len(sep["Z"]),
         "若相等则 §1b.11b「Z 是唯一」须重判")
    return sep, missed, readings


# ==================================================== 臂 3

def arm_3():
    emit("")
    emit("=" * 84)
    emit("臂 3 · F_2 与 Z/4 的作用 · Z 的 4 段在传递什么给什么")
    emit("=" * 84)
    emit("")
    emit("短正合列  0 -> F_2 --x2--> Z/4 --mod2--> F_2 -> 0")
    emit("")
    ker = [x for x in range(4) if (2 * x) % 4 == 0]
    im = sorted({(2 * x) % 4 for x in range(4)})
    emit("  Z/4 中：ker(x2) = %s    im(x2) = %s    相等? %s" % (ker, im, ker == im))
    emit("  x2 的分解： Z/4 --mod2--> F_2 --iota--> Z/4，"
         "iota(1) = 2   ==> 源与靶是同一个 F_2（= socle）")
    emit("  ==> 「4 段」= 2 段 x 2 段：粗结构 mod 2（哪一半）+ 细结构（半内哪一格）")
    emit("  ==> 传递的信息量 = 1 bit = 扩张类 in Ext^1_Z(F_2, F_2) = Z/2")
    emit("")
    gate("P5  ker(x2) = im(x2) = {0,2}（周期性的根）", ker == im == [0, 2],
         "与上一份脚本臂 C 的 Ext^i_{Z/4} 周期同一件事")

    # 扩张类：Z/4 vs F_2 (+) F_2，两者 socle 与商皆同，靠 x2 分开
    z4_x2 = sorted({(2 * x) % 4 for x in range(4)})
    ff_x2 = sorted({((2 * a) % 2, (2 * b) % 2) for a in range(2) for b in range(2)})
    emit("")
    emit("  扩张类实证 —— Z/4 与 F_2(+)F_2 的 socle 与商逐格相同，靠 x2 分开：")
    emit("    Z/4:        socle = %s  商 = F_2  x2 的像 = %s（非零）" % ([0, 2], z4_x2))
    emit("    F_2(+)F_2:  socle = 全体   商 = 0    x2 的像 = %s（零）" % ff_x2)
    emit("")

    # RP^2 上：两条列的连接同态
    dims, d1, d2 = rp2_complex()
    n1, n2 = dims[1], dims[2]
    delta1 = [[d2[i][j] for i in range(n1)] for j in range(n2)]   # d2^T : C^1 -> C^2

    def route_Z():
        """
        列 0 -> Z --x2--> Z --mod2--> F_2 -> 0，再 r 约化到 F_2。
        全程整数：z~ in {0,1}^n1 -> delta z~ in Z^n2（逐项偶）-> 整数除以 2 -> mod 2。
        """
        ws = set()
        for bits in range(1 << n1):
            v = [(bits >> i) & 1 for i in range(n1)]
            num = [sum(delta1[i][j] * v[j] for j in range(n1)) for i in range(n2)]
            if any(x % 2 for x in num):
                continue
            ws.add(tuple((x // 2) % 2 for x in num))
        return ws

    def route_Z4():
        """
        列 0 -> F_2 --iota--> Z/4 --mod2--> F_2 -> 0，iota(1) = 2。
        全程模 4：z~ in {0,1}^n1 视作 Z/4 元 -> delta 在 Z/4 中算（模 4 归约）
        -> 结果落在 iota(F_2) = {0,2} -> 经 iota^{-1} 读回 F_2（2 |-> 1）。
        与 route_Z 的差别：route_Z 保留整数（8 与 4 不同），
        route_Z4 在取商前先模 4（8 与 4 都变 0）。两条路的中间量不同。
        """
        ws = set()
        for bits in range(1 << n1):
            v = [(bits >> i) & 1 for i in range(n1)]
            num4 = [sum(delta1[i][j] * v[j] for j in range(n1)) % 4 for i in range(n2)]
            if any(x % 2 for x in num4):
                continue
            assert all(x in (0, 2) for x in num4), "未落在 iota(F_2) = {0,2}"
            ws.add(tuple(x // 2 for x in num4))
        return ws

    # 中间量确实不同的见证：找一个 delta z~ 分量绝对值 >= 4 的 z
    witness = None
    for bits in range(1 << n1):
        v = [(bits >> i) & 1 for i in range(n1)]
        num = [sum(delta1[i][j] * v[j] for j in range(n1)) for i in range(n2)]
        if any(x % 2 for x in num):
            continue
        if any(abs(x) >= 4 for x in num):
            witness = (bits, sorted({x for x in num}), sorted({x % 4 for x in num}))
            break

    w_via_Z = route_Z()
    w_via_Z4 = route_Z4()
    same = (w_via_Z == w_via_Z4)
    nonzero = any(any(x for x in w) for w in w_via_Z4)
    emit("  RP^2（六点，2^%d 个 mod-2 上链枚举）：" % n1)
    emit("    走 Z 列（整数除 2 再 mod 2）  像集合大小 = %d，含非零 = %s"
         % (len(w_via_Z), any(any(x for x in w) for w in w_via_Z)))
    emit("    走 Z/4 列（先模 4 再 iota^-1）像集合大小 = %d，含非零 = %s"
         % (len(w_via_Z4), nonzero))
    emit("    两集合逐格相同? %s" % same)
    if witness:
        emit("    中间量不同的见证：某 z 的 delta z~ 值集 = %s，模 4 后 = %s"
             % (witness[1], witness[2]))
    else:
        emit("    ⚠ 未找到 |delta z~| >= 4 的 z ==> 两条路中间量恒同，"
             "本臂独立性 = 0，读数不作证据")
    emit("")
    gate("P6  RP^2 上 delta（Z/4 列）非零且 = r(beta~)（Z 列）",
         nonzero and same and witness is not None,
         "Sq^1 = Z/4 扩张列的连接同态"
         if witness else "**中间量恒同，臂不独立**")


# ==================================================== main

def main():
    emit("f2_versus_z4_what_the_four_segments_carry.py")
    emit("")
    emit("问 1：1D∩2D 界面上传的不变量是什么？在各环上还剩什么？")
    emit("问 2：F_2 怎么与 Z/4 作用？Z 的 4 段在传递什么信息给什么目标？")
    emit("")
    arm_1()
    arm_2()
    arm_3()

    emit("")
    emit("=" * 84)
    emit("闸门汇总")
    emit("=" * 84)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("f2_versus_z4_what_the_four_segments_carry_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
