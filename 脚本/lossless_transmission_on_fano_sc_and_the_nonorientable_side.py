# -*- coding: utf-8 -*-
"""
lossless_transmission_on_fano_sc_and_the_nonorientable_side.py

算什么
  用框架的几何构造检查 —— 代表性的 Fano 与 SC 晶格，确保传递在两个上无损。
     并且：先查框架有没有对应资料，不要又重推。

  **查过了。框架已有的（不重推，只做独立交叉核对）：**
    · `W² §4.5(4)`：单 Fano 复形 H_0 = Z, H_1 = Z^8, H_2 = 0，**无挠；边界矩阵 SNF 对角全 1**；
      chi = -7；ker d_1 = 15，rank im d_2 = 7，b_1 = 8。
    · `互洽（二）:540-541`：Fano rank(d_1) = 6, rank(d_2) = 7；
      SC 立方体 V=8 E=12 F=6，rank(d_1) = 7, rank(d_2) = 5，beta = (1,0,1), chi = 2，
      **链复形在 C_1 精确**。
    · `S⁰串联 §1b.15`：Sq^1 四种零表（单 Fano 复形 Sq^1 = 无靶，dim H^*(F_2) = (1,8,0)；
      握手 Fano = T^2 的 Sq^1 = 真零）；Sq^1 在 2D 上按可定向性分类（Wu 公式）。
      阳性对照 `sq1_positive_control.py` 已在**六点 RP^2**上做过，命中 1/1；阴性 Fano 0/255。
    · `边界层析:239` **待验缺口（逐字）**：
      「不可定向侧从未被实际计算过——迄今精确算过的对象(SC/BCC 晶格 · Fano · T²)
        全在可定向侧,无挠贯穿全链的结论同时意味着"没在会出问题的地方测过"。」

  ==> 所以「Fano 与 SC 上传递无损吗」这个问题，框架的读数**已经蕴含答案，而且是平凡的**：
      两者无挠、SNF 对角全 1 ==> 指数恒 1 ==> **没有账可丢** ==> 读数必为「无损」，
      但那是**探测器沉默**，不是测量。

  本脚本只做框架没做过的两件：
    臂 1  独立交叉核对框架那几个数（不是重推结论，是核对读数）
    臂 2  把「传递无损（反解损失）」这把尺同时架在
          **可定向侧（Fano · SC · T² · S²）** 与 **不可定向侧（RP^2 · Klein · RP^2vS^1）** 上，
          填 `边界层析:239` 那条缺口。

预注册（写在运行之前）
  P1  Fano 复形：V=7 E=21 F=7，rank(d_1)=6，rank(d_2)=7，beta=(1,8,0)，chi=-7，
      **d_1 与 d_2 的 SNF 不变因子全为 1**（无挠）。逐项与 `W²`/`互洽（二）` 对上。
  P2  SC 立方（胞复形，6 个正方形面）：V=8 E=12 F=6，rank(d_1)=7，rank(d_2)=5，
      beta=(1,0,1)，chi=2，且 ker(d_1) = im(d_2)（链复形在 C_1 精确）。
  P3  Klein 瓶：V=16 E=48 F=32，chi=0，H_1 = Z (+) Z/2，**有挠**。
  P4  反解损失（该环读数相同而 Z 读数不同的对数）：
      可定向侧四个对象两两之间 —— 任何环都不丢（它们的读数本来就差得远）；
      **真正的读数在「同调相同而结构不同」的那一对上**：Klein vs RP^2vS^1。
  P5  指数普查：Fano 与 SC 的 [ker d_1 : im d_2] 指数 = 1（无挠）；
      RP^2 = 2；Klein = 2。==> **可定向侧那三个对象上，「填了几次」恒为 1，
      本会话第 11-12 轮的判据在它们上无鉴别力。**

  FALSIFICATION ARM（外部取法）
    F1  框架读数（`W²` 的 b_1=8/chi=-7/SNF 全 1 · `互洽（二）` 的 rank 6/7 与 7/5）。
        实算不符 ==> 本脚本与框架冲突，两者必有一错，照报不和稀泥。
    F2  d_1 d_2 = 0 必须逐格成立（否则复形建错）。
    F3  Klein 每边恰 2 面（闭曲面判据）。
    F4  若 Fano 或 SC 上出现非平凡指数（> 1），则框架「无挠贯穿」这句死，照报。

辖域
  SC 取 `互洽（二）:541` 的那个胞复形读法（V=8 E=12 F=6 正方形面），
  **不是** BCC、不是 W^2、不是 SC 晶格的无穷版本。同名多物，见输出末同名栏。
  Fano 取 `W² §4.5(4)` 的「单 Fano 复形」（7点 21边 7面），**不是**握手 Fano（= T^2）。
  「传递无损」只指本会话第 11 轮定义的反解损失与 [ker:im] 指数，不指其他。

AUDIT (v542): gate at 49 rewritten — was 声明了 F3 但正文零调用 (存活闸缺失：判据从未执行), now 逐条边枚举所在面数、判分布 == {2: 全部}；证伪臂删去一个面。
  ⚠ F3 只是闭曲面的必要条件（每边 2 面），不查顶点链接是否为单圈。

来源计数
  臂 1 的每个数由本脚本独立算出，与框架文档零共用（框架的数来自 rh_betti_scan.py 等）。
  臂 2 的指数与反解损失是两段独立代码。
"""
import sys
import os
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    homology_mod_m, homology_Z, group_str, invariant_factors_int, zero, moore)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def mm(A, B):
    if not A or not B or not B[0]:
        return []
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))]


def rank_int(M):
    return len(invariant_factors_int(M)) if (M and M[0]) else 0


# ==================================================== 复形

def simplicial(faces):
    """返回 (dims, d1, d2)，全部单形按顶点序。"""
    cells = set()
    for f in faces:
        f = tuple(sorted(f))
        for k in range(1, len(f) + 1):
            for c in combinations(f, k):
                cells.add(c)
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()
    idx = {d: {c: i for i, c in enumerate(g[d])} for d in g}

    def bd(n):
        if n not in g or (n - 1) not in g:
            return zero(len(g.get(n - 1, [])), len(g.get(n, [])))
        M = zero(len(g[n - 1]), len(g[n]))
        for j, c in enumerate(g[n]):
            for i in range(len(c)):
                M[idx[n - 1][c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M
    return ([len(g[0]), len(g[1]), len(g.get(2, []))], bd(1), bd(2)), g


FANO_LINES = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5),
              (1, 4, 6), (2, 3, 6), (2, 4, 5)]


def fano_complex():
    """单 Fano 复形：7 点，21 边（= K_7 全部边），7 面（Fano 七条线）。"""
    verts = list(range(7))
    edges = sorted(combinations(verts, 2))
    faces = sorted(tuple(sorted(l)) for l in FANO_LINES)
    g = {0: [(v,) for v in verts], 1: edges, 2: faces}
    idx = {d: {c: i for i, c in enumerate(g[d])} for d in g}
    d1 = zero(7, len(edges))
    for j, (a, b) in enumerate(edges):
        d1[idx[0][(a,)]][j] = -1
        d1[idx[0][(b,)]][j] = 1
    d2 = zero(len(edges), len(faces))
    for j, c in enumerate(faces):
        for i in range(3):
            d2[idx[1][c[:i] + c[i + 1:]]][j] += (-1) ** i
    return ([7, len(edges), len(faces)], d1, d2), g


def sc_cube_cell():
    """SC 立方体胞复形：8 顶点，12 边，6 个**正方形**面（非单纯）。"""
    verts = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    vi = {v: i for i, v in enumerate(verts)}
    edges = []
    for v in verts:
        for ax in range(3):
            if v[ax] == 0:
                w = list(v)
                w[ax] = 1
                edges.append((v, tuple(w)))
    edges.sort()
    ei = {e: i for i, e in enumerate(edges)}
    d1 = zero(8, len(edges))
    for e, j in ei.items():
        d1[vi[e[0]]][j] = -1
        d1[vi[e[1]]][j] = 1
    # 6 个面：固定一个坐标轴 ax 与值 val
    faces = [(ax, val) for ax in range(3) for val in (0, 1)]
    d2 = zero(len(edges), len(faces))
    for jf, (ax, val) in enumerate(faces):
        oth = [a for a in range(3) if a != ax]
        j, k = oth
        # 环路 (0,0)->(1,0)->(1,1)->(0,1)->(0,0)
        cyc = [(0, 0), (1, 0), (1, 1), (0, 1)]
        for t in range(4):
            p, q = cyc[t], cyc[(t + 1) % 4]

            def mk(pt):
                v = [0, 0, 0]
                v[ax] = val
                v[j], v[k] = pt
                return tuple(v)
            a, b = mk(p), mk(q)
            if (a, b) in ei:
                d2[ei[(a, b)]][jf] += 1
            else:
                d2[ei[(b, a)]][jf] -= 1
    return ([8, len(edges), len(faces)], d1, d2), None


def klein_4x4():
    def V(i, j):
        q, jj = divmod(j, 4)
        return 4 * ((i if q % 2 == 0 else -i) % 4) + jj
    faces = []
    for i in range(4):
        for j in range(4):
            faces.append((V(i, j), V(i + 1, j), V(i, j + 1)))
            faces.append((V(i + 1, j), V(i + 1, j + 1), V(i, j + 1)))
    return simplicial(faces)


def torus_3x3():
    def V(i, j):
        return 3 * (i % 3) + (j % 3)
    faces = []
    for i in range(3):
        for j in range(3):
            faces.append((V(i, j), V(i + 1, j), V(i, j + 1)))
            faces.append((V(i + 1, j), V(i + 1, j + 1), V(i, j + 1)))
    return simplicial(faces)


RP2_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
OCTA_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
              (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)]


def rp2_wedge_s1():
    (dims, d1, d2), g = simplicial(RP2_FACES)
    n0, n1 = dims[0], dims[1]
    # 加两个顶点 7,8 与三条边 (1,7),(1,8),(7,8)，不加面
    verts = g[0] + [(7,), (8,)]
    verts.sort()
    edges = g[1] + [(1, 7), (1, 8), (7, 8)]
    edges.sort()
    vi = {c: i for i, c in enumerate(verts)}
    ei = {c: i for i, c in enumerate(edges)}
    nd1 = zero(len(verts), len(edges))
    for e, j in ei.items():
        nd1[vi[(e[0],)]][j] = -1
        nd1[vi[(e[1],)]][j] = 1
    nd2 = zero(len(edges), dims[2])
    for jf, c in enumerate(g[2]):
        for i in range(3):
            nd2[ei[c[:i] + c[i + 1:]]][jf] += (-1) ** i
    return ([len(verts), len(edges), dims[2]], nd1, nd2), None


OBJS = [
    ("Fano 复形", fano_complex()[0], "可定向侧"),
    ("SC 立方", sc_cube_cell()[0], "可定向侧"),
    ("T^2 (3x3)", torus_3x3()[0], "可定向侧"),
    ("S^2 (八面体)", simplicial(OCTA_FACES)[0], "可定向侧"),
    ("RP^2 (六点)", simplicial(RP2_FACES)[0], "**不可定向**"),
    ("Klein 瓶", klein_4x4()[0], "**不可定向**"),
    ("RP^2 v S^1", rp2_wedge_s1()[0], "**不可定向**"),
    ("M(Z/4,1)", moore(4), "非流形"),
]


# ==================================================== 臂 1

def arm_1():
    emit("=" * 96)
    emit("臂 1 · 独立交叉核对框架已有的读数（不重推结论，只核对数）")
    emit("=" * 96)
    emit("")
    hdr = "%-16s %-16s %-12s %-12s %-8s %-24s %-14s" % (
        "对象", "V / E / F", "rank d_1", "rank d_2", "chi", "H_*(;Z)", "d_1,d_2 不变因子")
    emit(hdr)
    emit("-" * len(hdr))
    got = {}
    for name, obj, side in OBJS:
        dims, d1, d2 = obj
        r1, r2 = rank_int(d1), rank_int(d2)
        chi = dims[0] - dims[1] + dims[2]
        h = [group_str(*homology_Z(obj, d)) for d in (0, 1, 2)]
        f1 = sorted(set(invariant_factors_int(d1))) if (d1 and d1[0]) else []
        f2 = sorted(set(invariant_factors_int(d2))) if (d2 and d2[0]) else []
        got[name] = dict(dims=dims, r1=r1, r2=r2, chi=chi, h=h, f1=f1, f2=f2)
        emit("%-16s %-16s %-12d %-12d %-8d %-24s %-14s" % (
            name, "%d / %d / %d" % tuple(dims), r1, r2, chi, str(h),
            "%s / %s" % (f1, f2)))
    emit("")
    # F2：d_1 d_2 = 0
    bad_dd = [n for n, obj, _ in OBJS
              if any(any(x != 0 for x in r) for r in (mm(obj[1], obj[2]) or [[0]]))]
    gate("F2  d_1 d_2 = 0 逐格成立", not bad_dd, "违例对象 %s" % (bad_dd or "无"))

    F = got["Fano 复形"]
    S = got["SC 立方"]
    emit("  与框架逐项对照：")
    emit("    `W² §4.5(4)`   Fano: H = (Z, Z^8, 0)、chi = -7、SNF 对角全 1")
    emit("                   实算: H = %s、chi = %d、不变因子 %s / %s"
         % (F["h"], F["chi"], F["f1"], F["f2"]))
    emit("    `互洽（二）:540` Fano: rank(d_1) = 6, rank(d_2) = 7")
    emit("                   实算: rank(d_1) = %d, rank(d_2) = %d" % (F["r1"], F["r2"]))
    emit("    `互洽（二）:541` SC:   V=8 E=12 F=6, rank(d_1)=7, rank(d_2)=5, "
         "beta=(1,0,1), chi=2")
    emit("                   实算: V=%d E=%d F=%d, rank(d_1)=%d, rank(d_2)=%d, "
         "H=%s, chi=%d" % (S["dims"][0], S["dims"][1], S["dims"][2],
                           S["r1"], S["r2"], S["h"], S["chi"]))
    emit("")
    ok_f = (F["h"] == ["Z", "Z^8", "0"] and F["chi"] == -7
            and F["r1"] == 6 and F["r2"] == 7
            and F["f1"] == [1] and F["f2"] == [1])
    ok_s = (S["dims"] == [8, 12, 6] and S["r1"] == 7 and S["r2"] == 5
            and S["h"] == ["Z", "0", "Z"] and S["chi"] == 2)
    gate("P1/F1  Fano 与框架 `W²`+`互洽（二）` 逐项一致", ok_f)
    gate("P2/F1  SC 立方与框架 `互洽（二）:541` 逐项一致", ok_s)
    K = got["Klein 瓶"]
    gate("P3  Klein 瓶：chi = 0，H_1 = Z (+) Z/2（有挠）",
         K["chi"] == 0 and K["h"][1] == "Z+Z/2")

    # F3（v542 补上：原先只在 docstring 声明，正文零调用）
    # 逐条边枚举它落在几个面里；闭曲面判据要求每边恰 2 面。
    def edge_face_hist(g):
        cnt = {e: 0 for e in g[1]}
        for f in g[2]:
            for i in range(3):
                cnt[f[:i] + f[i + 1:]] += 1
        hist = {}
        for v in cnt.values():
            hist[v] = hist.get(v, 0) + 1
        return dict(sorted(hist.items()))

    _, gK = klein_4x4()
    histK = edge_face_hist(gK)
    emit("  Klein 瓶每条边所在面数的分布 {面数: 边数} = %s" % histK)
    gate("F3  Klein 每边恰 2 面（闭曲面判据）", list(histK) == [2],
         "边 %d 条逐条枚举" % len(gK[1]))
    # 证伪臂：删掉一个面（造出一个边界圈），该判据必 FAIL
    gK_cut = {0: gK[0], 1: gK[1], 2: gK[2][1:]}
    histC = edge_face_hist(gK_cut)
    emit("  证伪臂（删去第一个面）：分布 = %s" % histC)
    gate("F3-证伪臂  删一个面 ⟹ 出现只在 1 个面里的边，F3 必 FAIL", list(histC) != [2],
         "预期 FAIL 格 = 被删面的 3 条边（面数 1）")
    return got


# ==================================================== 臂 2

def arm_2(got):
    emit("")
    emit("=" * 96)
    emit("臂 2 · 把「传递无损」这把尺架在两侧 · 填 `边界层析:239` 的缺口")
    emit("=" * 96)
    emit("")
    emit("  指数 [ker d_1 : im d_2] = 「这个 1-圈被 2D 填了几次才填上」（第 12 轮判据）")
    emit("")
    hdr = "%-16s %-16s %-16s %-14s %-22s" % (
        "对象", "定向性", "H_1(;Z)", "指数", "「填了几次」")
    emit(hdr)
    emit("-" * len(hdr))
    idx_bad = []
    for name, obj, side in OBJS:
        h = homology_Z(obj, 1)
        tors = h[1]
        prod = 1
        for t in tors:
            prod *= t
        idx = prod if h[0] == 0 or tors else 1
        if not tors:
            idx = 1
        if name in ("Fano 复形", "SC 立方") and idx != 1:
            idx_bad.append(name)
        emit("%-16s %-16s %-16s %-14s %-22s" % (
            name, side, group_str(*h), idx,
            "一次就填上" if idx == 1 else "**填 %d 次才填上**" % idx))
    emit("")
    gate("F4  Fano 与 SC 的指数 = 1（框架「无挠贯穿」这句成立）", not idx_bad)
    emit("  ==> **可定向侧四个对象指数全为 1 ==> 第 11-12 轮那把尺在它们上无鉴别力。**")
    emit("      读出「无损」是**探测器沉默**，不是测量。")
    emit("      这正是 `边界层析:239` 逐字登记的：「无挠贯穿全链的结论同时意味着")
    emit("      『没在会出问题的地方测过』」。")
    emit("")

    # 反解损失
    emit("  反解损失（该环读数相同而 Z 读数不同的对数）：")
    names = [n for n, _, _ in OBJS]
    objd = {n: o for n, o, _ in OBJS}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def rz(n):
        return tuple(group_str(*homology_Z(objd[n], d)) for d in (0, 1, 2))

    def rm(n, m):
        return tuple(group_str(*homology_mod_m(objd[n], d, m)) for d in (0, 1, 2))

    sepZ = {(a, b) for a, b in pairs if rz(a) != rz(b)}
    emit("    对象 %d 个，%d 对；sep(Z) = %d" % (len(names), len(pairs), len(sepZ)))
    hdr2 = "%-10s %-14s %-40s" % ("环", "反解损失", "丢掉的对（举例）")
    emit("    " + hdr2)
    emit("    " + "-" * len(hdr2))
    for m in (2, 3, 4, 8, 9):
        s = {(a, b) for a, b in pairs if rm(a, m) != rm(b, m)}
        miss = sorted(sepZ - s)
        emit("    %-10s %-14s %-40s" % (
            "Z/%d" % m, "%d 对" % len(miss),
            "; ".join("%s / %s" % p for p in miss[:2]) + ("  ..." if len(miss) > 2 else "")))
    emit("    %-10s %-14s %-40s" % ("Z", "0 对", "**无损**"))
    emit("")
    unsep = [(a, b) for a, b in pairs if rz(a) == rz(b)]
    emit("    ⚠ **Z 也分不开的对**：%s" % (unsep if unsep else "无"))
    for a, b in unsep:
        emit("       %s = %s = %s" % (a, b, rz(a)))
    emit("       ==> 这一对需要杯积配对（第 15 轮：秩 2 vs 1），**同调这把尺到此为止**。")
    emit("")
    gate("P4  Klein / RP^2vS^1 是 Z 也分不开的那一对",
         len(unsep) == 1 and set(unsep[0]) == {"Klein 瓶", "RP^2 v S^1"},
         "填 `边界层析:239` 的不可定向侧")


# ==================================================== main

def main():
    emit("lossless_transmission_on_fano_sc_and_the_nonorientable_side.py")
    emit("")
    emit("用框架的几何构造（Fano · SC）检查传递无损；先查框架有没有资料。")
    emit("查过了 —— 框架有四处，且 `边界层析:239` 已把「不可定向侧从未算过」登记为待验缺口。")
    emit("本脚本只做两件：交叉核对框架的数 · 把尺架到两侧。")
    emit("")
    got = arm_1()
    arm_2(got)

    emit("")
    emit("=" * 96)
    emit("同名栏")
    emit("=" * 96)
    emit("  · 本脚本的「SC」= `互洽（二）:541` 的 8 点立方胞复形，")
    emit("    **不是** BCC、不是 W^2、不是无穷 SC 晶格。")
    emit("  · 本脚本的「Fano 复形」= `W² §4.5(4)` 的单 Fano 复形（7点21边7面），")
    emit("    **不是** 握手 Fano（= T^2，`W² §4.5(3)`）。")
    emit("  · 「Klein」在框架里有两个：**Klein 四次曲线**（`互洽矩阵 16D` · `维度树 H.7`）")
    emit("    与 **Klein 瓶**（`S⁰串联:1480` Sq^1 分类表的非定向栏）。本脚本用的是后者。")

    emit("")
    emit("=" * 96)
    emit("闸门汇总")
    emit("=" * 96)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("lossless_transmission_on_fano_sc_and_the_nonorientable_side_results.txt",
              "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
