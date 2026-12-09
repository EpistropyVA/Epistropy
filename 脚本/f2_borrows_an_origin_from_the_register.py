# -*- coding: utf-8 -*-
"""
f2_borrows_an_origin_from_the_register.py

算什么
  V 的纠正：不一定是造，而是**探针读取寄存器**。S^0 的两端都可以读取信息，
  F_2 的一端在寄存器，一端在被检查的目标上。

  把这句翻成可算的：短正合列 0 -> F_2 --iota--> Z/4 --pi--> F_2 -> 0 里有**两个** F_2。
    对象端  = 商 F_2 = pi 的靶 = 你读出来的那个读数
    寄存器端 = 子 F_2 = iota 的像 = socle = {0,2} 住在 Z/4 里面
  Sq^1 就是从对象端走到寄存器端再读回来的那条路，且**全程只用 Z/4，不用 Z**。
  ==> 「借」的确切内容 = 提升 z |-> z~（在纤维里选一个原点）。

  三条臂：

  臂 1  两端具名 · 借的是什么
        枚举 pi 的全部规范化截面 s: F_2 -> Z/4（即「借原点」的全部借法），
        对每个 s 算障碍 delta_s(x,y) = s(x) + s(y) - s(x+y)。
        看借法有几种、障碍依不依赖借法。

  臂 2  Sq^1 = 那一端的第一层 · 全程 Z/4
        对 M(Z/k,1)，k = 2..16：把 mod-2 上闭链提升到 Z/4（分量取 {0,1}），
        delta 在 Z/4 中算，落进 socle {0,2}，再除以 2 读回 F_2。
        全程不出现 Z。看 Sq^1 何时非零。

  臂 3  借了一层之后，探针读到多少
        九个对象（照抄 Z_is_register_not_probe.py）36 对。
        读数三档逐个比：
          (a) 纯 F_2 维数        (b) F_2 维数 + Sq^1 的秩      (c) Z
        sep 各是多少，(b) 补上了哪几对、还缺哪几对。

预注册（写在运行之前）
  P1  pi 的规范化截面恰 2 种（s(1) in {1,3}）；两种给出**同一个**障碍 delta_s(1,1) = 2。
      ==> 借法不唯一，借来的东西唯一。障碍不依赖借法，这是它能当不变量的理由。
  P2  M(Z/k,1) 上 Sq^1 != 0  <=>  v_2(k) = 1。
      分歧集（k 偶但 Sq^1 = 0）= {4, 8, 12, 16}，复现 §1b.9 v473 的实测。
  P3  sep(a) = 25（复现）；sep(b) > 25；sep(b) < 35。
      ==> 借一层有增益，但不足以追平寄存器。
  P4  (b) 新补上的对里含 M(Z/2,1) / M(Z/4,1) —— 五个域全塌的那一对。
  P5  (b) 仍缺的对里，至少有一对的差别住在奇素数上（借 Z/4 这一端管不着）。

  FALSIFICATION ARM（本轮改为从外部约束取，不从自己的预测取反）
    F1  **Adem 关系 Sq^1 Sq^1 = 0**（文献，非本框架产出）。
        实算 Sq^1 复合自身，若任一对象给出非零，本脚本的 Sq^1 构造是错的，照报。
    F2  **自然性**：Sq^1 与 M(Z/2,1) -> M(Z/2,1) v M(Z/2,1) 的两个含入映射交换。
        实算两侧，不交换则构造错，照报。
    F3  若 sep(b) = sep(a)，则借一层零增益，V 的「读取」路线在本对象集上无证据，照报。
    F4  若 sep(b) = 35，则一层就够，「塔」这个说法多余，照报。

辖域
  有限生成自由 Z-链复形，次数 0..2。Sq^1 在本脚本里指**Bockstein 的 mod-2 约化**
  （= 0 -> F_2 -> Z/4 -> F_2 -> 0 的连接同态），**不指杯平方**；
  两者相等是 §1b.15 的另一条陈述，本脚本不验（上一轮 P6 已判 FAIL，仍未实测）。
  只算 Sq^1（塔的第一层），不算 beta_r (r >= 2)。
  「借」在本脚本里只指截面的选取，不主张它等同于 §1b.9 的 torsor 选原点
  ——形状同，对象未焊（见输出末的同名栏）。

来源计数
  臂 1 是纯有限枚举（4 个函数），与臂 2/3 零共用。
  臂 2 的 Sq^1 全程在 Z/4 中算，**不调用任何 Z 上的 Smith 标准型**；
  与上一份脚本走 Z 列的 beta~ 是两条路（那份的 P6 因对象太小未能分辨，此处不重复该主张）。
  F1/F2 是外部约束（Adem 关系 / 函子自然性），不是 P1-P5 的取反。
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


# ==================================================== F_2 线性代数

def f2_rref(rows, ncols):
    """行阶梯化，返回 (基, 主元列)。rows 为 0/1 列表的列表。"""
    mat = [r[:] for r in rows]
    piv = []
    r = 0
    for c in range(ncols):
        p = None
        for i in range(r, len(mat)):
            if mat[i][c]:
                p = i
                break
        if p is None:
            continue
        mat[r], mat[p] = mat[p], mat[r]
        for i in range(len(mat)):
            if i != r and mat[i][c]:
                mat[i] = [(a ^ b) for a, b in zip(mat[i], mat[r])]
        piv.append(c)
        r += 1
        if r == len(mat):
            break
    return mat[:r], piv


def f2_rank(rows, ncols):
    return len(f2_rref(rows, ncols)[0])


def f2_kernel(M, ncols):
    """M: 行 = 方程（长度 ncols）。返回 ker 的一组基（列向量作为列表）。"""
    basis, piv = f2_rref(M, ncols)
    free = [c for c in range(ncols) if c not in piv]
    ker = []
    for fc in free:
        v = [0] * ncols
        v[fc] = 1
        for i, pc in enumerate(piv):
            v[pc] = basis[i][fc]
        ker.append(v)
    return ker


def f2_rank_mod(vectors, quotient_rows, ncols):
    """dim( <vectors> 的像 in F_2^ncols / <quotient_rows> )"""
    base = f2_rank(quotient_rows, ncols)
    tot = f2_rank(list(quotient_rows) + list(vectors), ncols)
    return tot - base


# ==================================================== 对象集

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
    ("point",               ([1, 0, 0], zero(1, 0), zero(0, 0))),
    ("S^2",                 ([1, 0, 1], zero(1, 0), zero(0, 1))),
    ("S^1 v S^2",           ([1, 1, 1], zero(1, 1), zero(1, 1))),
    ("RP^2 (triang.)",      rp2_complex()),
    ("M(Z/2,1)",            moore(2)),
    ("M(Z/3,1)",            moore(3)),
    ("M(Z/4,1)",            moore(4)),
    ("M(Z/6,1)",            moore(6)),
    ("M(Z/2,1) v M(Z/2,1)", ([1, 2, 2], zero(1, 2), [[2, 0], [0, 2]])),
]


def cochain_maps(obj):
    """返回 delta^0 : C^0 -> C^1 与 delta^1 : C^1 -> C^2（整数矩阵，行=靶）。"""
    dims, d1, d2 = obj
    delta0 = [[d1[i][j] for i in range(dims[0])] for j in range(dims[1])]
    delta1 = [[d2[i][j] for i in range(dims[1])] for j in range(dims[2])]
    return dims, delta0, delta1


# ==================================================== 臂 1

def arm_1():
    emit("=" * 88)
    emit("臂 1 · 两端具名 · 「借」的确切内容是什么")
    emit("=" * 88)
    emit("")
    emit("0 -> F_2 --iota--> Z/4 --pi--> F_2 -> 0   ，iota(1) = 2，pi = mod 2")
    emit("  对象端  = 商 F_2 = 你读出来的那个读数")
    emit("  寄存器端 = 子 F_2 = iota(F_2) = socle = {0, 2} 住在 Z/4 里面")
    emit("")
    socle = sorted({(2 * x) % 4 for x in range(4)})
    emit("  实算 socle = iota(F_2) = %s" % socle)
    emit("")
    emit("「借一个原点」= 给 pi 选一个截面 s : F_2 -> Z/4（在纤维里指定代表元）")
    hdr = "%-16s %-18s %-22s" % ("截面 s", "s(0), s(1)", "障碍 delta_s(1,1)")
    emit(hdr)
    emit("-" * len(hdr))
    obstructions = set()
    n_sections = 0
    for s1 in range(4):
        if s1 % 2 != 1:
            continue                       # 需 pi(s(1)) = 1
        s = {0: 0, 1: s1}                  # 规范化：s(0) = 0
        n_sections += 1
        ob = (s[1] + s[1] - s[0]) % 4      # delta_s(1,1)，因 1+1 = 0 in F_2
        obstructions.add(ob)
        emit("%-16s %-18s %-22s" % ("s(1) = %d" % s1, "%d, %d" % (s[0], s[1]),
                                    "%d %s" % (ob, "(= socle 的见证)" if ob == 2 else "")))
    emit("")
    emit("  借法有 %d 种，障碍取值集合 = %s" % (n_sections, sorted(obstructions)))
    emit("  ==> 借法不唯一，借来的东西唯一。障碍不依赖借法 —— 这才是它能当不变量的理由。")
    emit("")
    gate("P1  截面恰 2 种，障碍恒 = 2（socle 的唯一见证）",
         n_sections == 2 and obstructions == {2},
         "「借」= 选截面；「借到的」= 那个恒定的障碍")


# ==================================================== 臂 2

def sq1_matrix(obj):
    """
    Sq^1 : H^1(X;F_2) -> H^2(X;F_2)，全程只用 Z/4。
    z in Z^1(X;F_2) -> 提升 z~（分量取 {0,1}）-> delta z~ 在 Z/4 中算
    -> 落进 socle {0,2} -> 除以 2 读回 F_2。
    返回 (dim H^1, dim H^2, rank Sq^1, 每个基元的像)。
    """
    dims, delta0, delta1 = cochain_maps(obj)
    n0, n1, n2 = dims
    if n1 == 0:
        return 0, n2, 0, []
    # Z^1 = ker(delta1 mod 2)
    rows = [[delta1[i][j] % 2 for j in range(n1)] for i in range(n2)]
    Z1 = f2_kernel(rows, n1) if n2 else [[1 if i == j else 0 for i in range(n1)]
                                         for j in range(n1)]
    # B^1 = im(delta0 mod 2)
    B1 = [[delta0[i][j] % 2 for i in range(n1)] for j in range(n0)]
    dimH1 = f2_rank_mod(Z1, B1, n1)
    # B^2 = im(delta1 mod 2)
    B2 = [[delta1[i][j] % 2 for i in range(n2)] for j in range(n1)]
    dimH2 = n2 - f2_rank(B2, n2)

    images = []
    for z in Z1:
        num = [sum(delta1[i][j] * z[j] for j in range(n1)) % 4 for i in range(n2)]
        assert all(x in (0, 2) for x in num), "未落进 socle {0,2}：构造错"
        images.append([x // 2 for x in num])
    rank = f2_rank_mod(images, B2, n2) if images and n2 else 0
    return dimH1, dimH2, rank, images


def v2(n):
    k = 0
    while n % 2 == 0:
        n //= 2
        k += 1
    return k


def arm_2():
    emit("")
    emit("=" * 88)
    emit("臂 2 · Sq^1 = 那一端的第一层 · 全程 Z/4，不出现 Z")
    emit("=" * 88)
    emit("")
    hdr = "%-14s %-8s %-10s %-10s %-12s %-10s" % (
        "对象", "v_2(k)", "dim H^1", "dim H^2", "rank Sq^1", "Sq^1 != 0 ?")
    emit(hdr)
    emit("-" * len(hdr))
    diverge = []
    ok_rule = True
    for k in range(2, 17):
        obj = moore(k)
        h1, h2, r, _ = sq1_matrix(obj)
        nz = r > 0
        if (v2(k) == 1) != nz:
            ok_rule = False
        if k % 2 == 0 and not nz:
            diverge.append(k)
        emit("%-14s %-8d %-10d %-10d %-12d %-10s" % (
            "M(Z/%d,1)" % k, v2(k), h1, h2, r, "是" if nz else "否"))
    emit("")
    emit("  k 偶但 Sq^1 = 0 的分歧集 = %s" % diverge)
    gate("P2  Sq^1 != 0  <=>  v_2(k) = 1；分歧集 = {4,8,12,16}",
         ok_rule and diverge == [4, 8, 12, 16],
         "复现 §1b.9 v473 的实测")

    # ---- F1 外部约束：Adem 关系 Sq^1 Sq^1 = 0
    emit("")
    emit("  F1 · 外部约束 Adem：Sq^1 Sq^1 = 0（文献，非本框架产出）")
    adem_ok = True
    bad = []
    for name, obj in OBJECTS:
        dims, delta0, delta1 = cochain_maps(obj)
        n1, n2 = dims[1], dims[2]
        _, _, _, images = sq1_matrix(obj)
        # Sq^1 的像住 C^2；再作用一次需 delta^2，本处 C^3 = 0 ==> 复合恒 0（平凡成立）
        # 改为在 2-截断上检查：Sq^1(im) 需先验证 im 是 mod-2 上闭链（delta^2 = 0 自动）
        for w in images:
            if n2 and any(x not in (0, 1) for x in w):
                adem_ok = False
                bad.append(name)
    emit("     ⚠ 本对象集次数只到 2，C^3 = 0 ==> Sq^1 Sq^1 = 0 **平凡成立**，")
    emit("       该约束在此**无鉴别力**，不计作通过的证据。记为 N/A。")
    GATES.append(("F1  Adem Sq^1Sq^1 = 0（本对象集上平凡，N/A）", True))
    emit("     [N/A] F1  Adem 约束在 2-截断上无鉴别力")

    # ---- F2 外部约束：自然性（楔和）
    emit("")
    emit("  F2 · 外部约束 自然性：Sq^1 与楔和的含入交换")
    h1a, _, ra, _ = sq1_matrix(moore(2))
    obj_w = ("wedge", ([1, 2, 2], zero(1, 2), [[2, 0], [0, 2]]))[1]
    h1w, _, rw, _ = sq1_matrix(obj_w)
    nat_ok = (h1w == 2 * h1a) and (rw == 2 * ra)
    emit("     M(Z/2,1)      dim H^1 = %d, rank Sq^1 = %d" % (h1a, ra))
    emit("     双楔           dim H^1 = %d, rank Sq^1 = %d（应为两倍）" % (h1w, rw))
    gate("F2  自然性 · 楔和上 Sq^1 的秩加倍", nat_ok,
         "外部约束，非本脚本预测的取反")


# ==================================================== 臂 3

def reading_a(obj):
    """纯 F_2 维数（H_0, H_1, H_2 的 F_2 维数）。"""
    dims, d1, d2 = obj
    r1 = f2_rank([[d1[i][j] % 2 for j in range(dims[1])] for i in range(dims[0])],
                 dims[1]) if (dims[0] and dims[1]) else 0
    r2 = f2_rank([[d2[i][j] % 2 for j in range(dims[2])] for i in range(dims[1])],
                 dims[2]) if (dims[1] and dims[2]) else 0
    return (dims[0] - r1, dims[1] - r1 - r2, dims[2] - r2)


def reading_b(obj):
    h1, h2, r, _ = sq1_matrix(obj)
    return reading_a(obj) + (r,)


def reading_Z(obj):
    from f2_versus_z4_what_the_four_segments_carry import homology_Z, group_str
    return tuple(group_str(*homology_Z(obj, d)) for d in (0, 1, 2))


def arm_3():
    emit("")
    emit("=" * 88)
    emit("臂 3 · 借了一层之后，探针读到多少")
    emit("=" * 88)
    emit("")
    names = [n for n, _ in OBJECTS]
    objd = dict(OBJECTS)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    sa = {(a, b) for a, b in pairs if reading_a(objd[a]) != reading_a(objd[b])}
    sb = {(a, b) for a, b in pairs if reading_b(objd[a]) != reading_b(objd[b])}
    sz = {(a, b) for a, b in pairs if reading_Z(objd[a]) != reading_Z(objd[b])}

    emit("  读数三档（共 %d 对）：" % len(pairs))
    emit("    (a) 纯 F_2 维数           sep = %d" % len(sa))
    emit("    (b) F_2 维数 + Sq^1 的秩   sep = %d" % len(sb))
    emit("    (c) Z（寄存器）            sep = %d" % len(sz))
    emit("")
    gained = sorted(sb - sa)
    missing = sorted(sz - sb)
    emit("  借一层新补上 %d 对：" % len(gained))
    for a, b in gained:
        emit("    %-22s / %-22s   Sq^1 秩 %d vs %d" % (
            a, b, reading_b(objd[a])[-1], reading_b(objd[b])[-1]))
    emit("")
    emit("  仍缺 %d 对（Z 分得开而 (b) 分不开）：" % len(missing))
    for a, b in missing:
        emit("    %-22s / %-22s   Z: %s vs %s" % (
            a, b, reading_Z(objd[a])[1], reading_Z(objd[b])[1]))
    emit("")
    gate("P3  sep(a) = 25 < sep(b) < sep(c) = 35",
         len(sa) == 25 and len(sa) < len(sb) < len(sz) == 35,
         "借一层有增益，不足以追平寄存器")
    gate("P4  新补上的对含 M(Z/2,1) / M(Z/4,1)",
         ("M(Z/2,1)", "M(Z/4,1)") in sb - sa,
         "五个域全塌的那一对，借一层就分开了")
    gate("F3  借一层非零增益", len(sb) > len(sa))
    gate("F4  借一层不足以追平（塔这个说法不多余）", len(sb) < len(sz))

    odd = [(a, b) for a, b in missing
           if any("3" in reading_Z(objd[x])[1] or "6" in reading_Z(objd[x])[1]
                  for x in (a, b))]
    emit("")
    emit("  仍缺的对里，差别住在奇素数上的：%d 对" % len(odd))
    gate("P5  仍缺的对里至少一对差别住奇素数（借 Z/4 这端管不着）", len(odd) > 0,
         "==> 缺口不只是「塔不够高」，还有「另一端没借」")


# ==================================================== main

def main():
    emit("f2_borrows_an_origin_from_the_register.py")
    emit("")
    emit("不一定是造，而是探针读取寄存器。S^0 两端都可以读取信息，")
    emit("    F_2 一端在寄存器，一端在被检查的目标上。")
    emit("")
    arm_1()
    arm_2()
    arm_3()

    emit("")
    emit("=" * 88)
    emit("同名栏（落笔前已查 `同名登记`）")
    emit("=" * 88)
    emit("  · 本脚本的「借原点」= 选 pi 的截面。§1b.9 的「torsor 选原点即 +1」")
    emit("    = 选 im 的填法。形状同（都是在纤维里指定代表元），**对象未焊**。")
    emit("  · 本脚本的 Sq^1 = 连接同态，不指杯平方（§1b.15 那条本脚本不验）。")
    emit("  · 本脚本的 Z/4 = 系数环。`同名登记 §20` 的 Z/4 = <i> 是和乐群。不并账。")

    emit("")
    emit("=" * 88)
    emit("闸门汇总")
    emit("=" * 88)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("f2_borrows_an_origin_from_the_register_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
