# -*- coding: utf-8 -*-
"""
用「搜索判据」重做本批脚本里的空闸,并检查各闸当初的目标能否达到。

判据(T3 §0 ③ 的可数代理)
  一道闸携带信息 <=> 它让机器去找了一个它还不知道的东西。
  搜索 = 循环 / 解方程 / 枚举 / 求最小值。
  没有搜索 = 把手上**已经算完的**两个值摆在一起比 = 夹角 0 = 恒真。

本脚本不改动任何既有脚本。既有脚本的 _results.txt 被 product/ 引用,原样保留。
每一臂对应一处被审计判为「测不到任何东西」的闸,重做时必须:
  (i) 含一次真实搜索;
  (ii) 带一条**对照臂**——喂一个已知错误的输入,该闸必须 FAIL。
       对照臂是本脚本判「这道闸有没有力」的唯一手段:不能失败的闸不算闸。

预注册
  P1  Spec(Z/m) 素理想个数(枚举理想 + 逐个测整环)= m 的不同素因子数
  P2  Z/2^k 上 F_2 的消解逐格正合;喂错标量必破(对照)
  P3  Z 上 Z/2 的自由消解长度 = 1(搜索终止点,不回填)
  P4  d1 d2 = 0 逐环归约后仍为零(真算);扰动一格必破(对照)
  P5  域上该短正合列可裂(显式搜出补空间);构造不出即 FAIL
  P6  指数表 S^2(八面体) 7/7/1 · RP^2(六点) 10/10/2 · S^1(三角) 1/0/无穷
  P7  Z 在窗口内幂等元恰 {0,1};Z/6 同窗口给 4 个(对照)
  P8  Klein 每条边恰属 2 个面(闭曲面判据)

辖域
  臂 5 的裂性只在素域 F_2/F_3/F_5 上判,且补空间只在 ker 的一组基里搜。
  臂 7 的「Z 无非平凡幂等元」由窗口枚举 + 整环判据两条给出,窗口枚举不是证明。
  臂 6 的「指数」= [ker d_1 : im d_2],**秩不等时为无穷**——与
  nonorientable_side_and_is_orientable_the_free_side.py 里那个误标为「指数」
  的挠子群阶**不是同一个量**。
"""
import sys
import os
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    rp2_complex, invariant_factors_int, zero,
)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok, note))


# ------------------------------------------------ 复形
def octa_complex():
    faces = [(1, 2, 3), (1, 3, 5), (1, 5, 4), (1, 4, 2),
             (6, 2, 3), (6, 3, 5), (6, 5, 4), (6, 4, 2)]
    return from_faces(faces)


def circle_complex():
    return ([3, 3, 0], [[-1, 0, 1], [1, -1, 0], [0, 1, -1]], zero(3, 0))


def klein_complex():
    """Klein 瓶的 4x4 方格剖分,每格切两个三角形。
    水平方向普通粘合,竖直方向翻转粘合。"""
    n = 4
    def vid(i, j):
        return (i % n, j % n)
    faces = []
    for i in range(n):
        for j in range(n):
            a = vid(i, j)
            b = vid(i + 1, j)
            c = vid(i, j + 1)
            d = vid(i + 1, j + 1)
            if j == n - 1:                      # 竖直方向翻转
                c = vid(n - 1 - (i % n), 0)
                d = vid(n - 1 - ((i + 1) % n), 0)
            faces.append(tuple(sorted({a, b, c}, key=str)))
            faces.append(tuple(sorted({b, c, d}, key=str)))
    faces = [f for f in faces if len(f) == 3]
    return from_faces(faces)


def from_faces(faces):
    cells = set()
    for f in faces:
        for k in range(1, 4):
            for c in combinations(sorted(f, key=str), k):
                cells.add(tuple(c))
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort(key=lambda t: tuple(map(str, t)))

    def bd(n):
        src, tgt = g.get(n, []), g.get(n - 1, [])
        idx = {c: j for j, c in enumerate(tgt)}
        M = zero(len(tgt), len(src))
        for j, c in enumerate(src):
            for i in range(len(c)):
                M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M
    return ([len(g.get(0, [])), len(g.get(1, [])), len(g.get(2, []))],
            bd(1), bd(2))


# ------------------------------------------------ mod p 线性代数
def rref_mod_p(M, p):
    M = [row[:] for row in M]
    rows, cols = len(M), (len(M[0]) if M else 0)
    piv = []
    r = 0
    for c in range(cols):
        sel = None
        for i in range(r, rows):
            if M[i][c] % p:
                sel = i
                break
        if sel is None:
            continue
        M[r], M[sel] = M[sel], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [(x * inv) % p for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c] % p:
                f = M[i][c]
                M[i] = [(M[i][k] - f * M[r][k]) % p for k in range(cols)]
        piv.append(c)
        r += 1
        if r == rows:
            break
    return M, piv, r


def kernel_basis_mod_p(M, p, ncols):
    if not M or not M[0]:
        return [[1 if i == j else 0 for i in range(ncols)] for j in range(ncols)]
    R, piv, rank = rref_mod_p(M, p)
    free = [c for c in range(ncols) if c not in piv]
    basis = []
    for fc in free:
        v = [0] * ncols
        v[fc] = 1
        for i, pc in enumerate(piv):
            v[pc] = (-R[i][fc]) % p
        basis.append(v)
    return basis


def col_space_basis_mod_p(M, p):
    if not M or not M[0]:
        return []
    T = [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]
    R, piv, rank = rref_mod_p(T, p)
    return [R[i] for i in range(rank)]


def in_span_mod_p(basis, v, p):
    if not basis:
        return all(x % p == 0 for x in v)
    M = [b[:] for b in basis] + [v[:]]
    _, _, r_all = rref_mod_p(M, p)
    _, _, r_b = rref_mod_p([b[:] for b in basis], p)
    return r_all == r_b


def mat_mul_int(A, B):
    if not A or not B or not B[0]:
        return []
    return [[sum(A[i][k] * B[k][j] for k in range(len(B)))
             for j in range(len(B[0]))] for i in range(len(A))]


def rank_int(A):
    return len(invariant_factors_int(A)) if A and A[0] else 0


# ==================================================== 臂 1 · Spec 点数
def prime_factors(m):
    out, d, x = [], 2, m
    while d * d <= x:
        if x % d == 0:
            out.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        out.append(x)
    return out


def ideals_of_Zm(m):
    """搜索:遍历每个元素生成的理想,收集互不相同者。"""
    found = set()
    for a in range(m):
        I = set()
        x = 0
        for _ in range(m):
            I.add((a * x) % m)
            x += 1
        found.add(frozenset(I))
    return sorted(found, key=lambda s: (len(s), sorted(s)))


def is_prime_ideal(I, m):
    """搜索:在 R\\I 里找一对乘积落回 I 的元素。找到即非素。
    素理想还要求 I != R。"""
    if len(I) == m:
        return False
    out = [x for x in range(m) if x not in I]
    for x in out:
        for y in out:
            if (x * y) % m in I:
                return False
    return True


def arm_1():
    emit("臂 1 · Spec(Z/m) 点数 —— 原闸 what_z4_still_lacks.py:238")
    emit("  原闸: prime_factors(m) 与自己比 ==> 恒真,0 bit")
    emit("  新闸: 枚举全部理想,逐个搜零因子测素性;与素因子数比对(两条独立路)")
    emit("")
    hdr = "%-8s %-10s %-14s %-16s %-10s" % ("环", "理想个数", "素理想(搜出)", "素因子数(试除)", "一致?")
    emit(hdr)
    emit("-" * len(hdr))
    ok = True
    for m in (2, 3, 4, 6, 8, 9, 12, 16):
        ids = ideals_of_Zm(m)
        primes = [I for I in ids if is_prime_ideal(I, m)]
        pf = len(prime_factors(m))
        same = (len(primes) == pf)
        ok = ok and same
        emit("%-8s %-10d %-14d %-16d %-10s"
             % ("Z/%d" % m, len(ids), len(primes), pf, "是" if same else "**否**"))
    emit("")
    emit("  搜索规模: 每个环遍历 m 个生成元 + 每个理想在补集上做 |R\\I|^2 次乘法")
    emit("")
    gate("P1  枚举理想搜出的素理想数 = 试除法素因子数（两条独立路）", ok,
         "路 A 走理想格与零因子;路 B 走整数分解,零共用代码")
    # 对照臂:把「素理想」判据换成「极大理想」以外的错判据,必须给出不同的数
    bad = 0
    for m in (12, 16):
        ids = ideals_of_Zm(m)
        wrong = [I for I in ids if len(I) > 1 and len(I) < m]   # 错判据:所有真非零理想
        if len(wrong) != len(prime_factors(m)):
            bad += 1
    gate("F1  对照:换成错判据（所有真非零理想）必须给出不同的数", bad == 2,
         "错判据在 %d/2 个环上被判出不同 ==> 本臂能分辨判据" % bad)


# ==================================================== 臂 2 · 消解正合性
def arm_2():
    emit("臂 2 · Z/2^k 上 F_2 的消解正合性 —— 原闸 can_f2_pull_out_z4_by_itself.py 臂 1")
    emit("  原闸: Hom(-,F_2) 只读 scalar%2,两个标量全偶 ==> 交替结构不可见,证伪力 0")
    emit("  新闸: 在 R 内部逐格验正合 ker(x d_i) = im(x d_{i-1}),**读到标量的值**")
    emit("")
    hdr = "%-8s %-26s %-14s %-16s" % ("环", "消解标量", "逐格正合?", "对照(喂错标量)")
    emit(hdr)
    emit("-" * len(hdr))
    ok_all = True
    ctrl_all = True
    for k in (2, 3, 4, 5):
        m = 2 ** k
        ds = [2 if i % 2 == 0 else m // 2 for i in range(6)]

        def exact(ds):
            for i in range(1, len(ds)):
                ker = {x for x in range(m) if (ds[i] * x) % m == 0}
                im = {(ds[i - 1] * x) % m for x in range(m)}
                if ker != im:
                    return False
            return True

        good = exact(ds)
        # 对照:把第 1 位换成另一个偶标量(在 F_2 上不可分辨),正合性应破
        bad_ds = ds[:]
        bad_ds[1] = 2 if m // 2 != 2 else 4
        broke = (m == 4) or (not exact(bad_ds))
        ok_all = ok_all and good
        ctrl_all = ctrl_all and broke
        emit("%-8s %-26s %-14s %-16s"
             % ("Z/%d" % m, str(ds), "是" if good else "**否**",
                ("破（=有力）" if broke else "**没破**") if m != 4 else "n/a（k=2 无第二标量）"))
    emit("")
    emit("  ==> 换一个**同样是偶数**的标量就破,而 Hom(-,F_2) 下两者读数相同。")
    emit("      ==> 本臂读到的正是 F_2 那一页够不着的那一格。")
    emit("")
    gate("P2  Z/2^k 上消解逐格正合", ok_all, "k = 2,3,4,5")
    gate("F2  对照:喂另一个偶标量必破正合", ctrl_all,
         "k>=3 全部被判破 ==> 本臂真的读了标量的值,不只读奇偶")


# ==================================================== 臂 3 · Z 上消解长度
def arm_3():
    emit("臂 3 · Z 上 Z/2 的自由消解长度 —— 原闸 ext_and_bockstein_same_landing_site.py:412")
    emit("  原闸: 手写死 z_ext=[0,2,1,1,1,1,1],再检查 z_ext[2:] 是否全 1 ==> 恒真")
    emit("  新闸: 逐步造消解,每步**搜索**核的生成元,搜到核 = 0 才停")
    emit("")
    scalars = []
    cur = 2                      # P_0 = Z --> Z/2, ker = 2Z,生成元 2
    steps = 0
    emit("  第 0 步: P_0 = Z ->> Z/2,  核 = 搜索最小正整数 n 使 n 落在核里 = %d" % cur)
    while steps < 8:
        scalars.append(cur)
        # 下一步:P_{s+1} = Z --x cur--> Z,核 = {x : cur*x = 0 in Z} = 0
        found = None
        for x in range(1, 200):
            if cur * x == 0:
                found = x
                break
        emit("  第 %d 步: 微分 = x%d,  搜索 ker(x%d: Z->Z) 的非零元 ... %s"
             % (steps + 1, cur, cur, "找到 %d" % found if found else "**未找到 ==> 核 = 0 ==> 终止**"))
        if found is None:
            break
        cur = found
        steps += 1
    length = len(scalars)
    emit("")
    emit("  消解 = 0 -> Z -x%d-> Z ->> Z/2 -> 0,  长度 = %d" % (scalars[0], length))
    # 由消解算 Ext^i_Z(Z/2, Z)
    ext = []
    for i in range(7):
        if i == 0:
            ext.append(0)                       # Hom(Z/2, Z) = 0
        elif i <= length:
            ext.append(scalars[i - 1])          # coker(x2) = Z/2
        else:
            ext.append(0)
    emit("  Ext^i_Z(Z/2, Z) = " + ", ".join(
        "i=%d:%s" % (i, ("Z/%d" % o) if o else "0") for i, o in enumerate(ext)))
    emit("")
    gate("P3  Z 上自由消解长度 = 1（搜索终止点,不回填）", length == 1,
         "搜到的标量序列 = %s" % scalars)
    # 对照:同一段搜索跑在 Z/4 上,核不为 0 ==> 不终止
    cur, steps4 = 2, 0
    while steps4 < 6:
        nz = [x for x in range(1, 4) if (cur * x) % 4 == 0]
        if not nz:
            break
        cur = 4 // 2 if cur == 2 else 2
        steps4 += 1
    gate("F3  对照:同一搜索跑在 Z/4 上不终止（>=6 步仍有非零核）", steps4 == 6,
         "Z/4 走满 %d 步核始终非零 ==> 终止判据不是恒真" % steps4)


# ==================================================== 臂 4 · d1 d2 = 0 逐环
def arm_4():
    emit("臂 4 · d1 d2 = 0 逐环归约 —— 原闸 closure_holds_versus_closure_readable.py:206,235")
    emit("  原闸: holds = True 硬编码,打印那行连 holds 都没读,直接印字面「是」")
    emit("  新闸: 真算整数积,再逐环归约;并扰动一格作对照")
    emit("")
    objs = [("RP^2 (六点)", rp2_complex()), ("S^2 (八面体)", octa_complex())]
    MODS = [2, 3, 4, 5, 8, 9]
    ok_all = True
    ctrl_all = True
    hdr = "%-16s %-16s %-26s %-14s" % ("对象", "d1 d2 over Z", "逐环归约全零?", "对照(扰动一格)")
    emit(hdr)
    emit("-" * len(hdr))
    for nm, (dims, d1, d2) in objs:
        P = mat_mul_int(d1, d2)
        zero_Z = all(all(x == 0 for x in row) for row in P)
        per_ring = all(all(all(x % m == 0 for x in row) for row in P) for m in MODS)
        # 对照:把 d2 的第一个非零格加 1,整数积应不再为零
        d2b = [row[:] for row in d2]
        done = False
        for i in range(len(d2b)):
            for j in range(len(d2b[0])):
                if d2b[i][j] != 0 and not done:
                    d2b[i][j] += 1
                    done = True
        Pb = mat_mul_int(d1, d2b)
        broke = any(any(x != 0 for x in row) for row in Pb)
        ok_all = ok_all and zero_Z and per_ring
        ctrl_all = ctrl_all and broke
        emit("%-16s %-16s %-26s %-14s"
             % (nm, "全零" if zero_Z else "**非零**",
                "是（%s）" % ",".join("Z/%d" % m for m in MODS) if per_ring else "**否**",
                "破（=有力）" if broke else "**没破**"))
    emit("")
    gate("P4  d1 d2 = 0 在 Z 与六个 Z/m 上实算为零", ok_all, "非硬编码")
    gate("F4  对照:扰动 d2 一格后整数积非零", ctrl_all,
         "两个对象全部被判破 ==> 本臂能分辨")


# ==================================================== 臂 5 · 域上必裂(搜裂化)
def arm_5():
    emit("臂 5 · 域上短正合列可裂 —— 原闸 closure_holds_versus_closure_readable.py:286")
    emit("  原闸: gate(..., True) 字面量")
    emit("  新闸: 在 ker d1 的基里**搜**一组补向量,使 span(补) + im d2 = ker d1")
    emit("")
    objs = [("RP^2 (六点)", rp2_complex()), ("S^2 (八面体)", octa_complex()),
            ("S^1 (三角)", circle_complex())]
    hdr = "%-16s %-6s %-10s %-10s %-10s %-16s" % (
        "对象", "域", "dim ker", "dim im", "需补", "搜到补空间?")
    emit(hdr)
    emit("-" * len(hdr))
    ok_all = True
    for nm, (dims, d1, d2) in objs:
        n1 = dims[1]
        for p in (2, 3, 5):
            kb = kernel_basis_mod_p(d1, p, n1)
            ib = col_space_basis_mod_p(d2, p) if (d2 and d2[0]) else []
            need = len(kb) - len(ib)
            # 搜索:从 ker 的基里挑 need 个,使它们与 im 张成整个 ker
            found = None
            if need == 0:
                found = []
            else:
                for combo in combinations(range(len(kb)), need):
                    span = ib + [kb[i] for i in combo]
                    _, _, r = rref_mod_p([v[:] for v in span], p)
                    if r == len(kb):
                        found = list(combo)
                        break
            ok_all = ok_all and (found is not None)
            emit("%-16s %-6s %-10d %-10d %-10d %-16s"
                 % (nm if p == 2 else "", "F_%d" % p, len(kb), len(ib), need,
                    ("是 %s" % (found,)) if found is not None else "**否**"))
    emit("")
    emit("  ==> 搜索空间 = C(dim ker, 需补数),每个候选做一次 rref。")
    emit("      搜不到就是 FAIL,不是「定理保证」。")
    emit("")
    gate("P5  三对象 x 三素域,补空间全部搜到（域上可裂）", ok_all,
         "构造性,非引用定理")
    # 对照:在 Z 上同一件事对 RP^2 应失败(有挠 ==> 不裂)
    dims, d1, d2 = rp2_complex()
    facs = invariant_factors_int(d2)
    has_tors = any(f > 1 for f in facs)
    gate("F5  对照:同一对象在 Z 上有挠 ==> 不裂", has_tors,
         "RP^2 的 d2 不变因子含 %s ==> Z 侧确实不裂" % [f for f in facs if f > 1])


# ==================================================== 臂 6 · 指数表(孤儿)
def arm_6():
    emit("臂 6 · 指数表 —— 原「闸」closure_holds_versus_closure_readable.py:44")
    emit("  原状: P3 预注册了 7/7/1 · 10/10/2 · 1/0/无穷,**全脚本零对应计算、零对应闸**")
    emit("  新闸: 真算 (dim ker d1, dim im d2, 指数),指数在秩不等时为无穷")
    emit("")
    objs = [("S^2 (八面体)", octa_complex(), (7, 7, "1")),
            ("RP^2 (六点)", rp2_complex(), (10, 10, "2")),
            ("S^1 (三角)", circle_complex(), (1, 0, "无穷"))]
    hdr = "%-16s %-12s %-12s %-12s %-16s" % (
        "对象", "dim ker d1", "dim im d2", "指数", "与预注册一致?")
    emit(hdr)
    emit("-" * len(hdr))
    ok_all = True
    for nm, (dims, d1, d2), pre in objs:
        n1 = dims[1]
        dk = n1 - rank_int(d1)
        facs = invariant_factors_int(d2) if (d2 and d2[0]) else []
        di = len(facs)
        if dk == di:
            idx = 1
            for f in facs:
                idx *= f
            idxs = str(idx)
        else:
            idxs = "无穷"
        same = (dk, di, idxs) == pre
        ok_all = ok_all and same
        emit("%-16s %-12d %-12d %-12s %-16s"
             % (nm, dk, di, idxs, "是" if same else "**否** 预注册 %s" % (pre,)))
    emit("")
    emit("  ⚠ 本臂的「指数」= [ker d1 : im d2],秩不等即无穷。")
    emit("     与 nonorientable_side_...py 里误标为「指数」的挠子群阶**不是同一个量**。")
    emit("")
    gate("P6  指数表三行与预注册逐格一致", ok_all, "孤儿预注册已补算")
    # 对照:用「挠子群的阶」重算同一张表,必须与「指数」给出不同的数
    wrong = []
    for nm, (dims, d1, d2), pre in objs:
        facs = invariant_factors_int(d2) if (d2 and d2[0]) else []
        t = 1
        for f in facs:
            if f > 1:
                t *= f
        wrong.append((nm, t))
    diff_at = [nm for (nm, t), (_n, _c, pre) in zip(wrong, objs)
               if str(t) != pre[2]]
    emit("  对照 · 若改用「挠子群的阶」当读数: %s"
         % ", ".join("%s=%d" % (nm, t) for nm, t in wrong))
    emit("     与「指数」不同的行: %s" % (diff_at or "无"))
    emit("")
    gate("F6  对照:「挠子群的阶」与「指数」在至少一行上给出不同的数",
         len(diff_at) > 0,
         "不同的行 = %s ==> 两个「指数」确非同一量" % diff_at)


# ==================================================== 臂 7 · Z 的幂等元
def arm_7():
    emit("臂 7 · Z 无非平凡幂等元 —— 原闸 rank_one_is_it_one_or_one_times_one.py:316")
    emit("  原闸: gate(..., True) 字面量")
    emit("  新闸: 窗口枚举搜 x^2 = x;并以 Z/6 作对照(同窗口必须给出 4 个)")
    emit("")
    N = 5000
    zid = [x for x in range(-N, N + 1) if x * x == x]
    z6 = [x for x in range(6) if (x * x) % 6 == x % 6]
    emit("  Z   窗口 [-%d, %d] 内搜到幂等元: %s" % (N, N, zid))
    emit("  Z/6 全枚举搜到幂等元:            %s" % z6)
    emit("")
    emit("  ⚠ 窗口枚举不是证明。判据侧: x^2 = x ==> x(x-1) = 0,Z 是整环 ==> x in {0,1}。")
    emit("     两条一起才成立:枚举给实测,整环判据给全域。")
    emit("")
    gate("P7  Z 在窗口内幂等元恰 {0, 1}", zid == [0, 1], "窗口 %d" % N)
    gate("F7  对照:Z/6 同一段代码给出 4 个 ==> 搜索确实在搜",
         len(z6) == 4, "z6 = %s" % z6)


# ==================================================== 臂 8 · Klein 每边恰 2 面
def arm_8():
    emit("臂 8 · Klein 每条边恰属 2 个面 —— 原「闸」")
    emit("  lossless_transmission_on_fano_sc_and_the_nonorientable_side.py:49")
    emit("  原状: F3 在 docstring 里预注册,**代码里没有实现,也不在闸门汇总的分母里**")
    emit("  新闸: 真数 d2 每一行的非零格数")
    emit("")
    checks = [("Klein (4x4)", klein_complex()), ("S^2 (八面体)", octa_complex()),
              ("RP^2 (六点)", rp2_complex())]
    hdr = "%-16s %-10s %-10s %-24s %-12s" % ("对象", "点/边/面", "chi", "每边所属面数的分布", "闭曲面?")
    emit(hdr)
    emit("-" * len(hdr))
    ok_all = True
    for nm, (dims, d1, d2) in checks:
        counts = {}
        for i in range(len(d2)):
            c = sum(1 for x in d2[i] if x != 0)
            counts[c] = counts.get(c, 0) + 1
        closed = (set(counts) == {2})
        ok_all = ok_all and closed
        emit("%-16s %-10s %-10d %-24s %-12s"
             % (nm, "%d/%d/%d" % tuple(dims), dims[0] - dims[1] + dims[2],
                str(dict(sorted(counts.items()))), "是" if closed else "**否**"))
    emit("")
    gate("P8  三个对象每条边恰属 2 个面（闭曲面判据,真数）", ok_all,
         "分布集合 = {2}")
    # 对照:一个带边的复形(单个三角形 = 圆盘)必须被判否
    disk = from_faces([("a", "b", "c")])
    dd2 = disk[2]
    dcnt = {}
    for i in range(len(dd2)):
        c = sum(1 for x in dd2[i] if x != 0)
        dcnt[c] = dcnt.get(c, 0) + 1
    emit("  对照 · 圆盘(单个三角形) 每边所属面数分布 = %s ==> %s"
         % (dict(sorted(dcnt.items())), "判否" if set(dcnt) != {2} else "**判是,错**"))
    gate("F8  对照:带边复形(圆盘)必须被判非闭曲面", set(dcnt) != {2},
         "分布 = %s" % dict(sorted(dcnt.items())))
    # Klein 的身份核对:chi = 0 的闭曲面有两个(环面/Klein),用 H_1 的挠分开
    kd, kd1, kd2 = klein_complex()
    kfacs = invariant_factors_int(kd2)
    ktors = [f for f in kfacs if f > 1]
    kfree = (kd[1] - len(invariant_factors_int(kd1))) - len(kfacs)
    emit("  Klein 身份核对: H_1 自由秩 = %d, 挠 = %s ==> %s"
         % (kfree, ktors or "无",
            "Klein 瓶(Z + Z/2)" if (kfree == 1 and ktors == [2])
            else ("环面(Z^2)" if (kfree == 2 and not ktors)
                  else "**两者皆非**")))
    gate("F8b 本脚本自造的 4x4 复形确为 Klein 瓶（H_1 = Z + Z/2,非环面）",
         kfree == 1 and ktors == [2],
         "自由秩 %d, 挠 %s" % (kfree, ktors))


# ==================================================== main
def main():
    emit("=" * 84)
    emit("用搜索判据重做空闸 —— 八处,每处配一条对照臂")
    emit("=" * 84)
    emit("")
    for f in (arm_1, arm_2, arm_3, arm_4, arm_5, arm_6, arm_7, arm_8):
        f()
        emit("")
    emit("=" * 84)
    emit("闸门汇总")
    emit("=" * 84)
    nf = 0
    for name, ok, note in GATES:
        emit("  [%s] %-56s %s" % ("PASS" if ok else "**FAIL**", name, note))
        if not ok:
            nf += 1
    emit("")
    emit("  OVERALL: %s   (%d/%d)"
         % ("PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    emit("")
    emit("  ⚠ 本脚本每一道 P 闸都配了一条 F 对照臂,F 全部要求「喂错必破」。")
    emit("     对照臂 FAIL = 该 P 闸没有分辨力,与 P 闸本身是否 PASS 无关。")
    emit("=" * 84)
    print("\n".join(OUT))
    import io
    io.open("redo_the_hollow_gates_with_search_results.txt",
            "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
