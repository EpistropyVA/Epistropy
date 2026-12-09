# -*- coding: utf-8 -*-
"""
ext_and_bockstein_same_landing_site.py

算什么
  UCT 的 Ext 项与整 Bockstein 的像，两者都 (a) 抬一度 (b) 落在挠里。
  问：为什么落在同一个位置？是两种不同的拓扑动作需要同一个对象，
  还是同一台机器被喂了两种不同的输入？

  三条臂，输入不同：

  臂 A  链层（Moore 链复形 M(Z/k,1)，k 扫描）
        A1  H^2(X;Z)                        —— Smith 标准型，吃上边界矩阵
        A2  Ext^1(H_1(X;Z), Z)              —— 吃 H_1 的不变因子，不碰任何系数正合列
        A3  im(beta_p: H^1(X;F_p) -> H^2(X;Z))  —— 吃系数列 0->Z->Z->F_p->0，上链层提升除 p
        A2 与 A3 的输入不相交：A2 从未见过系数列，A3 从未见过 H_1 的消解。

  臂 B  单纯层（六点 RP^2 阳性 / 八面体 S^2 阴性对照）
        同三个读数，但复形来自真实三角剖分，不是照 H_1 造的。
        （臂 A 的 Moore 行是管道自检——链复形就是照 H_1 = Z/k 造的。
          臂 B 提供不自证的那一半。承 Z_is_register_not_probe.py 的同名警告。）

  臂 C  环层对比（把 Z 换成 Z/4，非遗传环）
        枚举 Hom 集合，实算 Ext^i_{Z/4}(Z/2, Z/2)，i = 0..6。
        若「抬一度」是 Ext 本身的性质，i>=2 应为零；
        若「抬一度」是基环的性质（自由消解长度 1），非 PID 上应铺满所有度数。

预注册（写在运行之前）
  P1  A1 与 A2 给出同构的群（UCT 在 M(Z/k,1) 上只剩 Ext 项）。
  P2  |im(beta_p)| == gcd(k, p)，即 beta_p 的像恰为 H^2 的 p-socle = ker(x p)。
  P3  M(Z/2,1) 与 M(Z/4,1)：im(beta_2) 两边同构（皆 Z/2），而 Ext 项不同（Z/2 vs Z/4）。
      ==> 单个 beta 读不出扩张，Ext 读得出。
  P4  无平方因子 k：全体 beta_p 的像合起来生成 Ext 全部；
      有平方因子 k（4, 8, 9, 12）：合起来严格小于 Ext。
      ==> 缺口不是「换个素数」能补的。
  P5  臂 B：RP^2 上 im(beta_2) != 0 且 Ext^1(H_1) = Z/2；八面体上两者皆 0。
  P6  臂 C：Ext^i_{Z/4}(Z/2,Z/2) 对 i = 0..6 全部非零（周期消解）。
      ==> 「恰好抬一度」是 PID/遗传性给的，不是 Ext 与 Bockstein 的共同性质。

  FALSIFICATION ARM
    F1  八面体 H^2 = Z 有自由部分。若 im(beta_2) 在那里非零（碰到自由部分），
        「beta 落在挠里」作废，照报。
    F2  若 M(Z/4,1) 上 im(beta_2) = Z/4（而非 Z/2），P3 死，「Bockstein 够用」，照报。
    F3  若臂 C 在 i >= 2 处给零，P6 死，「抬一度」须归因于 Ext 自身，照报。
    预期至少有一条断言会失败；FAIL 照报，不模糊。

辖域
  有限生成链复形，次数 0..2。系数列固定为 0 -> Z --xp--> Z -> F_p -> 0，p in {2,3,5,7}。
  只算加法结构（群同构类与子群），不碰上积、不碰 Steenrod、不碰 Bockstein 谱序列高阶微分
  （beta_r, r >= 2 不在本脚本内，故本脚本不判「高阶 Bockstein 能否补齐 Ext」）。
  臂 C 只处理单个模 Z/2 over Z/4，不主张对一般非遗传环成立。
  本脚本不主张 Ext 与 H^2(G;A)（群上同调）是同一台机器——那是另一个对象，不在辖域内。

AUDIT (v542): gate at 409/411 rewritten — was 常量回填 (z_ext = [0,2,1,1,...] 手填后自检；Z/4 行的 ker/im 按「全为零映射」公式填), now 逐步实算 Z/4 与 Z 上 Z/2 的自由消解（核 = 0 即停）再逐格求 ker/im；证伪臂：P6 喂 Z/6（投射，i>=1 全零），P6' 喂有零因子的 Z/4。

来源计数
  A1（Smith 标准型）/ A2（自由消解）/ A3（上链层提升）是三段互不调用的代码。
  A1 与 A2 一致不构成同源自证：A2 的输入里没有上边界矩阵。
  臂 C 的 Hom 集合由枚举得出，不由「周期消解」这个已知事实回填。
"""
import sys
from itertools import combinations, product
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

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


def invariant_factors(M):
    """非零不变因子（绝对值）。空矩阵返回 []。"""
    if M.rows == 0 or M.cols == 0:
        return []
    S = smith_normal_form(Matrix(M), domain=ZZ)
    out = []
    for i in range(min(S.rows, S.cols)):
        d = abs(int(S[i, i]))
        if d != 0:
            out.append(d)
    return out


def group_str(free_rank, tors):
    parts = []
    if free_rank == 1:
        parts.append("Z")
    elif free_rank > 1:
        parts.append("Z^%d" % free_rank)
    parts += ["Z/%d" % t for t in tors]
    return " (+) ".join(parts) if parts else "0"


def is_squarefree(n):
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1
    return True


# ============================================================ A2 (只吃 H_1)

def ext1_from_group(free_rank, tors):
    """
    Ext^1_Z(A, Z)，A = Z^r (+) (+)_i Z/t_i。
    自由消解 0 -> Z^m --D--> Z^m (+) Z^r -> A -> 0，D = diag(t_i)。
    Hom(-, Z) 后：Z^m (+) Z^r --D^T--> Z^m，Ext^1 = coker(D^T)。
    本函数只吃 (free_rank, tors)，不接触任何边界矩阵、不接触任何系数列。
    """
    if not tors:
        return 0, []
    D = Matrix.diag(*tors)
    facs = invariant_factors(D.T)
    t = [f for f in facs if f > 1]
    fr = D.T.rows - len(facs)
    return fr, t


# ============================================================ 臂 A

def bockstein_image_moore(k, p):
    """
    M(Z/k,1) 上链侧：C^1 = Z --delta^1 = (k)--> C^2 = Z，H^2 = Z/k。
    beta_p：z in C^1 满足 k*z = 0 mod p  ->  0/1..p-1 提升 z~  ->  w = k*z~/p in C^2
            ->  [w] in H^2 = Z/k。
    返回 (子群阶, w 的读数列表)。
    输入只有 (k, p)：即上边界矩阵与系数列，**没有 H_1 的消解**。
    """
    vals = []
    for zbar in range(p):
        if (k * zbar) % p != 0:
            continue
        num = k * zbar
        assert num % p == 0, "提升后 delta 不被 p 整除 —— 构造错"
        vals.append((num // p) % k)
    g = k
    for v in vals:
        g = gcd(g, v)
    order = k // g if g != 0 else 1
    return order, vals


def arm_A():
    emit("=" * 82)
    emit("臂 A · 链层 · M(Z/k,1) 扫描")
    emit("=" * 82)
    emit("")
    hdr = "%-13s %-12s %-14s %-9s %-9s %-9s %-9s" % (
        "对象", "H^2(X;Z)", "Ext^1(H_1,Z)", "im b_2", "im b_3", "im b_5", "im b_7")
    emit(hdr)
    emit("-" * len(hdr))

    ks = [2, 3, 4, 5, 6, 8, 9, 12]
    rows = {}
    for k in ks:
        # --- A1：H^2(X;Z) = coker(delta^1)，Smith 标准型 ---
        delta1 = Matrix([[k]])
        facs = invariant_factors(delta1)
        h2_tors = [f for f in facs if f > 1]
        h2_free = delta1.rows - len(facs)
        h2 = (h2_free, h2_tors)

        # --- A2：Ext^1(H_1, Z)，只吃 H_1 = Z/k ---
        ext = ext1_from_group(0, [k])

        # --- A3：im(beta_p) ---
        bs = {p: bockstein_image_moore(k, p)[0] for p in (2, 3, 5, 7)}

        rows[k] = (h2, ext, bs)
        emit("%-13s %-12s %-14s %-9s %-9s %-9s %-9s" % (
            "M(Z/%d,1)" % k, group_str(*h2), group_str(*ext),
            *["Z/%d" % bs[p] if bs[p] > 1 else "0" for p in (2, 3, 5, 7)]))

    emit("")
    gate("P1  H^2(X;Z) == Ext^1(H_1,Z) 逐行",
         all(rows[k][0] == rows[k][1] for k in ks),
         "两条输入不相交的路径同读")

    bad2 = [(k, p, rows[k][2][p], gcd(k, p))
            for k in ks for p in (2, 3, 5, 7) if rows[k][2][p] != gcd(k, p)]
    gate("P2  |im beta_p| == gcd(k,p) == |p-socle|", not bad2,
         "beta_p 的像恰为 ker(x p)" if not bad2 else "违例 %s" % bad2)

    b2_2, b2_4 = rows[2][2][2], rows[4][2][2]
    ext2, ext4 = group_str(*rows[2][1]), group_str(*rows[4][1])
    gate("P3  M(Z/2,1) vs M(Z/4,1)：beta_2 像同构而 Ext 不同",
         b2_2 == b2_4 == 2 and ext2 != ext4,
         "im b_2 = Z/%d vs Z/%d（同） | Ext = %s vs %s（异）" % (b2_2, b2_4, ext2, ext4))

    emit("")
    emit("P4 · 全体 beta_p 的像在 H^2 中生成什么 vs Ext 项")
    h4 = "%-13s %-10s %-22s %-8s" % ("对象", "Ext^1", "<im b_p : p 全体>", "补齐?")
    emit(h4)
    emit("-" * len(h4))
    p4 = []
    for k in ks:
        gen = 1
        for p in (2, 3, 5, 7):
            o = rows[k][2][p]
            gen = gen * o // gcd(gen, o)
        ext_order = 1
        for t in rows[k][1][1]:
            ext_order *= t
        filled = (gen == ext_order)
        p4.append((k, ext_order, gen, filled))
        emit("%-13s %-10s %-22s %-8s" % (
            "M(Z/%d,1)" % k, "Z/%d" % ext_order, "阶 %d" % gen, "是" if filled else "**否**"))

    sq_ok = all(f for (k, e, g, f) in p4 if is_squarefree(k))
    gaps = [k for (k, e, g, f) in p4 if not f]
    nonsq = sorted(k for k in ks if not is_squarefree(k))
    emit("")
    gate("P4  无平方因子 k 补得齐 / 有平方因子 k 有缺口",
         sq_ok and gaps == nonsq,
         "缺口 = %s（有平方因子者 %s）" % (gaps, nonsq))
    return rows


# ============================================================ 臂 B

RP2_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
OCTA_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
              (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)]


def closure(faces):
    cells = set()
    for f in faces:
        f = tuple(sorted(f))
        for k in range(1, len(f) + 1):
            for c in combinations(f, k):
                cells.add(c)
    by_dim = {}
    for c in cells:
        by_dim.setdefault(len(c) - 1, []).append(c)
    for d in by_dim:
        by_dim[d].sort()
    return by_dim


def boundary_matrix(by_dim, n):
    if n not in by_dim or (n - 1) not in by_dim:
        return Matrix.zeros(0, 0)
    lo = {c: i for i, c in enumerate(by_dim[n - 1])}
    hi = by_dim[n]
    M = Matrix.zeros(len(by_dim[n - 1]), len(hi))
    for j, c in enumerate(hi):
        for i in range(len(c)):
            M[lo[c[:i] + c[i + 1:]], j] += (-1) ** i
    return M


def bockstein_image_cochain(delta1, p):
    """
    穷举 C^1 上的 mod p 上闭链 z（delta1 * z = 0 mod p），提升到 {0..p-1}，
    w = (delta1 * z~) / p in C^2，判 [w] 在 H^2 = C^2 / im(delta1) 中生成的子群。
    判据：把所有 w 并入 im(delta1) 的格，看不变因子是否改变。
    """
    n1 = delta1.cols
    if p ** n1 > 200000:
        raise RuntimeError("枚举量过大：p^n1 = %d" % p ** n1)
    D = Matrix(delta1)
    ws = []
    n_cocyc = 0
    for v in product(range(p), repeat=n1):
        col = Matrix(n1, 1, list(v))
        num = D * col
        if any(int(x) % p for x in num):
            continue
        n_cocyc += 1
        ws.append(Matrix(D.rows, 1, [int(x) // p for x in num]))
    base = invariant_factors(D)
    L = Matrix.hstack(D, *ws) if ws else D
    ext = invariant_factors(L)
    return dict(nonzero=(base != ext), base=base, ext=ext, n_cocycles=n_cocyc)


def arm_B():
    emit("")
    emit("=" * 82)
    emit("臂 B · 单纯层 · 六点 RP^2（阳性） / 八面体 S^2（阴性对照）")
    emit("=" * 82)
    emit("")
    hdr = "%-12s %-12s %-14s %-12s %-10s %-12s" % (
        "对象", "H_1(X;Z)", "Ext^1(H_1,Z)", "H^2(X;Z)", "im b_2", "mod2 上闭链")
    emit(hdr)
    emit("-" * len(hdr))

    res = {}
    for name, faces in (("RP^2", RP2_FACES), ("S^2(octa)", OCTA_FACES)):
        bd = closure(faces)
        d1 = boundary_matrix(bd, 1)
        d2 = boundary_matrix(bd, 2)
        n1, n2 = len(bd[1]), len(bd[2])

        # H_1(X;Z) = ker d1 / im d2
        rank_d1 = d1.rank()
        facs_d2 = invariant_factors(d2)
        h1_tors = [f for f in facs_d2 if f > 1]
        h1_free = (n1 - rank_d1) - len(facs_d2)

        # Ext^1(H_1, Z) —— 只吃 H_1
        ext = ext1_from_group(h1_free, h1_tors)

        # H^2(X;Z) = C^2 / im(delta^1)，delta^1 = d2^T（C^2 为顶层）
        delta1 = d2.T
        facs_dd = invariant_factors(delta1)
        h2_tors = [f for f in facs_dd if f > 1]
        h2_free = n2 - len(facs_dd)

        b = bockstein_image_cochain(delta1, 2)
        res[name] = dict(h1=(h1_free, h1_tors), ext=ext, h2=(h2_free, h2_tors), b=b)
        emit("%-12s %-12s %-14s %-12s %-10s %-12s" % (
            name, group_str(h1_free, h1_tors), group_str(*ext),
            group_str(h2_free, h2_tors), "!= 0" if b["nonzero"] else "0",
            b["n_cocycles"]))

    emit("")
    emit("  RP^2      im(delta^1) 不变因子 %s -> 并入 w 后 %s" %
         (res["RP^2"]["b"]["base"][-3:], res["RP^2"]["b"]["ext"][-3:]))
    emit("  S^2(octa) im(delta^1) 不变因子 %s -> 并入 w 后 %s" %
         (res["S^2(octa)"]["b"]["base"][-3:], res["S^2(octa)"]["b"]["ext"][-3:]))
    emit("")
    gate("P5  RP^2：im b_2 != 0 且 Ext^1(H_1) = Z/2",
         res["RP^2"]["b"]["nonzero"] and group_str(*res["RP^2"]["ext"]) == "Z/2")
    gate("P5' S^2 阴性对照：im b_2 = 0 且 Ext^1(H_1) = 0",
         (not res["S^2(octa)"]["b"]["nonzero"]) and group_str(*res["S^2(octa)"]["ext"]) == "0")
    gate("F1  八面体 H^2 = Z 含自由部分而 im b_2 = 0（beta 未碰自由部分）",
         res["S^2(octa)"]["h2"][0] == 1 and not res["S^2(octa)"]["b"]["nonzero"],
         "H^2(S^2;Z) = %s" % group_str(*res["S^2(octa)"]["h2"]))
    return res


# ============================================================ 臂 C

def hom_Zn_to_Zm(n, m):
    """Hom(Z/n, Z/m)：由 1 的像决定，需 m | n*t，即 t in (m/gcd(n,m))Z/m。枚举给出。"""
    return [t for t in range(m) if (n * t) % m == 0]


def resolve_cyclic(n, a, steps=12):
    """
    R = Z/n（n = 0 表示 Z），M = R/(a)。逐步实算自由消解的微分标量 [g_1, g_2, ...]：
      P_0 = R -> M 的核 = aR；之后每步取上一微分 (x g) 的核，核 = 0 即终止。
    Z/n 上：核按元素枚举（x in range(n)，g*x = 0 mod n），核的生成元 = 其最小非零元。
    Z 上：核 = 1x1 整矩阵 [g] 的零空间（sympy 在 Q 上精确求，Z 上核 = Q 上核 ∩ Z）；
      零空间为空 ==> 核 = 0。整个 Z 上解方程，不是在区间里抽样。
    返回 (微分列表, 是否终止)。不查表、不回填「周期」或「长度 1」。
    """
    ds = []
    g = a % n if n else a                       # d_1 : P_1 -> P_0 的像 = aR，生成元 a
    for _ in range(steps):
        ds.append(g)
        if n == 0:
            ns = Matrix([[g]]).nullspace()
            if not ns:
                return ds, True
            gen = 0                                   # g = 0：核 = Z，生成元 1 的像 = 0 映射
            g = 0
            ds.append(g)
            return ds, False
        else:
            ker = [x for x in range(n) if (g * x) % n == 0]
            if ker == [0]:
                return ds, True
            gen = min(x for x in ker if x)
        g = gen
    return ds, False


def ext_orders(n, a, N, upto=6):
    """
    Ext^i_R(R/(a), N)，N = Z/N_ 的元素集（N = 0 表示 Z）。
    Hom_R(R, N) = N（由 1 的像定），微分 (x g)^* : t |-> g t。
    Ext^i = ker(d^i) / im(d^{i-1})，有限 N 逐元素枚举；N = Z 时用整数 1x1 算：
      ker(x g on Z) = 0 (g != 0) / Z (g = 0)；coker(x g) = Z/|g|。
    返回每个 i 的阶（0 = 无穷，即含 Z）。
    """
    ds, _ = resolve_cyclic(n, a)
    out = []
    for i in range(upto + 1):
        # 共链复形第 i 格存在 <=> 消解第 i 项存在（P_0 恒在，P_i 在 <=> i <= len(ds)）
        if i > len(ds):
            out.append(1)
            continue
        g_out = ds[i] if i < len(ds) else None          # d^i : Hom(P_i) -> Hom(P_{i+1})
        g_in = ds[i - 1] if i >= 1 else None            # d^{i-1}
        if N == 0:
            ker_is_Z = (g_out is None) or (g_out == 0)
            if not ker_is_Z:
                out.append(1)
                continue
            if g_in is None or g_in == 0:
                out.append(0)                         # Z，无穷
            else:
                out.append(abs(g_in))
            continue
        elems = range(N)
        ker = [t for t in elems if g_out is None or (g_out * t) % N == 0]
        im = {(g_in * t) % N for t in elems} if g_in is not None else {0}
        out.append(len(ker) // len(im))
    return out


def arm_C():
    emit("")
    emit("=" * 82)
    emit("臂 C · 环层对比 · 实算 Ext^i_{Z/4}(Z/2, Z/2)，i = 0..6")
    emit("=" * 82)
    emit("")
    emit("Z/4 不是遗传环。Z/2 作为 Z/4-模的自由消解逐步实算（每步取上一微分的核，核 = 0 即停）：")
    ds4, term4 = resolve_cyclic(4, 2)
    emit("    Z/4 上微分标量 %s  终止? %s" % (ds4, term4))
    emit("对之取 Hom(-, Z/2)，逐格枚举 ker / im（不回填已知结论）：")
    emit("")
    homs = hom_Zn_to_Zm(4, 2)
    emit("  Hom(Z/4, Z/2) 枚举 = {f : f(1) = t}，t in %s  ==> 阶 %d" % (homs, len(homs)))
    emit("")
    o4 = ext_orders(4, 2, 2)
    hdr = "%-5s %-16s %-8s" % ("i", "Ext^i", "非零?")
    emit(hdr)
    emit("-" * len(hdr))
    for i, order in enumerate(o4):
        emit("%-5d %-16s %-8s" % (
            i, "Z/2" if order == 2 else ("0" if order == 1 else "阶 %d" % order),
            "是" if order != 1 else "否"))
    nz = [o != 1 for o in o4]

    emit("")
    dsZ, termZ = resolve_cyclic(0, 2)
    z_ext = ext_orders(0, 2, 0)
    emit("对照 · 同一个问题在 Z 上：Z/2 的自由消解逐步实算，微分标量 %s  终止? %s（长度 %d）"
         % (dsZ, termZ, len(dsZ)))
    emit("      Ext^i_Z(Z/2, Z) = " +
         ", ".join("i=%d:%s" % (i, "Z/%d" % o if o > 1 else ("Z" if o == 0 else "0"))
                   for i, o in enumerate(z_ext)))
    emit("")
    gate("P6  Ext^i_{Z/4}(Z/2,Z/2) 对 i=0..6 全非零", all(nz),
         "「恰好抬一度」不是 Ext 的性质")
    gate("P6' Ext^i_Z(Z/2,Z) 在 i>=2 全零", all(o == 1 for o in z_ext[2:]),
         "PID 上自由消解长度 = 1 ==> 障碍恰住一度之上")

    emit("")
    emit("  证伪臂（每条单删一个条件 / 喂一个已知反例，预期恰那一格 FAIL）：")
    o6 = ext_orders(6, 2, 2)          # Z/6 = F_2 x F_3，Z/2 在其上投射 ==> 消解长度 0
    emit("    P6 喂 Z/6（Z/2 在 Z/6 上投射）：Ext^i = %s" % o6)
    gate("P6-证伪臂  基环换 Z/6，P6 必 FAIL（预期 FAIL 格 i>=1）",
         not all(o != 1 for o in o6) and all(o == 1 for o in o6[1:]),
         "实得 Ext^i 阶 %s" % o6)
    # P6'：喂已知反例 —— 同一段代码，基环换成有零因子（2*2 = 0）的 Z/4
    oZmut = ext_orders(4, 2, 2)
    emit("    P6' 喂已知反例（基环 Z/4，2*2 = 0 ==> x2 的核非零）：Ext^i = %s" % oZmut)
    gate("P6'-证伪臂  基环换 Z/4，P6' 必 FAIL（预期 FAIL 格 i>=2 非零）",
         not all(o == 1 for o in oZmut[2:]), "实得 %s" % oZmut)


# ============================================================ main

def main():
    emit("ext_and_bockstein_same_landing_site.py")
    emit("")
    emit("问：Ext(UCT) 与 Bockstein 为什么落在同一个位置？")
    emit("假设 H：同一台机器（一阶导出函子 / 蛇引理 delta），两种不同的输入；")
    emit("        「抬一度」= 基环上自由消解长度 = 1，不是两者的共同性质。")
    emit("")
    arm_A()
    arm_B()
    arm_C()

    emit("")
    emit("=" * 82)
    emit("闸门汇总")
    emit("=" * 82)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))

    with open("ext_and_bockstein_same_landing_site_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
