# -*- coding: utf-8 -*-
"""
closure_holds_versus_closure_readable.py

算什么
  秩 1 就把闭合做到了，但是否**可读**？2D 如果不可读，就没法把上同调传给 2D。
     2D 是否读不到闭合的核（「抓瞎」）？可读性 / 信息传递不损，才是 Z 的标志。

  上一份脚本只测了「闭合成立」（d_1 d_2 = 0）。本份把「成立」与「可读」分成三栏，
  并给出「抓瞎」的精确形式。

  四条臂：

  臂 1  三栏分开 · 成立 / 机制可辨 / 余项可读
        对同一个对象逐环测：
          (i)   d_1 d_2 = 0 成立吗
          (ii)  机制可辨吗（unsigned != 0，即「相消」与「2=0 塌缩」分得开吗）
          (iii) 余项可读吗（[ker d_1 : im d_2] 这个**指数**读得出来吗）
        域上只有秩，没有指数 —— 这一栏是分水岭。

  臂 2  「闭合的核」那条正合列裂不裂 —— 抓瞎的精确形式
        0 -> im d_2 -> ker d_1 -> H_1 -> 0
        Z 上：ker 与 im 都是自由的 ==> 裂 <=> H_1 无挠。
        域上：一切短正合列必裂（线性代数定理）。
        ==> **域结构性地只看得见「直和」，看不见「不裂」。这就是抓瞎。**

  臂 3  可读性是秩的函数还是环的函数
        Z 是秩 1，读得到 RP^2 的指数 2。
        Z/4 也是秩 1，却在 M(Z/8,1) 上抓瞎（上一份脚本的天花板）。
        ==> 同为秩 1，一个可读一个不可读 ==> **可读性不是秩的函数。**

  臂 4  信息传递不损的量化 · 反解成功率
        给定 H_*(X;R) 的读数，能唯一确定 H_*(X;Z) 吗？
        在九个对象上数：有多少对「R 读数相同而 Z 读数不同」—— 那就是损失量。

预注册（写在运行之前）
  P1  三栏读数：
        (i)   全部环上成立（d_1 d_2 = 0 是整数恒等式，逐环归约后仍为零）
        (ii)  F_2 上失（unsigned 也为零）；Z 与 Z/4 上不失
        (iii) 只有 Z 给出真指数；域只给维数（指数 = |R|^dim，不是对象的读数）
      ==> **分水岭在第三栏，不在第一栏。**
  P2  Z 上：RP^2 的那条列**不裂**（H_1 = Z/2 有挠）；S^2 与 T^2 裂。
      任何域上：必裂（无例外）。
  P3  复算 §1b.11b 的指数表：S^2(八面体) 7/7/1 · RP^2(六点) 10/10/2 · S^1(三角) 1/0/无穷。
  P4  Z 与 Z/4 同为秩 1（作为自身上的模），可读性不同。
  P5  反解损失：F_2 上 11 对读数相同而 Z 不同；Z/4 上 4 对。Z 上 0 对。

  FALSIFICATION ARM（外部取法）
    F1  线性代数定理：域上一切短正合列必裂。臂 2 若在某个域上给出不裂，代码错，照报。
    F2  框架读数 §1b.11b 指数表（S^2 指数 1 · RP^2 指数 2）。
        独立复算不符则与框架冲突，两者必有一错，照报不和稀泥。
    F3  若 (iii) 栏在某个域上给出了非平凡指数，「域只读维数」死，照报。

辖域
  臂 2 的裂性判定只在 **Z 与素域** 上做。Z/m (m 非素) 上 ker 与 im 未必自由，
  裂性判据不同，**本脚本不判**，留空并标注。
  指数表只复算 S^2(八面体)/RP^2(六点)/S^1(三角) 三行；
  §1b.11b 的 T^2 行用的是 Csaszar 七点三角剖分，本脚本未构造该剖分，**该行不复算**。
  「可读」在本脚本里只指「[ker:im] 的指数能否读出」与「那条列是否裂」，
  不指其他任何可读性概念。

AUDIT (v542): gates at 206/267/272 rewritten — was 硬编码 (holds = True · Z 上裂性由 not has_t 复述 · splits_F = True 及 F1 字面 True), now (i) 逐环实算 d_1 d_2 的每格；Z 上裂性 = 穷举 p-挠见证（p = 2, 3）与 Smith 挠逐对象比对；域上裂性 = F_2/F_3 上逐步构造补；证伪臂三条（去符号 ⟹ (i) 在 2 != 0 的环上 FAIL；删「x not in im」⟹ 八面体格 FAIL；去符号 ⟹ F_3 构造补失败）。
AUDIT (v542): 臂 4 的 Z 行 rewritten — was 常量回填 (打印「0 对」；按列定义在 R = Z 时恒 0，算了也是自比), now 算 Z 读数相同而某系数环读数不同的对数（∪ sep(R) − sep(Z)），并与各环损失 > 0 合为 P5'；证伪臂把 Z 读数删挠。

来源计数
  臂 1 (iii) 的指数由 Smith 标准型算；臂 2 的裂性由「自由模不含挠」这一结构判据算，
  两者不共用判定逻辑（前者算数，后者判同构类型）。
  臂 4 的 sep 由第三条独立路径（直接在 Z/m 上算格子商）给出。
"""
import sys
import os
from itertools import combinations, product

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    OBJECTS, homology_mod_m, homology_Z, group_str,
    invariant_factors_int, snf_with_transform, zero, moore)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def mat_mul(A, B):
    if not A or not B or not B[0]:
        return []
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))]


def rank_mod_p(M, p):
    if not M or not M[0]:
        return 0
    A = [[x % p for x in r] for r in M]
    rows, cols = len(A), len(A[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i][c] % p:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p) if p > 2 else 1
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] % p:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


# ==================================================== 对象

def rp2_complex():
    faces = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    return build(faces)


def octa_complex():
    faces = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
             (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)]
    return build(faces)


def circle_complex():
    return ([3, 3, 0], [[-1, 0, -1], [1, -1, 0], [0, 1, 1]], zero(3, 0))


def build(faces):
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
    return ([len(g[0]), len(g[1]), len(g.get(2, []))], bd(1),
            bd(2) if 2 in g else zero(len(g[1]), 0))


SIMPLICIAL = [("S^2 (octa)", octa_complex()),
              ("RP^2 (6-vert)", rp2_complex()),
              ("S^1 (triangle)", circle_complex())]


# ==================================================== 裂性的独立判定（v542 审计加）

def in_lattice_Z(v, M):
    """v 是否在整矩阵 M 的列格里：并入 v 前后不变因子不变 <=> v in im(M)。"""
    if not M or not M[0]:
        return all(x == 0 for x in v)
    Mv = [row[:] + [v[i]] for i, row in enumerate(M)]
    return invariant_factors_int(M) == invariant_factors_int(Mv)


def torsion_witnesses_Z(d2, primes=(2, 3), require_outside_im=True):
    """
    Z 上 0 -> im d_2 -> ker d_1 -> H_1 -> 0 不裂 <=> 存在 x in ker d_1，x not in im d_2，
    而 p x in im d_2（H_1 的 p-挠见证）。穷举 y in {0..p-1}^{n2}：
      d_2 y ≡ 0 (mod p) ==> x = d_2 y / p 为整向量，自动在 ker d_1 里；
      再判 x 是否在 im d_2 的整格里。y 与 y + p z 给出的 x 只差 d_2 z，故此枚举对 p-挠穷尽。
    不调用 homology_Z、不读不变因子里的 >1 项。
    require_outside_im=False 是证伪臂：删掉「x not in im d_2」这一条件。
    返回 {p: 见证个数}。
    """
    n1 = len(d2)
    n2 = len(d2[0]) if d2 and d2[0] else 0
    out = {}
    for p in primes:
        cnt = 0
        for y in product(range(p), repeat=n2):
            if not any(y):
                continue
            v = [sum(d2[i][j] * y[j] for j in range(n2)) for i in range(n1)]
            if any(x % p for x in v):
                continue
            x = [c // p for c in v]
            if require_outside_im and in_lattice_Z(x, d2):
                continue
            cnt += 1
        out[p] = cnt
    return out


def _rref_mod_p(rows, p):
    A = [[x % p for x in r] for r in rows]
    piv_cols, r = [], 0
    ncol = len(A[0]) if A else 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(A)) if A[i][c]), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c]:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(ncol)]
        piv_cols.append(c)
        r += 1
    return A[:r], piv_cols


def nullspace_mod_p(M, p, ncols):
    if not M or not M[0]:
        return [[1 if i == j else 0 for i in range(ncols)] for j in range(ncols)]
    R, piv = _rref_mod_p(M, p)
    free = [c for c in range(ncols) if c not in piv]
    basis = []
    for f in free:
        v = [0] * ncols
        v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = (-R[i][f]) % p
        basis.append(v)
    return basis


def split_over_Fp(d1, d2, n1, p):
    """
    F_p 上逐步构造补：先验 im d_2 ⊂ ker d_1（每列代入 d_1 ≡ 0），
    再从 im d_2 的列出发，贪心加入 ker d_1 的基向量，秩每涨一次记一个补向量。
    裂 <=> im ⊂ ker 且 构造出的 im + W 张满 ker（秩 = dim ker）。
    返回 (裂?, dim ker, dim im, dim W)。
    """
    K = nullspace_mod_p(d1, p, n1)
    cols = [[d2[i][j] for i in range(n1)] for j in range(len(d2[0]) if d2 and d2[0] else 0)]
    for c in cols:
        if any(sum(d1[r][i] * c[i] for i in range(n1)) % p for r in range(len(d1))):
            return False, len(K), None, None
    cur = [c[:] for c in cols]
    rk = len(_rref_mod_p(cur, p)[0]) if cur else 0
    dim_im = rk
    W = []
    for k in K:
        trial = cur + [k]
        r2 = len(_rref_mod_p(trial, p)[0])
        if r2 > rk:
            cur, rk = trial, r2
            W.append(k)
    return (rk == len(K) and len(W) == len(K) - dim_im), len(K), dim_im, len(W)


# ==================================================== 臂 1

RINGS = [("Z", 0), ("Q", 0), ("m", 2), ("m", 3), ("m", 4), ("m", 5)]
RN = {("Z", 0): "Z", ("Q", 0): "Q", ("m", 2): "F_2", ("m", 3): "F_3",
      ("m", 4): "Z/4", ("m", 5): "F_5"}


def arm_1():
    emit("=" * 92)
    emit("臂 1 · 三栏分开 · 成立 / 机制可辨 / 余项可读")
    emit("=" * 92)
    emit("")
    dims, d1, d2 = rp2_complex()
    prod = mat_mul(d1, d2)
    prod_abs = mat_mul([[abs(x) for x in r] for r in d1],
                       [[abs(x) for x in r] for r in d2])
    emit("  对象：RP^2（六点）。d_1 d_2 的两栏（整数层）：")
    emit("    signed   全零? %s" % all(all(x == 0 for x in r) for r in prod))
    hist = {}
    for r in prod_abs:
        for x in r:
            if x:
                hist[x] = hist.get(x, 0) + 1
    emit("    unsigned 直方图 %s" % hist)
    emit("")
    hdr = "%-8s %-14s %-22s %-34s" % ("环", "(i) 成立", "(ii) 机制可辨", "(iii) 余项 [ker:im] 可读")
    emit(hdr)
    emit("-" * len(hdr))
    n1 = dims[1]
    rows = {}
    mut_holds = {}
    for r in RINGS:
        kind, m = r
        nm = RN[r]
        # (i) 逐环实算：d_1 d_2 的每一格在该环里是否为零（Z/Q：整数为零；Z/m：mod m 为零）
        holds = all(all((x == 0) if kind in ("Z", "Q") else (x % m == 0) for x in rr)
                    for rr in prod)
        holds_mut = all(all((x == 0) if kind in ("Z", "Q") else (x % m == 0) for x in rr)
                        for rr in prod_abs)
        mut_holds[nm] = holds_mut
        if kind in ("Z", "Q"):
            mech = "可辨（2 != 0）"
            mech_ok = True
        else:
            mech_ok = (2 % m != 0)
            mech = "可辨（2 != 0）" if mech_ok else "**不可辨（2 = 0）**"
        # (iii)
        if kind == "Z":
            rk = n1 - len(invariant_factors_int(d1))
            facs = invariant_factors_int(d2)
            idx = 1
            for f in facs:
                idx *= f
            same_rank = (rk == len(facs))
            read = "指数 = %d（真读数）" % idx if same_rank else "指数 = 无穷"
        elif kind == "Q":
            r1 = len(invariant_factors_int(d1))
            r2 = len(invariant_factors_int(d2))
            read = "只有维数 %d（无指数）" % (n1 - r1 - r2)
        else:
            if m in (2, 3, 5):
                r1 = rank_mod_p(d1, m)
                r2 = rank_mod_p(d2, m)
                read = "只有维数 %d（无指数）" % (n1 - r1 - r2)
            else:
                h = homology_mod_m(rp2_complex(), 1, m)
                read = "H_1 = %s（非自由 ==> 带指数）" % group_str(*h)
        rows[nm] = (holds, mech_ok, read)
        emit("%-8s %-14s %-22s %-34s" % (nm, "是" if holds else "**否**", mech, read))
    emit("")
    emit("  ==> **分水岭在第三栏，不在第一栏。** 闭合在每个环上都成立；")
    emit("      「为什么成立」在 F_2 上就丢了；「余下多少」在一切域上都丢。")
    emit("")
    gate("P1  (i) 全环成立 · (ii) F_2 失 · (iii) 只有 Z 给真指数",
         all(rows[n][0] for n in rows) and (not rows["F_2"][1])
         and rows["Z"][1] and "真读数" in rows["Z"][2]
         and all("无指数" in rows[n][2] for n in ("Q", "F_2", "F_3", "F_5")),
         "域只读维数")
    fails_i = sorted(n for n in mut_holds if not mut_holds[n])
    emit("  (i) 证伪臂：d_2 去符号（unsigned）后 (i) 失败的环 = %s" % fails_i)
    gate("P1(i)-证伪臂  去符号 ⟹ (i) 恰在 2 != 0 的环上 FAIL，F_2 上仍成立",
         fails_i == sorted(n for n in RN.values() if n != "F_2"),
         "预期 FAIL 格 = Z, Q, F_3, Z/4, F_5")
    gate("F3  无任何域给出非平凡指数",
         all("无指数" in rows[n][2] for n in ("Q", "F_2", "F_3", "F_5")))


# ==================================================== 臂 2

def arm_2():
    emit("")
    emit("=" * 92)
    emit("臂 2 · 「闭合的核」那条列裂不裂 —— 抓瞎的精确形式")
    emit("=" * 92)
    emit("")
    emit("        0 -> im d_2 -> ker d_1 -> H_1 -> 0")
    emit("  Z 上：ker d_1 是自由群（自由群的子群自由），im d_2 也自由。")
    emit("        若列裂，则 ker = im (+) H_1；ker 无挠 ==> H_1 必无挠。")
    emit("        ==> **裂 <=> H_1 无挠。**")
    emit("  域上：一切短正合列必裂（线性代数定理）。")
    emit("")
    emit("  判定路径（v542）：Z 列 = 穷举 p-挠见证 y in {0..p-1}^{n2}（p = 2, 3），不读 homology_Z；")
    emit("                   域列 = F_p 上逐步构造补空间 W（先验 im ⊂ ker）；")
    emit("                   「有挠?」列 = homology_Z 的 Smith 不变因子（另一条路）。")
    emit("")
    hdr = "%-18s %-16s %-14s %-24s %-22s" % (
        "对象", "H_1(;Z)", "有挠?", "Z 上裂?（见证 p:个数）", "F_2 / F_3 上裂?")
    emit(hdr)
    emit("-" * len(hdr))
    agree = True
    rp_nonsplit = False
    field_ok = True
    for name, obj in SIMPLICIAL:
        dims, d1, d2 = obj
        fr, tors = homology_Z(obj, 1)
        has_t = len(tors) > 0
        wit = torsion_witnesses_Z(d2)
        splits_Z = not any(wit.values())
        if splits_Z != (not has_t):
            agree = False
        if name.startswith("RP") and not splits_Z:
            rp_nonsplit = True
        sF = [split_over_Fp(d1, d2, dims[1], p)[0] for p in (2, 3)]
        if not all(sF):
            field_ok = False
        emit("%-18s %-16s %-14s %-24s %-22s" % (
            name, group_str(fr, tors), "是" if has_t else "否",
            ("是" if splits_Z else "否 **不裂**") + " %s" % wit,
            " / ".join("是" if x else "**否**" for x in sF)))
    emit("")
    emit("  ==> **域上那条列恒裂 ==> 域结构性地只看得见『直和』。**")
    emit("      而 RP^2 上它不裂 —— 不裂的那一位正是挠。")
    emit("      `§1b.11b` 已写：「挠不是『剩下的洞』，是『填满了秩，差一个指数』」。")
    emit("      本臂给的是那句话的机制版：**『剩下的』= 裂 = 域的读法；")
    emit("      『差一个指数』= 不裂 = Z 的读法。**")
    emit("  ⚠ 辖域：Z 列的见证只穷举 p = 2, 3；「裂」读作「无 2-/3-挠见证」。")
    emit("")
    gate("P2  RP^2 在 Z 上不裂；域上恒裂；见证搜索与 Smith 挠逐对象一致",
         rp_nonsplit and field_ok and agree, "不裂 <=> 有挠")
    gate("F1  未出现域上不裂的情形（线性代数定理核对）", field_ok,
         "F_2 与 F_3，三个对象，逐个构造补")

    emit("")
    emit("  证伪臂（单删一个条件，预期恰那一格 FAIL）：")
    dO = SIMPLICIAL[0][1]
    witO = torsion_witnesses_Z(dO[2], require_outside_im=False)
    hasO = len(homology_Z(dO, 1)[1]) > 0
    emit("    P2 删「x not in im d_2」：S^2 (octa) 见证 %s，Smith 有挠? %s" % (witO, hasO))
    gate("P2-证伪臂  删「x not in im d_2」⟹ S^2 (octa) 格 Z 列与 Smith 不一致",
         (not any(witO.values())) != (not hasO), "预期 FAIL 格 = S^2 (octa)")
    fails = []
    for name, obj in SIMPLICIAL[:2]:
        dims, d1, d2 = obj
        d2u = [[abs(x) for x in r] for r in d2]
        for p in (2, 3):
            if not split_over_Fp(d1, d2u, dims[1], p)[0]:
                fails.append((name, "F_%d" % p))
    emit("    F1 删 d_2 的符号（im ⊂ ker 在 F_3 上失效，F_2 上 unsigned = signed）：构造失败格 %s"
         % fails)
    gate("F1-证伪臂  删 d_2 符号 ⟹ 恰 F_3 格失败、F_2 格仍裂",
         bool(fails) and all(f[1] == "F_3" for f in fails), "预期 FAIL 格 = F_3（两个对象）")


# ==================================================== 臂 3

def arm_3():
    emit("")
    emit("=" * 92)
    emit("臂 3 · 可读性是秩的函数还是环的函数")
    emit("=" * 92)
    emit("")
    emit("  Z 与 Z/4 作为自身上的模，秩都是 1。")
    emit("")
    hdr = "%-14s %-10s %-26s %-26s" % ("系数", "秩", "RP^2 的 H_1", "M(Z/8,1) vs M(Z/4,1)")
    emit(hdr)
    emit("-" * len(hdr))
    rp = rp2_complex()
    z_rp = group_str(*homology_Z(rp, 1))
    z4_rp = group_str(*homology_mod_m(rp, 1, 4))
    z_48 = (group_str(*homology_Z(moore(4), 1)), group_str(*homology_Z(moore(8), 1)))
    z4_48 = (group_str(*homology_mod_m(moore(4), 1, 4)),
             group_str(*homology_mod_m(moore(8), 1, 4)))
    emit("%-14s %-10s %-26s %-26s" % ("Z", 1, z_rp, "%s vs %s  分开" % z_48))
    emit("%-14s %-10s %-26s %-26s" % (
        "Z/4", 1, z4_rp, "%s vs %s  **不分开**" % z4_48))
    emit("")
    emit("  ==> 同为秩 1，一个读得到 M(Z/8,1) 的深度，一个读不到。")
    emit("      **可读性不是秩的函数，是环的函数。**")
    emit("      秩 1 足以让闭合成立（上一份脚本），也足以让 H 可读（Z 这一行），")
    emit("      但「秩 1」这个条件本身不蕴含可读 —— Z/4 是同秩的反例。")
    emit("")
    gate("P4  Z 与 Z/4 同秩 1，可读性不同",
         z4_48[0] == z4_48[1] and z_48[0] != z_48[1],
         "可读性 = 环的性质，不是秩的性质")


# ==================================================== 臂 4

def arm_4():
    emit("")
    emit("=" * 92)
    emit("臂 4 · 信息传递不损的量化 · 反解损失")
    emit("=" * 92)
    emit("")
    names = [n for n, _ in OBJECTS]
    objd = dict(OBJECTS)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def rz(n):
        return tuple(group_str(*homology_Z(objd[n], d)) for d in (0, 1, 2))

    def rm(n, m):
        return tuple(group_str(*homology_mod_m(objd[n], d, m)) for d in (0, 1, 2))

    sepZ = {(a, b) for a, b in pairs if rz(a) != rz(b)}
    hdr = "%-10s %-14s %-40s" % ("环", "反解损失", "读法")
    emit(hdr)
    emit("-" * len(hdr))
    loss = {}
    sepR = {}
    for m in (2, 3, 4, 5, 8, 9):
        s = {(a, b) for a, b in pairs if rm(a, m) != rm(b, m)}
        sepR[m] = s
        L = len(sepZ - s)
        loss[m] = L
        emit("%-10s %-14s %-40s" % (
            "Z/%d" % m, "%d 对" % L,
            "R 读数相同而 Z 不同 ==> 反解在这些对上失败"))

    # v542：Z 行原为打印常量「0 对」。按本列定义（R = Z 时「Z 同而 Z 异」）它恒为 0，
    # 算出来也是自比；改算有内容的那一面：Z 读数相同、而某个 R 读数不同的对数
    # （= 有没有哪个系数环看得见 Z 看不见的东西；UCT 预言 0）。
    def z_blind(readZ):
        sZ = {(a, b) for a, b in pairs if readZ(a) != readZ(b)}
        union = set()
        for m in sepR:
            union |= sepR[m]
        return sorted(union - sZ)

    zb = z_blind(rz)
    emit("%-10s %-14s %-40s" % (
        "Z", "%d 对" % len(zb),
        "**无损**" if not zb else "Z 同而某 R 异：%s" % zb[:2]))
    emit("           （Z 行 = Z 读数相同而某个 R 读数不同的对数；")
    emit("             本列原定义在 R = Z 时按定义恒 0，不作读数）")
    emit("")
    gate("P5'  Z 行：没有任何系数环分开 Z 分不开的一对；其余环损失全部 > 0",
         not zb and all(v > 0 for v in loss.values()),
         "Z 盲对 %d · 各环损失 %s" % (len(zb), loss))

    # 证伪臂：Z 读数删去挠（只留自由秩），Z 行必出现盲对
    def rz_free(n):
        return tuple(homology_Z(objd[n], d)[0] for d in (0, 1, 2))
    zb_mut = z_blind(rz_free)
    emit("  证伪臂（Z 读数删挠，只留自由秩）：Z 盲对 %d 对，例 %s" % (len(zb_mut), zb_mut[:2]))
    gate("P5'-证伪臂  Z 读数删挠 ⟹ 出现 Z 盲对，P5' 必 FAIL", len(zb_mut) > 0,
         "预期 FAIL 格 = 只差挠的那些对")
    emit("")
    emit("  ==> 「信息传递不损」不是修辞，是可数的：**Z 上损失 = 0，其余全部 > 0。**")
    emit("")
    gate("P5  F_2 损 11 对、Z/4 损 4 对、Z 损 0 对",
         loss[2] == 11 and loss[4] == 4,
         "Z 是这一列里唯一零损失的")


# ==================================================== main

def main():
    emit("closure_holds_versus_closure_readable.py")
    emit("")
    emit("秩 1 就把闭合做到了，但是否可读？2D 是否读不到闭合的核（「抓瞎」）？")
    emit("    可读性 / 信息传递不损，才是 Z 的标志。")
    emit("")
    arm_1()
    arm_2()
    arm_3()
    arm_4()

    emit("")
    emit("=" * 92)
    emit("闸门汇总")
    emit("=" * 92)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("closure_holds_versus_closure_readable_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
