# -*- coding: utf-8 -*-
r"""
is_the_cone_height_the_z4_kernel_line.py

算什么（Q2 · Q3）：把立方体表面（W¹ 几何层，`W³` 约定 b 的 {±1}³）的锥顶抬出 ℝ³ 放在 (体心, h)，
  问这根 h 轴与 `⟦锚:虚4D两定义⟧` 定义 B（ℤ⁴ 沿 𝟙 ＝ (1,1,1,1) 投影：±eᵢ ↦ 立方体 8 角，原点 ↦ 体心）
  的核线 𝟙 是不是同一根；再比单锥（一个顶 h）与悬挂（两个顶 ±h）。只算、只报。

坐标：ℝ⁴ ＝ ℝ³ × ℝ_h。tᵢ ＝ 四条体对角轴代表，取 `同名登记 ⟦锚:体心一轴两点⟧`「t₁ ＝ (1,1,1) 等四轴，
  Σtᵢ ＝ 0」：t ＝ (1,1,1), (1,−1,−1), (−1,1,−1), (−1,−1,1)；T_a ＝ {tᵢ}，T_b ＝ {−tᵢ}（立方体的两个内接
  正四面体；W³ 的 K[P] ＝ ∂T₊ ⊔ ∂T₋ 即此二者的边界，哪个记 ＋ 不影响本脚本读数）。
  φ : ℝ⁴ → ℝ³ × ℝ_h，eᵢ ↦ (tᵢ, 1)，即 φ(x) ＝ (Σxᵢtᵢ, Σxᵢ) ＝ (投影 T, 核高度 h)（同锚「高度 h ＝ Σxᵢ」）。

格（每格写：搜什么 · 搜的集合是否 ＝ 主张的集合）：
  B1 φ 的形状：线性同构？φ(𝟙)？Gram（是否相似变换）？φ(𝟙^⊥) ＝ ℝ³×0？——恒等式核对，非搜索。
  B2 Stab_{B₄}(±𝟙)（在 384 个带号置换里搜）经 φ 共轭后在 h 上的特征 χ：与 ε（g𝟙 ＝ ±𝟙 的号）逐元比；
     与平凡特征比。搜索集 ＝ B₄ 全体 ＝ 主张「哪些元保 𝟙 线」量化的集合。复算 `⟦锚:迹轴4D核观察轴⟧`「ℤ⁴核帽特征 ε」。
  B3 构形比对：C_cone(h₀) ＝ 角 {±1}³×{0} ∪ {(0,h₀)} 对 C_ℤ⁴ ＝ φ(±eᵢ) ∪ {0}。
     (a) 8 个底点的仿射维数（3 对 4）；
     (b) 全部 8! 个双射 角 → ±eᵢ 中，存在仿射映射（ℝ³ → ℝ⁴）实现它的个数（主张「无任何仿射映射」量化全部双射 ⟹ 搜索集 ＝ 主张集）；
     (c) 反向：全部 8! 个双射 ±eᵢ → 角 中，存在仿射映射 ℝ⁴ → ℝ⁴ 使原点 ↦ (0,h₀) 的个数，h₀ ＝ 0 与 h₀ ＝ 1 各数；
         h₀ ＝ 0 时再数其中核为 𝟙 线者。
  B4 h 轴是否内禀：C_cone(h₀) 的保距对称群（在 ℝ⁴ 带号置换里搜，384）与它在 h 上的特征；
     C_ℤ⁴ 的 φ⁻¹ 点集对称群（B₄ 全体）中保 𝟙 线者个数、𝟙 线的轨道长。
  B5 B 档锥（`W³ ⟦锚:新点锥两集合⟧`「B 档 : 锥过 K[P]」，单顶 𝟘 同锥 ∂T₊ 与 ∂T₋）在 ℝ⁴：
     (a) ℝ³ 刚性坐标下 K[P] 自身闸 0；(b) ε 抬升 K[P]^ε（T_a 在 h＝＋1，T_b 在 h＝−1）闸 0 与 v＝原点 的锥嵌入；
     (c) 𝟙 轴 {(0,t)} 上一维排列（过 K[P]^ε 四点的超平面与该轴交点为临界，逐段判）：有效 t 的集合；
     (d) 对照：立方体表面放在 h＝0，h 轴 {(0,t)} 上同法逐段判。
  B6（Q3）单锥对悬挂：抽象复形 C ＝ a∗∂Q、S ＝ {a₊,a₋}∗∂Q（∂Q 取 6 个方面）。
     Aut（networkx 在关联二部图上全枚举）阶；限制到底上为 Ψ（对径）的元有几个、各自是否固定顶、
     作用是否自由（无胞被整体保持）；ℝ⁴ 中 ε 作用下单顶 (0,h₀) 的稳定子阶（在 O_h × 号作用里数）。

辖域：上列坐标与复形；精确有理；锥嵌入判定引擎 import 自 `where_can_each_levels_cone_apex_sit_in_its_own_space.py`。
  同调（锥可缩、ΣS² ＝ S³）是文献值，不计作读数，本脚本不算。

预注册（运行前写；「主线程」＝派遣方猜测，「手推」＝本臂推演；不中照报）：
  Q2 主线程：没把握；后者顶在中心、锥是径向的，可能对不上。
     手推：B1 φ ＝ 2×等距，φ(𝟙) ＝ (0,0,0,4) ⟹ 作为「直线」h 轴 ＝ 𝟙 线（PASS 格）；
           B2 χ ＝ ε 48/48，与平凡特征不符 24/48；
           B3(a) 3 对 4；(b) 0/40320；(c) h₀＝1：0；h₀＝0：384，其中核为 𝟙 线 48；
           B4 C_cone 的对称群 48、h 上特征全平凡；B₄ 中保 𝟙 线 48/384，轨道长 8（𝟙 不内禀于 ±eᵢ∪0）；
           B5 (a) FAIL（∂T₊、∂T₋ 交叉）；(b) PASS；(c) 有效 t ＝ (−2, 2)；(d) 全轴有效。
     ⟹ 手推判：桥在「直线」一级接上，在「构形」与「特征」两级断：断口量 ＝ 底点仿射维数 3≠4，与 h 上的
        O_h 特征 1≠ε；ℤ⁴ 构形实为 B 档两集合锥（顶在中间、底按 ε 分两层），不是单锥抬顶。
     FAIL 格：B3(b) 计数 > 0（存在把抬顶锥搬成 ±eᵢ∪0 的仿射映射）⟹ 断口判断作废。
  Q3 主线程：「单向」即只取一个顶，两个顶正是被对径互换的一对。
     手推：|Aut C| ＝ 48、|Aut S| ＝ 96；Ψ 在 S 上有 2 个提升：一个固定两顶（不自由），一个互换（自由）；
           ε 作用下单顶稳定子 24（＝ ker ε ＝ T_d）。⟹ 「被对径互换」只对 −I₄（ε 那个提升）成立，
           对 −I₃⊕1 不成立：预期半中。FAIL 格：Ψ 在 S 上只有 1 个提升。
  活性闸：K1 引擎（复用，见 import 脚本自测）· K4 B3(b) 的判定器在「角 → φ⁻¹(角, 0)」这一已知仿射双射上须报存在
          · K5 B6 的 Aut 计数器在 ∂Q 本身须报 48。
"""
import io
import itertools
import sys
import time
from collections import Counter
from fractions import Fraction as Fr

import networkx as nx

import where_can_each_levels_cone_apex_sit_in_its_own_space as A

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/is_the_cone_height_the_z4_kernel_line_results.txt"

_LOG = []
SUMMARY = []
GATES = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def gate(name, ok, detail=""):
    GATES.append((name, bool(ok)))
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


fmt = A.fmt
F = lambda *a: tuple(Fr(x) for x in a)

T = [F(1, 1, 1), F(1, -1, -1), F(-1, 1, -1), F(-1, -1, 1)]
E4 = [tuple(Fr(1 if i == j else 0) for j in range(4)) for i in range(4)]


def matmul(A_, B_):
    n, m, p = len(A_), len(B_), len(B_[0])
    return [[sum(Fr(A_[i][k]) * Fr(B_[k][j]) for k in range(m)) for j in range(p)] for i in range(n)]


def matvec(M, v):
    return tuple(sum(Fr(M[i][j]) * Fr(v[j]) for j in range(len(v))) for i in range(len(M)))


def inv4(M):
    n = len(M)
    R = [[Fr(x) for x in M[i]] + [Fr(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if R[r][c] != 0)
        R[c], R[piv] = R[piv], R[c]
        pv = R[c][c]
        R[c] = [x / pv for x in R[c]]
        for r in range(n):
            if r != c and R[r][c] != 0:
                f = R[r][c]
                R[r] = [R[r][j] - f * R[c][j] for j in range(2 * n)]
    return [row[n:] for row in R]


def det(M):
    M = [[Fr(x) for x in r] for r in M]
    n = len(M)
    d = Fr(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [M[r][j] - f * M[c][j] for j in range(n)]
    return d


def main():
    T0 = time.time()
    log("=" * 78)
    log("is_the_cone_height_the_z4_kernel_line.py")
    log("=" * 78)

    # ---------------- B1 φ
    log("\n[B1] φ : eᵢ ↦ (tᵢ, 1)")
    PHI = [[T[j][i] for j in range(4)] for i in range(3)] + [[Fr(1)] * 4]  # 列 ＝ φ(eⱼ)
    dphi = det(PHI)
    one = (Fr(1),) * 4
    phi1 = matvec(PHI, one)
    G = matmul([list(r) for r in zip(*PHI)], PHI)  # φᵀφ
    sim = all(G[i][j] == (4 if i == j else 0) for i in range(4) for j in range(4))
    perp_ok = all(matvec(PHI, v)[3] == 0 for v in [F(1, -1, 0, 0), F(0, 1, -1, 0), F(0, 0, 1, -1)])
    log(f"  det φ ＝ {dphi} · φ(𝟙) ＝ {fmt(phi1)} · φᵀφ ＝ 4I：{sim}（φ ＝ 2 × 等距）· φ(𝟙^⊥) ⊂ ℝ³×0：{perp_ok}")
    log(f"  φ(±eᵢ)：{[fmt(matvec(PHI, e)) for e in E4]} 及其负")
    b1 = dphi != 0 and phi1 == F(0, 0, 0, 4) and sim and perp_ok
    SUMMARY.append(("B1", "φ 的形状（直线一级）", "φ 线性同构 ＝ 2×等距，φ(𝟙) ∈ h 轴",
                    f"det {dphi} · φ(𝟙) ＝ {fmt(phi1)} · φᵀφ＝4I {sim} · φ(𝟙^⊥)＝ℝ³×0 {perp_ok}", "PASS" if b1 else "FAIL"))
    PHIi = inv4(PHI)

    # ---------------- B2 Stab(±𝟙) 的 h 特征
    log("\n[B2] Stab_{B₄}(±𝟙) 经 φ 共轭后在 h 上的特征")
    B4 = A.signed_perms(4)
    stab = [g for g in B4 if matvec(g, one) in (one, tuple(-x for x in one))]
    chi_eq_eps = 0
    chi_triv = 0
    blocks = set()
    block_ok = True
    minusI3_chi = None
    for g in stab:
        Mg = matmul(matmul(PHI, [list(r) for r in g]), PHIi)
        # 块对角？
        if any(Mg[3][j] != 0 for j in range(3)) or any(Mg[i][3] != 0 for i in range(3)):
            block_ok = False
        chi = Mg[3][3]
        eps = 1 if matvec(g, one) == one else -1
        chi_eq_eps += (chi == eps)
        chi_triv += (chi == 1)
        blk = tuple(tuple(Mg[i][j] for j in range(3)) for i in range(3))
        blocks.add(blk)
        if blk == tuple(tuple(Fr(-1 if i == j else 0) for j in range(3)) for i in range(3)):
            minusI3_chi = chi
    sp3 = set(tuple(tuple(Fr(x) for x in r) for r in M) for M in A.signed_perms(3))
    log(f"  |Stab| ＝ {len(stab)}/{len(B4)} · 共轭后块对角 {block_ok} · 3×3 块互异 {len(blocks)}，全落 O_h（带号置换）{blocks <= sp3}")
    log(f"  χ(g) ＝ ε(g)：{chi_eq_eps}/{len(stab)} · χ 平凡：{chi_triv}/{len(stab)} · −I₃ 的提升在 h 上 χ ＝ {minusI3_chi}")
    b2 = len(stab) == 48 and block_ok and chi_eq_eps == 48 and chi_triv == 24 and minusI3_chi == -1
    SUMMARY.append(("B2", "𝟙 线上的 O_h 特征", "χ ＝ ε（48/48）；平凡 24/48；−I₃ 提升 χ＝−1",
                    f"|Stab| {len(stab)} · χ＝ε {chi_eq_eps}/48 · χ＝1 {chi_triv}/48 · −I₃ 提升 χ＝{minusI3_chi}", "PASS" if b2 else "FAIL"))

    # ---------------- B3 构形比对
    log("\n[B3] 构形：C_cone(h₀) 对 C_ℤ⁴")
    corners = [F(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
    pm_e = E4 + [tuple(-x for x in e) for e in E4]
    base_cone = [c + (Fr(0),) for c in corners]
    base_z4 = [matvec(PHI, e) for e in pm_e]
    log(f"  φ(±eᵢ) 的 h 坐标：{[str(p[3]) for p in base_z4]}；前三坐标 ＝ 立方体角：{sorted(p[:3] for p in base_z4) == sorted(corners)}")
    ad_cone = A.affine_dim(base_cone)
    ad_z4 = A.affine_dim(base_z4)
    log(f"  (a) 8 底点仿射维数：C_cone {ad_cone} · C_ℤ⁴ {ad_z4}；原点 ∈ 底点仿射包：C_ℤ⁴ 是（±eᵢ 中点）· C_cone 顶 (0,h₀≠0) 否")

    # (b) 角 → ±eᵢ 双射，存在仿射映射 ℝ³ → ℝ⁴？
    # 选 4 个仿射无关的角定映射，再核其余 4 个
    idx0 = [0, 1, 2, 4]  # (1,1,1),(1,1,-1),(1,-1,1),(-1,1,1)
    Bm = [[corners[i][k] - corners[idx0[0]][k] for i in idx0[1:]] for k in range(3)]  # 3×3 列 ＝ 差向量
    Bi = inv4(Bm)

    def affine_exists(src, dst_of):
        # src: 8 点 ℝ³；dst_of: 列表同序目标 ℝ^m。以 idx0 定 A(x) ＝ d0 + L(x − s0)
        s0 = src[idx0[0]]
        d0 = dst_of[idx0[0]]
        m = len(d0)
        Dm = [[dst_of[i][k] - d0[k] for i in idx0[1:]] for k in range(m)]
        L = matmul(Dm, Bi)
        for i in range(8):
            y = tuple(d0[k] + sum(L[k][j] * (src[i][j] - s0[j]) for j in range(3)) for k in range(m))
            if y != tuple(dst_of[i]):
                return False
        return True

    known = [matvec(PHIi, c + (Fr(0),)) for c in corners]
    gate("K4 判定器在已知仿射双射（角 ↦ φ⁻¹(角,0)）上报存在", affine_exists(corners, known))
    cnt_b = 0
    for perm in itertools.permutations(range(8)):
        if affine_exists(corners, [pm_e[perm[i]] for i in range(8)]):
            cnt_b += 1
    log(f"  (b) 角 → ±eᵢ 的 8! ＝ 40320 个双射中，可由仿射映射 ℝ³→ℝ⁴ 实现的：{cnt_b}")

    # (c) ±eᵢ → 角 × {0}，且原点 ↦ (0,h₀)
    def count_c(h0):
        cnt = 0
        cnt_k1 = 0
        tgt_o = (Fr(0), Fr(0), Fr(0), Fr(h0))
        for perm in itertools.permutations(range(8)):
            # 线性部分由 e₁..e₄ 的像定（A(x) ＝ A(0) ＋ L x），核其余 4 个
            imgs = [base_cone[perm[i]] for i in range(8)]
            L = [[imgs[j][k] - tgt_o[k] for j in range(4)] for k in range(4)]
            ok = all(tuple(tgt_o[k] + sum(L[k][j] * pm_e[i][j] for j in range(4)) for k in range(4)) == imgs[i] for i in range(4, 8))
            if ok:
                cnt += 1
                if all(x == 0 for x in matvec(L, one)):
                    cnt_k1 += 1
        return cnt, cnt_k1

    c0, c0k = count_c(0)
    c1, c1k = count_c(1)
    log(f"  (c) ±eᵢ → 角×{{0}} 的 40320 个双射中，原点 ↦ (0,h₀) 的仿射映射存在：h₀＝0 {c0}（其中核 ⊇ 𝟙 线 {c0k}）· h₀＝1 {c1}")
    b3 = ad_cone == 3 and ad_z4 == 4 and cnt_b == 0 and c1 == 0 and c0 == 384 and c0k == 48
    SUMMARY.append(("B3", "构形比对（构形一级）", "底点仿射维 3 对 4；角→±eᵢ 仿射 0/40320；反向 h₀＝1 为 0，h₀＝0 为 384（核𝟙 48）",
                    f"仿射维 {ad_cone} 对 {ad_z4} · (b) {cnt_b}/40320 · (c) h₀＝1 {c1} · h₀＝0 {c0}（核𝟙 {c0k}）",
                    "PASS" if b3 else "FAIL"))

    # ---------------- B4 h 轴是否内禀
    log("\n[B4] h 轴／𝟙 线是否内禀于各自构形")
    for h0 in (1, 2):
        cfg = set(base_cone) | {(Fr(0), Fr(0), Fr(0), Fr(h0))}
        symg = [g for g in B4 if {matvec(g, p) for p in cfg} == cfg]
        hchar = Counter(g[3][3] for g in symg)
        log(f"  C_cone(h₀＝{h0})：带号置换中保构形者 {len(symg)} · 其 h 分量 {dict(hchar)}")
    cfgz = set(pm_e) | {(Fr(0),) * 4}
    symz = [g for g in B4 if {matvec(g, p) for p in cfgz} == cfgz]
    keep1 = [g for g in symz if matvec(g, one) in (one, tuple(-x for x in one))]
    orbit = {frozenset([matvec(g, one), tuple(-x for x in matvec(g, one))]) for g in symz}
    log(f"  ±eᵢ ∪ 0：带号置换中保构形者 {len(symz)} · 其中保 𝟙 线 {len(keep1)} · 𝟙 线的轨道长 {len(orbit)}")
    b4 = len(symz) == 384 and len(keep1) == 48 and len(orbit) == 8
    SUMMARY.append(("B4", "内禀性", "C_cone 对称群 48、h 特征全平凡；±eᵢ∪0 为 384，保 𝟙 线 48，轨道 8",
                    f"±eᵢ∪0 对称 {len(symz)} · 保𝟙 {len(keep1)} · 轨道 {len(orbit)}（C_cone 见 §2）", "PASS" if b4 else "FAIL"))

    # ---------------- B5 B 档锥在 ℝ⁴
    log("\n[B5] B 档锥 𝟘∗(∂T₊ ⊔ ∂T₋)")
    Ta = [c for c in corners if c[0] * c[1] * c[2] == 1]
    Tb = [c for c in corners if c[0] * c[1] * c[2] == -1]
    assert sorted(Ta) == sorted(T)

    def tet_cells(tag, pts):
        names = [f"{tag}{i}" for i in range(4)]
        cl = [(n,) for n in names] + list(itertools.combinations(names, 2)) + list(itertools.combinations(names, 3))
        return names, cl

    na, cla = tet_cells("a", Ta)
    nb_, clb = tet_cells("b", Tb)
    cells = cla + clb
    coord3 = {**{na[i]: Ta[i] for i in range(4)}, **{nb_[i]: Tb[i] for i in range(4)}}
    g3 = A.gate0(coord3, cells)
    log(f"  (a) ℝ³ 刚性坐标：K[P] 自身闸 0 违例 {len(g3)}（{dict(Counter(v[0] for v in g3))}）")
    coordE = {**{na[i]: Ta[i] + (Fr(1),) for i in range(4)}, **{nb_[i]: Tb[i] + (Fr(-1),) for i in range(4)}}
    gE = A.gate0(coordE, cells)
    vO = A.cone_violation((Fr(0),) * 4, coordE, cells)
    log(f"  (b) ε 抬升 K[P]^ε：闸 0 违例 {len(gE)} · v ＝ 原点 锥嵌入 {vO is None}")
    # φ⁻¹ 核：K[P]^ε 的顶点 ＝ ±eᵢ
    back = sorted(matvec(PHIi, p) for p in coordE.values())
    log(f"    φ⁻¹(K[P]^ε 顶点) ＝ ±eᵢ：{back == sorted(pm_e)}")
    segs = A.scan_line(coordE, cells, (Fr(0),) * 4, F(0, 0, 0, 1), 4)
    good = [t for t, ok in segs if ok]
    log(f"  (c) 𝟙 轴 (0,t)：一维排列代表 {len(segs)} · 逐段 {' '.join(('✓' if ok else '·') + str(t) for t, ok in segs)}")
    # (d) 立方体表面在 h＝0
    V4 = {format(i, "03b"): tuple(Fr(1 - 2 * int(ch)) for ch in format(i, "03b")) + (Fr(0),) for i in range(8)}
    edges = [(a, b) for a, b in itertools.combinations(sorted(V4), 2) if sum(x != y for x, y in zip(a, b)) == 1]
    faces = [tuple(sorted(k for k in V4 if k[ax] == val)) for ax in range(3) for val in "01"]
    qcells = [(k,) for k in sorted(V4)] + edges + faces
    segs_d = A.scan_line(V4, qcells, (Fr(0),) * 4, F(0, 0, 0, 1), 4)
    log(f"  (d) 立方体表面 h＝0，h 轴 (0,t)：逐段 {' '.join(('✓' if ok else '·') + str(t) for t, ok in segs_d)}")
    all_d = all(ok for _, ok in segs_d)
    # 有效区间
    valid_ts = sorted(t for t, ok in segs if ok)
    invalid_ts = sorted(t for t, ok in segs if not ok)
    b5 = len(g3) > 0 and len(gE) == 0 and vO is None and all_d
    SUMMARY.append(("B5", "B 档锥 𝟘∗K[P] 在 ℝ⁴", "(a) ℝ³ 闸 0 FAIL；(b) ε 抬升后嵌入、原点为顶；(c) 𝟙 轴有效 (−2,2)；(d) 立方体表面 h 轴全有效",
                    f"(a) 违例 {len(g3)} · (b) 闸 0 {len(gE)}、原点锥嵌入 {vO is None} · (c) 有效代表 t {[str(t) for t in valid_ts]}、无效 {[str(t) for t in invalid_ts]} · (d) 全有效 {all_d}",
                    "PASS" if b5 else "FAIL"))

    # ---------------- B6 单锥对悬挂
    log("\n[B6] 单锥 C ＝ a∗∂Q 对悬挂 S ＝ {a₊,a₋}∗∂Q（∂Q 取 6 方面）")
    Q = sorted(V4)
    Qfaces = faces

    def incidence_graph(vertices, maxcells):
        Gx = nx.Graph()
        for v in vertices:
            Gx.add_node(("v", v), kind="v")
        for i, c in enumerate(maxcells):
            Gx.add_node(("c", i), kind="c")
            for v in c:
                Gx.add_edge(("v", v), ("c", i))
        return Gx

    def autos(vertices, maxcells):
        Gx = incidence_graph(vertices, maxcells)
        GM = nx.algorithms.isomorphism.GraphMatcher(Gx, Gx, node_match=lambda a, b: a["kind"] == b["kind"])
        out = []
        for m in GM.isomorphisms_iter():
            out.append({k[1]: v[1] for k, v in m.items() if k[0] == "v"})
        return out

    autQ = autos(Q, Qfaces)
    gate("K5 Aut 计数器在 ∂Q 上报 48", len(autQ) == 48, f"{len(autQ)}")
    Cmax = [tuple(f) + ("a",) for f in Qfaces]
    Smax = [tuple(f) + ("a+",) for f in Qfaces] + [tuple(f) + ("a-",) for f in Qfaces]
    autC = autos(Q + ["a"], Cmax)
    autS = autos(Q + ["a+", "a-"], Smax)
    psi = {k: "".join("1" if ch == "0" else "0" for ch in k) for k in Q}

    def all_cells(maxcells):
        cs = set()
        for c in maxcells:
            for r in range(1, len(c) + 1):
                for sub in itertools.combinations(c, r):
                    cs.add(frozenset(sub))
        return cs

    # 注意：方面是 4 顶点，子集并不全是胞；只用「整体保持」判自由 ⟹ 取真实胞集
    def true_cells(maxcells, apexes):
        cs = set()
        for f in Qfaces:
            cs.add(frozenset(f))
        for e in [(a_, b_) for a_, b_ in itertools.combinations(Q, 2) if sum(x != y for x, y in zip(a_, b_)) == 1]:
            cs.add(frozenset(e))
        for v in Q:
            cs.add(frozenset([v]))
        base = list(cs)
        for ap in apexes:
            cs.add(frozenset([ap]))
            for c in base:
                cs.add(c | {ap})
        return cs

    lifts = []
    for g in autS:
        if all(g[k] == psi[k] for k in Q):
            cellsS = true_cells(Smax, ["a+", "a-"])
            fixed_cells = [c for c in cellsS if frozenset(g[x] for x in c) == c]
            lifts.append((g["a+"], g["a-"], len(fixed_cells)))
    liftsC = []
    for g in autC:
        if all(g[k] == psi[k] for k in Q):
            cellsC = true_cells(Cmax, ["a"])
            fixed_cells = [c for c in cellsC if frozenset(g[x] for x in c) == c]
            liftsC.append((g["a"], len(fixed_cells)))
    log(f"  |Aut ∂Q| {len(autQ)} · |Aut C| {len(autC)} · |Aut S| {len(autS)}")
    log(f"  Ψ 在 C 上的提升：{liftsC}（(a 的像, 被整体保持的胞数)）")
    log(f"  Ψ 在 S 上的提升：{lifts}（(a₊ 的像, a₋ 的像, 被整体保持的胞数)；0 ⟺ 自由）")
    # ε 作用下单顶稳定子：O_h 带 ε 作用于 h
    Oh = A.signed_perms(3)

    def eps_of(M):
        # ε ＝ T_d × ⟨−I⟩ 的第二因子：保 T_a 者 ＋1，换 T_a↔T_b 者 −1
        img = sorted(matvec(M, t) for t in Ta)
        return 1 if img == sorted(Ta) else -1

    stab_eps = sum(1 for M in Oh if eps_of(M) == 1)  # (0,h₀) 被 (M, ε(M)) 固定 ⟺ ε(M)＝1
    stab_triv = len(Oh)
    log(f"  ℝ⁴ 中单顶 (0,h₀≠0) 的 O_h 稳定子：h 取平凡特征 {stab_triv} · h 取 ε {stab_eps}（＝ ker ε）")
    sw = [l for l in lifts if l[0] == "a-"]
    fx = [l for l in lifts if l[0] == "a+"]
    b6 = (len(autC) == 48 and len(autS) == 96 and len(lifts) == 2 and len(sw) == 1 and sw[0][2] == 0
          and len(fx) == 1 and fx[0][2] > 0 and stab_eps == 24)
    SUMMARY.append(("B6", "单锥对悬挂（Q3）", "|Aut C| 48 · |Aut S| 96；Ψ 在 S 上 2 提升（一固定不自由、一互换自由）；ε 下单顶稳定子 24",
                    f"|Aut C| {len(autC)} · |Aut S| {len(autS)} · Ψ 提升 S {lifts} · C {liftsC} · 单顶稳定子 平凡 {stab_triv}／ε {stab_eps}",
                    "PASS" if b6 else "FAIL"))

    log(f"\n用时 {time.time() - T0:.1f}s")
    write_results()


def write_results():
    lines = ["# is_the_cone_height_the_z4_kernel_line_results.txt", "",
             "## §1 预注册格读数（首节）", "",
             "| 格 | 问 | 预期（手推） | 读数 | PASS／FAIL |", "|---|---|---|---|---|"]
    for s in SUMMARY:
        lines.append("| " + " | ".join(s) + " |")
    npass = sum(1 for _, ok in GATES if ok)
    lines += ["", f"活性闸：{npass}/{len(GATES)} PASS（引擎自测见 import 脚本）",
              "辖域：W³ 约定 b 立方体 {±1}³ · tᵢ 取同名登记「体心一轴两点」四轴 · φ : eᵢ ↦ (tᵢ,1) · 精确有理",
              "", "## §2 全部输出", ""]
    lines += _LOG
    io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
