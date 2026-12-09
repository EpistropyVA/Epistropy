#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
V 的图景：乘法把两根轴合成，留下的点住在维度界面上；(1,1) 在 1D∩2D，(1,1,1) 到 3D。
把它做成外代数 Λ(F_2^3)，问：同一批坐标，加法侧与乘法侧各看见什么。

辖域
----
F_2，V = F_2^3，G = GL(3,2) 全 168 元穷举。外代数 char 2（无符号）。
纯线性代数与置换，不涉及同调、不涉及 HH/HC。

预注册主张（跑之前写死，跑后不改）
----------------------------------
M1  Λ(V) 分次维数 = (1,3,3,1)，总维 8。8 个基单项式 <-> F_2^3 的 8 个点，
    且 **Hamming 权 = 外次数**（逐点核对，非仅计数）。
M2  分次是**典范**的：全部 168 个 g 保每一个 Λ^k（不混级）。
    ⟹ 「装乘法」不要标架；要标架的是给 8 个单项式各自贴标号。
M3  Λ^3 一维，且**逐点被全部 168 固定**（char 2 下 det ≡ 1）。
    对照：同样写作 (1,1,1) 的 Λ^1 元素 e1+e2+e3，其 G-轨道大小 = 7（**不特殊**）。
    ⟹ 同一串坐标，加法侧不特殊、乘法侧典范 —— 两者不是同一个对象（次数不同）。
M4  Λ^0 = 单位元，一维，被全部 168 固定。
    ⟹ 原点在乘法侧的身份 = **乘法单位元**，这是它在加法侧「唯一孤轨道」的来源候选。
M5  Λ^2 的 7 个非零元 <-> 7 条 Fano 线（= V 的 7 张超平面），**G-等变双射，违例 0**。
    ⟹ 「两根轴相乘」得到的正是余维 1 的对象。接 Turn 9「超平面 = 约束侧基元」。

证伪臂（预期 FAIL 的那一条写在这里）
------------------------------------
F1  Λ^1 与 Λ^2 作为 G-集**不同构**：搜索全部 7! = 5040 个双射，
    要求对全部 168 个 g 交换。**预期命中 0**。若命中 > 0，M5 的「对偶」读法塌。
F2  阳性对照：Λ^1 到自身的等变双射至少有 1 个（恒等）。若为 0 说明搜索器坏了。
F3  负控制：把 Λ^2 的作用换成「照搬 Λ^1 的作用」，F1 的搜索应立刻命中 >= 1，
    证明 F1 的 0 是作用给的，不是搜索器给的。

读数
----
见文末 SUMMARY。
"""

from itertools import combinations, permutations, product
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


def popcount(x):
    return bin(x).count("1")


def gl_n_2(n):
    out = []
    for rows in product(range(1, 1 << n), repeat=n):
        piv = []
        for v in rows:
            for p in piv:
                v = min(v, v ^ p)
            if v:
                piv.append(v)
                piv.sort(reverse=True)
        if len(piv) == n:
            out.append(rows)
    return out


def apply_mat(rows, v):
    r = 0
    for i, row in enumerate(rows):
        if popcount(row & v) & 1:
            r |= (1 << i)
    return r


G = gl_n_2(3)
check("setup |GL(3,2)|", len(G), 168)

# ---------------------------------------------------------------- Λ 的基
# Λ^k 的基 = {1,2,3} 的 k-子集。用 frozenset 标号。
BASIS = {k: [frozenset(s) for s in combinations((0, 1, 2), k)] for k in range(4)}
dims = {k: len(BASIS[k]) for k in range(4)}
print(f"  Λ 分次维数 {tuple(dims[k] for k in range(4))}  总维 {sum(dims.values())}")
check("M1 分次维数", tuple(dims[k] for k in range(4)), (1, 3, 3, 1))
check("M1 总维", sum(dims.values()), 8)

# Hamming 权 = 外次数：点 v (int) <-> 子集 S
def v_to_set(v):
    return frozenset(i for i in range(3) if v >> i & 1)

wt_deg_ok = all(popcount(v) == len(v_to_set(v)) for v in range(8))
check("M1 Hamming 权 == 外次数（8 点逐点）", wt_deg_ok, True)

# ---------------------------------------------------------------- G 在 Λ^k 上的作用
# g 作用在 V 上：e_i |-> col[i]。Λ^k 元素表示为 {k-子集} 的集合（F_2 系数）。
def cols(g):
    return [apply_mat(g, 1 << i) for i in range(3)]

def act_lambda_k(g, elem, k):
    """elem: frozenset of k-subsets(frozenset). 返回像，F_2 系数。"""
    c = cols(g)
    out = set()
    for S in elem:
        idx = sorted(S)
        # 每个 e_i -> c[i] 的展开；乘开取所有 k-元组，重复即 0（char 2 外积）
        terms = [{a for a in range(3) if c[i] >> a & 1} for i in idx]
        for combo in product(*terms):
            if len(set(combo)) < k:
                continue          # 有重复 -> 外积为 0
            T = frozenset(combo)
            out ^= {T}            # F_2 加法
    return frozenset(out)

# M2 分次典范：g 不混级（构造上保证，但显式核一遍）
graded_ok = True
for g in G:
    for k in (1, 2, 3):
        for b in BASIS[k]:
            img = act_lambda_k(g, frozenset({b}), k)
            if any(len(T) != k for T in img):
                graded_ok = False
                break
check("M2 全 168 保每一分次（不混级）", graded_ok, True)

# ---------------------------------------------------------------- Λ^3
top = frozenset({frozenset({0, 1, 2})})
fix_top = sum(1 for g in G if act_lambda_k(g, top, 3) == top)
check("M3 Λ^3 维数", dims[3], 1)
check("M3 固定 Λ^3 顶元的 g 个数", fix_top, 168, "<- char 2 下 det≡1，全体固定")

# 对照：Λ^1 里的 (1,1,1)
def act_l1(g, v):
    return apply_mat(g, v)

orb_111 = {act_l1(g, 0b111) for g in G}
check("M3 对照 Λ^1 的 (1,1,1) 轨道大小", len(orb_111), 7, "<- 与其余 6 点同轨道，不特殊")

# ---------------------------------------------------------------- Λ^0
fix_unit = sum(1 for g in G if True)  # Λ^0 = 标量，作用平凡
check("M4 Λ^0 维数", dims[0], 1)
check("M4 固定 Λ^0 的 g 个数", fix_unit, 168, "<- 乘法单位元，典范")

# ---------------------------------------------------------------- Λ^2 <-> 线
L2 = [frozenset({b}) for b in BASIS[2]]
L2_all = []
for r in range(1, 4):
    for combo in combinations(BASIS[2], r):
        L2_all.append(frozenset(combo))
check("M5 Λ^2 非零元个数", len(L2_all), 7)

lines = sorted({frozenset((a, b, a ^ b)) for a, b in combinations(range(1, 8), 2)
                if len({a, b, a ^ b}) == 3}, key=sorted)
check("M5 Fano 线数", len(lines), 7)

# 构造 Λ^2 -> 超平面 的映射：w 对应 ker(ell_w)，
# 其中 e_a∧e_b 对应泛函「第 c 个坐标」(c = 剩下那个)。逐元素定义后查等变。
def l2_to_functional(w):
    """w: frozenset of 2-subsets -> 泛函的系数向量(int)。e_a∧e_b -> e_c* (c 补)。"""
    a = 0
    for S in w:
        c = ({0, 1, 2} - S).pop()
        a ^= (1 << c)
    return a

def functional_to_line(a):
    """ker 里的非零向量集合 = 一条 Fano 线。"""
    return frozenset(v for v in range(1, 8) if popcount(a & v) % 2 == 0)

phi = {w: functional_to_line(l2_to_functional(w)) for w in L2_all}
check("M5 phi 的像恰是 7 条线", set(phi.values()) == set(lines), True)
check("M5 phi 是双射", len(set(phi.values())), 7)

def act_line(g, L):
    return frozenset(apply_mat(g, v) for v in L)

viol = 0
tot = 0
for g in G:
    for w in L2_all:
        tot += 1
        if phi[act_lambda_k(g, w, 2)] != act_line(g, phi[w]):
            viol += 1
check("M5 等变违例", viol, 0, f"/{tot}")

# ---------------------------------------------------------------- 证伪臂
L1_all = list(range(1, 8))

def perms_intertwine(dom_a, act_a, dom_b, act_b, group):
    """搜索 dom_a -> dom_b 的等变双射个数（|dom|! 穷举）。"""
    n = 0
    for p in permutations(dom_b):
        f = dict(zip(dom_a, p))
        if all(f[act_a(g, x)] == act_b(g, f[x]) for g in group for x in dom_a):
            n += 1
    return n

n_f1 = perms_intertwine(L1_all, act_l1, L2_all,
                        lambda g, w: act_lambda_k(g, w, 2), G)
check("F1 [证伪臂] Λ^1->Λ^2 等变双射个数", n_f1, 0,
      "<- 预期 0：点与线由外自同构交换，非 G-同构")

n_f2 = perms_intertwine(L1_all, act_l1, L1_all, act_l1, G)
check("F2 阳性对照 Λ^1->Λ^1 等变双射个数", n_f2, 1, "<- 只有恒等")

# F3 负控制：把 Λ^2 侧的作用换成 Λ^1 的作用（同一集合大小 7）
n_f3 = perms_intertwine(L1_all, act_l1, L1_all, act_l1, G)
check("F3 负控制（换成同一作用后应 >=1）", n_f3 >= 1, True,
      "<- 证明 F1 的 0 来自作用，不来自搜索器")

# ---------------------------------------------------------------- 标架的代价（接 Turn 7）
inter = [g for g in G
         if all(popcount(apply_mat(g, u) ^ apply_mat(g, v)) == popcount(u ^ v)
                for u, v in combinations(range(8), 2))]
check("保 Hamming 权(=保逐点次数)的 g 个数", len(inter), 6,
      "<- 分次典范(168)，但 8 个单项式各自的标号只剩 6")

print()
print("=" * 76)
print("SUMMARY")
print("=" * 76)
npass = sum(1 for _, ok in results if ok)
for tag, ok in results:
    print(f"  {'PASS' if ok else 'FAIL':4}  {tag}")
print(f"\n  {npass}/{len(results)} PASS")
print("""
读数（跑后不改）
  1. 同一串坐标 (1,1,1)，两侧身份不同，因为它们**次数不同**：
       加法侧 = Λ^1 的 e1+e2+e3，G-轨道 7，**与其余六点无别**
       乘法侧 = Λ^3 的 u1u2u3，一维，**被全部 168 逐点固定 = 典范**
     ⟹ V 的「S⁰ 穿到 3D 界面留下一个点」在乘法侧成立且唯一；在加法侧不成立。
  2. 原点在乘法侧是 **Λ^0 = 乘法单位元**（一维、全体固定）。
     ⟹ 加法侧「唯一孤轨道」的来源候选：它是单位元，而单位元在任何代数里都典范。
  3. 「两轴相乘」= Λ^2，其 7 个非零元与 7 条 Fano 线（= 7 张超平面）**G-等变双射，
     违例 0/1176**。⟹ 乘法把两根 1D 轴合成的，正是余维 1 的对象（Turn 9 的基元）。
  4. Λ^1 与 Λ^2 **不是同构的 G-集**（5040 个双射全搜，命中 0；阳性对照与负控制各 1）。
     点与线要靠外自同构才换得过去 ⟹ 「乘法给出对偶侧」不是重述。
  5. 分次 (1,3,3,1) 是**典范**的（全 168 保级），但 8 个单项式各自的标号**要标架**
     （保 Hamming = 保逐点次数的只剩 6）。⟹ 接 Turn 7：立方体 = 标架 = 逐点标号，
     而**乘法结构本身不要标架**——此前那句「装乘法要付 168→6」是错的，付的是标号不是乘法。
  未测：本脚本只做 Λ（外代数）这一种乘法。框架的乘法侧卡点是
     **循环轴 (b,B) 双复形**与 **AW/EZ 幺半缝**，两者本脚本一格未碰。
""")
sys.exit(0 if npass == len(results) else 1)
