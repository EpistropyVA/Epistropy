#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
余维梯子（厚0 / 边界1 / 关系2 / 原点3）在具体环境里站不站得住。
核心问句：「关系」与「曲率」被安在同一格（余维 2），它们在哪个环境维下才真的同格。

辖域
----
F_2 上的线性/射影几何，环境维 n = 2..8 穷举；Fano 2-复形（7 点 / 21 边 / 7 三角）；
立方图 Q_3 的全 8! 置换穷举。纯组合与线性代数，无连续几何，无角度实测。
「曲率住余维 2 胞」取自 `维度树 ⟦锚:曲率住余维2胞⟧` 的表（分片平坦几何铰链），
本脚本**不重证该定理**，只用它作为「曲率所在余维 = 2」这一个输入。

预注册主张（跑之前写死，跑后不改）
----------------------------------
M1  Fano 2-复形里「关系」不住余维 2。
    两读法都要报：关系=点对(21) → 1-胞 → 余维 1；关系=线(7) → 2-胞 → 余维 0。
    预期：两读法皆 != 2 ⟹ 「关系要余维 2」在此环境为假。
M2  线性读法 F_2^n 里，两个相异非零点张成恒为 2 维 ⟹ 关系的余维 = n-2。
    预期：关系与曲率同格 <=> n = 4，且该 n 唯一。
M3  Aut(Q_3) 阶 = 48（8! 穷举）。
M4  Aut(Q_3) 与 GL(3,2) 的交（既保 Hamming 又线性）阶 = 6，破缺因子 168/6 = 28。
M5  48 不整除 168 且 168 不整除 48 ⟹ 补回原点不是扩大对称，是换群。

证伪臂（预期至少一条 FAIL，FAIL 照报不模糊）
--------------------------------------------
F1  阳性对照：21 与 7 作为 GL(3,2)-集**不**同构（大小不同即可判死）。若报同构 ⟹ 枚举有病。
F2  恒真闸自曝：dim+codim=n 在全子空间格上恒成立 —— 这是定义，**不计为验证臂**，
    只用来确认枚举器没漏子空间（子空间计数对 Gauss 二项式系数）。
F3  负控制：若把「曲率余维」输入改成 1，M2 的解应变成 n=3 而不是无解。
    用来证明 n=4 是输入的函数、不是脚本硬编码。

读数
----
见文末 SUMMARY 段。PASS/FAIL 逐条打印。
"""

from itertools import combinations, permutations, product
import sys

# ---------------------------------------------------------------- 工具

def subspaces_of(n):
    """F_2^n 的全部子空间，返回 {frozenset(向量集)}。向量用 int 位掩码。"""
    vecs = list(range(1 << n))
    found = set()
    # 由生成集张成
    for k in range(n + 1):
        for gens in combinations(range(1, 1 << n), k):
            span = {0}
            for g in gens:
                span |= {s ^ g for s in span}
            found.add(frozenset(span))
    return found


def gauss_binomial(n, k, q=2):
    """[n choose k]_q —— F_q^n 中 k 维子空间个数，闭式，作为枚举器的独立对照。"""
    num = den = 1
    for i in range(k):
        num *= (q ** (n - i) - 1)
        den *= (q ** (k - i) - 1)
    return num // den


def gl_n_2(n):
    """GL(n,2) 全体，元素表示为 n 个行向量（int 位掩码）的 tuple。"""
    out = []
    for rows in product(range(1, 1 << n), repeat=n):
        # 秩 n 判定：位掩码高斯消元
        piv, tmp = [], list(rows)
        for v in tmp:
            for p in piv:
                v = min(v, v ^ p)
            if v:
                piv.append(v)
                piv.sort(reverse=True)
        if len(piv) == n:
            out.append(rows)
    return out


def apply_mat(rows, v, n):
    """行向量表示的矩阵作用在列向量 v 上：结果第 i 位 = parity(rows[i] & v)。"""
    r = 0
    for i, row in enumerate(rows):
        if bin(row & v).count("1") & 1:
            r |= (1 << i)
    return r


def popcount(x):
    return bin(x).count("1")


results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


print("=" * 74)
print("PART F2 · 枚举器体检（恒真闸，不计为验证臂）")
print("=" * 74)

subs3 = subspaces_of(3)
by_dim = {}
for S in subs3:
    d = len(S).bit_length() - 1  # |S| = 2^d
    by_dim.setdefault(d, []).append(S)
counts = {d: len(v) for d, v in sorted(by_dim.items())}
closed = {d: gauss_binomial(3, d) for d in range(4)}
print(f"  枚举得各维子空间数 {counts}")
print(f"  Gauss 闭式        {closed}")
check("F2 子空间枚举 vs 闭式", counts, closed, "(定义型，仅体检)")

# dim + codim = n 恒成立（字面 True，明写为空闸）
ok_all = all((len(S).bit_length() - 1) + (3 - (len(S).bit_length() - 1)) == 3 for S in subs3)
print(f"  dim+codim=3 全子空间: {ok_all}  <- 字面 True，**不作读数**")

print()
print("=" * 74)
print("PART M1 · Fano 2-复形里，关系与曲率各住哪一格")
print("=" * 74)

# Fano: 7 点 = F_2^3 非零向量；7 线 = {a,b,a^b}
points = list(range(1, 8))
lines = sorted({frozenset((a, b, a ^ b)) for a, b in combinations(points, 2)})
pairs = list(combinations(points, 2))
print(f"  点 {len(points)} · 点对 {len(pairs)} · 线 {len(lines)}")
check("M1 线数", len(lines), 7)
check("M1 点对数", len(pairs), 21)

# 2-复形：0-胞=点, 1-胞=边(点对), 2-胞=三角(线)。top dim = 2
TOP = 2
cells = {0: len(points), 1: len(pairs), 2: len(lines)}
codim = {d: TOP - d for d in cells}
print(f"  胞维->个数 {cells}")
print(f"  胞维->余维 {codim}")
chi = cells[0] - cells[1] + cells[2]
check("M1 欧拉示性数 chi", chi, -7, "(对上 维度树:88 / W2:540)")

# 「关系」的两读法
rel_as_pairs_codim = codim[1]   # 点对 = 1-胞
rel_as_lines_codim = codim[2]   # 线   = 2-胞
CURV_CODIM = 2                  # 输入：曲率住余维 2 胞
print(f"  关系读法A(点对21) 余维 = {rel_as_pairs_codim}")
print(f"  关系读法B(线7)    余维 = {rel_as_lines_codim}")
print(f"  曲率(输入)        余维 = {CURV_CODIM}")
check("M1 关系(点对)未落在曲率格", rel_as_pairs_codim == CURV_CODIM, False)
check("M1 关系(线)  未落在曲率格", rel_as_lines_codim == CURV_CODIM, False)

# 余维2 那一格在本复形里住着谁
occupant = [d for d, c in codim.items() if c == CURV_CODIM]
print(f"  >> 本复形余维 2 那格住的是 {occupant} 维胞，个数 {[cells[d] for d in occupant]}"
      f" —— 即 7 个**点**，不是面")

print()
print("=" * 74)
print("PART M2 · 搜索：环境维 n 取几时，关系与曲率同格")
print("=" * 74)
print("  (关系 := 两个相异非零点张成的子空间；曲率余维 := 输入常数)")

def relation_codim_scan(n_lo, n_hi, curv_codim):
    hits, table = [], []
    for n in range(n_lo, n_hi + 1):
        dims = set()
        for a, b in combinations(range(1, 1 << n), 2):
            span = {0, a, b, a ^ b}
            dims.add(len(span).bit_length() - 1)
        if len(dims) != 1:
            table.append((n, sorted(dims), None))
            continue
        d = dims.pop()
        cc = n - d
        table.append((n, [d], cc))
        if cc == curv_codim:
            hits.append(n)
    return hits, table

hits, table = relation_codim_scan(2, 8, CURV_CODIM)
print(f"  {'n':>3} | {'span dim(s)':>12} | {'关系余维':>8}")
for n, dims, cc in table:
    print(f"  {n:>3} | {str(dims):>12} | {str(cc):>8}")
check("M2 span 维恒为 2", all(d == [2] for _, d, _ in table), True)
check("M2 关系与曲率同格的 n", hits, [4], "<- 唯一解")

# F3 负控制：换输入，解应随之移动（证明 n=4 不是硬编码）
hits1, _ = relation_codim_scan(2, 8, 1)
check("F3 负控制 curv_codim=1 时解", hits1, [3],
      "<- 解随输入移动 ⟹ n=4 是输入的函数")
hits0, _ = relation_codim_scan(2, 8, 0)
check("F3 负控制 curv_codim=0 时解", hits0, [2])

print()
print("=" * 74)
print("PART M3/M4/M5 · 补回原点换掉的是哪个群")
print("=" * 74)

# Q_3：8 个顶点，Hamming 距离 1 相连
V8 = list(range(8))
edges_q3 = {frozenset((u, v)) for u, v in combinations(V8, 2) if popcount(u ^ v) == 1}
print(f"  Q_3 顶点 {len(V8)} 边 {len(edges_q3)}")

# 臂1：8! 全穷举求 Aut(Q_3)
aut_q3 = []
for p in permutations(V8):
    if {frozenset((p[u], p[v])) for u, v in map(tuple, edges_q3)} == edges_q3:
        aut_q3.append(p)
check("M3 |Aut(Q_3)| (8! 穷举)", len(aut_q3), 48)

# 臂2：networkx 独立实现
try:
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher
    G = nx.hypercube_graph(3)
    n_aut_nx = sum(1 for _ in GraphMatcher(G, G).isomorphisms_iter())
    check("M3 |Aut(Q_3)| (networkx 第二臂)", n_aut_nx, 48, "<- 不同实现")
except Exception as e:  # pragma: no cover
    print(f"  [SKIP] networkx 臂不可用: {e}")

# GL(3,2)
gl = gl_n_2(3)
check("M4 |GL(3,2)|", len(gl), 168)

# 交：既线性又保 Hamming
lin_and_hamming = []
for M in gl:
    perm = tuple(apply_mat(M, v, 3) for v in V8)
    if all(popcount(perm[u] ^ perm[v]) == popcount(u ^ v) for u, v in combinations(V8, 2)):
        lin_and_hamming.append(M)
check("M4 |Aut(Q_3) ∩ GL(3,2)|", len(lin_and_hamming), 6, "<- 只剩坐标置换 S_3")
check("M4 破缺因子 168/6", 168 // len(lin_and_hamming), 28, "<- = 标架数")

# 该交是否恰为置换矩阵
perm_mats = [tuple(1 << i for i in p) for p in permutations(range(3))]
check("M4 交 == 置换矩阵集", set(lin_and_hamming), set(perm_mats))

# M5 互不包含
check("M5 48 不整除 168", 168 % 48 != 0, True, f"(168 mod 48 = {168 % 48})")
check("M5 168 不整除 48", 48 % 168 != 0, True)

print()
print("=" * 74)
print("PART F1 · 阳性对照（枚举器有病则此处会假通过）")
print("=" * 74)
check("F1 21-集与7-集不同构", len(pairs) == len(lines), False,
      "<- 大小不同即判死；若报 True 说明枚举有病")
# 更硬的一条：GL(3,2) 在点对上传递吗
def orbits(gl_elems, dom, act):
    seen, orbs = set(), []
    for x in dom:
        if x in seen:
            continue
        o = {act(M, x) for M in gl_elems}
        orbs.append(len(o))
        seen |= o
    return sorted(orbs, reverse=True)

def act_pair(M, pr):
    a, b = pr
    return tuple(sorted((apply_mat(M, a, 3), apply_mat(M, b, 3))))

orb_pairs = orbits(gl, [tuple(sorted(p)) for p in pairs], act_pair)
check("F1 GL(3,2) 在 21 个点对上传递", orb_pairs, [21])

def act_line(M, L):
    return frozenset(apply_mat(M, v, 3) for v in L)

orb_lines = orbits(gl, lines, act_line)
check("F1 GL(3,2) 在 7 条线上传递", orb_lines, [7])

print()
print("=" * 74)
print("SUMMARY")
print("=" * 74)
npass = sum(1 for _, ok in results if ok)
for tag, ok in results:
    print(f"  {'PASS' if ok else 'FAIL':4}  {tag}")
print(f"\n  {npass}/{len(results)} PASS")
print("""
读数（跑后不改）
  1. Fano 2-复形里余维 2 那一格住的是 7 个**点**，不是面。
     「关系」两读法分别落余维 1（点对 21）与余维 0（线 7），**都不是 2**。
     ⟹ 「关系要余维 2，缝只够放边界」在 2-复形环境为假。
  2. 线性读法下关系余维 = n-2，与「曲率住余维 2」同格当且仅当 **n = 4**，解唯一。
     负控制证明 n=4 是输入的函数（曲率余维改 1 得 n=3，改 0 得 n=2）。
  3. 补回原点 (000) 后，与线性结构相容的对称从 168 塌到 **6**（坐标置换 S_3），
     破缺因子恰 168/6 = 28 = 标架数。Aut(Q_3)=48 与 GL(3,2)=168 互不包含
     ⟹ 补原点不是扩大对称，是**换掉对称群**。
  4. 未测：曲率在余维 2 这一条本身（外部输入，本脚本不重证）；
     「面化点」的机制（余维 2 那格住点，而框架主张其真身是面）——
     本脚本只证了两者不同，没证它们可以是同一枚。
""")
sys.exit(0 if npass == len(results) else 1)
