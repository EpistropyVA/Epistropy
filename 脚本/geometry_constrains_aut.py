#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么: V 的问题 (v462) —— 框架下的协边/几何结构会不会约束同构范围?
  抽象侧: 8 个平移 Fano 两两同构, 同构群 = GL(3,F2), 阶 168。
  几何侧: 若要求同构与立方体(SC 胞腔)几何相容, 还剩多少?

做法 (全穷举, 无采样):
  (1) 立方体图 Q3: 顶点 {0,1}^3, 边 = Hamming 距离 1
  (2) 穷举 8! = 40320 个顶点置换, 筛出保边者 => Aut(Q3)
  (3) 取其中固定 000 者 => 保几何的"线性候选"
  (4) 判其中哪些是 F2-线性 => 几何允许的 GL(3,F2) 子群
  (5) 对比 |GL(3,F2)| = 168, 给收缩因子
  (6) 平移那一半是否也被约束 (即"哪一个 Fano"这个身份自由度)
  (7) 21 个对合里有几个是几何可实现的

预注册:
  A. 若几何子群 = GL(3,F2) 全部 => 几何不约束, V 的猜想否
  B. 若真子群 => 几何约束, 给出指数
  C. 平移部分若全部保留 => 身份自由度不受约束, 与内部同构自由度分离
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from itertools import permutations

V = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
IX = {v: i for i, v in enumerate(V)}

def ham(a, b):
    return sum(p != q for p, q in zip(a, b))

EDGES = {frozenset((IX[a], IX[b])) for a in V for b in V if ham(a, b) == 1}

# ---------- (2) Aut(Q3) ----------
auts = []
for p in permutations(range(8)):
    if all(frozenset((p[i], p[j])) in EDGES for e in EDGES for i, j in [tuple(e)]):
        auts.append(p)
print("=" * 72)
print("(2) 立方体图 Q3 的自同构群")
print("=" * 72)
print(f"  |V| = 8, |E| = {len(EDGES)}")
print(f"  |Aut(Q3)| = {len(auts)}    (理论: 2^3 · 3! = 48)")

# ---------- (3)(4) 固定 000 且 F2-线性 ----------
ZERO = IX[(0, 0, 0)]
fix0 = [p for p in auts if p[ZERO] == ZERO]
print(f"  固定 000 的自同构: {len(fix0)}    (= |Aut| / 8, 轨道-稳定子)")

def is_linear(p):
    """p 作为 F2^3 上的映射是否线性: p(a XOR b) = p(a) XOR p(b)"""
    img = {V[i]: V[p[i]] for i in range(8)}
    for a in V:
        for b in V:
            axb = tuple((a[k] ^ b[k]) for k in range(3))
            l = img[axb]
            r = tuple(img[a][k] ^ img[b][k] for k in range(3))
            if l != r:
                return False
    return True

geo_lin = [p for p in fix0 if is_linear(p)]
print(f"  其中 F2-线性者: {len(geo_lin)}")

# ---------- (5) 对比 GL(3,F2) ----------
def mats():
    return [tuple(tuple((b >> (3 * i + j)) & 1 for j in range(3)) for i in range(3))
            for b in range(512)]
def rank2(M):
    A = [list(r) for r in M]; r = 0
    for c in range(3):
        piv = next((i for i in range(r, 3) if A[i][c]), None)
        if piv is None: continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(3):
            if i != r and A[i][c]:
                A[i] = [(a + b) % 2 for a, b in zip(A[i], A[r])]
        r += 1
    return r
GL = [M for M in mats() if rank2(M) == 3]

print()
print("=" * 72)
print("(5) 收缩")
print("=" * 72)
print(f"  |GL(3,F2)|                = {len(GL)}")
print(f"  几何允许的线性同构        = {len(geo_lin)}")
print(f"  指数 [GL(3,F2) : 几何子群] = {len(GL) // len(geo_lin)}")

# 几何子群是什么
def as_matrix(p):
    img = {V[i]: V[p[i]] for i in range(8)}
    cols = [img[(1, 0, 0)], img[(0, 1, 0)], img[(0, 0, 1)]]
    return tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
geo_mats = [as_matrix(p) for p in geo_lin]
is_perm_mat = all(sorted(sum(m, ())) == [0,0,0,0,0,0,1,1,1] and
                  all(sum(r) == 1 for r in m) and
                  all(sum(m[i][j] for i in range(3)) == 1 for j in range(3))
                  for m in geo_mats)
print(f"  几何子群全部为置换矩阵? {is_perm_mat}   => 即坐标置换群 S_3 (阶 6)")

# ---------- (6) 平移是否被约束 ----------
def transl(t):
    return tuple(IX[tuple(V[i][k] ^ t[k] for k in range(3))] for i in range(8))
tr_ok = sum(1 for t in V if transl(t) in set(auts))
print()
print("=" * 72)
print("(6) 平移部分 —— 即『哪一个 Fano』这个身份自由度")
print("=" * 72)
print(f"  8 个平移中被立方体几何允许的: {tr_ok} / 8")
print(f"  => 身份自由度{'不受几何约束' if tr_ok == 8 else '被约束'}")

# ---------- (7) 对合 ----------
invol_GL = [M for M in GL if M != ((1,0,0),(0,1,0),(0,0,1)) and
            tuple(tuple(sum(M[i][t]*M[t][j] for t in range(3)) % 2 for j in range(3))
                  for i in range(3)) == ((1,0,0),(0,1,0),(0,0,1))]
geo_set = set(geo_mats)
geo_invol = [M for M in invol_GL if M in geo_set]
print()
print("=" * 72)
print("(7) 21 个非平凡对合中几何可实现的")
print("=" * 72)
print(f"  GL(3,F2) 非平凡对合: {len(invol_GL)}")
print(f"  其中几何可实现:      {len(geo_invol)}   (S_3 的 3 个对换)")

print()
print("=" * 72)
print("判定")
print("=" * 72)
print(f"  B 成立: 几何**约束**同构范围。168 -> {len(geo_lin)}, 指数 {len(GL)//len(geo_lin)}。")
print(f"  C 成立: 平移 {tr_ok}/8 全部保留 => **身份自由度与内部同构自由度分离**;")
print(f"          几何砍的是『两个 Fano 怎么贴合』, 不是『它是哪一个』。")
print(f"  ⚠ 指数 {len(GL)//len(geo_lin)} 与 |Theta_7| = Z_28 撞脸, **按住不焊**(同数不同物, 未验).")
print("=" * 72)
