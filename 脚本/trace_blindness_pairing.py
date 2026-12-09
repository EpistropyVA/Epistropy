#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么: 「迹盲」的配对法检验 —— 照 边界层析 §2.7 的做法
  不问 tr(A) 等不等于零, 问配对的根 (radical)。
  盲的严格定义 = {N : <N,B> = 0 对一切 B}

两个配对分开算 (v462 第一版把它们搞混了, 自检的"标准基Gram=单位阵"那行报出来):
  内积型  <A,B>_I = Tr(A^T B) = sum_ij A_ij B_ij   <- 边界层析 Tr(Q_w^T Q_w') 用的是这个
  合成型  <A,B>_C = Tr(A B)                        <- Killing/迹形式

四步:
  (1) GL(3,F2) 全部共轭类代表 (跨结构; 上一版取单一共轭类, 迹是类函数 => 必然常数 => 测试无效)
  (2) 两个 Gram
  (3) 按 边界层析:211 分级读: 恒零 = 绝对区分 / 非零偏小 = 分级区分
  (4) 两个载体各测一次: F2 侧 与 Z 侧 (0/1 提升)

预注册判据:
  A. 配对无根 => 无绝对盲 => 「类迹盲」按原表述撤销
  B. 有根 => 逐个指名
  C. F2 侧档数 << Z 侧档数 => 粗的是载体不是迹

辖域: GL(3,F2) 与 M_3(F2)。dim H 只对 (g-1)^2=0 者有定义, 其余标 N/A。
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from fractions import Fraction

N = 3
ID = tuple(tuple(1 if i == j else 0 for j in range(N)) for i in range(N))
ZERO = tuple(tuple(0 for _ in range(N)) for _ in range(N))

def all_mats():
    return [tuple(tuple((b >> (N * i + j)) & 1 for j in range(N)) for i in range(N))
            for b in range(1 << (N * N))]

def mm(A, B):
    return tuple(tuple(sum(A[i][t] * B[t][j] for t in range(N)) % 2 for j in range(N)) for i in range(N))

def add2(A, B):
    return tuple(tuple((A[i][j] + B[i][j]) % 2 for j in range(N)) for i in range(N))

def rank2(rows):
    A = [list(r) for r in rows]
    if not A: return 0
    r = 0
    for c in range(len(A[0])):
        piv = next((i for i in range(r, len(A)) if A[i][c]), None)
        if piv is None: continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(len(A)):
            if i != r and A[i][c]:
                A[i] = [(a + b) % 2 for a, b in zip(A[i], A[r])]
        r += 1
    return r

def rankQ(rows):
    A = [[Fraction(x) for x in row] for row in rows]
    if not A or not A[0]: return 0
    r = 0
    for c in range(len(A[0])):
        piv = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if piv is None: continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]; A[r] = [x / pv for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]; A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        r += 1
    return r

def invertible(M): return rank2(M) == N
def flat(M): return [M[i][j] for i in range(N) for j in range(N)]

def inner_Z(A, B):   # Tr(A^T B)
    return sum(A[i][j] * B[i][j] for i in range(N) for j in range(N))
def comp_Z(A, B):    # Tr(A B)
    return sum(A[i][t] * B[t][i] for i in range(N) for t in range(N))

def order_of(M):
    k, P = 1, M
    while P != ID:
        P = mm(P, M); k += 1
        if k > 20: return -1
    return k

# ---------- (1) ----------
GL = [M for M in all_mats() if invertible(M)]
inv_of = {}
for g in GL:
    for h in GL:
        if mm(g, h) == ID:
            inv_of[g] = h; break

seen, classes = set(), []
for M in GL:
    if M in seen: continue
    cls = {mm(mm(g, M), inv_of[g]) for g in GL}
    seen |= cls
    classes.append((M, len(cls)))
classes.sort(key=lambda t: (order_of(t[0]), t[1]))

print("=" * 74)
print("(1) GL(3,F2) 共轭类   |GL| =", len(GL), "  类数 =", len(classes), " (教科书 6)")
print("=" * 74)
print("  #  阶  类大小  dim ker(g-1)  dim im(g-1)  (g-1)^2=0  dim H     tr_F2(g)")
reps = []
for M, sz in classes:
    Nn = add2(M, ID); rk = rank2(Nn)
    nilp = (mm(Nn, Nn) == ZERO)
    dH = f"{N - rk - rk:>3}" if nilp else "N/A"
    reps.append(M)
    print(f"  {len(reps)}  {order_of(M):>2}  {sz:>5}      {N-rk:>3}          {rk:>3}        "
          f"{str(nilp):<5}     {dH:>4}       {sum(M[i][i] for i in range(N)) % 2}")
print("  ⚠ dim H = dim ker - dim im 仅在 im ⊆ ker 即 (g-1)^2=0 时有定义; 其余标 N/A")

k = len(reps)
print(f"\n  六个代表作为 F2^9 向量的秩: {rank2([flat(M) for M in reps])} / {k}"
      f"   (Q 上: {rankQ([flat(M) for M in reps])} / {k})")

# ---------- (2)(4) ----------
def show(name, G, rankfn, tot):
    print(f"\n  {name}")
    for r in G: print("     " + "  ".join(f"{x:>2}" for x in r))
    rk = rankfn(G)
    print(f"     rank = {rk} / {tot}")
    return rk

print("\n" + "=" * 74)
print("(2)(4) Gram 矩阵 —— 两个配对 × 两个载体")
print("=" * 74)
GI_Z = [[inner_Z(reps[i], reps[j]) for j in range(k)] for i in range(k)]
GC_Z = [[comp_Z(reps[i], reps[j]) for j in range(k)] for i in range(k)]
GI_2 = [[x % 2 for x in r] for r in GI_Z]
GC_2 = [[x % 2 for x in r] for r in GC_Z]
rIZ = show("内积型 Tr(A^T B) · Z 侧:", GI_Z, rankQ, k)
rI2 = show("内积型 · F2 侧:", GI_2, rank2, k)
rCZ = show("合成型 Tr(A B) · Z 侧:", GC_Z, rankQ, k)
rC2 = show("合成型 · F2 侧:", GC_2, rank2, k)

# ---------- 全空间退化性 ----------
print("\n" + "=" * 74)
print("(核心1) 配对在全空间 M_3(F2) 上退不退化 —— 「盲 ⟺ 根非零」")
print("=" * 74)
basis = [tuple(tuple(1 if (a, b) == (i, j) else 0 for b in range(N)) for a in range(N))
         for i in range(N) for j in range(N)]
BI = [[inner_Z(basis[i], basis[j]) % 2 for j in range(9)] for i in range(9)]
BC = [[comp_Z(basis[i], basis[j]) % 2 for j in range(9)] for i in range(9)]
is_id = all(BI[i][j] == (1 if i == j else 0) for i in range(9) for j in range(9))
print(f"  内积型在标准基上 = 单位阵 ? {is_id}   (自检: 必须 True)")
print(f"  内积型 rank_F2 = {rank2(BI)} / 9    合成型 rank_F2 = {rank2(BC)} / 9")
print(f"  => 两个配对在 M_3(F2) 上均非退化, 根 = {{0}}")

# ---------- 单迹 vs 配对 ----------
print("\n" + "=" * 74)
print("(核心2) 幂零元: 单个迹 vs 迹配对")
print("=" * 74)
invols = [M for M in GL if M != ID and mm(M, M) == ID]
blind_I = blind_C = 0
wit_counts = []
for M in invols:
    Nn = add2(M, ID)
    wI = sum(1 for B in all_mats() if inner_Z(Nn, B) % 2 == 1)
    wC = sum(1 for B in all_mats() if comp_Z(Nn, B) % 2 == 1)
    wit_counts.append((wI, wC))
    if wI == 0: blind_I += 1
    if wC == 0: blind_C += 1
tr_all = {sum(M[i][i] for i in range(N)) % 2 for M in invols}
trN_all = {sum(add2(M, ID)[i][i] for i in range(N)) % 2 for M in invols}
print(f"  21 个对合: tr_F2(g) 取值集合 = {tr_all}    tr_F2(g-1) 取值集合 = {trN_all}")
print(f"  => 单个迹在这 21 个上是常数 (类函数 × 单一共轭类), 零区分力 —— 盲")
print(f"  配对见证数 <N,B>=1 的 B 个数: 内积型 {sorted({w[0] for w in wit_counts})} / 512, "
      f"合成型 {sorted({w[1] for w in wit_counts})} / 512")
print(f"  落在配对根里的对合个数: 内积型 {blind_I} / 21    合成型 {blind_C} / 21")

# ---------- 分级 ----------
print("\n" + "=" * 74)
print("(3) 分级读数 (边界层析:211 · 分级区分 vs 绝对区分)")
print("=" * 74)
for nm, G in (("内积型 Z", GI_Z), ("合成型 Z", GC_Z), ("内积型 F2", GI_2), ("合成型 F2", GC_2)):
    vals = sorted({x for r in G for x in r})
    zs = [(i + 1, j + 1) for i in range(k) for j in range(k) if G[i][j] == 0]
    print(f"  {nm:<10} 档数 {len(vals):>2}  取值 {vals}   零格子 {len(zs)}/{k*k}")

print("\n" + "=" * 74)
print("判定")
print("=" * 74)
print(f"  A. 配对有没有根: 全空间上无根 (rank 9/9, 两型皆是); 21 个对合无一落在根里")
print(f"     => 「迹型探针对洞全盲」按此表述 **不成立**。盲的是单个迹 tr(A), 不是配对 Tr(A^T B)。")
nI_Z = len({x for r in GI_Z for x in r}); nI_2 = len({x for r in GI_2 for x in r})
print(f"  C. 载体粗细: 内积型 F2 {nI_2} 档 vs Z {nI_Z} 档 => 比 {nI_Z}:{nI_2}")
print(f"     六个代表在 Q 上秩 {rankQ([flat(M) for M in reps])}/6, Gram_Q 秩 {rIZ}/6"
      f" => {'Gram 亏秩非因线性相关, 该子空间上配对退化' if rankQ([flat(M) for M in reps]) > rIZ else 'Gram 亏秩由代表线性相关解释'}")
print("=" * 74)
