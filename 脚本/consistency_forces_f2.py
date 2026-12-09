# -*- coding: utf-8 -*-
"""consistency_forces_f2.py

辖域: 7 点集上全部 STS(7) (= Fano 平面的块集), F2 系数链复形。
问题(V 起弦): 闭合的实质是不是"两份的一致性检验"? 能不能做成阶段式(#3+#4 比对 #1+#2)?
读数, 逐项穷举, 不用闭式:
  1. 单个 Fano 的边界是什么? 两个 Fano 的边界相不相等?
  2. d(A+B) 是不是 0
  3. 有多少置换 sigma 使 sigma(A) = B (即 B 是不是 A 的"拷贝", 拷贝有几种)
  4. 最多能凑几个两两无公共块的 STS(7)? -> 决定阶段式做不做得了
"""
from itertools import combinations, permutations

PTS = list(range(7))
TRIPLES = list(combinations(PTS, 3))
E = sorted(combinations(PTS, 2))
EI = {e: i for i, e in enumerate(E)}

def all_sts():
    out = []
    def rec(ch, used, start):
        if len(ch) == 7:
            out.append(frozenset(ch)); return
        for i in range(start, len(TRIPLES)):
            t = TRIPLES[i]; ps = set(combinations(t, 2))
            if ps & used: continue
            rec(ch + [t], used | ps, i + 1)
    rec([], set(), 0)
    return out

S = all_sts()
print("STS(7) 个数 =", len(S))

def bdry(sts):
    """F2 边界: 21 位向量, 每块贡献它的 3 条边"""
    v = [0] * 21
    for b in sts:
        for e in combinations(sorted(b), 2):
            v[EI[e]] ^= 1
    return tuple(v)

A = None; B = None
for a in S:
    for b in S:
        if a != b and not (a & b):
            A, B = a, b; break
    if A: break

dA, dB = bdry(A), bdry(B)
print("\n[1] 单个 Fano 的 F2 边界: 非零位数 =", sum(dA), "/ 21  ->", "全部 21 条边各一次" if sum(dA) == 21 else "其他")
print("    dA == dB :", dA == dB)
print("[2] d(A+B) 非零位数 =", sum(x ^ y for x, y in zip(dA, dB)), " -> 闭合" if sum(x ^ y for x,y in zip(dA,dB))==0 else "")

cnt = 0
for p in permutations(PTS):
    img = frozenset(tuple(sorted(p[i] for i in b)) for b in A)
    if img == B: cnt += 1
print("[3] 使 sigma(A)=B 的置换数 =", cnt, " (|S_7|=5040; 若 =168 则 = |Aut(Fano)|)")

# [4] 最大两两无公共块的 STS 集
idx = {s: i for i, s in enumerate(S)}
adj = [set() for _ in S]
for i, a in enumerate(S):
    for j, b in enumerate(S):
        if i < j and not (a & b):
            adj[i].add(j); adj[j].add(i)
print("[4] 每个 STS 的无公共块伙伴数 =", sorted({len(x) for x in adj}))

best = []
def expand(cur, cand):
    global best
    if len(cur) > len(best): best = list(cur)
    for v in sorted(cand):
        expand(cur + [v], cand & adj[v] & {u for u in cand if u > v})
expand([], set(range(len(S))))
print("    最大两两无公共块的 STS 个数 =", len(best), " ->",
      "阶段式(需 >=4 份)可行" if len(best) >= 4 else "阶段式不可行, 一致性检验只能成对")
