# -*- coding: utf-8 -*-
"""审计员第三轮质疑: 「最小覆盖数 = 7」只由 2000 次随机前缀抽样得到，
那是弱采样——它只探测「随机排列的前 k 项恰好构成覆盖」这一种事件，
不是穷举所有 k-子集。若某个 5-子集或 6-子集也能覆盖全部 105 对，
则「最小 = 7」是错的，只是被弱方法漏掉。

穷举替换弱采样。C(15,5)=3003 · C(15,6)=5005 · C(15,7)=6435，成本可忽略。

PRE-REGISTERED
  P0 下界: 每个平面覆盖 C(7,2)=21 对，105/21 = 5 ⟹ k >= 5。
     k=5 要成立必须是完美分拆（零重叠）。
  P1 穷举 k=5,6,7，报告首个可行 k。我不知道答案。
     若 k=5 或 6 可行 ⟹ 「最小 7」判错，本会话该读数作废。
  P2 同时穷举「点覆盖」最小 k（全 15 点），随机采样给的最小是 3。
  P3 顺带把审计员②指出的真闸补上: 各 q 上「线圈向量线性独立」
     ——filled == #lines × q(q-1)/2 不是计数强制的，可能失败。
"""
import sys
from itertools import combinations
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import galois, numpy as np

def pg32():
    pts = list(range(1,16))
    return pts, [tuple(p for p in pts if bin(a&p).count("1")%2==0) for a in range(1,16)]

pts, planes = pg32()
allpairs = set(combinations(range(1,16),2))
pairsets = [frozenset(combinations(sorted(P),2)) for P in planes]
print(f"PG(3,2): 15 点 · 15 平面 · 每面覆盖 {len(pairsets[0])} 对 · 共 {len(allpairs)} 对")
print(f"P0 计数下界: ceil(105/21) = {-(-105//21)}")

print("\nP1 穷举最小边覆盖（覆盖全部 105 对）")
found = None
for k in (5,6,7):
    n = 0; hit = []
    for combo in combinations(range(15), k):
        u = set()
        for i in combo: u |= pairsets[i]
        n += 1
        if len(u) == 105:
            hit.append(combo)
            if len(hit) >= 3: break
    print(f"  k={k}: 穷举 {n} 个子集，可行者 {'>=' if len(hit)>=3 else ''}{len(hit)}"
          + (f"  例: {hit[0]}" if hit else ""))
    if hit and found is None: found = k
print(f"  ⟹ 真正的最小边覆盖数 = {found}")
print(f"  2000 次随机前缀抽样给出的最小 = 7   一致? {found == 7}")

print("\nP2 穷举最小点覆盖（覆盖全部 15 点）")
ptsets = [frozenset(P) for P in planes]
fp = None
for k in (2,3):
    hit = [c for c in combinations(range(15),k)
           if len(set().union(*[ptsets[i] for i in c])) == 15]
    print(f"  k={k}: 可行者 {len(hit)}" + (f"  例: {hit[0]}" if hit else ""))
    if hit and fp is None: fp = k
print(f"  ⟹ 真正的最小点覆盖数 = {fp}   随机抽样给的最小 = 3   一致? {fp == 3}")

print("\nP3 审计员②的真闸: 线圈向量线性独立吗（可能失败，非计数强制）")
def pg2_gf(q):
    GF = galois.GF(q); els=[GF(i) for i in range(q)]
    ps,seen=[],set()
    for a in els:
        for b in els:
            for c in els:
                v=(a,b,c)
                if all(int(x)==0 for x in v): continue
                for x in v:
                    if int(x)!=0: n=tuple(int(y/x) for y in v); break
                if n not in seen: seen.add(n); ps.append(n)
    ps.sort(); pi={p:i for i,p in enumerate(ps)}
    L=set()
    for a in els:
        for b in els:
            for c in els:
                if all(int(x)==0 for x in (a,b,c)): continue
                l=tuple(sorted(pi[p] for p in ps if int(a*GF(p[0])+b*GF(p[1])+c*GF(p[2]))==0))
                if l: L.add(l)
    return len(ps), sorted(L)
def ech(vs):
    piv={}
    for w in vs:
        while w:
            h=w.bit_length()-1
            if h in piv: w^=piv[h]
            else: piv[h]=w; break
    return piv
for q in (2,3,4):
    nV,L = pg2_gf(q)
    E=sorted(combinations(range(nV),2)); ei={e:i for i,e in enumerate(E)}
    lc=[]
    for l in L:
        b=l[0]
        for a,c in combinations(l[1:],2):
            lc.append((1<<ei[tuple(sorted((b,a)))])^(1<<ei[tuple(sorted((a,c)))])^(1<<ei[tuple(sorted((c,b)))]))
    pred = len(L)*q*(q-1)//2
    got  = len(ech(lc))
    print(f"  q={q}: 生成向量 {len(lc)} 条  预测秩 {len(L)}x{q*(q-1)//2}={pred}  实测秩 {got}  "
          f"独立? {got==pred==len(lc)}")
