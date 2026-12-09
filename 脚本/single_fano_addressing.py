# -*- coding: utf-8 -*-
"""single_fano_addressing.py

对照上一份 w2_level_addressing (载体 = 闭曲面, 14 面)。本份载体 = 单个 Fano (7 条线)。
问题: 逐界面的重数各是多少? 块寻址(连续区间)在哪些界面成立?
读数: 穷举, 不预设。同时报"单份 vs 两份"的差, 定位重数 2 到底从哪来。
"""
from itertools import combinations

PTS = list(range(7)); TRIPLES = list(combinations(PTS, 3))
E = sorted(combinations(PTS, 2)); EI = {e: i for i, e in enumerate(E)}

def all_sts():
    out = []
    def rec(ch, used, st):
        if len(ch) == 7: out.append(frozenset(ch)); return
        for i in range(st, len(TRIPLES)):
            t = TRIPLES[i]; ps = set(combinations(t, 2))
            if ps & used: continue
            rec(ch + [t], used | ps, i + 1)
    rec([], set(), 0); return out

S = all_sts(); A = B = None
for a in S:
    for b in S:
        if a != b and not (a & b): A, B = a, b; break
    if A: break
LA, LB = sorted(A), sorted(B)

def iface(name, upper, sup, lower_n):
    ss = [set(sup(u)) for u in upper]
    mult = {}
    for s in ss:
        for x in s: mult[x] = mult.get(x, 0) + 1
    disj = all(not (ss[i] & ss[j]) for i in range(len(ss)) for j in range(i+1, len(ss)))
    cover = set().union(*ss) == set(range(lower_n)) if ss else False
    print("  %-26s 上%2d 下%2d | 支撑%s | 重数谱%s | 不交=%-5s | %s"
          % (name, len(ss), lower_n, sorted({len(s) for s in ss}),
             sorted(set(mult.values())), disj,
             "可连续分块" if (disj and cover) else "不可"))

print("载体 A = 单个 Fano (7 条线)")
iface("Fano -> 线", ["#a"], lambda u: range(7), 7)
iface("线 -> 边", LA, lambda t: [EI[e] for e in combinations(t, 2)], 21)
iface("边 -> 点", E, lambda e: list(e), 7)

print("\n载体 A+B = 闭曲面 (14 面, 上一份脚本的对象)")
FA = LA + LB
iface("Fano -> 线", ["#a", "#b"], lambda u: range(0,7) if u=="#a" else range(7,14), 14)
iface("线 -> 边", FA, lambda t: [EI[e] for e in combinations(t, 2)], 21)

print("\n块寻址的显式区间 (单 Fano, 线 -> 边):")
n = 1
for i, t in enumerate(LA, 1):
    es = sorted(EI[e] for e in combinations(t, 2))
    print("   线#%d = %s  ->  边 #%d-#%d  (下标 %s)" % (i, t, n, n+2, es)); n += 3
print("   21 条边被 7 条线恰好划分, 每线 3 条, 零重叠")
