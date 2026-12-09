"""升序定向 o₀ 下，七条 Fano 线各取作 L∞ 时 κ 的分布型；第二支对照。
问：o₀ 的「唯一 1+3 线」是哪条（Fano机制 §7 κ 卡；原读数只在沿革行，未注脚本）。
定义照 Fano机制 §7「最小修复」卡与 κ 卡：
  o₀ ＝ 七个三元组 (1,2,3) (1,4,5) (2,4,6) (2,5,7) (1,6,7) (3,4,7) (3,5,6)，列出的循环顺序为正向；
  正邻居：e_a e_b = +e_{a⊕b} 时 b 为 a 的正邻居 ⟹ 在含 a 的循环三元组 (a,x,y) 里，x 是 a 的正邻居；
  κ(p) ＝ 仿射点 p（不在 L∞ 上的 4 点）的正邻居落在 L∞ 中的个数；分布型 ＝ 4 个 κ 值的重数分拆。
预注册（写于跑前，取自沿革行与 κ 卡表）：
  P1 o₀：{2,4,6} 为 1+3（κ 依 (e₁,e₃,e₅,e₇) 为 (3,1,1,1)），{2,5,7} {3,4,7} {3,5,6} 为 2+2，{1,2,3} {1,4,5} {1,6,7} 全不同
  P2 o₀ 上 1+3 型恰 1 条（Fano机制 §8 ①「非交错表恰有一条」的一个实例）
  P3 第二支（反转 (1,2,3) 与 (2,5,7)）在 L∞ = {2,4,6} 上 κ ＝ (2,2,2,0)，独点 e₇
  证伪臂 F1：把 o₀ 换成第二支，P1 的整行分布不应原样复现（交错表 7 条线同型，不该恰一条 1+3）
运行：python which_lines_are_one_plus_three_under_the_ascending_orientation.py"""
from collections import Counter

O0 = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]


def flip(table, flips):
    return [(a, c, b) if (a, b, c) in flips else (a, b, c) for a, b, c in table]


def pos(table):
    p = {i: set() for i in range(1, 8)}
    for t in table:
        for k in range(3):
            p[t[k]].add(t[(k + 1) % 3])
    return p


def kappa(table, line):
    P = pos(table)
    aff = [x for x in range(1, 8) if x not in line]
    return tuple(len(P[a] & set(line)) for a in aff), aff


def shape(ks):
    m = sorted(Counter(ks).values(), reverse=True)
    return {(3, 1): '1+3', (2, 2): '2+2', (1, 1, 1, 1): '全不同'}.get(tuple(m), str(m))


def survey(table):
    return {tuple(sorted(t)): (shape(kappa(table, t)[0]), kappa(table, t)[0]) for t in table}


o0 = survey(O0)
for ln, (s, k) in sorted(o0.items()):
    print('o₀', ln, s, k)
exp = {(2, 4, 6): '1+3', (2, 5, 7): '2+2', (3, 4, 7): '2+2', (3, 5, 6): '2+2', (1, 2, 3): '全不同', (1, 4, 5): '全不同', (1, 6, 7): '全不同'}
assert {k: v[0] for k, v in o0.items()} == exp, 'P1 FAIL'
assert o0[(2, 4, 6)][1] == (3, 1, 1, 1), 'P1 κ FAIL'
assert sum(v[0] == '1+3' for v in o0.values()) == 1, 'P2 FAIL'
B2 = flip(O0, {(1, 2, 3), (2, 5, 7)})
k2, aff = kappa(B2, (2, 4, 6))
print('第二支 L∞={2,4,6}', k2, '仿射点', aff)
assert k2 == (2, 2, 2, 0) and aff[k2.index(0)] == 7, 'P3 FAIL'
b2 = survey(B2)
print('第二支各线分布型', Counter(v[0] for v in b2.values()))
assert {k: v[0] for k, v in b2.items()} != exp, 'F1 证伪臂未开火'
print('P1 P2 P3 PASS · 证伪臂 F1 开火（第二支 7 线分布型与 o₀ 不同）')
