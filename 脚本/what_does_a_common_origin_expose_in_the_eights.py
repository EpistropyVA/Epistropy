"""给四个「8」同一个原点：原点的稳定子把其余 7 点分成几层（suborbit 谱）。
算什么：对每个 8 元载体及其群 G，取一点 o，枚举 G 的全部元素，求 Stab(o) 在 8 点上的轨道。
辖域：四个载体——F₂³ 与 AGL(3,2)（1344）· 立方体顶点 {±1}³ 与 O_h（48）· ±e_i（i≤4）与 B₄（384）· ℤ/8 与 D₈（16）。
预注册：AGL 1+7 · O_h 1+3+3+1 · B₄ 1+1+6 · D₈ 1+2+2+2+1；层数 ＝ 该置换群的 rank。
对照：O（24，只含旋转）层谱应与 O_h 同 · S₈ 全群（闭包现算）应塌成 1+7 · GL(3,2) 原点挪到非零点应得 1+1+6（与 B₄ 层谱撞，群阶不同）。
"""
import itertools
import numpy as np


def closure(gens, n):
    G = {tuple(range(n))}
    frontier = list(G)
    while frontier:
        new = []
        for g in frontier:
            for s in gens:
                h = tuple(s[g[i]] for i in range(n))
                if h not in G:
                    G.add(h); new.append(h)
        frontier = new
    return G


def shells(G, o, n):
    stab = [g for g in G if g[o] == o]
    seen, out = set(), []
    for x in range(n):
        if x in seen: continue
        orb = {g[x] for g in stab}
        seen |= orb; out.append(len(orb))
    return len(G), len(stab), out


res = {}
# AGL(3,2) on F2^3
V = list(itertools.product([0, 1], repeat=3)); idx = {v: i for i, v in enumerate(V)}
perms = []
for m in itertools.product([0, 1], repeat=9):
    A = np.array(m).reshape(3, 3)
    if round(np.linalg.det(A)) % 2 == 0: continue
    for t in V:
        perms.append(tuple(idx[tuple((A @ np.array(v) + np.array(t)) % 2)] for v in V))
res["7+1  AGL(3,2) on F2^3"] = shells(set(perms), 0, 8)
# O_h on cube {±1}^3
C = list(itertools.product([1, -1], repeat=3)); ci = {v: i for i, v in enumerate(C)}
oh = set()
for p in itertools.permutations(range(3)):
    for s in itertools.product([1, -1], repeat=3):
        oh.add(tuple(ci[tuple(s[k] * v[p[k]] for k in range(3))] for v in C))
res["2^3  O_h on cube"] = shells(oh, 0, 8)
o_rot = set()
for p in itertools.permutations(range(3)):
    sign_p = np.linalg.det(np.eye(3)[list(p)])
    for s in itertools.product([1, -1], repeat=3):
        if round(sign_p * np.prod(s)) != 1: continue
        o_rot.add(tuple(ci[tuple(s[k] * v[p[k]] for k in range(3))] for v in C))
res["2^3  O (rotations) on cube [falsifier]"] = shells(o_rot, 0, 8)
# B4 on ±e_i
X = [(i, s) for i in range(4) for s in (1, -1)]; xi = {x: k for k, x in enumerate(X)}
b4 = set()
for p in itertools.permutations(range(4)):
    for s in itertools.product([1, -1], repeat=4):
        b4.add(tuple(xi[(p[i], s[i] * e)] for (i, e) in X))
res["4x2  B4 on ±e_i"] = shells(b4, 0, 8)
# D8 on Z/8
r = tuple((i + 1) % 8 for i in range(8)); f = tuple((-i) % 8 for i in range(8))
res["Z/8  D8 on octagon"] = shells(closure([r, f], 8), 0, 8)
# S8 falsifier (computed): full symmetric group must collapse to 1+7
s8 = closure([tuple([1, 0] + list(range(2, 8))), tuple(list(range(1, 8)) + [0])], 8)
res["S8 [falsifier]"] = shells(s8, 0, 8)
# GL(3,2) (non-transitive 7+1): origin at its own 0, and origin moved to a nonzero point
gl = {g for g in perms if g[0] == 0}
res["7+1  GL(3,2), origin at 0"] = shells(gl, 0, 8)
res["7+1  GL(3,2), origin at nonzero point"] = shells(gl, 1, 8)

pre = {"7+1  AGL(3,2) on F2^3": [1, 7], "2^3  O_h on cube": [1, 3, 3, 1], "2^3  O (rotations) on cube [falsifier]": [1, 3, 3, 1],
       "4x2  B4 on ±e_i": [1, 1, 6], "Z/8  D8 on octagon": [1, 2, 2, 2, 1], "S8 [falsifier]": [1, 7], "7+1  GL(3,2), origin at 0": [1, 7], "7+1  GL(3,2), origin at nonzero point": [1, 1, 6]}
for k, (g, st, sh) in res.items():
    ok = sorted(sh) == sorted(pre[k])
    print(f"{'PASS' if ok else 'FAIL'}  {k:42s} |G|={g:5d} |Stab|={st:4d} shells={sh} rank={len(sh)}")
