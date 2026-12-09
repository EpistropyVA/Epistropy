# -*- coding: utf-8 -*-
"""w2_level_addressing.py

辖域: W2 双 Fano 载体 —— 7 点, 21 边, 14 面(=两个无公共块的 STS(7)), 2 个 Fano, 1 个 W2。
问题: 给每一层的条目一根连续编号 #1..#N, 上一层的每个条目能否占下一层的一段"连续区间"?
判据(可数, 不预设答案): 对每个界面, 逐条目取其在下层的支撑, 然后
   (a) 支撑并集是否覆盖下层全部
   (b) 支撑两两是否不交  -> 不交 == 划分 == 可分块寻址
   (c) 下层每个条目被上层用了几次 (重数谱)
本脚本枚举出一个具体的无公共块 STS 对, 不使用任何闭式结论。
"""
from itertools import combinations

PTS = list(range(7))
TRIPLES = list(combinations(PTS, 3))

def all_sts():
    out = []
    def rec(ch, used, start):
        if len(ch) == 7:
            out.append(tuple(ch)); return
        for i in range(start, len(TRIPLES)):
            t = TRIPLES[i]; ps = set(combinations(t, 2))
            if ps & used: continue
            rec(ch + [t], used | ps, i + 1)
    rec([], set(), 0)
    return out

S = all_sts()
A = B = None
for a in S:
    for b in S:
        if a != b and not (set(a) & set(b)):
            A, B = a, b; break
    if A: break
print("选定一对无公共块的 STS(7):")
print("  Fano#1 =", A)
print("  Fano#2 =", B)

FACES = list(A) + list(B)                      # L2: 14 面, #1..#14
EDGES = sorted({e for f in FACES for e in combinations(f, 2)})  # L1
POINTS = PTS                                    # L0
LEVELS = {"L0 点": POINTS, "L1 边": EDGES, "L2 面": FACES,
          "L3 Fano": ["#a", "#b"], "L4 W2": ["W2"]}
for k, v in LEVELS.items():
    print("  %-9s N = %d" % (k, len(v)))

def report(name, upper, support, lower):
    """support: 上层条目 -> 下层条目下标集合"""
    sup = [set(support(u)) for u in upper]
    union = set().union(*sup) if sup else set()
    disjoint = all(not (sup[i] & sup[j]) for i in range(len(sup)) for j in range(i + 1, len(sup)))
    mult = {}
    for s in sup:
        for x in s:
            mult[x] = mult.get(x, 0) + 1
    spec = sorted({m for m in mult.values()})
    print("\n界面 %s" % name)
    print("  上层条目数 = %d, 每条支撑大小 = %s" % (len(sup), sorted({len(s) for s in sup})))
    print("  (a) 覆盖下层全部 :", union == set(range(len(lower))))
    print("  (b) 支撑两两不交 :", disjoint, " ->", "划分, 可连续分块" if disjoint else "重叠, 不可连续分块")
    print("  (c) 下层重数谱   :", spec, "  (总登记 %d = %d x %d)"
          % (sum(mult.values()), len(lower), sum(mult.values()) // len(lower)))

eidx = {e: i for i, e in enumerate(EDGES)}
report("L4 W2 -> L3 Fano", LEVELS["L4 W2"], lambda u: [0, 1], LEVELS["L3 Fano"])
report("L3 Fano -> L2 面", LEVELS["L3 Fano"],
       lambda u: range(0, 7) if u == "#a" else range(7, 14), FACES)
report("L2 面 -> L1 边", FACES,
       lambda f: [eidx[e] for e in combinations(f, 2)], EDGES)
report("L1 边 -> L0 点", EDGES, lambda e: list(e), POINTS)
