# -*- coding: utf-8 -*-
"""staged_parity_and_Z_check.py

辖域: 7 点, 两个无公共块 STS(7) 的 14 张面, 21 条边。
问题(V): (1) 阶段式偶性 —— 两个闭链之间的"偶性"是什么算子?
         (2) 能不能在 Z 上做一致性检验?
读数, 穷举, 不用闭式:
  A. F2 侧: 全 1 系数是否给闭链 (即 14 张面同权求和的边界)
  B. Z  侧: 枚举全部 2^14 个 ±1 定向, 数有几个使 Z-边界为 0
  C. 若 Z 侧有解 -> 检验在 Z 上可做, 但先要选定向; 数一下要几位
  D. 阶段式: 两个 F2 闭链之间比什么 —— 比边界(恒 0, 零 bit) 还是比同调类
"""
from itertools import combinations, product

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
FACES = sorted(A) + sorted(B)

def dZ(tri):
    """Z 边界, 三角形 (v0<v1<v2) -> [v1v2] - [v0v2] + [v0v1]"""
    v0, v1, v2 = tri
    out = [0] * 21
    out[EI[(v1, v2)]] += 1; out[EI[(v0, v2)]] -= 1; out[EI[(v0, v1)]] += 1
    return out

D = [dZ(f) for f in FACES]

# A. F2 侧
f2 = [0] * 21
for d in D:
    for i, x in enumerate(d):
        f2[i] ^= (x % 2)
print("[A] F2, 14 面全权重 1 : 边界非零位数 =", sum(f2), "->", "闭链" if sum(f2) == 0 else "非闭链")

# B. Z 侧
sols = []
for signs in product((1, -1), repeat=14):
    acc = [0] * 21
    for s, d in zip(signs, D):
        for i, x in enumerate(d):
            acc[i] += s * x
    if not any(acc):
        sols.append(signs)
print("[B] Z, 枚举 2^14 =", 2**14, "个 +-1 定向 : 使 Z-边界=0 的个数 =", len(sols))
if sols:
    print("    ->", "可在 Z 上闭合" , "| 解成对(整体翻号)" if len(sols) % 2 == 0 else "")
    import math
    print("[C] 选定向的代价 = log2(解数以外的选择) : 14 位里被钉死 %d 位, 自由 %.2f 位"
          % (14 - math.log2(len(sols)), math.log2(len(sols))))
else:
    print("    -> Z 上不可闭合: 该曲面不可定向, 检验只能在 F2 做")

# D. 阶段式
def f2bd(sts):
    v = [0]*21
    for b in sts:
        for e in combinations(sorted(b), 2): v[EI[e]] ^= 1
    return tuple(v)
print("[D] 阶段式: A+B 与 (另一对) C+D 都是 F2 闭链 -> 两者的边界都恒为 0")
print("    比边界 = 0 vs 0 -> 鉴别力 0 bit; 阶段级的比对必须换算子(比同调类, 即 ker/im)")
