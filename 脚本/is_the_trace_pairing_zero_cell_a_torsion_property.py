# -*- coding: utf-8 -*-
"""迹配对的「零格子」是环的 2-挠性质吗？（互洽（终）⟦锚:F₂与R的四条切法⟧ 的 ④ 切法）

原表：六个共轭类代表 36 对上 ℤ 0/36 · 𝔽₂ 13/36 · 切法 (0,0,1,1,1) · 对应「R 有 2-挠元」。
triage #41 的主张：Tr(AᵀB) 不是类函数，零格子数随代表选取而变，④ 的真值向量不是环性质。
这条要换实现再读一遍，并判「四个机制」要不要重数。

枚举集：GL(3,2) 全 168 元（独立写法：3×3 位矩阵 det≠0，不走 trace_blindness_pairing），0/1 提升到 ℤ。
读数：
  R1 六代表（原脚本的取法：逐类首见）36 对，模 m 的零格子，m＝0(ℤ),2,3,4,5,6,7,8,9。
  R2 全量 168² 的取值分布；模 m 零占比。
  R3 代表取遍：6 类 |c₁|×…×|c₆| ＝ 1·21·56·42·24·24 ＝ 约 1.5 亿，主张空间 ≤ 10⁴ 才穷举，
     这里按「每类选一个」的积空间过大 ⟹ 对 36 格用「格级可达集」代替抽样：
     对每一对类 (Ci,Cj)，全量枚举 Ci×Cj 的取值集合。这是 36 格里每格能取到的值的精确集合，
     ⟹ 零格子数的上界（可达 0 的格数）与下界（恒 0 的格数）都是精确的，不靠随机。
  R4 类函数检验：Tr(AB) 是不是类函数对（共轭同一个 g）？Tr(AᵀB) 呢？
     σ_g(A,B)＝(gAg⁻¹,gBg⁻¹) 下 Tr(AB) 在 ℤ 上是否不变（0/1 提升后不是环同态，要实测）。
  R5 换环的 ④：在 ℤ/m 上「存在零格子」对全量恒真吗？真值向量取决于什么？

预注册：
  校准：六代表 ℤ 内积型取值 1..6、0/36；𝔽₂ 13/36、合成型 12/36（原表）。
  判据 F1：存在类对使 ℤ 上取到 0 ⟹「ℤ 0/36」不是环性质，是代表选取。
  判据 F2：𝔽₃ 零格子数 ≥ 𝔽₂ ⟹「2-挠」切法不成立（奇素数挠一样出零）。
  判据 F3：若全量上 ℤ 也有零，则 ④ 的 ℤ 格由「假」变「真」，④ 的切法向量塌成全真 ⟹ 第四机制不存在，
           「四个机制」重数；若 ℤ 全量无零，则 ④ 留，只改名「挠」。
"""
import os
import collections
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


N = 3


def det2(M):
    a = M
    return (a[0] * (a[4] * a[8] ^ a[5] * a[7]) ^ a[1] * (a[3] * a[8] ^ a[5] * a[6]) ^ a[2] * (a[3] * a[7] ^ a[4] * a[6])) & 1


def mul2(A, B):
    return tuple(sum(A[3 * i + k] * B[3 * k + j] for k in range(3)) % 2 for i in range(3) for j in range(3))


GL = [m for m in product((0, 1), repeat=9) if det2(m)]
assert len(GL) == 168
ID = (1, 0, 0, 0, 1, 0, 0, 0, 1)
INV = {g: next(h for h in GL if mul2(g, h) == ID) for g in GL}


def tt(A, B):
    """Tr(AᵀB) ＝ 逐元素内积（ℤ）。"""
    return sum(a * b for a, b in zip(A, B))


def tc(A, B):
    """Tr(AB)（ℤ，0/1 提升）。"""
    return sum(A[3 * i + j] * B[3 * j + i] for i in range(3) for j in range(3))


def classes():
    seen = set()
    res = []
    for g in GL:  # 位矩阵字典序
        if g in seen:
            continue
        c = sorted({mul2(mul2(h, g), INV[h]) for h in GL})
        seen |= set(c)
        res.append(c)
    return res


CL = classes()
say(f"共轭类 {len(CL)} · 大小 {sorted(len(c) for c in CL)}（预期 1,21,24,24,42,56）")
assert sorted(len(c) for c in CL) == [1, 21, 24, 24, 42, 56]


def zero_count(vals, m):
    return sum((v == 0) if m == 0 else (v % m == 0) for v in vals)


def trace_blindness_reps():
    """原脚本的六代表：读 results 的 ℤ Gram 对照，找一组匹配。"""
    target = [[3, 1, 2, 1, 1, 2], [1, 3, 3, 3, 3, 3], [2, 3, 4, 3, 3, 4], [1, 3, 3, 4, 4, 4], [1, 3, 3, 4, 5, 5], [2, 3, 4, 4, 5, 6]]
    # 对角线 ＝ 1 的个数：3,3,4,4,5,6；用回溯找 Gram 完全一致的代表组，证明原读数可复现。
    order = [1, 21, 56, 42, 24, 24]
    byS = {}
    for c in CL:
        byS.setdefault(len(c), []).append(c)
    pools = []
    used = {}
    for s in order:
        k = used.get(s, 0)
        used[s] = k + 1
        pools.append(byS[s] if s == 24 else [byS[s][0]])
    sols = 0
    witness = None

    def rec(i, picked):
        nonlocal sols, witness
        if i == 6:
            sols += 1
            if witness is None:
                witness = list(picked)
            return
        for pool in pools[i]:
            for g in pool:
                if g in picked:
                    continue
                if sum(g) != target[i][i]:
                    continue
                if all(tt(picked[j], g) == target[j][i] for j in range(i)):
                    picked.append(g)
                    rec(i + 1, picked)
                    picked.pop()

    rec(0, [])
    return sols, witness


sols, reps = trace_blindness_reps()
say(f"\n校准：原 Gram 表可由 {sols} 组代表复现")
assert sols >= 1
valsI = [tt(a, b) for a in reps for b in reps]
valsC = [tc(a, b) for a in reps for b in reps]
say(f"  内积型取值集 {sorted(set(valsI))} · 合成型取值集 {sorted(set(valsC))}")
say("R1 六代表 36 对 · 模 m 零格子（内积型／合成型）：")
for m in (0, 2, 3, 4, 5, 6, 7, 8, 9):
    say(f"  m={'ℤ' if m == 0 else m}: {zero_count(valsI, m)}/36 · {zero_count(valsC, m)}/36")
assert zero_count(valsI, 0) == 0 and zero_count(valsI, 2) == 13 and zero_count(valsC, 2) == 12

allI = collections.Counter(tt(a, b) for a in GL for b in GL)
allC = collections.Counter(tc(a, b) for a in GL for b in GL)
say(f"\nR2 全量 168² ＝ {168 ** 2}")
say(f"  内积型分布 {dict(sorted(allI.items()))}")
say(f"  合成型分布 {dict(sorted(allC.items()))}")
for m in (0, 2, 3, 4, 5, 7):
    a = sum(c for v, c in allI.items() if (v == 0 if m == 0 else v % m == 0))
    b = sum(c for v, c in allC.items() if (v == 0 if m == 0 else v % m == 0))
    say(f"  m={'ℤ' if m == 0 else m}: 内积型零 {a} ({a / 168 ** 2:.3%}) · 合成型零 {b} ({b / 168 ** 2:.3%})")

# R3 格级可达集：36 格（类对）
say("\nR3 类对 36 格的精确可达值集（全量，不抽样）：")
CLs = sorted(CL, key=len)
reach = {}
for i, ci in enumerate(CLs):
    for j, cj in enumerate(CLs):
        reach[(i, j)] = {tt(a, b) for a in ci for b in cj}
for m in (0, 2, 3):
    can = sum(any((v == 0 if m == 0 else v % m == 0) for v in s) for s in reach.values())
    must = sum(all((v == 0 if m == 0 else v % m == 0) for v in s) for s in reach.values())
    say(f"  m={'ℤ' if m == 0 else m}: 可取零的格 {can}/36 · 恒零的格 {must}/36 ⟹ 零格子数 随代表可在此区间内变动")

# R4 类函数检验
say("\nR4 共轭不变性（σ_g 同时作用两元）在 ℤ 上：")
for nm, f in (("内积型 Tr(AᵀB)", tt), ("合成型 Tr(AB)", tc)):
    bad = 0
    tot = 0
    for a in reps:
        for b in reps:
            for g in GL:
                tot += 1
                bad += f(mul2(mul2(g, a), INV[g]), mul2(mul2(g, b), INV[g])) != f(a, b)
    say(f"  {nm}: 不变性违例 {bad}/{tot}")
bad2 = sum((tc(mul2(mul2(g, a), INV[g]), mul2(mul2(g, b), INV[g])) - tc(a, b)) % 2 != 0 for a in reps for b in reps for g in GL)
say(f"  合成型 mod 2（真正的迹形式，应不变）：违例 {bad2}")
bad3 = sum((tt(mul2(mul2(g, a), INV[g]), mul2(mul2(g, b), INV[g])) - tt(a, b)) % 2 != 0 for a in reps for b in reps for g in GL)
say(f"  内积型 mod 2：违例 {bad3}")

# R5 单元素层：mod 2 真值下，合成型的类对格是否单值（Tr(AB) mod 2 依赖 (a,b) 而非其类）
single = sum(len({tc(a, b) % 2 for a in ci for b in cj}) == 1 for ci in CLs for cj in CLs)
say(f"\nR5 合成型 mod 2 在类对格上单值的格数 {single}/36（不是 36 ⟹ 合成型按类对也不是良定义）")

with open(os.path.join(HERE, "is_the_trace_pairing_zero_cell_a_torsion_property_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
