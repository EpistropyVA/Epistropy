"""平面 Fano → 立方体：坐标外扩 ＝ 乘 Hamming 重 ＝ 清掉第 4 齐次坐标的分母（v615，V 11-08）

e₇ 原位 ＝ 2D Fano 面心；变形后获第三轴高度；从 4D 看用除法扫 W² 内部（可细分、可有小数），
   体积明显大于 Fano 面积，且 7 点坐标外扩。
载体：平面 Fano 画在单纯形 x+y+z=1 上：v ↦ v/wt(v)（基点在角、中点在边中点、e₇ 在面心）。
   立方体 Fano：v 本身。⟹ 外扩因子 ＝ wt(v)；齐次地 [v : wt(v)] → [v : 1]（`W³ ⟦锚:第四坐标即对的总权⟧`：w 是径向）。
检：
 [1] 外扩因子逐点 ＝ wt
 [2] 分辨率 1/m 下格点数：平面三角形 vs 立方体 Fano 的凸包；每加倍 m 两者各加几位（斜率 ＝ 维数）
 [3] 平面 Fano 7 点全部落格需要的最小 m；立方体需要的 m
 [4] 二进制（借 ½ 细分 ＝ ℤ[½]）能否到达各点：分母是 2 的幂才能有限步到达
证伪臂 [F]：若「体积大于面积」按同一分辨率计数不成立（某 m 处 3D 点数 ≤ 2D 点数），报出该 m。
"""
from fractions import Fraction as Fr
from math import comb, log2, lcm
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)

V = {i: tuple((i >> b) & 1 for b in range(3)) for i in range(1, 8)}
wt = {i: sum(v) for i, v in V.items()}
flat = {i: tuple(Fr(x, wt[i]) for x in v) for i, v in V.items()}
print("点 · F₂³ · 平面位置 · 外扩因子")
for i in V:
    f = [V[i][k] / flat[i][k] for k in range(3) if flat[i][k]]
    print(f"  e{i} {V[i]} {tuple(str(x) for x in flat[i])} ×{f[0]}")
    check(f"[1] e{i} 外扩因子 ＝ wt = {wt[i]}", all(x == wt[i] for x in f))
check("平面 7 点全在 x+y+z=1 上", all(sum(p) == 1 for p in flat.values()))

print("\n[2] 分辨率 1/m 的格点：平面三角形 C(m+2,2) vs 立方体 Fano 凸包 ＝ [0,1]³ 去掉 x+y+z<1 的角")
def n2(m): return comb(m + 2, 2)
def n3(m): return (m + 1) ** 3 - comb(m + 2, 3)
brute = lambda m: sum(1 for a in range(m+1) for b in range(m+1) for c in range(m+1) if a + b + c >= m)
check("n3 闭式 ＝ 穷举（m ≤ 12）", all(n3(m) == brute(m) for m in range(1, 13)))
first_bad = [m for m in range(1, 200) if n3(m) <= n2(m)]
print("  m · 2D · 3D · log₂(3D/2D)")
for m in (1, 2, 3, 4, 6, 8, 16, 32, 64, 128):
    print(f"  {m:4d} · {n2(m):6d} · {n3(m):8d} · {log2(n3(m)/n2(m)):.4f}")
check("[F] 每个 m ≤ 199：3D 点数 > 2D 点数", not first_bad)
for m in (64, 128, 256, 512):
    d2 = log2(n2(2*m)/n2(m)); d3 = log2(n3(2*m)/n3(m))
    print(f"  m={m}→{2*m}：2D 加 {d2:.4f} 位 · 3D 加 {d3:.4f} 位 · 差 {d3-d2:.4f}")
check("每加倍一次分辨率，第三轴多存的位数 → 1（m=512→1024 差在 0.01 内）",
      abs(log2(n3(1024)/n3(512)) - log2(n2(1024)/n2(512)) - 1) < 0.01)
print(f"  m=1：2D 格点 {n2(1)}（仅三个基点）· 3D 格点 {n3(1)}")
check("m=1 时立方体凸包的格点 ＝ 恰好 Fano 7 点", n3(1) == 7)

print("\n[3] 7 点全部落格的最小 m")
need = lcm(*(x.denominator for p in flat.values() for x in p))
print(f"  平面：lcm(分母) = {need}（基 1 · 中点 2 · e₇ 3）· 立方体：1")
check("平面需 m 为 6 的倍数", need == 6)

print("\n[4] 借 ½ 细分（ℤ[½]，`W³` 细分方向）能否有限步到达")
for i in V:
    dens = {x.denominator for x in flat[i]}
    dy = all((d & (d - 1)) == 0 for d in dens)
    print(f"  e{i}: 分母 {sorted(dens)} → {'有限步到达' if dy else '二进制无限循环，永不到达'}")
check("只有 e₇（面心，分母 3）二进制到达不了", [i for i in V if not all((x.denominator & (x.denominator-1)) == 0 for x in flat[i])] == [7])
print("  ⅓ 的二进制 = 0.010101…（周期 2）")

print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
