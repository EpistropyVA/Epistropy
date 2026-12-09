"""is_the_cut_an_action_or_an_element — 三段图里的截止，是动作型还是元素型（v622）

算什么：路径复形 0..n 当作时间线，ᵰ 截两刀分三段（历史 H ｜ 当前 C ｜ 潜能 F），在 ℤ 与 𝔽₂ 上算
        原像侧（∂ 作用在各段的 1-链上）与对偶侧（δ 作用在各段顶点的指示函数上），以及 χ。
判别式：动作型截止 ＝ 两侧都在系统内、在各段之和里两两抵消；元素型截止 ＝ 系统里真缺一块，和里抵消不掉。
辖域：一维路径复形；「线 ＝ 时间、段 ＝ 周期」是 V 的三段图读法（◇），本脚本只算模型。
      有限模型的末端 v_n 是截断页，不是刀口（∞ 不可达在有限模型里表示不出来）。
预注册（运行前写定）：
  P1 ∂(C) 支撑 ＝ {a,b}（两刀）；ℤ 上 ＝ v_b − v_a
  P2 δ(1_C) ＝ 恰两条跨刀边
  P3 ∂H+∂C+∂F ＝ ∂(全线)：内部刀口 a、b 抵消，只剩 {0,n}
  P4 δ(1_H)+δ(1_C)+δ(1_F) ＝ δ(1_全) ＝ 0；加一个「存在外」顶点 o 接 v₀ 后 δ(1_系统) ≠ 0
  P5 χ(全线) ＝ 1 对 n＝3..60 恒成立，而 f-向量随 n 增
  P6 χ(H∪C) ＝ χ(H)+χ(C)−χ(刀口点) ＝ 1+1−1
  对照臂（预期 FAIL）：断线——删去边 (a,a+1)——P3 的「刀口抵消」在此必须失败，和里多出 {a,a+1}；
  若对照臂也「抵消」，说明闸恒真、P3 无分辨力。
调用方：一次性，产出已消费（v622 主线程判 D¹ 在截止中是动作型还是元素型）。
"""
from collections import Counter

def bd(edges):                      # ∂ of a 1-chain (ℤ): Σ (v_{j} − v_{i}) over oriented edges (i,j)
    c = Counter()
    for i, j in edges:
        c[j] += 1; c[i] -= 1
    return {v: k for v, k in c.items() if k}

def mod2(ch):
    return {v for v, k in ch.items() if k % 2}

def add(*chs):
    c = Counter()
    for ch in chs:
        for v, k in ch.items(): c[v] += k
    return {v: k for v, k in c.items() if k}

def delta(S, edges):                # δ(1_S) over 𝔽₂: edges with exactly one endpoint in S
    return {e for e in edges if (e[0] in S) != (e[1] in S)}

def path(lo, hi): return [(i, i + 1) for i in range(lo, hi)]

results, n, a, b = [], 12, 4, 8
H, C, F = path(0, a), path(a, b), path(b, n)
E = H + C + F

def chk(name, ok, got):
    results.append((name, ok)); print(f"{'PASS' if ok else 'FAIL'}  {name}  ·  {got}")

chk("P1 ∂(C) 𝔽₂ 支撑 ＝ {a,b}", mod2(bd(C)) == {a, b}, sorted(mod2(bd(C))))
chk("P1 ∂(C) ℤ ＝ v_b − v_a", bd(C) == {b: 1, a: -1}, bd(C))
VH, VC, VF = set(range(0, a + 1)), set(range(a + 1, b + 1)), set(range(b + 1, n + 1))
chk("P2 δ(1_C) ＝ 两条跨刀边", delta(VC, E) == {(a, a + 1), (b, b + 1)}, sorted(delta(VC, E)))
s = add(bd(H), bd(C), bd(F))
chk("P3 ∂H+∂C+∂F 只剩 {0,n}（ℤ）", s == {n: 1, 0: -1}, s)
chk("P3 同上（𝔽₂）", mod2(s) == {0, n}, sorted(mod2(s)))
tot = delta(VH, E) ^ delta(VC, E) ^ delta(VF, E)
chk("P4 δ(1_H)+δ(1_C)+δ(1_F) ＝ 0", tot == set(), tot)
Eo = E + [("o", 0)]
sysV = VH | VC | VF
chk("P4 加存在外 o–v₀：δ(1_系统) ＝ {(o,0)}", delta(sysV, Eo) == {("o", 0)}, delta(sysV, Eo))
chi = [(m + 1) - m for m in range(3, 61)]
chk("P5 χ(全线) ≡ 1，n＝3..60", set(chi) == {1}, f"χ 集 {set(chi)} · f 由 (4,3) 增到 (61,60)")
chi_H, chi_C, chi_cut = (a + 1) - a, (b - a + 1) - (b - a), 1
chk("P6 χ(H∪C) ＝ χ(H)+χ(C)−χ(刀口)", chi_H + chi_C - chi_cut == (b + 1) - b, f"{chi_H}+{chi_C}−{chi_cut}")
# 对照臂：断线（缺边 (a,a+1)），C 从 a+1 起
Cb = path(a + 1, b)
sb = add(bd(H), bd(Cb), bd(F))
ctrl = mod2(sb) == {0, n}
chk("对照 断线时刀口仍抵消？（预期 FAIL）", ctrl, sorted(mod2(sb)))
print()
main = [ok for nm, ok in results if not nm.startswith("对照")]
print(f"主臂 {sum(main)}/{len(main)} PASS · 对照臂 {'FAIL（闸有分辨力）' if not ctrl else 'PASS（闸恒真！）'}")
