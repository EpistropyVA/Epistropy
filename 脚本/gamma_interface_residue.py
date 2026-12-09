# -*- coding: utf-8 -*-
"""
gamma_interface_residue.py

算什么: Euler-Mascheroni gamma 作为离散/连续界面残差的逐步结构。
        gamma := lim_n [ sum_{k<=n} 1/k  -  ln n ]
        离散侧 = 有限求和(每个部分和可示例化) · 连续侧 = ln n
        单步失配 d_n := 1/n - ln(n/(n-1))

辖域: 纯数值。不判定 gamma 的超越性(至今未证)。
      "谁多谁少"给出两个读数(差 / 比), 二者量纲不同, 不可混用。

读数落点: gamma_interface_residue_results.txt (并排同放)
正文落点: product/math/S0串联 §4 「gamma 的结构: 不是累积, 是残余」
"""
from mpmath import mp, mpf, log, euler

mp.dps = 30
OUT = []


def emit(line=""):
    print(line)
    OUT.append(line)


def harmonic(n):
    """精确部分和; n 过大时用渐近式(误差 O(n^-4))。"""
    if n <= 10 ** 6:
        return sum(mpf(1) / k for k in range(1, n + 1))
    return log(n) + euler + mpf(1) / (2 * n) - mpf(1) / (12 * n ** 2)


def step_mismatch(n):
    """第 n 步: 离散增量 1/n 减去连续增量 ln(n/(n-1))。n>=2。"""
    return mpf(1) / n - log(mpf(n) / (n - 1))


emit("gamma = %s" % euler)
emit()
emit("%-12s %-16s %-14s %-16s %-12s" % ("n", "sum 1/k", "ln n", "diff(disc-cont)", "ratio d/ln n"))
for n in [1, 10, 10 ** 2, 10 ** 4, 10 ** 6, 10 ** 8]:
    S = harmonic(n)
    L = log(n)
    d = S - L
    r = "--" if n == 1 else str(d / L)[:10]
    emit("%-12d %-16s %-14s %-16s %-12s" % (n, str(S)[:14], str(L)[:12], str(d)[:14], r))

emit()
emit("单步失配 d_n = 1/n - ln(n/(n-1))  ->  恒负, ~ -1/(2n^2)")
emit("%-12s %-20s %-20s" % ("n", "d_n", "-1/(2n^2)"))
for n in [2, 10, 10 ** 2, 10 ** 3, 10 ** 4]:
    emit("%-12d %-20s %-20s" % (n, str(step_mismatch(n))[:18], str(-mpf(1) / (2 * n ** 2))[:18]))

emit()
N = 200000
total = mpf(0)
for n in range(2, N + 1):
    total += step_mismatch(n)
emit("1 + sum_{n=2}^{%d} d_n = %s" % (N, total + 1))
emit("gamma                  = %s" % euler)
emit("残差                    = %s   (预期 ~ 1/(2N) = %s)"
     % (str((total + 1) - euler)[:14], str(mpf(1) / (2 * N))[:14]))

emit()
emit("结论(三条):")
emit("  1. 结构为残余非累积: 第一步给满 1 (1/1=1 而 ln1=0), 此后逐步扣减, 收敛于 gamma。")
emit("  2. 绝对差恒为常数 gamma; 相对比 gamma/ln n -> 0。两个读数量纲不同, 引用须标明取哪个。")
emit("  3. 每个部分和均有限可示例化, gamma 不在任何一行 -- 图纸上有, 跑动到不了。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
