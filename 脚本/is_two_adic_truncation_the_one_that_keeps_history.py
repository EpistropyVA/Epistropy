"""预算 k 位的截断：哪一侧保持运算、让「上一周期的结果」不被后来的位改写？（v615，V 11-08）

𝔽₂ 截取无限长的全可能性，转为有限可运算的元素；本周期有多少预算就截断多少？
主张（预注册）：
  [1] 2-adic 截断 ℤ_(2) → ℤ/2^k 是环同态：低 k 位的和与积只依赖输入的低 k 位（进位向高位走，被丢掉的尾巴改不了已读部分）
  [2] 实二进制截断（取小数点后 k 位）不是同态：存在 a,b 使「先截后加」≠「先加后截」（进位从无限尾巴往回走）
  [3] 预算升级 k → k+1 时，2-adic 读数相容：r_{k+1} ≡ r_k (mod 2^k) —— 已读的位永不改写（上一周期都是定数）
      实数侧：同一个数 a+b 在不同预算下的截断，已读的位会被改写
  [4] e₇ 轴在 𝔽₂ 上的射影闭包 ＝ {000, 111, 方向 111}（面心 ⅓≡1 · 洞 · 体心推到无穷远）＝ 𝔽₂² 去零，恰 2 位、税 0
证伪臂：[2] 本身是 [1] 的对照臂；若实数侧也 100% 相容，则「𝔽₂ 截断特殊」不成立。
"""
from fractions import Fraction as Fr
from itertools import product
import random
random.seed(0)
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)
def r2(x, k):  # ℤ_(2) → ℤ/2^k
    m = 2 ** k
    return x.numerator * pow(x.denominator, -1, m) % m
def trunc_real(x, k):  # 小数点后 k 位（向下截）
    return Fr(int(x * 2 ** k), 2 ** k)
odds = [Fr(p, q) for q in (1, 3, 5, 7, 9, 11, 13, 15) for p in range(0, 2 * q) if Fr(p, q).denominator % 2 == 1]
K = 8
ok_add = all((r2(a, K) + r2(b, K)) % 2 ** K == r2(a + b, K) for a, b in product(odds, repeat=2))
ok_mul = all((r2(a, K) * r2(b, K)) % 2 ** K == r2(a * b, K) for a, b in product(odds, repeat=2))
print(f"[1] 2-adic，k={K}，{len(odds)}² 对")
check("[1] 加法：先截后加 ＝ 先加后截（全部）", ok_add)
check("[1] 乘法：先截后乘 ＝ 先乘后截（全部）", ok_mul)
units = [x for x in odds if 0 <= x < 1]
bad = sum(trunc_real(a, K) + trunc_real(b, K) != trunc_real(a + b, K) for a, b in product(units, repeat=2))
print(f"[2] 实二进制，k={K}，[0,1) 内 {len(units)}² 对：先截后加 ≠ 先加后截 {bad} 对（{bad/len(units)**2:.1%}）")
check("[2] 实数侧截断不保持加法（对照臂应 > 0）", bad > 0)
a, b = Fr(1, 3), Fr(2, 3)
print(f"    例 ⅓+⅔：先截 {trunc_real(a,K)} + {trunc_real(b,K)} = {trunc_real(a,K)+trunc_real(b,K)} · 先加 {trunc_real(a+b,K)}")
x = Fr(1, 3)
seq = [r2(x, k) for k in range(1, 11)]
print("[3] ⅓ 在 ℤ/2^k，k=1..10：", seq)
check("[3] 2-adic：升预算时已读位不改（r_{k+1} ≡ r_k mod 2^k）", all(seq[i + 1] % 2 ** (i + 1) == seq[i] for i in range(9)))
s = a + b - Fr(1, 2 ** 20)    # 一个尾巴很长的数：1 − 2^-20 ＝ 0.111…1（20 个 1）
digs = lambda y, k: format(int(y * 2 ** k), f"0{k}b") if y < 1 else "1." + "0" * k
read = [format(int(s * 2 ** k), f"0{k}b") for k in (4, 8)]
s2 = s + Fr(1, 2 ** 20)       # 尾巴补上一位
read2 = [format(int(s2 * 2 ** k), f"0{k}b") if s2 < 1 else "进位到整数位" for k in (4, 8)]
print(f"    实数侧：0.111…1（20 个 1）在预算 4/8 下读 {read}；尾巴再进一位后读 {read2}")
check("[3] 实数侧：尾巴的一次进位改写了已读的全部位", read2[0] != read[0])
proj = [((1, 1, 1), 1), ((1, 1, 1), 0), ((0, 0, 0), 1)]   # [v : w]：111 · 方向 111 · 000
span = {tuple((sum(c * p[0][i] for c, p in zip(cs, proj[:2])) % 2) for i in range(3)) + ((sum(c * p[1] for c, p in zip(cs, proj[:2])) % 2),)
        for cs in product((0, 1), repeat=2)}
print("[4] e₇ 轴的 𝔽₂ 射影闭包（齐次 [v:w]）：", sorted(span))
check("[4] span{(111,1),(111,0)} ＝ 4 元 ＝ 𝔽₂²，非零者恰为 111 · 方向 111 · 000", len(span) == 4 and ((0, 0, 0, 1) in span))
print("    同口径对照：按点数 P¹(𝔽₂) 3 点税 2 − log₂3 ≈ 0.415 对 P² 7 点 0.193；按张成 𝔽₂² 对 𝔽₂³ 两边皆 0（v615 原印「2 位、税 0 对 Fano 0.193」是跨口径配对，已撤）")
print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
