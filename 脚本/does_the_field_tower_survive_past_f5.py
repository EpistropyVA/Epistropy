"""域塔 F_q -> F_{q+1} 的每一环是否存在。

对象：`互洽（全）§42`「P^2(F_q) 每条线上 q+1 个点，线上的点关系对应 F_{q+1}（下一级域）」，
      链写作 F_2 -> F_3 -> F_4 -> F_5 -> ...（`互洽矩阵` 行 7「域塔级联律」同句）。
判据：F_{q+1} 存在 <=> q+1 是素数幂。一环 q -> q+1 存在 <=> q 与 q+1 同为素数幂。

两臂（方法不同）：
  A 枚举：q < N 逐个判 q、q+1 是否素数幂。
  B 闭式：相邻素数幂必有一个是 2 的幂（奇偶），其余由 Mihailescu 定理（2002）只剩 (8,9)：
         {q : q = 2^p - 1 为素数（Mersenne）} ∪ {q : q + 1 = 2^(2^k) + 1 为素数（Fermat）} ∪ {8}
         ⚠ B 臂的「只有这些」是引用的定理，不是本脚本推导；本脚本对 q < N 核两臂集合相等。
辖域：q < N（N 见下）。不证 N 以外；N 以外由定理管。
读数写入同名 _results.txt。
"""
from sympy import factorint, isprime

N = 10**6


def is_prime_power(n):
    return n > 1 and len(factorint(n)) == 1


# A 枚举
arm_a = [q for q in range(2, N) if is_prime_power(q) and is_prime_power(q + 1)]

# B 闭式
mersenne = [2**p - 1 for p in range(2, 21) if isprime(2**p - 1) and 2**p - 1 < N]
fermat_minus_1 = [2**(2**k) for k in range(0, 5) if isprime(2**(2**k) + 1) and 2**(2**k) < N]
arm_b = sorted(set(mersenne) | set(fermat_minus_1) | {8})

# 阳性对照：已知必在集内的 q
for q in (2, 3, 4, 7, 8):
    assert q in arm_a, q
# 阴性对照：F_6、F_10、F_12 不存在
for q in (5, 9, 11):
    assert q not in arm_a, q

first_breaks = [q for q in range(2, 40) if is_prime_power(q) and not is_prime_power(q + 1)]

lines = [
    f"辖域 q < {N}",
    f"A 枚举  链存活的 q：{arm_a}",
    f"B 闭式  Mersenne {mersenne} ∪ Fermat-1 {fermat_minus_1} ∪ {{8}} = {arm_b}",
    f"A == B：{arm_a == arm_b}",
    f"q < 40 中 q 为素数幂而 F_(q+1) 不存在：{first_breaks}（首断 q = 5：无 F_6）",
    f"存活环数 / q < N 的素数幂数：{len(arm_a)} / {sum(1 for q in range(2, N) if is_prime_power(q))}",
]
assert arm_a == arm_b
out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
