"""实在与可能性全加起来是什么？—— ℚ ＝ ℤ[½] ＋ ℤ_(2)，交为 ℤ；税在乘积公式里全额平账（v615，V 11-08）

整体是 ℚ 吗？自然截断的预算是 ℤ 给出的吗？
主张（预注册）：
  [1] 0 → ℤ → ℤ[½] ⊕ ℤ_(2) → ℚ → 0 正合（映射 (a,b) ↦ a − b）：
      满射 ＝ 每个有理数拆成「二分侧 ＋ 𝔽₂ 侧」（部分分式，Bézout）；核 ＝ 对角上的 ℤ（Turn 11 已验 ℤ[½] ∩ ℤ_(2) = ℤ）
  [2] Fano 的税 log₂(8/7) 在乘积公式里平账：∞ 位 +0.193 · 2 位 −3 · 7 位 +log₂7，和为 0
      （`互洽（二） ⟦锚:乘积公式补结构⟧`：连续位是全体离散位的精确补。辖域：x ∈ ℚ^×；π 不在此账）
  [3] 预算：ℤ/2^k ＝ 长 2^k 的 ℤ 段首尾粘合；k ＝ log₂(段长) ＝ 施加 S⁰ 的次数；k=1 即 [0,2] 粘 0~2（Turn 9）＝ 𝔽₂
证伪臂 [F]：把 ℤ_(2) 换成 ℤ（只要整数），[1] 的满射失败（⅓ 拆不出来）。
"""
from fractions import Fraction as Fr
from math import log2
import random
random.seed(1)
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)
def split(x):  # x = a + b，a ∈ ℤ[½]，b ∈ ℤ_(2)
    q = x.denominator; e = 0
    while q % 2 == 0: q //= 2; e += 1
    if e == 0: return Fr(0), x
    m, two = q, 2 ** e      # 1/(2^e m) = u/2^e + v/m，u·m + v·2^e = 1
    u = pow(m, -1, two); v = (1 - u * m) // two
    return Fr(x.numerator * u, two), Fr(x.numerator * v, m)
samples = [Fr(random.randint(-500, 500), random.choice([1, 2, 3, 4, 6, 8, 12, 24, 40, 96, 7 * 16, 3 * 5 * 64])) for _ in range(400)]
good = 0
for x in samples:
    a, b = split(x)
    good += (a + b == x) and (a.denominator & (a.denominator - 1) == 0) and (b.denominator % 2 == 1)
check(f"[1] 满射：{good}/400 个有理数拆成 二分 ＋ 奇分母", good == 400)
for x in (Fr(1, 3), Fr(1, 6), Fr(5, 24)):
    a, b = split(x); print(f"    {x} = {a} + {b}")
# v615 当场更正：初稿此处两行，一行是空闸（测的是 ½ 的分母，与核无关，恒 PASS），一行优先级写乱。改为真测：
dy = {Fr(p, 2 ** e) for e in range(0, 6) for p in range(-64, 65)}
od = {Fr(p, q) for q in (1, 3, 5, 7, 9, 15) for p in range(-64, 65)}
inter = dy & od
check(f"[1] 核：ℤ[½] 与 ℤ_(2) 的公共元（各取 {len(dy)}、{len(od)} 个样本）全为整数", all(x.denominator == 1 for x in inter) and len(inter) > 0)
reps = [Fr(1, 3) - n for n in range(-5, 6)]
check("[F] 只用 ℤ 代替 ℤ_(2)：⅓ − n（n ∈ ℤ）没有一个落在 ℤ[½] 里", not any((r.denominator & (r.denominator - 1)) == 0 for r in reps))

def vp(x, p):
    n, d, e = x.numerator, x.denominator, 0
    while n % p == 0: n //= p; e += 1
    while d % p == 0: d //= p; e -= 1
    return e
def ledger(x):
    ps = [p for p in range(2, 50) if all(p % r for r in range(2, p)) and (x.numerator % p == 0 or x.denominator % p == 0)]
    row = {"∞": log2(abs(x))}
    for p in ps: row[p] = -vp(x, p) * log2(p)
    return row
print("\n[2] log₂ 账（每位 log₂|x|_v，单位 bit）")
for x in (Fr(8, 7), Fr(2), Fr(1, 3), Fr(4, 3)):
    row = ledger(x)
    print(f"    x={x}: " + " · ".join(f"{k}: {v:+.6f}" for k, v in row.items()) + f" · 和 {sum(row.values()):+.1e}")
    check(f"[2] x={x} 各位之和 = 0", abs(sum(row.values())) < 1e-12)
row = ledger(Fr(8, 7))
check("[2] 8/7：∞ 位恰为税 3 − log₂7", abs(row["∞"] - (3 - log2(7))) < 1e-12)
check("[2] 8/7：2 位 −3（F₂³ 的 3 位）、7 位 +log₂7（7 个点）", abs(row[2] + 3) < 1e-12 and abs(row[7] - log2(7)) < 1e-12)

print("\n[3] 预算：ℤ/2^k ＝ 长 2^k 的 ℤ 段 [0, 2^k] 粘合两端")
for k in range(1, 5):
    seg = list(range(2 ** k + 1)); glued = sorted({x % 2 ** k for x in seg})
    print(f"    k={k}: 段 {seg[0]}..{seg[-1]}（端点 S⁰ = {{{seg[0]}, {seg[-1]}}}）→ 粘合后 {len(glued)} 元 ＝ ℤ/{2**k} · log₂(段长) = {k}")
check("[3] k=1：{0,1,2} 粘 0~2 ＝ {0,1} ＝ 𝔽₂", sorted({x % 2 for x in (0, 1, 2)}) == [0, 1])
print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
