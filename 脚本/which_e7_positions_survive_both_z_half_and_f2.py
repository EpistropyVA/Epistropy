"""e₇ 轴上的位置，哪些同时被 S⁰ 侧（ℤ[½]，二分细分）与 𝔽₂ 侧（ℤ_(2)，模 2 读数）承认？（v615，V 11-08）

从 4D（W³ 八份 W² 黏合）核验 3D；上下游双重约束；须能周期化运行（奇偶）；S⁰ 是 ℤ 的代表，𝔽 给什么约束。
预注册主张：
  [1] t ∈ [0,1]∩ℚ 同时属于 ℤ[½]（分母是 2 的幂）与 ℤ_(2)（分母为奇数，可模 2 约化）⟺ t ∈ {0,1}
      ⟹ e₇(t)=(t,t,t) 上两边都承认的位置恰为 {000, 111}，即握手 S⁰（W² ⟦锚:两个e7握手⟧）
  [2] 面心 t=⅓ 只在 𝔽₂ 侧：ℤ_(2) 中 ⅓ ≡ 1 (mod 2) ⟹ 读成 e₇；2-adic 展开纯周期 …0101011
      体心 t=½ 只在 ℤ[½] 侧：模 2 无定义（W³ ⟦锚:二等于零推到无穷远⟧ 推到无穷远）
  [3] ⅓ 的实二进制（向右）与 2-adic（向左）周期相同 ＝ ord₃(2) ＝ 2
  [4] W³ 的黏合映射 x ↦ 1−2x（W³ §0：观察原点 ＝ W² 体心之像）把体心 ½ 送到 0（清掉分母 2），
      把 {0,1} 送到 {+1,−1} ＝ ℤ^×；模 2 后 ±1 全为 1（𝔽₂^× = {1}，W³ §2.2「F₂无负号」）
证伪臂 [F]：若约束只取一侧（只要 ℤ[½] 或只要 ℤ_(2)），[0,1] 内承认的点无穷多（分母 ≤ 64 时 > 2 个）。
"""
from fractions import Fraction as Fr
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)
pow2 = lambda q: q & (q - 1) == 0
pts = {Fr(p, q) for q in range(1, 65) for p in range(q + 1)}
both = sorted(t for t in pts if pow2(t.denominator) and t.denominator % 2 == 1)
only_half = [t for t in pts if pow2(t.denominator)]
only_f2 = [t for t in pts if t.denominator % 2 == 1]
print(f"[1] 分母 ≤ 64：两边都承认 {[str(t) for t in both]} · 只要 ℤ[½] {len(only_half)} 个 · 只要 ℤ_(2) {len(only_f2)} 个")
check("[1] 两边都承认的恰为 {0,1}", both == [0, 1])
check("[F] 单侧约束各承认 > 2 个", len(only_half) > 2 and len(only_f2) > 2)

def two_adic_digits(x, k):  # x ∈ ℤ_(2)，取前 k 位（低位在前）
    m = 2 ** k
    v = x.numerator * pow(x.denominator, -1, m) % m
    return [(v >> i) & 1 for i in range(k)]
d = two_adic_digits(Fr(1, 3), 16)
print("[2] ⅓ 的 2-adic 位（低→高）", "".join(map(str, d)), " ⟹ 写成 …" + "".join(map(str, d[::-1])))
check("[2] ⅓ ≡ 1 (mod 2)：模 2 读成 1（即 e₇ 那一位）", d[0] == 1)
check("[2] 自第二位起纯周期 10（周期 2）", all(d[i] == (1 if i % 2 == 1 else 0) for i in range(1, 16)))
check("[2] 体心 ½ 不在 ℤ_(2)（分母偶，模 2 无定义）", Fr(1, 2).denominator % 2 == 0)
s = Fr(1, 3); real = []
for _ in range(16):
    s *= 2; b = int(s); real.append(b); s -= b
print("[3] ⅓ 的实二进制（高→低）0." + "".join(map(str, real)))
check("[3] 实二进制周期 2（01）", all(real[i] == i % 2 for i in range(16)))
check("[3] 两边周期 ＝ ord₃(2) ＝ 2", min(k for k in range(1, 5) if pow(2, k, 3) == 1) == 2)

f = lambda x: 1 - 2 * x
print("[4] x ↦ 1−2x：0 →", f(0), "· 1 →", f(1), "· ½ →", f(Fr(1, 2)), "· ⅓ →", f(Fr(1, 3)))
check("[4] 体心 ½ ↦ 0（分母 2 被清掉）", f(Fr(1, 2)) == 0)
check("[4] {0,1} ↦ {+1,−1} ＝ ℤ^×", {f(0), f(1)} == {1, -1})
check("[4] 模 2 后 +1 与 −1 同为 1（符号那一位在 𝔽₂ 里丢失）", (1 % 2) == ((-1) % 2) == 1)
check("[4] 面心 ⅓ ↦ ⅓：黏合映射清不掉奇分母（分母 3 仍在）", f(Fr(1, 3)).denominator == 3)
print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
