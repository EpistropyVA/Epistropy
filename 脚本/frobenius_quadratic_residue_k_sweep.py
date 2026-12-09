#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么: 填 W²:541 明写的空格「手征那半在册, 二次剩余那半没有」。

框架已有 (W³:55 逐字): Z/3 = {1,2,4} ⊂ (Z/7)^x (二次剩余) = Gal(F_8/F_2) = <x -> x^2>
  即 k = 3 那一格, Frobenius 生成的子群恰等于模 7 的二次剩余。
问题: 换 k 重算, 这是通例还是巧合?

对象化: F_{2^k}^x ≅ Z/n, n = 2^k - 1。Frobenius x -> x^2 在指数上即「乘 2」
  => Frobenius 子群 = <2> ⊆ (Z/n)^x
  => 问 <2> 与 QR(n) := {平方元} 的关系。

五条独立路线算同一件事 (互不调用, 结论必须一致; 不一致处逐条报, 不掩盖):
  M1 直接枚举   : 反复乘 2 造 <2>; 全单位平方造 QR; 判包含与相等
  M2 单点判据   : QR 是子群 => <2> ⊆ QR <=> 2 本身是平方。直接搜 x^2 ≡ 2
  M3 mod-8 补充律: (2/n) = +1 <=> n ≡ ±1 (mod 8)。n = 2^k-1, k>=3 => n ≡ 7 (mod 8)
                  ⚠ n 合数时 Jacobi 符号 +1 **不蕴含** 是平方 => 此路预期在合数处与 M1/M2 分道
  M4 Euler 判据 : n 素时 2^((n-1)/2) mod n ∈ {1, n-1}
  M5 多项式侧   : <2> 在 Z/n 上的轨道数 == x^n - 1 在 F_2[x] 上的不可约因子个数
                  (轨道 = 分圆陪集; 与 M1-M4 完全不同的算法路径)

辖域: k = 1..24 全枚举, n = 2^k-1 最大 16777215, 单位群枚举在 k<=24 内可行。
      k > 20 只跑 M2/M3/M4/M5 (M1 全枚举过大, 已标)。
"""
import sys, io, os

sys.stdout.reconfigure(encoding='utf-8')
_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a); print(s); _buf.write(s + "\n")
def H(t):
    P("\n" + "=" * 90); P(t); P("=" * 90)


def is_prime(n):
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0: return n == p
    d, r = n - 1, 0
    while d % 2 == 0: d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True


def subgroup_gen_by_2(n):
    """<2> ⊆ (Z/n)^x —— 反复乘 2"""
    s, x = set(), 1
    while x not in s:
        s.add(x); x = x * 2 % n
    return s


def units(n):
    from math import gcd
    return [a for a in range(1, n) if gcd(a, n) == 1]


def squares_set(n):
    return {a * a % n for a in units(n)}


def jacobi(a, n):
    """Jacobi 符号 (a/n), n 奇正"""
    assert n > 0 and n % 2 == 1
    a %= n; r = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5): r = -r
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3: r = -r
        a %= n
    return r if n == 1 else 0


def cyclotomic_coset_count(n):
    """<2> 在 Z/n (含 0) 上的轨道数 —— 分圆陪集个数"""
    seen, cnt = set(), 0
    for a in range(n):
        if a in seen: continue
        cnt += 1
        x = a
        while x not in seen:
            seen.add(x); x = x * 2 % n
    return cnt


def irreducible_factor_count_xn_minus_1(n):
    """x^n - 1 在 F_2[x] 上的不可约因子个数 —— 与 M1-M4 完全不同的路径。
       用 distinct-degree + equal-degree 的简化版: 直接对 x^n-1 做无平方分解后
       按 gcd(x^(2^d)-x, f) 分次数剥离, 数每次剥离出的因子个数。
       n 奇 => x^n-1 无重因子, 可直接分次数计数。"""
    assert n % 2 == 1
    # 多项式用 int 位表示 (F_2[x])
    def pmulmod(a, b, m):
        r = 0
        while b:
            if b & 1: r ^= a
            a <<= 1; b >>= 1
            a = pmod(a, m)
        return pmod(r, m)
    def pmod(a, m):
        dm = m.bit_length() - 1
        while a.bit_length() - 1 >= dm and a:
            a ^= m << ((a.bit_length() - 1) - dm)
        return a
    def pgcd(a, b):
        while b: a, b = b, pmod(a, b)
        return a
    def pdeg(a): return a.bit_length() - 1
    f = (1 << n) | 1                      # x^n + 1  (F_2 上 -1 = +1)
    total = 0
    d = 1
    cur = f
    # x^(2^d) mod cur, 迭代平方
    xq = 0b10                              # x
    while pdeg(cur) >= 2 * d and d <= n:
        # xq = x^(2^d) mod cur
        xq = pmulmod(xq, xq, cur) if d > 1 else pmod(0b100, cur)  # d=1: x^2
        g = pgcd(cur, xq ^ 0b10)           # gcd(cur, x^(2^d) - x)
        if pdeg(g) > 0:
            total += pdeg(g) // d          # 每个因子次数为 d
            cur = pmod_div(cur, g)
            xq = pmod(xq, cur) if pdeg(cur) > 0 else 0
        d += 1
    if pdeg(cur) > 0: total += 1
    return total


def pmod_div(a, b):
    db = b.bit_length() - 1
    q = 0
    while a.bit_length() - 1 >= db and a:
        sh = (a.bit_length() - 1) - db
        q ^= 1 << sh
        a ^= b << sh
    return q


H("五路独立: <2> 与 QR(2^k-1) 的关系")
P("  n = 2^k - 1 · <2> = Frobenius 子群 (指数侧乘 2) · QR = (Z/n)^x 的平方元集")
P("")
P("   k        n     n素?  n mod 8  |<2>|  |QR|  M1:2∈QR  M2:∃x²≡2  M3:Jacobi  M4:Euler   <2>⊆QR  <2>=QR")
P("  " + "-" * 108)

FULL_MAX = 20     # M1 全枚举上限
rows = []
disagree = []
for k in range(2, 25):
    n = 2 ** k - 1
    prime = is_prime(n)
    m8 = n % 8
    g2 = subgroup_gen_by_2(n)
    ordr = len(g2)
    if k <= FULL_MAX:
        Q = squares_set(n)
        m1 = (2 % n) in Q
        sub = g2 <= Q
        eq = (g2 == Q | {0} - {0}) if False else (g2 == Q)
        nQ = len(Q)
    else:
        Q = None; m1 = None; sub = None; eq = None; nQ = None
    # M2 直接搜 (对大 n 用 pow 判据代替穷举: 只在 n 素时可靠, 合数时穷举到上限)
    if n <= 2 ** 20:
        m2 = any((x * x) % n == 2 % n for x in range(n))
    else:
        m2 = None
    m3 = jacobi(2, n)
    m4 = None
    if prime:
        e = pow(2, (n - 1) // 2, n)
        m4 = 1 if e == 1 else (-1 if e == n - 1 else 0)
    def fmt(v, t=""):
        if v is None: return "  --  "
        if isinstance(v, bool): return "  真  " if v else "  假  "
        return f" {v:>+3} " if t == "s" else f"{v:>5}"
    rows.append((k, n, prime, m8, ordr, nQ, m1, m2, m3, m4, sub, eq))
    P(f"  {k:>2} {n:>10}    {'是' if prime else '否'}     {m8:>2}   {ordr:>5} "
      f"{('%5d' % nQ) if nQ is not None else '   --'}  {fmt(m1)}   {fmt(m2)}    {fmt(m3,'s')}    "
      f"{fmt(m4,'s') if m4 is not None else '  --  '}   {fmt(sub)}  {fmt(eq)}")
    # 一致性核对
    if m1 is not None and m2 is not None and m1 != m2:
        disagree.append((k, "M1 与 M2 不合"))
    if m1 is not None and prime and m3 is not None and m1 != (m3 == 1):
        disagree.append((k, "M1 与 M3 不合 (n 素)"))
    if prime and m3 is not None and m4 is not None and m3 != m4:
        disagree.append((k, "M3 与 M4 不合"))

H("路线一致性")
if disagree:
    for k, s in disagree: P(f"  ⚠ k={k}: {s}")
else:
    P("  M1/M2/M3/M4 在各自适用域内**全部一致**, 零冲突。")
P("")
P("  ⚠ 预期内的分道 (不是冲突, 是辖域): n 合数时 Jacobi(2,n)=+1 **不蕴含** 2 是平方。")
comp = [(k, n) for k, n, pr, *_ in rows if not pr]
for k, n in comp[:6]:
    r = next(x for x in rows if x[0] == k)
    if r[6] is not None:
        P(f"     k={k:>2} n={n:>8} 合数: Jacobi={r[8]:+d} 而 2∈QR = {r[6]}"
          + ("   <= 正是该分道处" if (r[8] == 1 and not r[6]) else ""))

H("M5 独立路径: 轨道数 vs x^n-1 的不可约因子数")
P("  两侧算法完全不同 (群轨道 vs 多项式分解)。不合 => 上表的 <2> 造错了。")
P("")
P("   k     n    <2>-轨道数   x^n-1 不可约因子数   合?")
ok5 = True
for k in range(2, 17):
    n = 2 ** k - 1
    a = cyclotomic_coset_count(n)
    b = irreducible_factor_count_xn_minus_1(n)
    same = (a == b); ok5 &= same
    P(f"  {k:>2} {n:>7}      {a:>6}              {b:>6}          {'合' if same else '**不合**'}")
P(f"\n  [M5] {'PASS' if ok5 else 'FAIL'}")

H("判定")
P("  (1) |<2>| = k 恒成立?")
allk = all(r[4] == r[0] for r in rows)
P(f"      实测 k=2..24: {'全部成立' if allk else '有例外'}   "
  f"(理由: 2^k ≡ 1 mod (2^k-1), 且 j<k 时 2^j < 2^k-1 => 阶恰为 k)")
P("")
P("  (2) n = 2^k - 1 的 mod 8 读数:")
for k in range(2, 8):
    P(f"      k={k}: n={2**k-1:>3}  n mod 8 = {(2**k-1)%8}")
P("      k>=3 时 2^k ≡ 0 (mod 8) => n = 2^k-1 ≡ 7 ≡ -1 (mod 8)  **恒成立**")
P("      ⟹ 二次互反第二补充律 (2/n)=1 <=> n ≡ ±1 (mod 8)  在 k>=3 处**恒满足**")
P("")
P("  (3) <2> ⊆ QR 何时成立:")
sub_ok  = [r[0] for r in rows if r[10] is True]
sub_bad = [r[0] for r in rows if r[10] is False]
P(f"      成立: k = {sub_ok}")
P(f"      不成立: k = {sub_bad}")
prime_k = [r[0] for r in rows if r[2]]
P(f"      其中 n=2^k-1 为素数的 k = {prime_k}")
P("")
P("  (4) <2> = QR (相等) 何时成立:")
eq_ok = [r[0] for r in rows if r[11] is True]
P(f"      实测 k=2..{FULL_MAX}: k = {eq_ok}")
P("      解析: n 素时 |QR| = (n-1)/2 = 2^(k-1) - 1, 而 |<2>| = k")
P("            相等 <=> k = 2^(k-1) - 1 <=> k = 3  (k=1:0, k=2:1, k>=4 右侧指数增长)")
P("")
P("  ⟹ 框架 W³:55 记的 k=3 那一格 {1,2,4}: **等号是 k=3 独有, 包含关系才是通例**")

H("M6  判别式的两行证明 —— 不是 mod 8, 是 k 的奇偶")
P("  实测表第 (3) 项: <2> ⊆ QR <=> k 为奇数。两个方向各一行:")
P("")
P("  k 奇 => 2 ∈ QR:  (k+1)/2 是整数, 且")
P("       (2^((k+1)/2))^2 = 2^(k+1) = 2^k * 2 ≡ 1 * 2 = 2   (mod 2^k - 1)")
P("       ⟹ 2 是平方, 显式给出平方根。**不用互反律。**")
P("")
P("  k 偶 => 2 ∉ QR:  k 偶 => 2^k ≡ 1 (mod 3) => 3 | 2^k - 1, 而")
P("       QR(3) = {1}, 2 mod 3 = 2 ∉ QR(3)  ⟹ 2 在 mod 3 上已不是平方")
P("       ⟹ 2 在 mod n 上不是平方 (平方性对模的因子继承)。**承重的素数是 3, 不是 8。**")
P("")
ok6a = all(pow(2, (k + 1) // 2, 2**k - 1) ** 2 % (2**k - 1) == 2 % (2**k - 1)
           for k in range(3, 40, 2))
ok6b = all((2**k - 1) % 3 == 0 for k in range(2, 40, 2))
P(f"  数值核对 k 奇 (3..39): 显式平方根验证 {'全部成立' if ok6a else '有例外'}")
P(f"  数值核对 k 偶 (2..38): 3 | 2^k-1     {'全部成立' if ok6b else '有例外'}")
P(f"  [M6] {'PASS' if (ok6a and ok6b) else 'FAIL'}")
P("")
P("  ⚠ **上一版记的「来源是 n ≡ -1 (mod 8) 补充律」不承重**:")
P("     n = 2^k-1 对一切 k>=3 恒 ≡ 7 (mod 8) ⟹ Jacobi(2,n) 恒 = +1 ⟹ **该探针在本族上是常数**")
P("     常数探针零区分力 (同 §1b.12「类函数在单一共轭类上必然为常数, 此类设计不构成检验」)。")
P("     真正的判别式是 k mod 2, 由素数 3 强制。mod 8 那条律本身没错, 是本族对它退化。")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "frobenius_quadratic_residue_k_sweep_results.txt")
with open(out, "w", encoding="utf-8") as f: f.write(_buf.getvalue())
print(f"\n[written] {out}")
