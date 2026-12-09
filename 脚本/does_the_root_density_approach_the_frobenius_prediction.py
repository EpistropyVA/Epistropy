"""互洽（全）§51「无漏性」卡 · 据ᵇ 的读数：模 p 有根的素数比例 vs Frobenius 预测。

算什么：
  f = x⁴ − 10x² + 1（√2 + √3 的极小多项式，Gal = V₄ 在 4 根上正则作用）：模 p 有根 ⟺ Frob_p 固定一根 ⟺ Frob_p 平凡
        ⟺ (2/p) = (3/p) = 1（p ∤ 6）⟹ 预测密度 1/4。
  g = x² + 1：奇素数 p 模 p 有根 ⟺ p ≡ 1 (mod 4) ⟹ 预测密度 1/2。
  两法：p < BRUTE 逐个代入穷举（不依赖 Galois 论证）；全范围用 Legendre 判据；两法在穷举段逐素数一致（assert）。
辖域：原读数一格（p < 4000，各去分歧素数）＋ 奇素数 3 ≤ p < N，N ∈ {10³, 10⁴, 5×10⁴, 10⁵, 10⁶}；整数精确，无浮点判定（比例只在打印时除）。
来历：正典原记「〔亲验〕实测 0.2354 · 0.4900」，范围与计法住 2026-08-07 原始输出表头「实测（p<4000）」；本脚本复现：
      p < 4000、各去分歧素数（f 去 2、3 ⟹ p ≥ 5；g 去 2 ⟹ 奇素数）得 129/548 ＝ 0.2354 · 269/549 ＝ 0.4900（assert）。
调用方：正典 互洽（全） 该卡 据ᵇ 行引用本脚本与 _results.txt。
"""
from sympy import primerange, legendre_symbol

BRUTE = 4000
NS = [10**3, 10**4, 5 * 10**4, 10**5, 10**6]


def f_has_root_brute(p):
    return any((x * x * (x * x - 10) + 1) % p == 0 for x in range(p))


def f_has_root_legendre(p):
    if p == 3:
        return f_has_root_brute(3)
    return legendre_symbol(2, p) == 1 and legendre_symbol(3, p) == 1


ps_small = list(primerange(3, BRUTE))
for p in ps_small:
    assert f_has_root_brute(p) == f_has_root_legendre(p), p
    assert any((x * x + 1) % p == 0 for x in range(p)) == (p % 4 == 1), p
fa = [p for p in primerange(5, 4000)]
ga = [p for p in primerange(3, 4000)]
na = sum(1 for p in fa if f_has_root_legendre(p)); nb = sum(1 for p in ga if p % 4 == 1)
assert (na, len(fa), nb, len(ga)) == (129, 548, 269, 549), (na, len(fa), nb, len(ga))
orig = f"原读数复现：p < 4000 · f 取 p ≥ 5：{na}/{len(fa)} = {na/len(fa):.4f} · g 取奇素数：{nb}/{len(ga)} = {nb/len(ga):.4f}"
lines = [f"两法一致：3 ≤ p < {BRUTE} 共 {len(ps_small)} 个素数，f 与 g 的有根判定逐素数相同", orig]
for N in NS:
    ps = list(primerange(3, N))
    a = sum(1 for p in ps if f_has_root_legendre(p))
    b = sum(1 for p in ps if p % 4 == 1)
    lines.append(f"N = {N:>8} · 奇素数 {len(ps):>6} · f 有根 {a:>6}（{a / len(ps):.4f}，预测 1/4）· g 有根 {b:>6}（{b / len(ps):.4f}，预测 1/2）")
out = "\n".join(lines)
print(out)
open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8").write(out + "\n")
