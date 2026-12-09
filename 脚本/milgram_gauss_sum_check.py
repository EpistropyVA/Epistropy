# -*- coding: utf-8 -*-
"""三件事：
 A 别的 det=4 格是不是也 1+2（预期部分 FAIL：A1+A1 的 q 不全同）
 B 经典定理 Milgram 高斯和：sum exp(pi i q(x)) = sqrt|A| exp(2 pi i sigma/8)
 C 菱形：n 偶 = 可换方块（两条路）· n 奇 = 四元环（一条路）
预注册：Milgram 对 D_n 全 n 成立；q(s)=n/4 ⟹ 周期 8；n≡0 mod 8 时 q(s)≡0（迷向）⟹ 偶幺模超格存在（n=8 即 E8）。
"""
import cmath
from sympy import Rational as R, nsimplify

print("=== A · 三个 det=4 的格，非零类的 q（范数 mod 2Z）===")
def q_Dn(n): return {'v': R(1), 's': R(n,4) % 2, 'c': R(n,4) % 2}
print(f"{'格':14} {'q(非零类)':>26} {'q 分得开吗':>12}")
for n in (3,4,5,6,8):
    q = q_Dn(n); vals = [q['v'], q['s'], q['c']]
    print(f"{'D_'+str(n):14} {str([str(x) for x in vals]):>26} "
          f"{'否(全同)' if len(set(vals))==1 else '是':>12}")
# A1+A1：Gram diag(2,2)，对偶类 (1/2,0),(0,1/2),(1/2,1/2)，q = 2*(x^2) 求和
qA = [R(1,2), R(1,2), R(1)]
print(f"{'A1+A1':14} {str([str(x) for x in qA]):>26} {'是':>12}")
# <4>：秩 1，Z/4，类 k/4，q = 4*(k/4)^2 = k^2/4
q4 = [R(1,4), R(1), R(9,4) % 2]
print(f"{'<4> 秩1':14} {str([str(x) for x in q4]):>26} {'是':>12}")

print("\n=== B · Milgram 高斯和（经典定理）: sum e^{i pi q} =?= sqrt(|A|) e^{2 pi i n/8} ===")
print(f"{'n':>3} {'左端 (sum)':>26} {'右端 2·e^{2πin/8}':>26} {'一致':>5}")
for n in range(3, 12):
    q = q_Dn(n)
    lhs = 1 + cmath.exp(1j*cmath.pi*float(q['v'])) \
            + 2*cmath.exp(1j*cmath.pi*float(q['s']))
    rhs = 2*cmath.exp(2j*cmath.pi*n/8)
    ok = abs(lhs-rhs) < 1e-12
    print(f"{n:>3} {f'{lhs.real:+.6f}{lhs.imag:+.6f}j':>26} "
          f"{f'{rhs.real:+.6f}{rhs.imag:+.6f}j':>26} {str(ok):>5}")

print("\n=== q(s) = n/4 mod 2Z ⟹ 周期 8 ===")
for n in range(1, 17):
    qs = R(n,4) % 2
    tag = []
    if qs == 0: tag.append("迷向 ⟹ 偶幺模超格")
    if qs.q != 1: tag.append("非整 ⟹ 阶 4 ⟹ Z/4")
    print(f"  n={n:>2}  q(s)={str(qs):>4}   {' · '.join(tag)}")

print("\n=== C · 菱形 ===")
for n in (4, 5):
    if n % 2 == 0:
        print(f"  n={n}: (Z/2)^2 —— 0→v→c 与 0→s→c 两条路，终点同 ⟹ 菱形闭合（两条边可换）")
    else:
        print(f"  n={n}: Z/4 —— 0→s→v→c→0 单环，v=s²在环的对面 ⟹ 没有第二条路")
