"""d 维立方格的长度平方能造出哪些整数（n<=200）。一次性件。
预测：d=1 只有平方；d=2 首缺 3；d=3 缺的恰为 4^a(8b+7)，首缺 7；d=4 不缺（Lagrange）。
对照：三片平面格（a^2+b^2, a^2+2b^2, a^2+ab+b^2）合起来缺谁。
"""
from itertools import product
N = 200
R = range(0, 15)
def sums(d):
    return {s for v in product(R, repeat=d) if 0 < (s := sum(x*x for x in v)) <= N}
leg = {n for n in range(1, N+1) if (lambda m: m % 8 == 7)(next(n // 4**a for a in range(9) if (n // 4**a) % 4 or n % 4**(a+1)))}
for d in (1, 2, 3, 4):
    miss = sorted(set(range(1, N+1)) - sums(d))
    print(f"d={d}: 缺 {len(miss)} 个, 前几个 {miss[:8]}")
m3 = set(range(1, N+1)) - sums(3)
print("d=3 缺集 == {4^a(8b+7)}:", m3 == leg)
assert m3 == leg and not (set(range(1, N+1)) - sums(4))
S = range(-15, 16)
planes = {a*a+b*b for a in S for b in S} | {a*a+2*b*b for a in S for b in S} | {a*a+a*b+b*b for a in S for b in S}
print("三片平面格合起来缺:", sorted(set(range(1, 61)) - planes))
h = (0.5,)*4
print("4D 半体对角 (1/2,1/2,1/2,1/2) 长度平方:", sum(x*x for x in h))
