"""梅森素数 p = 2^k - 1 处 -A^3 = (-1+2s)/3 (s^2=-2) 的阶。一次性件。
预测（二次互反）：p 惯性，范一群 = Z/2^k，u^((p+1)/2) = (3/p) = -1 ⟹ u 是生成元。
对照臂：非梅森的惯性素数上 (3/p)=+1 时 u 不是生成元（哪格会 FAIL：若对照臂也全是生成元，判据无分辨力）。
"""
import sympy as sp

def mul(x, y, p):
    return ((x[0]*y[0] - 2*x[1]*y[1]) % p, (x[0]*y[1] + x[1]*y[0]) % p)

def power(x, n, p):
    r = (1, 0)
    while n:
        if n & 1:
            r = mul(r, x, p)
        x = mul(x, x, p); n >>= 1
    return r

def u_of(p):
    i3 = pow(3, -1, p)
    return ((-i3) % p, (2*i3) % p)

print("梅森: k | p | 惯性 | (3/p) | u^((p+1)/2) | 生成元")
for k in (3, 5, 7, 13, 17, 19, 31, 61):
    p = 2**k - 1
    assert sp.isprime(p)
    inert = sp.legendre_symbol(-2 % p, p) == -1
    u = u_of(p)
    half = power(u, (p + 1)//2, p)
    gen = half == (p - 1, 0) and power(u, p + 1, p) == (1, 0)
    print(f"  {k:2d} | 2^{k}-1 | {inert} | {int(sp.legendre_symbol(3, p)):+d} | {'-1' if half == (p-1, 0) else half} | {gen}")
    assert inert and gen
    # A = (A^3)^(3^-1 mod 2^k) 唯一立方根
    a3 = ((-u[0]) % p, (-u[1]) % p)
    A = power(a3, pow(3, -1, p + 1), p)
    assert power(A, 3, p) == a3 and power(A, (p + 1)//2, p) == (p - 1, 0)

print("对照臂（非梅森惯性素数）: p | (3/p) | u^((p+1)/2)==-1")
hit = {+1: [0, 0], -1: [0, 0]}
for p in sp.primerange(5, 400):
    if sp.legendre_symbol(-2 % p, p) != -1 or (p + 1) & p == 0:
        continue
    l3 = int(sp.legendre_symbol(3, p))
    isneg = power(u_of(p), (p + 1)//2, p) == (p - 1, 0)
    hit[l3][0 if isneg else 1] += 1
print("  (3/p)=-1: 半幂为-1 / 为+1 =", hit[-1], "  (3/p)=+1:", hit[+1])
assert hit[-1][1] == 0 and hit[+1][0] == 0 and hit[+1][1] > 0
import math
print("arg(1+sqrt(-2)) =", math.degrees(math.atan(math.sqrt(2))), " arccos(1/sqrt3) =", math.degrees(math.acos(1/math.sqrt(3))))
print("PASS")
