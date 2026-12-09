"""-A^3 = (-1+2s)/3, s^2 = -2。一次性件。
(a) 精确：-A^3 = pi/pibar, pi = 1+s（3 = pi*pibar）—— Hilbert 90 形式
(b) 逐素数 p 约化到 F_p[s]/(s^2+2)，读 -A^3 与 A^3 的阶，及范一群的阶
"""
import sympy as sp

s = sp.sqrt(-2)
u = (-1 + 2*s) / 3
assert sp.simplify(u - (1 + s) / (1 - s)) == 0          # (a)
assert sp.simplify(u * sp.conjugate(u) - 1) == 0
print("(a) -A^3 = (1+s)/(1-s), s=sqrt(-2), N=1  OK;  3 = (1+s)(1-s):", sp.expand((1+s)*(1-s)))

def mul(x, y, p):
    return ((x[0]*y[0] - 2*x[1]*y[1]) % p, (x[0]*y[1] + x[1]*y[0]) % p)

def order(x, p, cap):
    y, n = x, 1
    while y != (1, 0):
        y = mul(y, x, p); n += 1
        assert n <= cap
    return n

print("(b)  p | 型 | 范一群阶 | ord(-A^3) | ord(A^3)")
for p in sp.primerange(5, 60):
    inv3 = pow(3, -1, p)
    u_p = ((-inv3) % p, (2*inv3) % p)
    a3 = ((-u_p[0]) % p, (-u_p[1]) % p)
    split = sp.legendre_symbol(-2 % p, p) == 1
    g = p - 1 if split else p + 1
    assert mul(u_p, (u_p[0], (-u_p[1]) % p), p) == (1, 0)   # 范数 1 在约化后仍成立
    o1, o2 = order(u_p, p, p*p), order(a3, p, p*p)
    assert g % o1 == 0 and g % o2 == 0
    print(f"  {p:3d} | {'分裂' if split else '惯性'} | {g:3d} | {o1:3d} | {o2:3d}")
