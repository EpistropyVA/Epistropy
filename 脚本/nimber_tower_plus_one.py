"""Nimber tower: for each level K_n = nimbers < F_n (F_n = 2^(2^n)), is c_n := F_n^2 + F_n (nim ops) the +1-class of K_n,
i.e. x^2+x=c_n has no root in K_n and Tr_{K_n/F_2}(c_n)=1 ?  Also: is 1 still the +1-class at level n (Tr(1)=1)?
One-off; output consumed in-session."""
from functools import lru_cache

@lru_cache(maxsize=None)
def nim_mul(a, b):
    if a < 2 or b < 2:
        return a * b
    # find largest Fermat 2-power F with F <= max(a,b)
    m = max(a, b); F = 2
    while F * F <= m:
        F = F * F
    a1, a0 = divmod(a, F); b1, b0 = divmod(b, F)
    # (a1 F + a0)(b1 F + b0), F*F = F ^ (F>>1)
    hi = nim_mul(a1, b1); mid = nim_mul(a1, b0) ^ nim_mul(a0, b1); lo = nim_mul(a0, b0)
    return ((hi ^ mid) * F) ^ lo ^ nim_mul(hi, F >> 1)

def trace(c, deg):  # Tr over F_2 in field of 2^deg elements: sum c^(2^k)
    t, x = 0, c
    for _ in range(deg):
        t ^= x; x = nim_mul(x, x)
    return t

for n in range(0, 4):
    F = 2 ** (2 ** n); deg = 2 ** n
    c = nim_mul(F, F) ^ F
    in_im_c = any(nim_mul(x, x) ^ x == c for x in range(F))
    in_im_1 = any(nim_mul(x, x) ^ x == 1 for x in range(F))
    print(f"level K={F:<6} deg={deg:<3} c=F*F+F={c:<6} (=F/2? {c==F//2})  log2 c={c.bit_length()-1:<3} log2 F={deg:<3} "
          f"Tr(c)={trace(c,deg)}  c in im? {in_im_c}   Tr(1)={trace(1,deg)}  1 in im? {in_im_1}")

print("--- Frobenius of K_{n+1}/K_n in two coordinate systems ---")
def nim_pow(a, e):
    r = 1
    while e:
        if e & 1: r = nim_mul(r, a)
        a = nim_mul(a, a); e >>= 1
    return r
for n in range(0, 3):
    q = 2 ** (2 ** n); Q = q * q
    root = q                      # AS root: q*q + q = q/2
    frob_root = nim_pow(root, q)
    torus = [z for z in range(1, Q) if nim_pow(z, q + 1) == 1]   # ker N, order q+1
    inv_ok = all(nim_mul(nim_pow(z, q), z) == 1 for z in torus)  # z^q = z^-1
    print(f"K_{Q}/K_{q}: Frobenius(root={root}) = {frob_root}  (= root+1 ? {frob_root == root ^ 1})   "
          f"|ker N|={len(torus)} (=q+1? {len(torus)==q+1})  z^q = z^-1 on all? {inv_ok}")
