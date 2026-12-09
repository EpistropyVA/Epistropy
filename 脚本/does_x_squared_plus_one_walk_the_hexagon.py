"""ℤ/6 = ⟨Frobenius⟩ × ⟨deck⟩ in 𝔽₂ form (`谱序列 ⟦锚:边界步⟧`): f(x) = x² + 1 on 𝔽₈ = 𝔽₂[t]/(t³+t²+1), β = t.
Claim: one 6-orbit β¹→β³→β⁴→β⁵→β²→β⁶ on 𝔽₈∖𝔽₂; in SC coordinates (normal basis β¹=100, β²=010, β⁴=001, β⁵=011, β³=101, β⁶=110)
each step turns −60° about 111 (right-handed); f² = x⁴, f³ = x + 1. Control: f = x² alone gives two 3-orbits (not 6)."""
import math
def mul(a, b):
    r = 0
    for i in range(3):
        if b >> i & 1: r ^= a << i
    for d in (4, 3):
        if r >> d & 1: r ^= 0b1101 << (d - 3)
    return r
pw = [1]
for _ in range(6): pw.append(mul(pw[-1], 2))
log = {v: k for k, v in enumerate(pw)}
def orbit(f):
    x, o = pw[1], []
    for _ in range(7): o.append(log[x]); x = f(x)
    return o
o = orbit(lambda x: mul(x, x) ^ 1)
print("orbit of beta under x^2+1:", o)
sc = {1: (1,0,0), 2: (0,1,0), 4: (0,0,1), 5: (0,1,1), 3: (1,0,1), 6: (1,1,0)}
e1 = (1/math.sqrt(2), -1/math.sqrt(2), 0); e2 = (1/math.sqrt(6), 1/math.sqrt(6), -2/math.sqrt(6))
ang = {k: math.degrees(math.atan2(sum(a*b for a, b in zip(v, e2)), sum(a*b for a, b in zip(v, e1)))) % 360 for k, v in sc.items()}
steps = [round((ang[o[i+1]] - ang[o[i]]) % 360) for i in range(6)]
print("angle steps:", steps, "· all -60:", all(s == 300 for s in steps))
f2_ok = all(mul(mul(x, x) ^ 1, mul(x, x) ^ 1) ^ 1 == mul(mul(x, x), mul(x, x)) for x in pw)
print("f^2 == x^4 on F8*:", f2_ok)
print("control x^2 orbit of beta:", orbit(lambda x: mul(x, x))[:4], "(length 3 expected)")
