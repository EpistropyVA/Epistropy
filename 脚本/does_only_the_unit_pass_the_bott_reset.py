"""Bott reset Cl(0,n+8) ≅ Cl(0,n) ⊗ Cl(0,8) (≅ Cl(0,n) ⊗ M16(R)): is the unit the ONLY thing that passes?

互洽（二）"环末端检查": "单位 1⊗I 唯一穿过; e²=e 解集 {0,1}" — stated at n=0.
Any unital iso sends 1 to 1 (trivial); the content is the CENTRE.
Pre-registered (Cl(0,n), e_i² = -1, ω = e_1…e_n):
  centre dim = 1 (n even), 2 (n odd: span{1, ω});  ω² = (-1)^{n(n-1)/2} (-1)^n
  ω² = +1 exactly for n ≡ 3 mod 4 (n=3,7) ⟹ extra central idempotents (1±ω)/2: an S⁰ passes, not a lone unit.
  FAIL cells: ω² = +1 at n = 1 or 5 ; centre dim ≠ prediction.
Map between the two segments (standard): e_i ↦ e_i ⊗ ω8 (i ≤ n), f_j ↦ 1 ⊗ f_j.
  Check for n = 1..8: images square to -1, pairwise anticommute, and the 2^(n+8) monomials are distinct (bijective).
"""

def blade_mul(a, b):
    """product of basis blades (bitmasks) in Cl(0,n): returns (sign, blade)"""
    s, x = 0, a >> 1
    while x:
        s += bin(x & b).count("1")
        x >>= 1
    s += bin(a & b).count("1")          # each repeated e_i contributes e_i² = -1
    return (-1) ** s, a ^ b


def centre_blades(n):
    return [B for B in range(1 << n)
            if all(blade_mul(B, 1 << i)[0] == blade_mul(1 << i, B)[0] for i in range(n))]


gates = []
print(" n  centre  ω²")
for n in range(0, 10):
    C = centre_blades(n)
    omega = (1 << n) - 1
    w2 = blade_mul(omega, omega)[0] if n else 1
    pred_dim = 1 if n % 2 == 0 else 2
    pred_w2 = ((-1) ** (n * (n - 1) // 2)) * ((-1) ** n)
    print(f"{n:>2}  {len(C)}       {w2:+d}   {'split: (1±ω)/2 central idempotents' if (n % 2 and w2 == 1) else ''}")
    gates.append((f"n={n} centre dim {pred_dim}, ω² {pred_w2:+d}", len(C) == pred_dim and (n == 0 or w2 == pred_w2)))
split = [n for n in range(1, 10) if n % 2 and blade_mul((1 << n) - 1, (1 << n) - 1)[0] == 1]
gates.append(("split exactly at n ≡ 3 mod 4 within 1..9 (n=3,7)", split == [3, 7]))


def tmul(x, y):
    """ungraded tensor product of single terms (sign, a, b)"""
    s1, a1, b1 = x
    s2, a2, b2 = y
    sa, a = blade_mul(a1, a2) if True else None
    sb, b = blade_mul8(b1, b2)
    return s1 * s2 * sa * sb, a, b


def blade_mul8(a, b):
    return blade_mul(a, b)


W8 = (1 << 8) - 1
for n in range(1, 9):
    gens = [(1, 1 << i, W8) for i in range(n)] + [(1, 0, 1 << j) for j in range(8)]
    ok = True
    for i, g in enumerate(gens):
        if tmul(g, g) != (-1, 0, 0):
            ok = False
        for h in gens[i + 1:]:
            p, q = tmul(g, h), tmul(h, g)
            if not (p[1:] == q[1:] and p[0] == -q[0]):
                ok = False
    seen = set()
    m = len(gens)
    for S in range(1 << m):
        cur = (1, 0, 0)
        for k in range(m):
            if S >> k & 1:
                cur = tmul(cur, gens[k])
        seen.add(cur[1:])
    bij = len(seen) == 1 << m
    gates.append((f"Bott map n={n}: Clifford relations & bijective on monomials", ok and bij))

# which volume element survives as centre: image of ω_n is ω_n⊗ω8 (not central); image of ω_{n+8} is ω_n⊗1 (central)
for n in (3, 7):
    gens = [(1, 1 << i, W8) for i in range(n)] + [(1, 0, 1 << j) for j in range(8)]
    wn, wall = (1, 0, 0), (1, 0, 0)
    for g in gens[:n]:
        wn = tmul(wn, g)
    for g in gens:
        wall = tmul(wall, g)
    central = lambda z: all(tmul(z, g) == tmul(g, z) for g in gens)
    gates.append((f"n={n}: ω_n ↦ ω_n⊗ω8 not central; ω_(n+8) ↦ ω_n⊗1 central (so p±⊗I pass)",
                  wn[1:] == ((1 << n) - 1, W8) and not central(wn) and wall[1:] == ((1 << n) - 1, 0) and central(wall)))

for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
