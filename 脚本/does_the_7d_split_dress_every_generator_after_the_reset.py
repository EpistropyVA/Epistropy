"""Does the 7D centre split reach every dimension of the next Bott cycle?

Route claimed: Cl(0,7) ≅ Cl⁰(0,8) via e_i ↦ e_i e_8 (i = 1..7) sends ω₇ ↦ ±ω₈; the Bott map dresses every new
generator as e_i ⊗ ω₈ (relations checked in does_only_the_unit_pass_the_bott_reset.py). So the 7D split
½(1±ω₇) becomes the 8D chirality projectors ½(1±ω₈) worn by every generator of the next cycle.
Pre-registered:
  G1  images e_i e_8 square to −1 and pairwise anticommute (the even-part iso is a Clifford map)
  G2  image of ω₇ = ±ω₈ ; ω₈² = +1 ; ½(1±ω₈) idempotent in Cl(0,8)
  G3  ω₈ anticommutes with every e_j of Cl(0,8) (so it is not central there — it is the chirality, central only in Cl⁰)
  G4  first cycle: Cl(0,n) is a division algebra (only idempotents 0, 1) exactly for n = 0, 1, 2
      (ℝ, ℂ, ℍ); n = 3 is the first with a non-trivial idempotent. Proxy: a non-trivial idempotent exists ⟺
      some nonzero x has x² = x ≠ 1 — tested by the existence of a nonzero zero-divisor among (1±b)/2, b a blade with b² = +1.
  FAIL cells: ω₇ image not ±ω₈ ; a blade with b² = +1 (b ≠ 1) at n ≤ 2.
"""

def blade_mul(a, b):
    s, x = 0, a >> 1
    while x:
        s += bin(x & b).count("1")
        x >>= 1
    s += bin(a & b).count("1")
    return (-1) ** s, a ^ b


def mul(x, y):
    out = {}
    for a, ca in x.items():
        for b, cb in y.items():
            s, c = blade_mul(a, b)
            out[c] = out.get(c, 0) + s * ca * cb
    return {k: v for k, v in out.items() if v}


E8 = 1 << 7                       # e_8 is bit 7
imgs = [mul({1 << i: 1}, {E8: 1}) for i in range(7)]
g1 = all(mul(x, x) == {0: -1} for x in imgs) and all(
    mul(x, y) == {k: -v for k, v in mul(y, x).items()} for i, x in enumerate(imgs) for y in imgs[i + 1:])
w7_img = {0: 1}
for x in imgs:
    w7_img = mul(w7_img, x)
W8 = (1 << 8) - 1
g2a = list(w7_img.keys()) == [W8] and abs(list(w7_img.values())[0]) == 1
g2b = mul({W8: 1}, {W8: 1}) == {0: 1}
g3 = all(mul({W8: 1}, {1 << j: 1}) == {k: -v for k, v in mul({1 << j: 1}, {W8: 1}).items()} for j in range(8))

def has_plus_square_blade(n):
    return [b for b in range(1, 1 << n) if blade_mul(b, b) == (1, 0)]

g4_rows = {n: len(has_plus_square_blade(n)) for n in range(0, 11)}
print("blades with b² = +1 (b ≠ 1) per n:", g4_rows)
print("image of ω₇ under e_i ↦ e_i e_8:", w7_img)
g4 = all(g4_rows[n] == 0 for n in (0, 1, 2)) and all(g4_rows[n] > 0 for n in range(3, 11))

gates = [("G1 e_i e_8 is a Clifford map Cl(0,7) → Cl⁰(0,8)", g1),
         ("G2 ω₇ ↦ ±ω₈, ω₈² = +1", g2a and g2b),
         ("G3 ω₈ anticommutes with every e_j (chirality, not central in Cl(0,8))", g3),
         ("G4 no ½-projection from a blade at n ≤ 2; available from n = 3 on", g4)]
for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
