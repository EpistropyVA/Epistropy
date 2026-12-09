"""𝔽₃³ 上两种「平方」的可加性违例数：`互洽（终）`「写回 V 时位置已被占」卡 𝔽₃ 对照臂的出处（v662）。

卡里的 sq 取值在 Sym²V（同卡「sq 的像 F ⊂ Sym²V」行），违例 676/729；
`what_already_occupies_V_when_you_write_back.py` S5 与 `lambda_grades_versus_combination_laws.py` G5b 的 604/729 测的是逐坐标平方，另一个映射。

预注册：
  (a) sq_Sym : V → Sym²V , x ↦ x·x（次数 2 多项式）⟹ 违例 ⟺ 2xy ≠ 0 ⟺ x ≠ 0 ∧ y ≠ 0 ⟹ 26² = 676
  (b) sq_coord : V → V , (xᵢ) ↦ (xᵢ²) ⟹ 违例 ⟺ ∃i xᵢyᵢ ≠ 0 ⟹ 729 − 5³ = 604
  FAIL 格：任一计数与预期不符。
"""
from itertools import product

P = 3
V = list(product(range(P), repeat=3))
MONO = [(i, j) for i in range(3) for j in range(i, 3)]  # Sym² 基 e_i e_j, i ≤ j


def sym_sq(x):
    c = {m: 0 for m in MONO}
    for i in range(3):
        for j in range(3):
            m = (min(i, j), max(i, j))
            c[m] = (c[m] + x[i] * x[j]) % P
    return tuple(c[m] for m in MONO)


def coord_sq(x):
    return tuple((a * a) % P for a in x)


def add(u, v):
    return tuple((a + b) % P for a, b in zip(u, v))


def violations(sq):
    return sum(1 for x in V for y in V if sq(add(x, y)) != add(sq(x), sq(y)))


a, b = violations(sym_sq), violations(coord_sq)
print(f"(a) Sym² 平方违例 {a}/729  预期 676  {'PASS' if a == 676 else 'FAIL'}")
print(f"(b) 逐坐标平方违例 {b}/729  预期 604  {'PASS' if b == 604 else 'FAIL'}")
