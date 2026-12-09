"""
PSL(2,7) complete tensor product decomposition.
Uses exact arithmetic via sympy to avoid floating point.
"""
from sympy import sqrt, Rational, conjugate, I, simplify, Matrix

# θ = (-1 + i√7)/2, θ̄ = (-1 - i√7)/2
th  = Rational(-1,2) + I*sqrt(7)/2
thb = Rational(-1,2) - I*sqrt(7)/2

# Character table: rows = [ρ₁, ρ₃, ρ₃', ρ₆, ρ₇, ρ₈]
# Columns = conjugacy classes [1A, 2A, 3A, 4A, 7A, 7B]
chi = [
    [1,  1,  1,  1,  1,  1 ],   # ρ₁
    [3, -1,  0,  1, th, thb],   # ρ₃
    [3, -1,  0,  1, thb, th],   # ρ₃'
    [6,  2,  0,  0, -1, -1 ],   # ρ₆
    [7, -1,  1, -1,  0,  0 ],   # ρ₇
    [8,  0, -1,  0,  1,  1 ],   # ρ₈
]

names = ['ρ₁', 'ρ₃', 'ρ₃\'', 'ρ₆', 'ρ₇', 'ρ₈']
class_sizes = [1, 21, 56, 42, 24, 24]
G_order = 168

def inner_product(chi_a, chi_b):
    """⟨χ_a, χ_b⟩ = (1/|G|) Σ |C_g| χ_a(g) conj(χ_b(g))"""
    total = 0
    for j in range(6):
        total += class_sizes[j] * chi_a[j] * conjugate(chi_b[j])
    result = simplify(total / G_order)
    return int(result)

def tensor_char(i, j):
    """Character of ρ_i ⊗ ρ_j"""
    return [simplify(chi[i][k] * chi[j][k]) for k in range(6)]

print("=" * 70)
print("PSL(2,7) COMPLETE TENSOR PRODUCT DECOMPOSITION")
print("=" * 70)
print()

# Verification: check orthonormality
print("--- Orthonormality check ---")
for i in range(6):
    for j in range(i, 6):
        ip = inner_product(chi[i], chi[j])
        if i == j:
            assert ip == 1, f"Norm of {names[i]} = {ip} ≠ 1"
        else:
            assert ip == 0, f"⟨{names[i]},{names[j]}⟩ = {ip} ≠ 0"
print("All orthonormality checks passed.\n")

# Compute all tensor products
print("--- Tensor products ---\n")

results = {}
for i in range(6):
    for j in range(i, 6):
        tc = tensor_char(i, j)
        dim_check = int(simplify(tc[0]))

        decomp = []
        dim_sum = 0
        for k in range(6):
            mult = inner_product(tc, chi[k])
            if mult > 0:
                decomp.append((names[k], mult, int(simplify(chi[k][0]))))
                dim_sum += mult * int(simplify(chi[k][0]))

        assert dim_sum == dim_check, f"Dimension mismatch: {dim_sum} ≠ {dim_check}"

        label = f"{names[i]} ⊗ {names[j]}"
        dim_prod = f"({int(simplify(chi[i][0]))}×{int(simplify(chi[j][0]))}={dim_check})"

        parts = []
        for name, mult, _ in decomp:
            if mult == 1:
                parts.append(name)
            else:
                parts.append(f"{mult}{name}")

        result_str = " ⊕ ".join(parts)
        print(f"{label:16s} {dim_prod:10s} = {result_str}")
        results[(i,j)] = decomp

# Summary: fusion matrix
print("\n--- Fusion rules summary (multiplicity of ρ_k in ρ_i⊗ρ_j) ---\n")

header = f"{'⊗':16s}" + "".join(f"{n:>6s}" for n in names)
print(header)
print("-" * len(header))

for i in range(6):
    for j in range(i, 6):
        label = f"{names[i]}⊗{names[j]}"
        tc = tensor_char(i, j)
        mults = [inner_product(tc, chi[k]) for k in range(6)]
        row = f"{label:16s}" + "".join(f"{m:>6d}" for m in mults)
        print(row)

# Interesting structural facts
print("\n--- Structural observations ---\n")

# Which reps are self-conjugate?
print("Self-conjugate (real) representations:")
for i in range(6):
    is_real = all(simplify(chi[i][k] - conjugate(chi[i][k])) == 0 for k in range(6))
    if is_real:
        print(f"  {names[i]}: real")
    else:
        print(f"  {names[i]}: complex (conjugate pair)")

print()

# ρ₃ ⊗ ρ₃ decomposition (symmetric and antisymmetric)
print("Symmetric and antisymmetric parts of ρ₃ ⊗ ρ₃:")
# Sym²: χ(g) = (χ(g)² + χ(g²))/2
# Alt²: χ(g) = (χ(g)² - χ(g²))/2
# For each conjugacy class, need χ(g²):
# 1A: g²=1A → χ(1A)
# 2A: g²=1A → χ(1A)
# 3A: g²=3A → χ(3A) (3² mod 3 = 0, so g² has order 3, same class)
# 4A: g²=2A → χ(2A)
# 7A: g²=7B or 7A? 2 mod 7 maps: depends on which square class
#   Actually need to check: in PSL(2,7), squaring map on 7-cycles.
#   7A elements have order 7. g² also has order 7.
#   In PSL(2,7), 2 is a quadratic residue mod 7 (2³=8≡1),
#   so squaring maps 7A→7A and 7B→7B? No wait...
#   Actually 2 is NOT a QR mod 7. QRs mod 7 are {1,2,4}.
#   Wait: 1²=1, 2²=4, 3²=2, so QRs = {1,2,4}. So 2 IS a QR.
#   For the squaring map on conjugacy classes of order 7:
#   g has order 7, g² has order 7. The class of g² depends on whether
#   2 is a QR mod 7. Since 2 is QR mod 7, g and g² are in the same class.

chi_sq_3 = [None]*6
# g² class for each class:
# 1A→1A, 2A→1A, 3A→3A, 4A→2A, 7A→7A (since 2 is QR mod 7), 7B→7B
g2_class = [0, 0, 2, 1, 4, 5]  # 2 is QR mod 7, so 7A→7A, 7B→7B

# Wait, let me reconsider. In PSL(2,7), the squaring map on class 7A:
# An element of order 7 raised to power 2. Since PSL(2,7) acts on P¹(F₇),
# a Singer cycle generates a cyclic group of order 7. The two classes 7A
# and 7B are related by the outer automorphism (or by taking inverses? no,
# by taking non-residue powers).
#
# In general, g^k is in the same class as g iff k is a QR mod the order.
# For order 7: QRs mod 7 = {1, 2, 4}. Since 2 is QR, g² is conjugate to g.
# So 7A→7A and 7B→7B under squaring.

sym2_3 = []
alt2_3 = []
for c in range(6):
    chi_g = chi[1][c]  # ρ₃ at class c
    chi_g2 = chi[1][g2_class[c]]  # ρ₃ at g² class
    s = simplify((chi_g**2 + chi_g2) / 2)
    a = simplify((chi_g**2 - chi_g2) / 2)
    sym2_3.append(s)
    alt2_3.append(a)

print(f"  Sym²(ρ₃) character: {[simplify(x) for x in sym2_3]}")
print(f"  Alt²(ρ₃) character: {[simplify(x) for x in alt2_3]}")

# Decompose
print("  Sym²(ρ₃) = ", end="")
parts = []
for k in range(6):
    m = inner_product(sym2_3, chi[k])
    if m > 0:
        parts.append(f"{m}{names[k]}" if m > 1 else names[k])
print(" ⊕ ".join(parts))

print("  Alt²(ρ₃) = ", end="")
parts = []
for k in range(6):
    m = inner_product(alt2_3, chi[k])
    if m > 0:
        parts.append(f"{m}{names[k]}" if m > 1 else names[k])
print(" ⊕ ".join(parts))

# Same for ρ₃'
print("\nSymmetric and antisymmetric parts of ρ₃' ⊗ ρ₃':")
sym2_3p = []
alt2_3p = []
for c in range(6):
    chi_g = chi[2][c]
    chi_g2 = chi[2][g2_class[c]]
    s = simplify((chi_g**2 + chi_g2) / 2)
    a = simplify((chi_g**2 - chi_g2) / 2)
    sym2_3p.append(s)
    alt2_3p.append(a)

print(f"  Sym²(ρ₃') character: {[simplify(x) for x in sym2_3p]}")
print(f"  Alt²(ρ₃') character: {[simplify(x) for x in alt2_3p]}")

print("  Sym²(ρ₃') = ", end="")
parts = []
for k in range(6):
    m = inner_product(sym2_3p, chi[k])
    if m > 0:
        parts.append(f"{m}{names[k]}" if m > 1 else names[k])
print(" ⊕ ".join(parts))

print("  Alt²(ρ₃') = ", end="")
parts = []
for k in range(6):
    m = inner_product(alt2_3p, chi[k])
    if m > 0:
        parts.append(f"{m}{names[k]}" if m > 1 else names[k])
print(" ⊕ ".join(parts))
