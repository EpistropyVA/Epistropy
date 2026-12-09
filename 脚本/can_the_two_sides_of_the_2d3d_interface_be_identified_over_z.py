# Interface 2D∩3D = pairing Λ¹ × Λ² → Λ³ (互洽（终）「头死尾活」). Over F2 inside GL(3,2) no equivariant
# Λ¹↔Λ² exists (0/5040, same doc). Question: over Z, with the SC lattice's own symmetry, are the two sides identified?
# Λ²(g) in basis (e2∧e3, e3∧e1, e1∧e2) is the cofactor matrix cof(g) = det(g)·(g^{-1})^T.
import itertools
from fractions import Fraction

def det3(m):
    return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
            - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
            + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))

def cof(m):
    c = [[0]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            r = [k for k in range(3) if k != i]; s = [k for k in range(3) if k != j]
            minor = m[r[0]][s[0]]*m[r[1]][s[1]] - m[r[0]][s[1]]*m[r[1]][s[0]]
            c[i][j] = (-1)**(i+j) * minor
    return c

def scal(a, m):
    return [[a*x for x in row] for row in m]

# B3: signed permutation matrices (symmetry of the SC lattice / cube), order 48
B3 = []
for p in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        m = [[0]*3 for _ in range(3)]
        for i in range(3):
            m[i][p[i]] = sg[i]
        B3.append(m)
assert len(B3) == 48
twist = sum(1 for g in B3 if cof(g) == scal(det3(g), g))
plain = sum(1 for g in B3 if cof(g) == g)
rot = [g for g in B3 if det3(g) == 1]
print(f"B3 (48): cof(g) = det(g)*g for {twist}/48   [Λ² ≅ Λ¹⊗det]")
print(f"B3 (48): cof(g) = g        for {plain}/48   [= the det=+1 rotations: {len(rot)}]")
print(f"rotations O (24): cof(g) = g for {sum(1 for g in rot if cof(g)==g)}/24   [Λ² ≅ Λ¹, untwisted]")

# control: SL(3,Z) elements outside B3 (transvections): identification must FAIL
T = [[1,1,0],[0,1,0],[0,0,1]]
print("control transvection in SL(3,Z): det =", det3(T), " cof(T) == T ?", cof(T) == T)

# mod 2: GL(3,2) elements with cof(g) = g  (det = 1 always over F2)
def mod2(m): return [[x % 2 for x in row] for row in m]
G = []
for rows in itertools.product(itertools.product((0,1), repeat=3), repeat=3):
    m = [list(r) for r in rows]
    if det3(m) % 2 == 1:
        G.append(m)
assert len(G) == 168
fix = [g for g in G if mod2(cof(g)) == g]
perm = sum(1 for g in fix if all(sum(r) == 1 for r in g))
print(f"GL(3,2) (168): cof(g) = g for {len(fix)}/168, of which permutation matrices: {perm}   [= S3 = frame stabilizer]")
print("image of B3 mod 2 is S3:", len({tuple(map(tuple, mod2(g))) for g in B3}))
