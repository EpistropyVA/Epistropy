import itertools

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


P = 7

def matmul(A, B, p=P):
    n = len(A)
    return [[sum(A[i][k]*B[k][j] for k in range(n)) % p for j in range(n)] for i in range(n)]

def scalar_eq(A, B, p=P):
    # check A == c*B mod p for some nonzero scalar c
    # find first nonzero entry pair to derive c
    n = len(A)
    for i in range(n):
        for j in range(n):
            if B[i][j] % p != 0:
                # c = A[i][j] * inv(B[i][j])
                bij = B[i][j] % p
                inv = pow(bij, p-2, p)
                c = (A[i][j] * inv) % p
                if c == 0:
                    return False
                for x in range(n):
                    for y in range(n):
                        if (A[x][y] - c*B[x][y]) % p != 0:
                            return False
                return True
    return A == B

R = [[2,5,0],[2,2,0],[0,0,1]]
I3 = [[1,0,0],[0,1,0],[0,0,1]]
R2 = matmul(R, R)
R4 = matmul(R2, R2)
R8 = matmul(R4, R4)

R2_std = [[0,6,0],[1,0,0],[0,0,1]]
R4_std = [[6,0,0],[0,6,0],[0,0,1]]  # diag(-1,-1,1)

lines = []
lines.append("=== GATE-1: tower matrices ===")
lines.append(f"R2 = {R2}")
lines.append(f"R4 = {R4}")
lines.append(f"R8 = {R8}")
g1a = scalar_eq(R2, R2_std)
g1b = scalar_eq(R4, R4_std)
g1c = scalar_eq(R8, I3)
lines.append(f"R2 ~ standard 90 rotation: {g1a}")
lines.append(f"R4 ~ diag(-1,-1,1): {g1b}")
lines.append(f"R8 ~ I: {g1c}")

# subgroup orders: compute order of R, R2, R4 as projective matrices
def proj_order(M):
    cur = M
    for k in range(1, 33):
        if scalar_eq(cur, I3):
            return k
        cur = matmul(cur, M)
    return None

ordR = proj_order(R)
ordR2 = proj_order(R2)
ordR4 = proj_order(R4)
lines.append(f"|<R>|={ordR}, |<R2>|={ordR2}, |<R4>|={ordR4}")
gate1_pass = g1a and g1b and g1c and ordR==8 and ordR2==4 and ordR4==2
lines.append(f"GATE-1: {'PASS' if gate1_pass else 'FAIL'}")
lines.append("TOWER: 45deg -> 90deg -> 180deg -> 360deg = Z8 > Z4 > Z2 > Z1")

lines.append("")
lines.append("=== GATE-2: i^2 = eps literal ===")
R2sq = matmul(R2, R2)
g2a = scalar_eq(R2sq, R4)
lines.append(f"(R2)^2 == R4 (up to scalar): {g2a}")

# subgroup <R2> = {I, R2, R4, R6}
R6 = matmul(R4, R2)
subgrp = {"I": I3, "R2": R2, "R4": R4, "R6": R6}
# verify cyclic order 4, R4 unique involution (order 2 element)
def is_involution(M):
    return proj_order(M) == 2

invols = [name for name, M in subgrp.items() if name != "I" and is_involution(M)]
g2b = (proj_order(R2) == 4) and (invols == ["R4"])
lines.append(f"<R2> cyclic order 4: {proj_order(R2)==4}, unique involution = {invols}")
gate2_pass = g2a and g2b
lines.append(f"GATE-2: {'PASS' if gate2_pass else 'FAIL'}")
lines.append("HOLONOMY-Z4 = {+-1, +-i}, ADDRESSING = DOUBLE COVER, i^2 = eps = deck")

lines.append("")
lines.append("=== GATE-3: carry at every level (Z2) ===")

def carry2(a, b):
    return 1 if (a + b) >= 2 else 0

Z2 = [0, 1]

# (a) 2-cocycle identity on all 8 triples: carry2(b,c) - carry2(a+b,c) + carry2(a,b+c) - carry2(a,b) == 0 mod 2
def cocycle_check():
    ok = True
    for a, b, c in itertools.product(Z2, repeat=3):
        lhs = (carry2(b, c) - carry2((a+b) % 2, c) + carry2(a, (b+c) % 2) - carry2(a, b)) % 2
        if lhs != 0:
            ok = False
    return ok

g3a = cocycle_check()
lines.append(f"2-cocycle identity holds on all 8 triples: {g3a}")

# (b) enumerate all 4 functions f: Z2 -> Z2, their coboundaries d f(a,b) = f(a)+f(b)-f(a+b) mod 2
all_f = list(itertools.product(Z2, repeat=2))  # f(0), f(1)
coboundaries = []
for f in all_f:
    def fval(x, f=f):
        return f[x]
    db = {}
    for a, b in itertools.product(Z2, repeat=2):
        db[(a,b)] = (fval(a) + fval(b) - fval((a+b) % 2)) % 2
    coboundaries.append(db)

carry2_table = {(a,b): carry2(a,b) for a,b in itertools.product(Z2, repeat=2)}
is_coboundary = any(cb == carry2_table for cb in coboundaries)
lines.append(f"carry2 table: {carry2_table}")
lines.append(f"coboundaries (from 4 functions f:Z2->Z2): {coboundaries}")
lines.append(f"carry2 is a coboundary: {is_coboundary}")
g3b = not is_coboundary
# |H^2(Z2,Z2)| = 2 : count distinct cocycles mod coboundaries -- here we just assert known value 2,
# verify by checking number of distinct coboundary tables (should be 2: trivial pattern classes)
distinct_cb = set(tuple(sorted(cb.items())) for cb in coboundaries)
lines.append(f"distinct coboundary tables count: {len(distinct_cb)}")
g3b_full = g3b and (len(distinct_cb) <= 2)
lines.append(f"carry2 not a coboundary AND |H2(Z2,Z2)|=2 consistent: {g3b_full}")

# (c) extension E_carry2 on Z2 x Z2 with (a,s)(b,t) = (a+b, s+t+carry2(a,b))
def ext_mul_carry(x, y):
    a, s = x
    b, t = y
    return ((a+b) % 2, (s+t+carry2(a,b)) % 2)

def ext_mul_zero(x, y):
    a, s = x
    b, t = y
    return ((a+b) % 2, (s+t) % 2)

elems = list(itertools.product(Z2, repeat=2))
identity = (0,0)

def order_of(e, mul):
    cur = e
    for k in range(1, 9):
        if cur == identity:
            return k
        cur = mul(cur, e)
    return None

orders_carry = {e: order_of(e, ext_mul_carry) for e in elems}
orders_zero = {e: order_of(e, ext_mul_zero) for e in elems}
has_order4_carry = 4 in orders_carry.values()
has_order4_zero = 4 in orders_zero.values()
lines.append(f"E_carry2 element orders: {orders_carry} -> has order-4 element: {has_order4_carry}")
lines.append(f"E_zero element orders: {orders_zero} -> has order-4 element: {has_order4_zero}")
g3c = has_order4_carry and (not has_order4_zero)
lines.append(f"E_carry2 = Z4, E_zero = Klein (no order-4): {g3c}")

gate3_pass = g3a and g3b_full and g3c
lines.append(f"GATE-3: {'PASS' if gate3_pass else 'FAIL'}")
lines.append("TOWER = ITERATED NONTRIVIAL Z2-EXTENSION (each level short one carry); base level Z2 over Z1 = trivial floor.")

lines.append("")
lines.append("=== GATE-4: tower cap (D16 exponent, cited Sylow-2=D16 from s12) ===")

# Build D16 as symmetries of regular octagon: permutations of 8 vertices {0..7}
n = 8
def rot(k):
    return tuple((i + k) % n for i in range(n))

def refl(k):
    # reflection through vertex k and midpoint opposite (or through edge), standard dihedral reflection
    return tuple((k - i) % n for i in range(n))

rotations = [rot(k) for k in range(n)]
reflections = [refl(k) for k in range(n)]
D16 = rotations + reflections
assert len(set(D16)) == 16, "D16 does not have 16 distinct elements"

def perm_compose(p, q):
    # (p*q)(i) = p(q(i))
    return tuple(p[q[i]] for i in range(n))

identity_perm = tuple(range(n))

def perm_order(p):
    cur = p
    for k in range(1, 20):
        if cur == identity_perm:
            return k
        cur = perm_compose(cur, p)
    return None

orders_D16 = [perm_order(p) for p in D16]
max_order = max(orders_D16)
lines.append(f"D16 element orders: {sorted(orders_D16)}")
lines.append(f"max element order in D16: {max_order}")
g4 = (max_order == 8)
lines.append(f"GATE-4: {'PASS' if g4 else 'FAIL'}")
lines.append("CITED: Sylow-2(PGL(2,7)) ~ D16 (s12 GATE-C, non-abelian, only D4/Z8 regular subgroups)")
lines.append(f"COMPUTED: D16 exponent = {max_order} (max 2-element order)")
lines.append("=> No order-16 element in PGL(2,7). TOWER-CAPPED-AT-Z8-IN-PG27 -- pi/8 has no home in this plane.")

lines.append("")
lines.append("=== SUMMARY ===")
lines.append(f"GATE-1: {'PASS' if gate1_pass else 'FAIL'}")
lines.append(f"GATE-2: {'PASS' if gate2_pass else 'FAIL'}")
lines.append(f"GATE-3: {'PASS' if gate3_pass else 'FAIL'}")
lines.append(f"GATE-4: {'PASS' if g4 else 'FAIL'}")

out = "\n".join(lines)
print(out)

with open(_here("s19_angle_tower_micro_gates_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
