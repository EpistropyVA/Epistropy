# n=3: interface Λ¹×Λ²→Λ³, two sides not identifiable inside GL(3,2) (互洽（终）, 0/5040).
# n=4 (PG(3,2) = AG(3,2) ∪ Fano at infinity): claim both gluing objects are LINES of PG(3,2), i.e. points of Λ²(F2^4),
# whose wedge pairing Λ²×Λ²→Λ⁴ is self-dual and G-invariant; ℓ∧ℓ'=0 ⟺ ℓ,ℓ' meet.
#   3D side: e7 handshake = affine S0 {000,111};  2D side: Fano lines at infinity.
# Pre-registered FAIL cells: P3 arm (a non-wedge form must lose invariance); P6 (Turn-18 prediction: pairing fails at corners).
import itertools, random

PAIRS = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
def bit(v, i): return (v >> i) & 1
def wedge(u, v):  # Plücker coords in F2
    return tuple((bit(u,i)&bit(v,j)) ^ (bit(u,j)&bit(v,i)) for i, j in PAIRS)
def pair(p, q):   # ω∧ω' coefficient of e0e1e2e3 (signs vanish mod 2)
    P = dict(zip(PAIRS, p)); Q = dict(zip(PAIRS, q))
    return (P[(0,1)]&Q[(2,3)]) ^ (P[(0,2)]&Q[(1,3)]) ^ (P[(0,3)]&Q[(1,2)]) ^ \
           (P[(1,2)]&Q[(0,3)]) ^ (P[(1,3)]&Q[(0,2)]) ^ (P[(2,3)]&Q[(0,1)])
def dot6(p, q): return sum(a & b for a, b in zip(p, q)) & 1   # arm: plain dot product on Plücker coords

# vectors: bits 0..2 = affine coords x, bit 3 = homogeneous coordinate (1 = affine point, 0 = direction)
aff = lambda x: x | 8
nz = list(range(1, 16))
lines = {}
for u, v in itertools.combinations(nz, 2):
    L = frozenset((u, v, u ^ v)); lines.setdefault(L, wedge(u, v))
print("P1 lines of PG(3,2):", len(lines), "(expect 35)")
at_inf = [L for L in lines if all(not bit(p, 3) for p in L)]
affine = [L for L in lines if L not in at_inf]
print("P2 affine lines (S0 pairs of the cube) / lines at infinity (Fano):", len(affine), "/", len(at_inf), "(expect 28/7)")

# group: AGL(3,2) as 4x4 [[A,t],[0,1]] acting on columns; also random sample of GL(4,2)
def apply(cols, v):
    r = 0
    for i in range(4):
        if bit(v, i): r ^= cols[i]
    return r
GL3 = [c for c in itertools.product(range(1, 8), repeat=3) if len({0, c[0], c[1], c[2], c[0]^c[1], c[0]^c[2], c[1]^c[2], c[0]^c[1]^c[2]}) == 8]
AGL = [tuple(c) + (t | 8,) for c in GL3 for t in range(8)]
assert len(AGL) == 1344
def act_line(g, L):
    return frozenset(apply(g, p) for p in L)
plist = list(lines)
def invariant(form, group):
    bad = 0
    for g in group:
        for L1, L2 in itertools.combinations_with_replacement(plist, 2):
            M1, M2 = act_line(g, L1), act_line(g, L2)
            if form(lines[M1], lines[M2]) != form(lines[L1], lines[L2]): bad += 1
    return bad
print("P3 wedge pairing violations under AGL(3,2):", invariant(pair, AGL))
print("P3 arm: dot product on Plücker coords, violations under AGL(3,2):", invariant(dot6, AGL), "(expect > 0)")
random.seed(0)
def rand_gl4():
    while True:
        c = tuple(random.randrange(1, 16) for _ in range(4))
        span = {0}
        for x in c: span |= {s ^ x for s in span}
        if len(span) == 16: return c
sample = [rand_gl4() for _ in range(300)]
print("P3 wedge pairing violations under 300 random GL(4,2):", invariant(pair, sample))

meet_ok = all((pair(lines[A], lines[B]) == 0) == (len(A & B) > 0) for A, B in itertools.product(plist, repeat=2))
nondeg = all(any(pair(lines[A], lines[B]) for B in plist) for A in plist)
print("P4 ℓ∧ℓ'=0 ⟺ lines meet (35x35):", meet_ok, "| no line is orthogonal to all:", nondeg)

H = frozenset((aff(0), aff(7), 7))          # handshake S0 {000,111}, direction e7
lab = {1:'e1',2:'e2',4:'e4',3:'e3',5:'e5',6:'e6',7:'e7'}
met = [sorted(lab[p] for p in L) for L in at_inf if pair(lines[H], lines[L]) == 0]
print("P5 handshake {000,111} meets Fano lines at infinity:", met, "(expect exactly the 3 star lines through e7)")
E = frozenset((aff(0), aff(1), 1))          # cube edge S0 {000,100}, direction e1
print("    cube edge {000,e1} meets:", [sorted(lab[p] for p in L) for L in at_inf if pair(lines[E], lines[L]) == 0])

# P6: are corners distinguished by the pairing? cube group = translations ⋊ S3 (order 48) inside AGL(3,2)
S3 = [(a, b, c) for a, b, c in itertools.permutations((1, 2, 4))]
CUBE = [s + (t | 8,) for s in S3 for t in range(8)]
orb = {apply(g, aff(0)) for g in CUBE}
def profile(x):  # pairing profile of vertex x: how many lines through it, how many of them affine / meet each at-inf line
    through = [L for L in plist if aff(x) in L]
    return (len(through), tuple(sorted(sum(1 for M in at_inf if pair(lines[L], lines[M]) == 0) for L in through)))
profiles = {x: profile(x) for x in range(8)}
print("P6 cube group orbit of vertex 000:", len(orb), "| distinct pairing profiles over the 8 vertices:", len(set(profiles.values())))
print("    => pairing distinguishes corners:", len(set(profiles.values())) > 1, "(Turn-18 prediction said: yes)")
