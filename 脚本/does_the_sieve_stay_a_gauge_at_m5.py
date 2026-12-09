"""m=5: are the minimal exposer masks still exactly the circuits of size 3 and 4? If so, what are the omittable sets?

Reduction (proved in the companion note, checked here where checkable):
  * every mask of a lower m embeds via quotient maps F_2^m -> F_2^r (S = preimage of S'; E(S) = E_r(S') in the dual
    subspace) => all 3/4-circuits are masks at every m.
  * if S lies in an affine hyperplane, E(S) is a preimage of a lower mask and contains a lifted 3/4-circuit.
  * so a NEW minimal mask needs S affinely full-dim; then no functional is constant, E(S) = Walsh support of 1_S minus 0,
    which must have rank m and contain no circuit of size <= 4.  At m=5 such T (up to GL) are: basis (5), frame (6),
    basis + sum of four (6).  (rank-5 sets with no <=4-circuit have size <= 6: no [7,2,5] binary code, Griesmer.)
  => decide: is there a non-affine Boolean f on F_2^5 with Walsh support inside {0} U T, for each T type?
Exact method: choose |U| points making the character matrix invertible, enumerate all 0/1 assignments there,
solve for coefficients (Fraction), check f is 0/1 everywhere.
Pre-registered FAIL cells:
  K1 calibration (must find): m=3, T = frame of PG(2,2) (a 4-circuit) admits a non-affine Boolean f.
  K2 calibration (must NOT find): m=4, T = frame (5-circuit) admits none (exhaustive m=4 says the frame is not a mask).
  K3 prediction: m=5, none of the three T types admits a non-affine f.
  K4 count of 6-subsets of F_2^5 minus 0 containing no circuit of size <= 4 == 13888 + 83328 (= |GL(5,2)|/6! + |GL(5,2)|/5!).
  K5 GL(5,2)-torsor test: ordered versions of an omittable 6-set form one GL-orbit iff its set stabilizer has order 6!
     (frame: 720 predicted; basis + four-sum: 120 predicted).
"""
from fractions import Fraction as Fr
from itertools import product, combinations

def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) > 0 and len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)

def solve(A, b):
    n = len(A); M = [[Fr(x) for x in row] + [Fr(y)] for row, y in zip(A, b)]
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None: return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]; M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]

def boolean_with_support(m, T):
    """all non-affine Boolean f on F_2^m with Walsh support inside {0} U T; returns list of sets S."""
    pts = vecs(m); U = [tuple([0] * m)] + list(T)
    chi = lambda a, x: 1 - 2 * dot(a, x)
    # pick |U| points with invertible character matrix
    for xs in combinations(pts, len(U)):
        A = [[chi(a, x) for a in U] for x in xs]
        if solve(A, [0] * len(U)) is not None and solve(A, [1] + [0] * (len(U) - 1)) is not None:
            break
    found = []
    for vals in product([0, 1], repeat=len(U)):
        c = solve(A, list(vals))
        f = [sum(ci * chi(a, x) for ci, a in zip(c, U)) for x in pts]
        if all(v in (0, 1) for v in f):
            S = [x for x, v in zip(pts, f) if v == 1]
            if S and not is_affine(S): found.append(S)
    return found

e = lambda m, i: tuple(1 if j == i else 0 for j in range(m))
ok = True
k1 = boolean_with_support(3, [e(3, 0), e(3, 1), e(3, 2), (1, 1, 1)])
print(f"K1 m=3 frame support, non-affine Boolean f found: {len(k1)} -> {'PASS' if k1 else 'FAIL'}"); ok &= bool(k1)
if k1: print("   e.g.", k1[0])
k2 = boolean_with_support(4, [e(4, i) for i in range(4)] + [(1, 1, 1, 1)])
print(f"K2 m=4 frame support: {len(k2)} -> {'PASS' if not k2 else 'FAIL'}"); ok &= not k2
types = {"basis": [e(5, i) for i in range(5)],
         "frame": [e(5, i) for i in range(5)] + [(1, 1, 1, 1, 1)],
         "basis+four-sum": [e(5, i) for i in range(5)] + [(1, 1, 1, 1, 0)]}
for name, T in types.items():
    r = boolean_with_support(5, T)
    print(f"K3 m=5 {name}: non-affine Boolean f with that support: {len(r)} -> {'PASS' if not r else 'FAIL'}"); ok &= not r
    if r: print("   e.g.", r[0])

# K4: count 6-subsets of nonzero F_2^5 with no circuit of size <= 4 (bitmask ints)
nz = list(range(1, 32))
bad3 = lambda a, b, c: a ^ b ^ c == 0
cnt = 0; kinds = {"frame": 0, "other": 0}
for C in combinations(nz, 6):
    if any(a ^ b ^ c == 0 for a, b, c in combinations(C, 3)): continue
    if any(a ^ b ^ c ^ d == 0 for a, b, c, d in combinations(C, 4)): continue
    cnt += 1
    x = 0
    for a in C: x ^= a
    kinds["frame" if x == 0 else "other"] += 1
pred = 13888 + 83328
print(f"K4 omittable 6-sets: {cnt} (frames {kinds['frame']}, others {kinds['other']}); predicted {pred} -> {'PASS' if cnt == pred else 'FAIL'}")
ok &= cnt == pred
# no 7-set without <=4-circuit (max omittable size = 6)
any7 = False
for C in combinations(nz, 7):
    if any(a ^ b ^ c == 0 for a, b, c in combinations(C, 3)): continue
    if any(a ^ b ^ c ^ d == 0 for a, b, c, d in combinations(C, 4)): continue
    any7 = True; break
print(f"   7-set with no <=4-circuit exists: {any7} (predicted False)"); ok &= not any7

# K5: set stabilizers in GL(5,2) by counting (orbit-stabilizer): |GL(5,2)| / orbit size
GL5 = (32 - 1) * (32 - 2) * (32 - 4) * (32 - 8) * (32 - 16)
print(f"K5 |GL(5,2)| = {GL5}; frame stabilizer = {GL5 // kinds['frame'] if kinds['frame'] else None} (pred 720), "
      f"other stabilizer = {GL5 // kinds['other'] if kinds['other'] else None} (pred 120); 6! = 720")
print("   (orbit-stabilizer valid only if each kind is a single GL-orbit; frames: standard; other: the unique 5-circuit plus a free vector, any S_5 on the circuit extends uniquely)")
ok &= kinds['frame'] == GL5 // 720 and kinds['other'] == GL5 // 120
print("all held:", ok)
