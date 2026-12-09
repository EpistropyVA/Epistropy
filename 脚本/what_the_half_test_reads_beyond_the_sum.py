"""What does the half-test read beyond the F_2-sum of S?  (mod-4 split of the exposer mask)

For S in F_2^m, k = |S|, sigma = sum of S in F_2^m. Then c_a mod 2 = a.sigma for every functional a: the F_2 space holds
c_a mod 2 and nothing more. The half-test passes a iff c_a in {0, k/2, k}. Forced exposures from sigma alone:
  k odd          : every non-constant a                      (only constants pass)
  k = 0 mod 4    : every a with a.sigma = 1                  (balanced needs c = k/2 even)
  k = 2 mod 4    : every non-constant a with a.sigma = 0     (balanced needs c = k/2 odd)
  k = 0 mod 4, sigma = 0 : nothing forced -> needs c mod 4, which F_2 cannot store.
Measures, per class (k mod 4, sigma = 0?):
  F1 (theorem check, must PASS): forced set is inside E(S) for every non-affine S.
  F2: does the forced set alone already contain a circuit of size <= 4?  (then 'only <=4' is settled by sigma for S)
  F3: residual sets (forced set has no <=4 circuit): does E(S) still contain one?  (m<=4 exhaustive: must, by C1)
  Info: H(E) and H(E | k mod 4, sigma, affine dim) in bits over non-affine S (uniform on sets) - what the test reads
        beyond the F_2 data; and the same restricted to the residual class.
m = 3, 4 exhaustive; m = 5 random sample (seeded), reported as a sample.
"""
import random
from fractions import Fraction as Fr
from itertools import product, combinations
from collections import Counter, defaultdict
from math import log2

def run(m, sets_iter, label):
    nz = list(range(1, 1 << m))
    dot = lambda a, v: bin(a & v).count('1') & 1
    def affine_dim_and_ann(S):
        b = S[0]; basis = []
        for v in S:
            x = v ^ b
            for y in basis: x = min(x, x ^ y)
            if x: basis.append(x)
        ann = [a for a in nz if all(dot(a, v ^ b) == 0 for v in S)]
        return len(basis), set(ann)
    def is_affine(S, d): return len(S) == 1 << d
    def has_circ(E):
        Es = set(E)
        if any((a ^ b) in Es for a, b in combinations(E, 2)): return 3
        if any((a ^ b ^ c) in Es and (a ^ b ^ c) not in (a, b, c) for a, b, c in combinations(E, 3)): return 4
        return 0
    cls = Counter(); f1 = True; f2 = Counter(); f3 = Counter()
    joint = defaultdict(Counter); allE = Counter(); res_joint = defaultdict(Counter)
    for S in sets_iter:
        d, ann = affine_dim_and_ann(S); k = len(S)
        if is_affine(S, d): continue
        sig = 0
        for v in S: sig ^= v
        E = frozenset(a for a in nz if Fr(sum(dot(a, v) for v in S), k).denominator > 2)
        r = k % 4
        if r % 2 == 1: forced = {a for a in nz if a not in ann}
        elif r == 0: forced = {a for a in nz if dot(a, sig) == 1}
        else: forced = {a for a in nz if dot(a, sig) == 0 and a not in ann}
        key = (('odd' if r % 2 else f'{r} mod 4'), 'sigma=0' if sig == 0 else 'sigma!=0')
        cls[key] += 1
        f1 &= forced <= E
        hc = has_circ(sorted(forced))
        f2[(key, hc)] += 1
        if not hc:
            f3[(key, has_circ(sorted(E)))] += 1
            res_joint[(r, sig, d)][E] += 1
        joint[(r, sig, d)][E] += 1; allE[E] += 1
    N = sum(allE.values())
    H = lambda c: -sum(n / sum(c.values()) * log2(n / sum(c.values())) for n in c.values())
    Hcond = sum(sum(c.values()) / N * H(c) for c in joint.values())
    Nres = sum(sum(c.values()) for c in res_joint.values())
    Hres = sum(sum(c.values()) / Nres * H(c) for c in res_joint.values()) if Nres else 0
    print(f"== m={m} ({label}) non-affine sets: {N}")
    for kk in sorted(cls): print(f"   class {kk}: {cls[kk]}")
    print(f"   F1 forced subset of E for all: {'PASS' if f1 else 'FAIL'}")
    for kk in sorted(f2): print(f"   F2 {kk[0]} forced-set circuit (0=none,3,4): {kk[1]} -> {f2[kk]}")
    for kk in sorted(f3): print(f"   F3 residual {kk[0]} E has circuit (0=none,3,4): {kk[1]} -> {f3[kk]}")
    print(f"   info: H(E) = {H(allE):.3f} bits; H(E | k mod 4, sigma, dim) = {Hcond:.3f} bits; "
          f"residual class H(E | same) = {Hres:.3f} bits over {Nres} sets")
    return f1

ok = True
for m in (3, 4):
    pts = list(range(1 << m))
    it = ([p for i, p in enumerate(pts) if mask >> i & 1] for mask in range(1, 1 << (1 << m)))
    ok &= run(m, it, 'exhaustive')
random.seed(20261006)
samp = []
for _ in range(60000):
    k = random.randint(3, 29)
    samp.append(random.sample(range(32), k))
ok &= run(5, iter(samp), 'sample 60000, k uniform 3..29')
print("all F1 held:", ok)

# --- appended: the residual class carries a quadratic refinement ---
# For sigma = 0 all c_a are even; q(a) := c_a/2 mod 2. Claim (elementary): q(a+b) = q(a)+q(b)+B(a,b) with
# B(a,b) = a^T (sum_v v v^T) b mod 2 (Gram form of S). Checks, m = 4 exhaustive over residual sets:
#   Q1 the identity holds for all a, b (FAIL cell: a wrong polarization would break it)
#   Q2 k = 8: E(S) == {a != 0 : q(a) = 1} exactly
#   Q3 k = 12: E(S) vs q - reported (passing needs c in {0,6,12}: q alone does not decide)
#   Arf-type count: |{a : q(a)=1}| profile (for a nondegenerate B this is 2^{m-1} -/+ 2^{m/2-1} by Arf)
print("--- quadratic refinement on the residual class (m=4 exhaustive) ---")
m = 4; nz = list(range(1, 16)); dotp = lambda a, v: bin(a & v).count('1') & 1
q1 = True; q2 = Counter(); q3 = Counter(); prof = Counter(); rankB = Counter()
for mask in range(1, 1 << 16):
    S = [p for p in range(16) if mask >> p & 1]; k = len(S)
    if k % 4: continue
    sig = 0
    for v in S: sig ^= v
    if sig: continue
    if k in (4, 16): continue  # sigma=0 with k=4 is affine; k=16 is everything
    Ss = set(S)
    if k == 8 and all((x ^ y ^ z) in Ss for x in S for y in S for z in S): continue  # affine 3-flats (30)
    c = {a: sum(dotp(a, v) for v in S) for a in range(16)}
    q = {a: (c[a] // 2) & 1 for a in range(16)}
    B = lambda a, b: sum(dotp(a, v) * dotp(b, v) for v in S) & 1
    q1 &= all((q[a ^ b] - q[a] - q[b] - B(a, b)) % 2 == 0 for a in range(16) for b in range(16))
    E = frozenset(a for a in nz if Fr(c[a], k).denominator > 2)
    Q = frozenset(a for a in nz if q[a] == 1)
    if k == 8: q2[E == Q] += 1
    else: q3[(E == Q, E <= Q)] += 1
    rows = [sum(B(1 << i, 1 << j) << j for j in range(4)) for i in range(4)]
    r = 0
    for bit in range(4):
        piv = next((x for x in rows if x >> bit & 1), None)
        if piv is None: continue
        rows = [x ^ piv if x >> bit & 1 else x for x in rows if x != piv]; r += 1
    rankB[(k, r)] += 1; prof[(k, len(Q))] += 1
print(f"   Q1 q(a+b)=q(a)+q(b)+B(a,b) all residual sets: {'PASS' if q1 else 'FAIL'}")
print(f"   Q2 k=8: E == q^-1(1): {dict(q2)}")
print(f"   Q3 k=12: (E==q^-1(1), E subset q^-1(1)): {dict(q3)}")
print(f"   (k, rank B) -> count: {dict(sorted(rankB.items()))}")
print(f"   (k, |q^-1(1)|) -> count: {dict(sorted(prof.items()))}")
