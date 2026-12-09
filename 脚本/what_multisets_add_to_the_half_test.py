"""Half-test on multisets: weights n_x >= 0 on F_2^m, k = sum n, c_a = sum_{a.x=1} n_x, a exposed iff k does not divide 2c_a.
For 0/1 sets: exposed set E contains a circuit of length <= 4 unless S is an affine flat (proof: g^2 = 1 autocorrelation).
Multisets break g^2 = 1. Measured:
  V  violations: E nonempty and containing no circuit of length <= 4. Shapes of minimal violating E (size, rank,
     circuit? length).  Smallest max-weight (borrowed dims t = ceil log2 max weight) at which violations appear.
  W  new wholes: E empty but n is not lambda * (indicator of an affine flat). Shapes.
Exhaustive: m=2 weights 0..7, m=3 weights 0..3; sample: m=4 weights 0..3 (seeded).
Pre-registered FAIL cells:
  M1 weights restricted to 0/1 give zero violations and zero new wholes (the theorem; calibration of the code).
  M2 prediction: violations exist once max weight >= 2 (t >= 1).
"""
import random
from itertools import product, combinations
from collections import Counter

def analyse(m, weights_iter, label):
    N = 1 << m; nz = list(range(1, N))
    dot = lambda a, x: bin(a & x).count('1') & 1
    # affine flats as frozensets (enumerate by closure)
    fl = set()
    for mask in range(1, 1 << N):
        S = [x for x in range(N) if mask >> x & 1]
        if len(S) & (len(S) - 1) == 0:
            Ss = set(S)
            if all(x ^ y ^ z in Ss for x in S for y in S for z in S): fl.add(frozenset(S))
    def short_circ(E):
        Es = set(E)
        if any((a ^ b) in Es for a, b in combinations(E, 2)): return True
        return any((a ^ b ^ c) in Es and len({a, b, c, a ^ b ^ c}) == 4 for a, b, c in combinations(E, 3))
    def is_circuit(E):
        def xs(C):
            x = 0
            for a in C: x ^= a
            return x
        return xs(E) == 0 and all(xs(C) for r in range(1, len(E)) for C in combinations(E, r))
    def rank(vs):
        rows = list(vs); r = 0
        for bit in range(m):
            piv = next((x for x in rows if x >> bit & 1), None)
            if piv is None: continue
            rows = [x ^ piv if x >> bit & 1 else x for x in rows if x != piv]; r += 1
        return r
    viol = Counter(); viol_by_maxw = Counter(); new_whole = Counter(); total = 0; ex_v = {}; ex_w = {}
    zero_one_viol = 0; zero_one_new = 0
    for n in weights_iter:
        k = sum(n)
        if k == 0: continue
        total += 1
        E = tuple(a for a in nz if (2 * sum(n[x] for x in range(N) if dot(a, x))) % k)
        mw = max(n)
        if E and not short_circ(E):
            key = (len(E), rank(E), is_circuit(E))
            viol[key] += 1; viol_by_maxw[mw] += 1; ex_v.setdefault(key, n)
            if mw == 1: zero_one_viol += 1
        if not E:
            supp = frozenset(x for x in range(N) if n[x])
            uniform = len({n[x] for x in supp}) == 1 and supp in fl
            if not uniform:
                key = (len(supp), tuple(sorted(Counter(n[x] for x in supp).items())), supp in fl)
                new_whole[key] += 1; ex_w.setdefault(key, n)
                if mw == 1: zero_one_new += 1
    print(f"== m={m} ({label}): nonzero multisets {total}")
    print(f"   M1 0/1 weights: violations {zero_one_viol}, new wholes {zero_one_new} -> {'PASS' if zero_one_viol == zero_one_new == 0 else 'FAIL'}")
    print(f"   violations by max weight: {dict(sorted(viol_by_maxw.items()))}")
    for key in sorted(viol): print(f"   V (|E|, rank E, E is a circuit) {key}: {viol[key]}   e.g. n={ex_v[key]}")
    print(f"   new wholes total {sum(new_whole.values())}; shapes (|supp|, weight profile, supp is flat):")
    for key in sorted(new_whole)[:12]: print(f"     {key}: {new_whole[key]}   e.g. n={ex_w[key]}")
    if len(new_whole) > 12: print(f"     ... {len(new_whole)} shapes")
    return zero_one_viol == zero_one_new == 0, bool(viol)

ok1, v2 = analyse(2, product(range(8), repeat=4), 'exhaustive, weights 0..7')
ok2, v3 = analyse(3, product(range(4), repeat=8), 'exhaustive, weights 0..3')
random.seed(20261006)
ok3, v4 = analyse(4, ([random.randint(0, 3) for _ in range(16)] for _ in range(100000)), 'sample 100000, weights 0..3')
print("M1 all:", ok1 and ok2 and ok3, "| M2 violations exist (m=2,3,4):", v2, v3, v4)
