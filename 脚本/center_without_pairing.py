"""For m=1..4: count nonempty subsets of {0,1}^m whose barycenter is the body center 1/2*1, and how many of them
are NOT centrally symmetric (v -> 1-v not a bijection of S). Prediction: 0 non-symmetric for m<=3, >0 at m=4. One-off."""
from itertools import product
for m in range(1, 5):
    pts = list(product([0, 1], repeat=m)); n = len(pts)
    tot = bad = 0
    for mask in range(1, 1 << n):
        S = [pts[i] for i in range(n) if mask >> i & 1]
        k = len(S)
        if all(2 * sum(v[i] for v in S) == k for i in range(m)):
            tot += 1
            Ss = set(S)
            if not all(tuple(1 - x for x in v) in Ss for v in S):
                bad += 1
    print(f"m={m}: subsets averaging to body center {tot}, of which not centrally symmetric {bad}")
