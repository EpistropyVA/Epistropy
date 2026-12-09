"""Is the set of closing Q8 gluings exactly one coset of the det character of B4?

Product text (互洽（二） ⟦锚:B4的两个字符⟧) states "closed <=> det = -1, 384/384", but the
alignment itself was never saved to disk. This script redoes it by a convention-free route.

Object: the 384 admissible bijections phi: F2^3 -> Q8 (deck pairs {x, x+111} -> {q, -q}) and
their closed / not-closed verdict, both taken from does_the_handshake_close_under_q8.py
(imported; its own gates print first).
Route: for every ordered pair (phi1, phi2), psi = phi1^-1 o phi2 is a permutation of F2^3 that
preserves the 4 deck pairs, i.e. an element of B4. Its det is read as the numerical determinant of
the 4x4 signed permutation matrix on the deck pairs (reference point of each pair fixed on the
F2^3 side only, so the reference cancels: det(psi) is convention-free).
Claim: closed(phi1) == closed(phi2)  <=>  det(psi) = +1, for all 384^2 pairs.
Pre-registered FAIL cell: any pair where the two sides differ.
Discrimination arm: the other two index-2 characters of B4 (flip parity, perm parity) must FAIL
the same test (otherwise the test cannot tell det from them).
"""
import itertools
import numpy as np

import does_the_handshake_close_under_q8 as Q  # prints its own gates (rewraps stdout, not silenceable)
print("-- det-coset alignment --")

adm = Q.admissible
closed = []
for phi in adm:
    img = [frozenset(phi[x] for x in f) for f in Q.T]
    closed.append(all(v % 2 == 0 for v in Q.hits(img, Q.oidQ)))

pairs = Q.pairsF                      # 4 deck pairs (x, x^E7), reference point = first entry
where = {x: (k, 0) for k, (x, y) in enumerate(pairs)}
where.update({y: (k, 1) for k, (x, y) in enumerate(pairs)})
inv = [{v: k for k, v in phi.items()} for phi in adm]


def characters(psi):
    """psi: dict on F2^3 preserving deck pairs -> (det, flip parity, perm parity)."""
    Mx = np.zeros((4, 4))
    perm, nflip = [0] * 4, 0
    for k, (x, _) in enumerate(pairs):
        j, side = where[psi[x]]
        Mx[j, k] = -1.0 if side else 1.0
        perm[k] = j
        nflip += side
    d = int(round(np.linalg.det(Mx)))
    sgn = 1
    for a, b in itertools.combinations(range(4), 2):
        if perm[a] > perm[b]:
            sgn = -sgn
    return d, (-1) ** nflip, sgn


bad = {"det": 0, "flip": 0, "perm": 0}
dets = set()
for i, j in itertools.product(range(len(adm)), repeat=2):
    psi = {x: inv[i][adm[j][x]] for x in range(8)}
    d, f, p = characters(psi)
    dets.add(d)
    same = closed[i] == closed[j]
    bad["det"] += int(same != (d == 1))
    bad["flip"] += int(same != (f == 1))
    bad["perm"] += int(same != (p == 1))

n = len(adm) ** 2
print(f"admissible bijections {len(adm)} · closed {sum(closed)} · ordered pairs {n}")
print(f"det values seen {sorted(dets)} (must be [-1, 1])")
print(f"det  character: mismatches {bad['det']} / {n}   (claim: 0)")
print(f"flip character: mismatches {bad['flip']} / {n}  (discrimination: must be > 0)")
print(f"perm character: mismatches {bad['perm']} / {n}  (discrimination: must be > 0)")
ok = bad["det"] == 0 and bad["flip"] > 0 and bad["perm"] > 0 and sorted(dets) == [-1, 1]
print(f"VERDICT: {'PASS' if ok else 'FAIL'} -- closing set is {'exactly one det coset' if ok else 'NOT shown to be a det coset'}")
