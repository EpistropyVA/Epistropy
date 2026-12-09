"""What does a pure F2 probe need in order to read the canonical sedenion grading?

The 15 index gradings of S are the nonzero functionals f on F2^4 (are_the_O_and_S_gradings_the_same_s0.py:
algebra classes 7 (f(e8)=0) + 1 (f = top bit, canonical) + 7 (rest)).
A 'pure F2 probe' sees only the linear structure of the addresses: symmetry GL(4,2).
Orbits of the 15 functionals under:
  P0 GL(4,2)                      (nothing extra)
  P1 Stab(H0), H0 = span(e1,e2,e4) = indices 0..7 = ker f8   (direct duality: the base O fixed)
  P2 Stab(e8)                     (+1: the new generator l fixed)
  P3 Stab(e8) & Stab(H0)          (both: an anti-flag, e8 not in H0)
Pre-registered: P0 = [15]; P1 = 1 + 14; P2 = 7 + 8; P3 = 7 + 1 + 7 equal to the algebra classes.
Group orders: 20160, 1344, 1344, 168.
Falsification arm F: replace H0 by a hyperplane containing e8 (e.g. indices with bit0 = 0); then P3's partition is
  not the algebra partition (the anti-flag condition is load-bearing).
"""
import itertools

vecs = list(range(1, 16))


def apply(M, x):
    y = 0
    for i in range(4):
        if (x >> i) & 1:
            y ^= M[i]
    return y


G = []
for cols in itertools.permutations(vecs, 4):
    span = {0}
    for c in cols:
        span |= {s ^ c for s in span}
    if len(span) == 16:
        G.append(cols)


def fval(f, x):
    return bin(f & x).count("1") % 2


def orbits(group):
    seen, orbs = set(), []
    for f in vecs:
        if f in seen:
            continue
        orb = set()
        for M in group:
            img = [apply(M, x) for x in range(16)]
            for f2 in vecs:
                if all(fval(f2, img[x]) == fval(f, x) for x in range(16)):
                    orb.add(f2)
                    break
        seen |= orb
        orbs.append(sorted(orb))
    return sorted(orbs, key=lambda o: (len(o), o))


def stab_vec(group, v):
    return [M for M in group if apply(M, v) == v]


def stab_set(group, H):
    return [M for M in group if {apply(M, x) for x in H} == H]


H0 = set(range(8))
algebra = sorted([list(range(1, 8)), [8], list(range(9, 16))], key=lambda o: (len(o), o))
P0, P1 = orbits(G), orbits(stab_set(G, H0))
S2 = stab_vec(G, 8)
P2 = orbits(S2)
S3 = stab_set(S2, H0)
P3 = orbits(S3)
print("orders:", len(G), len(stab_set(G, H0)), len(S2), len(S3))
for name, p in (("P0", P0), ("P1", P1), ("P2", P2), ("P3", P3)):
    print(name, [len(o) for o in p], p)
Hbad = {x for x in range(16) if x & 1 == 0}
Pbad = orbits(stab_set(S2, Hbad))
print("F (H contains e8):", [len(o) for o in Pbad], Pbad)

res = [
    ("P0 GL(4,2): one orbit of 15", [len(o) for o in P0] == [15] and len(G) == 20160),
    ("P1 direct duality (base O fixed): 1 + 14", sorted(len(o) for o in P1) == [1, 14]),
    ("P2 +1 (l fixed): 7 + 8, group 1344", sorted(len(o) for o in P2) == [7, 8] and len(S2) == 1344),
    ("P3 anti-flag (l, O): 7 + 1 + 7 = algebra classes, group 168", P3 == algebra and len(S3) == 168),
    ("F  hyperplane through e8: partition differs from the algebra classes", Pbad != algebra),
]
for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}")
