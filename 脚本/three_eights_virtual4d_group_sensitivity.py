#!/usr/bin/env python3
"""
three_eights_virtual4d_group_sensitivity.py

WHY THIS EXISTS
  Companion to three_eights_gset_identity.py. In that script the symmetry group of
  decomposition (iii) "8 = 4 axes x 2 senses" (boundary-tomography L113) was assigned
  as B4 = (Z2)^4 : S4, order 384. That assignment is an INPUT chosen by the operator;
  the corpus states the count 4x2=8 and does not state a group. This script measures
  how far the verdict depends on that choice.

TWO CANDIDATE ASSIGNMENTS
  G_full = B4, order 384            -- all signed permutations of 4 axes
  G_bcc  = Stab_{B4}((1,1,1,1))     -- signed perms fixing the all-ones vector.
                                       Motivated by W3 L35: "W3 lives at the 3D/4D
                                       interface (BCC reading = Z^4 projected along
                                       (1,1,1,1))". If that projection axis is part of
                                       the structure, it must be fixed.

FALSIFICATION ARM
  Expected: the two assignments differ on at least one invariant. A run reporting
  identical invariants means the choice was immaterial and the flagged soft spot
  was not a soft spot -- report that outcome as-is, do not suppress it.

SCOPE
  Points are labelled idx = 2*axis + sign, axis in 0..3, sign in {0,1} (0 = plus).
  No claim about which assignment the corpus intends; the corpus does not say.
"""

from itertools import permutations, product, combinations

N = 8
IDENT = tuple(range(N))


def signed_perm(pi, t):
    """axis permutation pi, sign-flip vector t; returns image tuple on 8 points"""
    img = []
    for idx in range(N):
        ax, sg = divmod(idx, 2)
        nax = pi[ax]
        img.append(2 * nax + (sg ^ t[nax]))
    return tuple(img)


def b4_full():
    return {signed_perm(pi, t)
            for pi in permutations(range(4))
            for t in product([0, 1], repeat=4)}


def b4_stab_allones():
    """signed perms sending e_i -> +e_{pi(i)} only; these fix (1,1,1,1)"""
    return {signed_perm(pi, (0, 0, 0, 0)) for pi in permutations(range(4))}


def orbits(G):
    seen, out = set(), []
    for p in range(N):
        if p in seen:
            continue
        orb = sorted({g[p] for g in G})
        out.append(orb)
        seen.update(orb)
    return out


def stab_order(G, p=0):
    return sum(1 for g in G if g[p] == p)


def rank(G):
    seen, cnt = set(), 0
    for a in range(N):
        for b in range(N):
            if (a, b) in seen:
                continue
            cnt += 1
            seen.update({(g[a], g[b]) for g in G})
    return cnt


def splits_44(G):
    out = []
    for c in combinations(range(1, N), 3):
        A = frozenset((0,) + c)
        B = frozenset(set(range(N)) - A)
        if all(frozenset(g[x] for x in A) in (A, B) for g in G):
            out.append((sorted(A), sorted(B)))
    return out


def matchings(G):
    def gen(pts):
        if not pts:
            yield []
            return
        a = pts[0]
        for i in range(1, len(pts)):
            rest = pts[1:i] + pts[i + 1:]
            for m in gen(rest):
                yield [(a, pts[i])] + m
    out = []
    for m in gen(list(range(N))):
        blocks = {frozenset(p) for p in m}
        if all({frozenset(g[x] for x in blk) for blk in blocks} == blocks for g in G):
            out.append(sorted(tuple(sorted(b)) for b in blocks))
    return out


CASES = [("G_full = B4                 ", b4_full()),
         ("G_bcc  = Stab_B4((1,1,1,1)) ", b4_stab_allones())]

print("=" * 76)
print("VIRTUAL-4D  8 = 4 x 2 : sensitivity of the verdict to the group assignment")
print("=" * 76)
for name, G in CASES:
    print("%s |G|=%-4d orbits=%-14s stab(0)=%-3d rank=%d"
          % (name, len(G), str([len(o) for o in orbits(G)]), stab_order(G), rank(G)))
    s = splits_44(G)
    m = matchings(G)
    print("      invariant 4+4 splits = %d ; invariant 2x4 matchings = %d" % (len(s), len(m)))
    for a, b in s:
        print("        split    : %s | %s" % (a, b))
    for mm in m:
        print("        matching : %s" % (mm,))
    print()

f, bc = CASES[0][1], CASES[1][1]
differ = (len(splits_44(f)) != len(splits_44(bc))) or (rank(f) != rank(bc))
print("=" * 76)
print("READOUT")
print("=" * 76)
print("assignment-sensitive : %s" % ("YES" if differ else "NO"))
print("Under G_full there is no invariant 4+4 split; under G_bcc there is exactly one,")
print("namely {+e_i} vs {-e_i}. Whether decomposition (iii) carries a global two-valued")
print("readout is therefore NOT determined by the corpus as it stands -- it is fixed only")
print("once the group is fixed, and the corpus states the count 4x2 without a group.")
