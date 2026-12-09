#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fano_primitivity_vs_submodules.py

QUESTION
    Does "no subsystem at the SET level" imply "no subsystem at the MODULE level"?

OBJECT
    X = 7 nonzero vectors of F2^3, labelled by their integer value 1..7.
    Under the doc's table (e1=(100), e2=(010), e3=(110), e4=(001),
    e5=(101), e6=(011), e7=(111), first coordinate = LSB) the label k IS the
    integer, and the 7 Fano lines are exactly the XOR-triples a^b=c.
    G = GL(3,2) acting on X;  M = F2[X] = F2^7 the permutation module.

PRE-REGISTERED CLAIMS (stated before running; FAIL is reported verbatim)
    P1  G acts 2-transitively on X, |G| = 168.
    P2  G acts PRIMITIVELY on X: the only block systems are the two trivial ones.
    P3  M = F2^7 nevertheless carries a NON-trivial proper G-invariant subspace.
        (falsification arm: if the invariant-subspace lattice is only {0, M},
         the claim "module layer is strictly finer than set layer" DIES here.)
    P4  Cocycle stabiliser: the subgroup C <= G preserving the 7 oriented
        o0 triples (ascending orientation) is a proper subgroup, still transitive on X.
    P5  After additionally fixing the distinguished line L_inf = {2,4,6},
        the residual group has orbits {1} and {3,5,7} on the 4 affine points.
    P6  |orbit {3,5,7}| = 3 is ODD  ==>  every equivariant probe valued in
        S^0 = Z/2 is CONSTANT on it (Hom(Z/3, Z/2) = 0), i.e. S^0-blind.
        Tested by brute force over all 2^7 F2-labelings of X.

SCOPE
    Single object (Fano / F2^3). Nothing here is claimed for other lattices.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

POINTS = list(range(1, 8))
LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
COCYCLE = LINES  # o0 = ascending-orientation triples (Fano机制 §7)


# ---------- group ----------

def gl32():
    """All invertible 3x3 matrices over F2, as permutations of 1..7."""
    out = []
    for cols in itertools.product(range(1, 8), repeat=3):
        c1, c2, c3 = cols
        # image of basis vector k is cols[k]; extend by linearity via XOR
        perm = {}
        for v in POINTS:
            r = 0
            if v & 1:
                r ^= c1
            if v & 2:
                r ^= c2
            if v & 4:
                r ^= c3
            perm[v] = r
        if sorted(perm.values()) == POINTS:
            out.append(tuple(perm[v] for v in POINTS))
    return out


def apply(g, v):
    return g[v - 1]


G = gl32()


# ---------- P1 : order and 2-transitivity ----------

def check_2_transitive(grp):
    pairs = {(a, b) for a in POINTS for b in POINTS if a != b}
    hit = {(apply(g, a), apply(g, b)) for g in grp for (a, b) in [(1, 2)]}
    return hit == pairs


# ---------- P2 : block systems (Atkinson minimal blocks) ----------

def minimal_block(grp, x, y):
    """Smallest block of imprimitivity containing x and y (grp transitive)."""
    cls = {p: p for p in POINTS}

    def find(p):
        while cls[p] != p:
            cls[p] = cls[cls[p]]
            p = cls[p]
        return p

    def union(p, q):
        rp, rq = find(p), find(q)
        if rp != rq:
            cls[rq] = rp
            return True
        return False

    union(x, y)
    changed = True
    while changed:
        changed = False
        for g in grp:
            for p in POINTS:
                for q in POINTS:
                    if p < q and find(p) == find(q):
                        if union(apply(g, p), apply(g, q)):
                            changed = True
    return frozenset(p for p in POINTS if find(p) == find(1)) if find(x) == find(1) \
        else frozenset(p for p in POINTS if find(p) == find(x))


def block_systems(grp):
    """All nontrivial block systems, via minimal blocks through point 1."""
    found = set()
    for y in POINTS:
        if y == 1:
            continue
        b = minimal_block(grp, 1, y)
        if 1 < len(b) < 7:
            found.add(b)
    return found


# ---------- P3 : G-invariant subspaces of F2^7 ----------

def vec_apply(g, mask):
    """g acts on a subset-of-X bitmask (bit i-1 <-> point i)."""
    out = 0
    for v in POINTS:
        if mask >> (v - 1) & 1:
            out |= 1 << (apply(g, v) - 1)
    return out


def span(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    sp = {0}
    for b in basis:
        sp |= {s ^ b for s in sp}
    return frozenset(sp), len(basis)


def invariant_subspaces(grp):
    """All G-invariant F2-subspaces of F2^7, generated bottom-up."""
    subs = {}
    seeds = []
    for m in range(1, 128):
        orb = {vec_apply(g, m) for g in grp}
        sp, d = span(orb)
        subs[sp] = d
        seeds.append(sp)
    # close under sums of cyclic submodules
    changed = True
    cur = list(subs.keys())
    while changed:
        changed = False
        for a in list(cur):
            for b in seeds:
                sp, d = span(list(a) + list(b))
                if sp not in subs:
                    subs[sp] = d
                    cur.append(sp)
                    changed = True
    subs[frozenset({0})] = 0
    return subs


# ---------- P4/P5 : cocycle stabiliser ----------

def rotations(t):
    a, b, c = t
    return {(a, b, c), (b, c, a), (c, a, b)}


def preserves_cocycle(g):
    allowed = set()
    for t in COCYCLE:
        allowed |= rotations(t)
    for (a, b, c) in COCYCLE:
        if (apply(g, a), apply(g, b), apply(g, c)) not in allowed:
            return False
    return True


def orbits(grp, dom):
    seen, out = set(), []
    for p in dom:
        if p in seen:
            continue
        o = {apply(g, p) for g in grp}
        o = frozenset(o & set(dom))
        out.append(sorted(o))
        seen |= o
    return sorted(out, key=lambda s: (len(s), s))


# ---------- P6 : S^0 blindness, brute force ----------

def s0_probes_separating(grp, orbit):
    """Count F2-valued labelings of X that are grp-equivariant (grp-invariant)
    and NOT constant on `orbit`."""
    n = 0
    orbit = list(orbit)
    for mask in range(128):
        inv = all(vec_apply(g, mask) == mask for g in grp)
        if not inv:
            continue
        vals = {(mask >> (v - 1)) & 1 for v in orbit}
        if len(vals) > 1:
            n += 1
    return n


# ---------- run ----------

def main():
    print("=" * 72)
    print("fano_primitivity_vs_submodules.py -- set layer vs module layer")
    print("=" * 72)

    print("\n[P1] |GL(3,2)| =", len(G), "  expected 168 ->",
          "PASS" if len(G) == 168 else "FAIL")
    t2 = check_2_transitive(G)
    print("     2-transitive on 7 points ->", "PASS" if t2 else "FAIL")

    bs = block_systems(G)
    print("\n[P2] nontrivial block systems found:", len(bs))
    for b in sorted(bs, key=sorted):
        print("       ", sorted(b))
    print("     primitive ->", "PASS" if len(bs) == 0 else "FAIL")

    subs = invariant_subspaces(G)
    dims = sorted(subs.values())
    print("\n[P3] G-invariant subspaces of F2^7: dims =", dims)
    proper = [d for d in dims if 0 < d < 7]
    print("     nontrivial proper invariant subspace ->",
          "PASS" if proper else "FAIL (claim dies)")
    for sp, d in sorted(subs.items(), key=lambda kv: kv[1]):
        if 0 < d < 7:
            vs = sorted(sp)
            wts = sorted({bin(v).count('1') for v in vs if v})
            print("        dim %d  size %d  nonzero weights %s" % (d, len(vs), wts))

    C = [g for g in G if preserves_cocycle(g)]
    print("\n[P4] cocycle stabiliser |C| =", len(C))
    oc = orbits(C, POINTS)
    print("     orbits on 7 points:", oc)
    print("     proper subgroup ->", "PASS" if 0 < len(C) < 168 else "FAIL")
    print("     transitive on X ->", "PASS" if oc == [POINTS] else "FAIL")
    bsC = block_systems(C) if oc == [POINTS] else set()
    print("     nontrivial block systems of C:", [sorted(b) for b in bsC])

    LINF = {2, 4, 6}
    D = [g for g in C if {apply(g, v) for v in LINF} == LINF]
    AFF = [1, 3, 5, 7]
    print("\n[P5] stabiliser of L_inf={2,4,6} inside C: |D| =", len(D))
    od = orbits(D, AFF)
    print("     orbits on affine points", AFF, ":", od)
    ok5 = od == [[1], [3, 5, 7]]
    print("     expected [[1],[3,5,7]] ->", "PASS" if ok5 else "FAIL")

    trip = [3, 5, 7]
    nsep = s0_probes_separating(D, trip)
    print("\n[P6] D-invariant F2 labelings of X that separate", trip, ":", nsep)
    print("     S^0-blind on the triplet ->", "PASS" if nsep == 0 else "FAIL")
    # control arm: an odd-order-free comparison -- separate a 2-element orbit
    print("     [positive control] same test on the singleton+triplet split,")
    print("       i.e. labelings separating 1 from 3:",
          s0_probes_separating(D, [1, 3]),
          "(expected > 0; if 0, the probe machinery itself is dead)")

    print("\n" + "=" * 72)
    print("READING (scope: this object only)")
    print("  set layer   : primitive => zero block systems => indecomposable")
    print("  module layer: invariant subspaces exist       => decomposable")
    print("  => 'subsystem' is a function of the probe's value domain,")
    print("     not an intrinsic property of the object.")
    print("=" * 72)


if __name__ == "__main__":
    main()
