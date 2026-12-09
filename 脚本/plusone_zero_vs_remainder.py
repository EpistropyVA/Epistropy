# -*- coding: utf-8 -*-
"""
plusone_zero_vs_remainder.py

Two readings of the "+1" in 8 = 7+1 are on the books:

  remainder  -- what could not be paired off; the leftover after 2^k cancels
  zero       -- the origin; the element that makes the set a subspace,
                hence a group, hence invertible

The claim under test: these are not two +1's. The remainder reading is the
zero reading with the source not identified -- one blind, one grounded.

Sharpened to something that can fail: both readings pick out an element that
the whole group fixes. So test whether "fixed by all of G" determines the
element uniquely, and whether that element is the additive zero.

PRE-REGISTERED:
  A. G = GL(3,F2) acting on F2^3 has exactly ONE singleton orbit, and it is
     the additive zero.  =>  8 = 7 + 1 with the +1 identified, not merely
     counted. Blind and grounded agree here.
  B. G acting on the 128 probe configurations F2^7 has exactly TWO singleton
     orbits: weight 0 and weight 7. => the remainder reading returns TWO
     candidates where the zero reading returns one. THIS IS WHERE THE TWO
     READINGS COME APART.
  C. R2 (every line sums to 0) and R3 (every line sums to 1) both have 8
     elements and are both G-invariant. Each contains exactly one G-fixed
     configuration: R2 contains weight-0, R3 contains weight-7.
     Counting cannot tell them apart -- this is the FAIL arm already on
     record in S0-chain 1b.21. The zero element can: R2 is a subspace,
     R3 is not.
  If B returns one singleton, or C's two sets differ in size, the reading
  is wrong and the whole identification should be dropped.
"""

from itertools import product


# ---------------------------------------------------------------- GL(3,F2)

def mat_vec(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


def mat_mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


def build_group():
    G = []
    for bits in product([0, 1], repeat=9):
        M = (bits[0:3], bits[3:6], bits[6:9])
        # invertible over F2 <=> the 3 rows span F2^3
        span = {(0, 0, 0)}
        for c in product([0, 1], repeat=3):
            v = tuple(sum(c[i] * M[i][j] for i in range(3)) % 2 for j in range(3))
            span.add(v)
        if len(span) == 8:
            G.append(M)
    return G


VECS = [v for v in product([0, 1], repeat=3)]
PTS = [v for v in VECS if any(v)]          # the 7 Fano points
PIDX = {p: i for i, p in enumerate(PTS)}


def lines():
    out = set()
    for i, a in enumerate(PTS):
        for b in PTS[i + 1:]:
            c = tuple((a[k] + b[k]) % 2 for k in range(3))
            out.add(tuple(sorted([PIDX[a], PIDX[b], PIDX[c]])))
    return sorted(out)


LINES = lines()


# ---------------------------------------------------------------- orbits

def orbits(elements, act, G):
    seen, out = set(), []
    for e in elements:
        if e in seen:
            continue
        orb = {act(g, e) for g in G}
        seen |= orb
        out.append(sorted(orb))
    return out


def act_vec(g, v):
    return mat_vec(g, v)


def act_cfg(g, cfg):
    """g permutes the 7 points; a configuration is a tuple of 7 bits"""
    out = [0] * 7
    for i, p in enumerate(PTS):
        out[PIDX[mat_vec(g, p)]] = cfg[i]
    return tuple(out)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    G = build_group()
    print("Pre-registration is in the module docstring.")
    print("")
    print("|GL(3,F2)| = %d   (expected 168)" % len(G))
    print("Fano lines  = %d   (expected 7)" % len(LINES))

    print("")
    print("=" * 74)
    print("  A.  action on F2^3  --  the 8 = 7 + 1 interface")
    print("=" * 74)
    ob = orbits(VECS, act_vec, G)
    singles = [o for o in ob if len(o) == 1]
    print("  orbits           : %s" % [len(o) for o in ob])
    print("  singleton orbits : %d  ->  %s" % (len(singles), [o[0] for o in singles]))
    zero = (0, 0, 0)
    print("  the singleton IS the additive zero : %s"
          % (len(singles) == 1 and singles[0][0] == zero))

    print("")
    print("=" * 74)
    print("  B.  action on the 128 probe configurations F2^7")
    print("=" * 74)
    cfgs = [tuple(c) for c in product([0, 1], repeat=7)]
    ob2 = orbits(cfgs, act_cfg, G)
    print("  orbit count      : %d   (S0-chain 1b.21 reports 10)" % len(ob2))
    print("  orbit sizes      : %s" % sorted(len(o) for o in ob2))
    s2 = [o[0] for o in ob2 if len(o) == 1]
    print("  singleton orbits : %d  ->  weights %s" % (len(s2), [sum(c) for c in s2]))
    print("  => the remainder reading returns %d candidate(s);"
          " the zero reading returns 1." % len(s2))

    print("")
    print("=" * 74)
    print("  C.  R2 (lines sum 0)  vs  R3 (lines sum 1)  --  blind vs grounded")
    print("=" * 74)

    def line_sums(cfg, target):
        return all(sum(cfg[i] for i in L) % 2 == target for L in LINES)

    R2 = [c for c in cfgs if line_sums(c, 0)]
    R3 = [c for c in cfgs if line_sums(c, 1)]

    def report(name, R):
        inv = all(act_cfg(g, c) in set(R) for g in G for c in R)
        haszero = tuple([0] * 7) in R
        closed = all(tuple((a[i] + b[i]) % 2 for i in range(7)) in set(R)
                     for a in R for b in R)
        fixed = [c for c in R if all(act_cfg(g, c) == c for g in G)]
        print("  %-4s size=%d  G-invariant=%-5s  has zero=%-5s  closed under + =%-5s"
              % (name, len(R), inv, haszero, closed))
        print("       G-fixed element(s): %s   weight %s"
              % (len(fixed), [sum(c) for c in fixed]))
        return len(R), haszero, closed, [sum(c) for c in fixed]

    r2 = report("R2", R2)
    r3 = report("R3", R3)

    print("")
    print("=" * 74)
    print("VERDICT")
    print("=" * 74)
    blind_same = (r2[0] == r3[0])
    ground_diff = (r2[1] != r3[1]) or (r2[2] != r3[2])
    print("  counting alone separates R2 from R3 : %s" % (not blind_same))
    print("  zero/closure separates them         : %s" % ground_diff)
    if blind_same and ground_diff and len(s2) == 2 and len(singles) == 1:
        print("")
        print("  => CONFIRMED as stated. At the interface (A) the two readings")
        print("     coincide: the leftover IS the zero. One level up (B) the")
        print("     remainder reading returns two fixed points and can no longer")
        print("     name which is the origin; (C) shows the two sets it cannot")
        print("     separate. Remainder = zero with the source unidentified.")
    else:
        print("")
        print("  => NOT as stated. Do not carry the identification forward.")
