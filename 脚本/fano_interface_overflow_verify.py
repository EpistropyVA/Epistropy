# -*- coding: utf-8 -*-
"""
fano_interface_overflow_verify.py

Runs the verification list raised while reading S0-chaining 1b.21 and W2 4.5.
Everything is Burnside enumeration over the real group; nothing is estimated.

Objects:
    G = GL(3,2) = PGL(3,2) = Aut(PG(2,F_2)), order 168, acting on the 7 nonzero
    vectors of F_2^3.  A "probe configuration" assigns one symbol from an
    alphabet of size m to each of the 7 points.  1b.21 uses m = 2 and reports
    10 orbits, interface grid 8, "overflow 3.68 bit".

Open items this script measures:

  A. Reproduce 1b.21's numbers from the actual group (not from the document).

  B. 1b.21 states: "the model is an assumption -- one independent binary probe
     per point; changing the probe model changes the orbit count 10 and every
     bit reading with it."  Measure HOW it changes: sweep the alphabet size m
     and read the overflow bit  7*log2(m) - log2(orbits).

  C. Two documents describe "two Fano copies" differently and have never been
     read against each other:
        W2 4.5   : "this Fano's e7 is the neighbouring Fano's reference origin"
                   -> the copies SHARE a point, 13 points total
        1b.21    : "two Fanos on 14 points" -> copies are DISJOINT
     Measure both, plus the interchangeable variant, and report whether the
     two readings agree.  If they agree the interface gap is cosmetic; if they
     disagree the gap is load-bearing.

  D. The two quantities both called "overflow" in 1b.21:
        count-overflow = orbits - grid
        bit-overflow   = (probe bits) - log2(orbits)
     Check whether they can disagree in sign of change.

  E. 48 = 7^2 - 1 was hit while comparing sieves; the framework has zero
     mentions of it (probed: "7^2-1", "49-1", "F_49", "GF(49)").  The relevant
     general question is whether |point group of Z^n| = 2^n * n! coincides with
     (2^n - 1)^2 - 1 for structural reasons or only at n = 3.  Enumerate.

Pre-registered predictions (entered before running; FAIL reported verbatim):
  P1  Burnside on m=2 reproduces exactly 10 orbits.
  P2  as m grows, bit-overflow converges to log2(168) = 7.3923.
  P3  2^n * n! == (2^n - 1)^2 - 1 holds for n = 3 and for NO other n in 1..12.
  P4  glued (13-point) and disjoint (14-point) two-Fano models give different
      orbit counts and different overflow -- i.e. the doc gap is load-bearing.
  P5  the multiset shortcut C(k+9,k) equals the true Burnside count for the
      interchangeable k-copy model.
  P6  count-overflow and bit-overflow disagree in direction between k=1 and k=2
      (count vanishes, bits grow) for the interchangeable model.

At least one of these is expected to fail.  No prediction is adjusted after
seeing output.
"""

from itertools import product
from math import log2, comb, factorial
from fractions import Fraction

OUT = []


def emit(s=""):
    OUT.append(str(s))
    print(s)


# ---------------------------------------------------------------- build G
def build_gl32():
    """GL(3,2) as permutations of the 7 nonzero vectors of F_2^3.

    Points are indexed 1..7 by their binary value (b2 b1 b0)."""
    pts = list(range(1, 8))

    def apply(M, v):
        # v as bits (v>>0 &1, v>>1 &1, v>>2 &1) ; M rows as 3-bit ints
        out = 0
        for r in range(3):
            bit = bin(M[r] & v).count("1") & 1
            out |= bit << r
        return out

    perms = set()
    for M in product(range(8), repeat=3):
        img = [apply(M, v) for v in pts]
        if 0 in img:
            continue
        if len(set(img)) != 7:
            continue
        perms.add(tuple(img))
    return pts, sorted(perms)


PTS, G = build_gl32()


def cycles(perm, base):
    """number of cycles of a permutation given as image-tuple over `base`."""
    idx = {p: i for i, p in enumerate(base)}
    seen = [False] * len(base)
    c = 0
    for i in range(len(base)):
        if not seen[i]:
            c += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = idx[perm[j]]
    return c


CYC7 = [cycles(g, PTS) for g in G]

emit("=" * 74)
emit("0. group construction")
emit("=" * 74)
emit("  |GL(3,2)| enumerated = %d   (expected 168: %s)" % (len(G), len(G) == 168))
from collections import Counter
emit("  cycle-count distribution on the 7 points: %s" % dict(sorted(Counter(CYC7).items())))
emit("  log2|G| = %.6f" % log2(len(G)))

# ---------------------------------------------------------------- A
emit("")
emit("=" * 74)
emit("A. reproduce 1b.21 from the group itself (P1)")
emit("=" * 74)


def burnside(cyc_list, m, order):
    tot = sum(m ** c for c in cyc_list)
    assert tot % order == 0, "Burnside sum not divisible -- group/action mismatch"
    return tot // order


orb_m2 = burnside(CYC7, 2, len(G))
emit("  orbits of GL(3,2) on F_2^7 = %d" % orb_m2)
emit("  P1 (== 10): %s" % ("HELD" if orb_m2 == 10 else "FAILED"))
emit("")
emit("  interface grid (7 points + origin)      = 8   = 3 bit")
emit("  effective capacity  log2(orbits)        = %.6f bit" % log2(orb_m2))
emit("  probe bits                              = 7")
emit("  bit-overflow  7 - log2(orbits)          = %.6f bit" % (7 - log2(orb_m2)))
emit("  count-overflow  orbits - grid           = %d" % (orb_m2 - 8))
emit("  Fano's own contribution log2(orbits/8)  = %.6f bit" % log2(orb_m2 / 8))

# ---------------------------------------------------------------- B
emit("")
emit("=" * 74)
emit("B. changing the probe alphabet (P2) -- 1b.21 says this changes everything")
emit("=" * 74)
emit("    m = alphabet size per point (m=2 is the document's binary model)")
emit("")
emit("     m | orbits        | 7*log2(m) | log2(orbits) | bit-overflow | vs log2|G|")
emit("  -----+---------------+-----------+--------------+--------------+-----------")
lim = log2(len(G))
for m in [2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 128, 1024, 10 ** 4, 10 ** 6]:
    o = burnside(CYC7, m, len(G))
    probe = 7 * log2(m)
    ov = probe - log2(o)
    emit("  %6d | %13s | %9.4f | %12.4f | %12.6f | %+.6f"
         % (m, (str(o) if o < 10 ** 12 else "%.4e" % o), probe, log2(o), ov, ov - lim))
emit("")
emit("  P2: bit-overflow -> log2(168) = %.6f ?" % lim)
o_big = burnside(CYC7, 10 ** 6, len(G))
ov_big = 7 * log2(10 ** 6) - log2(o_big)
emit("      at m=10^6 : %.6f   |gap| = %.2e  ->  %s"
     % (ov_big, abs(ov_big - lim), "HELD" if abs(ov_big - lim) < 1e-4 else "FAILED"))
emit("")
emit("  reading: with a binary probe the overflow is 3.678 bit; refining the probe")
emit("           RAISES the overflow, converging to log2|G| = 7.392 bit.  the limit")
emit("           is the group's own size -- the labelling washed out by PGL(3,2).")
emit("           the binary model UNDER-reports the overflow by 3.71 bit because at")
emit("           m=2 many group elements still fix a configuration.")

# ---------------------------------------------------------------- C
emit("")
emit("=" * 74)
emit("C. two Fano copies: glued (W2 4.5) vs disjoint (1b.21)  (P4)")
emit("=" * 74)

# point stabiliser of e7 = 7 = (111)
STAB = [g for g in G if g[6] == 7]
emit("  Stab_G(e7) order = %d   (expected 168/7 = 24: %s)"
     % (len(STAB), len(STAB) == 24))

# glued model: 13 points = 6 free of copy A + shared e7 + 6 free of copy B
# group Stab x Stab acting coordinatewise; the shared point is fixed by both.
free = [p for p in PTS if p != 7]


def glued_cycles():
    """cycle counts on 13 coordinates for Stab x Stab."""
    idxfree = {p: i for i, p in enumerate(free)}
    res = []
    for ga in STAB:
        ca = cycles(tuple(ga[p - 1] for p in free), free)
        for gb in STAB:
            cb = cycles(tuple(gb[p - 1] for p in free), free)
            res.append(ca + cb + 1)   # +1 for the shared fixed point
    return res


CYC_GLUED = glued_cycles()

# disjoint model: 14 points, group G x G
CYC_DISJ = [ca + cb for ca in CYC7 for cb in CYC7]

# disjoint + interchangeable: (G x G) : S_2
def cyc_swap_part(m):
    """Burnside term for the elements that swap the two copies.

    An element (g,h)*swap sends (x,y) -> (h.y, g.x); its square is (gh, hg).
    Fixed configurations correspond to orbits of gh on 7 points -> m^{c(gh)}.
    Number of such elements = |G|^2."""
    tot = 0
    for ga in G:
        for gb in G:
            comp = tuple(ga[gb[p - 1] - 1] for p in PTS)
            tot += m ** cycles(comp, PTS)
    return tot


emit("")
emit("   m | glued 13pt orbits | disjoint 14pt orbits | disj+swap orbits")
emit("  ---+-------------------+----------------------+------------------")
for m in [2, 3, 4]:
    og = burnside(CYC_GLUED, m, len(STAB) ** 2)
    od = burnside(CYC_DISJ, m, len(G) ** 2)
    tot = sum(m ** c for c in CYC_DISJ) + cyc_swap_part(m)
    assert tot % (2 * len(G) ** 2) == 0
    osw = tot // (2 * len(G) ** 2)
    emit("  %2d | %17d | %20d | %16d" % (m, og, od, osw))

og2 = burnside(CYC_GLUED, 2, len(STAB) ** 2)
od2 = burnside(CYC_DISJ, 2, len(G) ** 2)
tot2 = sum(2 ** c for c in CYC_DISJ) + cyc_swap_part(2)
osw2 = tot2 // (2 * len(G) ** 2)

emit("")
emit("  at m = 2:")
emit("    glued    : 13 probe bits, %d orbits, bit-overflow = %.6f"
     % (og2, 13 - log2(og2)))
emit("    disjoint : 14 probe bits, %d orbits, bit-overflow = %.6f"
     % (od2, 14 - log2(od2)))
emit("    disj+swap: 14 probe bits, %d orbits, bit-overflow = %.6f"
     % (osw2, 14 - log2(osw2)))
emit("")
emit("  P4 (glued and disjoint differ): %s"
     % ("HELD" if og2 != od2 else "FAILED -- readings agree, gap is cosmetic"))
emit("  P5 (multiset shortcut C(11,2)=%d == swap-model orbits %d): %s"
     % (comb(11, 2), osw2, "HELD" if comb(11, 2) == osw2 else "FAILED"))

# ---------------------------------------------------------------- D
emit("")
emit("=" * 74)
emit("D. the two 'overflow' quantities (P6)")
emit("=" * 74)
emit("   k | model            | probes | orbits | grid 8^k | count-ovf | bit-ovf")
emit("  ---+------------------+--------+--------+----------+-----------+---------")
emit("   1 | single Fano      | %6d | %6d | %8d | %+9d | %7.4f"
     % (7, orb_m2, 8, orb_m2 - 8, 7 - log2(orb_m2)))
emit("   2 | disjoint         | %6d | %6d | %8d | %+9d | %7.4f"
     % (14, od2, 64, od2 - 64, 14 - log2(od2)))
emit("   2 | disjoint+swap    | %6d | %6d | %8d | %+9d | %7.4f"
     % (14, osw2, 64, osw2 - 64, 14 - log2(osw2)))
emit("   2 | glued (13 pt)    | %6d | %6d | %8d | %+9d | %7.4f"
     % (13, og2, 32, og2 - 32, 13 - log2(og2)))
emit("")
p6 = (orb_m2 - 8 > 0) and (osw2 - 64 < 0) and (14 - log2(osw2) > 7 - log2(orb_m2))
emit("  P6 (count-overflow flips sign while bit-overflow grows): %s"
     % ("HELD" if p6 else "FAILED"))
emit("  => 'overflow' names two quantities that move in opposite directions.")

# ---------------------------------------------------------------- E
emit("")
emit("=" * 74)
emit("E. is 48 = 7^2 - 1 structural or a low-dimension coincidence?  (P3)")
emit("=" * 74)
emit("  |point group of Z^n| = 2^n * n!   (signed permutation matrices)")
emit("  |PG(n-1,F_2)| points = 2^n - 1")
emit("")
emit("   n | 2^n * n! | 2^n - 1 | (2^n-1)^2 - 1 | equal?")
emit("  ---+----------+---------+---------------+-------")
hits = []
for n in range(1, 13):
    a = 2 ** n * factorial(n)
    b = 2 ** n - 1
    c = b * b - 1
    eq = (a == c)
    if eq:
        hits.append(n)
    emit("  %2d | %8d | %7d | %13d | %s" % (n, a, b, c, "YES" if eq else "no"))
emit("")
emit("  equalities at n = %s" % hits)
emit("  P3 (holds at n=3 and nowhere else in 1..12): %s"
     % ("HELD" if hits == [3] else "FAILED -- also at %s" % [h for h in hits if h != 3]))
emit("")
emit("  algebra: (2^n-1)^2 - 1 = 2^(n+1) * (2^(n-1) - 1)")
emit("           2^n * n!      = 2^n * n!")
emit("           equal  <=>  n! = 2*(2^(n-1) - 1)")
emit("   n | n!     | 2*(2^(n-1)-1)")
emit("  ---+--------+--------------")
for n in range(1, 9):
    emit("  %2d | %6d | %12d" % (n, factorial(n), 2 * (2 ** (n - 1) - 1)))

# ---------------------------------------------------------------- summary
emit("")
emit("=" * 74)
emit("PRE-REGISTERED VERDICTS")
emit("=" * 74)
emit("  P1 Burnside m=2 gives 10                    : %s" % ("HELD" if orb_m2 == 10 else "FAILED"))
emit("  P2 bit-overflow -> log2|G| = 7.3923         : %s"
     % ("HELD" if abs(ov_big - lim) < 1e-4 else "FAILED"))
emit("  P3 2^n n! == (2^n-1)^2-1 only at n=3        : %s"
     % ("HELD" if hits == [3] else "FAILED (hits=%s)" % hits))
emit("  P4 glued != disjoint                        : %s" % ("HELD" if og2 != od2 else "FAILED"))
emit("  P5 multiset shortcut == true Burnside       : %s"
     % ("HELD" if comb(11, 2) == osw2 else "FAILED"))
emit("  P6 the two overflows move oppositely        : %s" % ("HELD" if p6 else "FAILED"))
emit("")
emit("  scope: exact enumeration over the stated finite ranges; no asymptotic")
emit("  claim beyond the swept values.")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
