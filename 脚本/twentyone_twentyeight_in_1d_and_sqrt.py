# -*- coding: utf-8 -*-
"""
twentyone_twentyeight_in_1d_and_sqrt.py

Follow-up to flag_antiflag_torsion_and_i.py.

Q1  What are 21 (flags) and 28 (anti-flags) in 1D, i.e. as pair/edge data
    rather than as point-line data? Candidate readings under test:
      21 = C(7,2) = edges of K_7 on the imaginary units
      28 = C(8,2) = edges of K_8 once the origin / real unit is included
    The second is only structure if it is EQUIVARIANT. GL(3,2) is transitive
    on the 28 anti-flags; if it is not transitive on the 28 pairs-from-8 then
    the numerical match is a look-alike and must be reported as one.

Q2  The two i's. The holonomy i lives in 1D cohomology; the signed-extension
    i lives over 3x3 matrices. Descending needs a square root. Does that cost
    the cross-layer constant sqrt(2), or is it free at the involution point
    via the coincidence solution of X^2 = X and sqrt(1) = 1?
    Corpus on file:
      S0-series sec 1b.14 : idempotent x^2 = x is the fourth TAUTOLOGICAL
        probe, ZERO discriminating power (0 and 1 both satisfy it); all the
        power sits in the invertible half.
      S0-series sec 1b.15 : the only idempotent unit in any ring is 1.
      S0-series L72 : the i direction is the minimal store for a return that
        survives; -1 has no square root in R; 1D cannot hold it, so 2D is
        forced. S^0 = that hole's pi_0 in 1D, Z = the same hole's pi_1 in 2D.
      constants doc : i is algebraic, one orthogonal rotation, does NOT cross
        the finite/infinite boundary; sqrt(2) DOES (measuring a continuous
        diagonal with a discrete unit edge).
      S0-series L1408 : a square root in the multiplicative layer is a
        halving in the additive layer -- flagged shape-only, not load-bearing.
      S0-series sec 1b.9 + v473 correction : the integral Bockstein beta~ is
        NOT Sq^1; Sq^1 = r . beta~, and x cup x = Sq^1 for deg x = 1.

Scope: PG(2,F_2), labels 1..7 = nonzero F_2^3, index = a + 2b + 4c; the cube
is {0,1}^3 in R^3 under the same identification.
"""
import io
import sys
from itertools import combinations, permutations

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


PTS = list(range(1, 8))
VEC = list(range(8))
LINES = sorted({tuple(sorted((a, b, a ^ b)))
                for a, b in combinations(PTS, 2) if a ^ b != 0})


def gl32():
    res = []
    for B in permutations(PTS, 3):
        a, b, c = B
        if a ^ b == c:
            continue
        g = [0] * 8
        for m in VEC:
            v = 0
            if m & 1:
                v ^= a
            if m & 2:
                v ^= b
            if m & 4:
                v ^= c
            g[m] = v
        if sorted(g[1:]) == PTS:
            res.append(tuple(g))
    return res


G = gl32()
IDT = tuple(VEC)
FLAGS = [(p, L) for p in PTS for L in LINES if p in L]
ANTI = [(p, L) for p in PTS for L in LINES if p not in L]


def orbit_sizes(objs, act):
    seen, sizes = set(), []
    for o in objs:
        if o in seen:
            continue
        orb = {act(g, o) for g in G}
        seen |= orb
        sizes.append(len(orb))
    return sorted(sizes)


say("=" * 76)
say("twentyone_twentyeight_in_1d_and_sqrt.py")
say("=" * 76)

# ================================================================== Q1
say("")
say("Q1  21 AND 28 AS 1D DATA")
say("")
say("[1a] 21 = flags = edges of K_7, and the map is canonical")
say("     A flag (p, L) has p in L, so L minus p is an unordered PAIR of")
say("     points. Conversely a pair {a,b} spans the line {a, b, a xor b} and")
say("     names the point a xor b. Test that this is a bijection:")
fwd = {}
for (p, L) in FLAGS:
    fwd[(p, L)] = tuple(sorted(q for q in L if q != p))
pairs7 = [tuple(sorted(c)) for c in combinations(PTS, 2)]
say("     flags %d   unordered pairs of distinct points %d"
    % (len(FLAGS), len(pairs7)))
say("     map is injective : %s" % (len(set(fwd.values())) == len(FLAGS)))
say("     map is onto       : %s" % (set(fwd.values()) == set(pairs7)))
say("     inverse recovers the point (a xor b == p) : %s"
    % all(a ^ b == p for (p, L), (a, b) in fwd.items()))
say("     -> a FLAG IS AN EDGE. Its 0-level point is the edge's F_2 sum,")
say("        i.e. the edge's own closure. Nothing 2D is needed to state it.")

say("")
say("[1b] is 28 = C(8,2), i.e. edges of K_8 with the origin included?")
say("     Numerically yes. Structurally only if GL(3,2) acts the same way")
say("     on both. GL(3,2) is transitive on the 28 anti-flags; check the")
say("     28 unordered pairs from the 8 vectors:")
pairs8 = [tuple(sorted(c)) for c in combinations(VEC, 2)]
say("     |pairs from 8| = %d" % len(pairs8))
o8 = orbit_sizes(pairs8, lambda g, o: tuple(sorted((g[o[0]], g[o[1]]))))
oa = orbit_sizes(ANTI, lambda g, o: (g[o[0]],
                                     tuple(sorted(g[q] for q in o[1]))))
say("     GL(3,2) orbit sizes on pairs-from-8 : %s" % o8)
say("     GL(3,2) orbit sizes on anti-flags   : %s" % oa)
say("     -> the pair set splits 7 + 21 (pairs containing the origin, and")
say("        pairs of two nonzero vectors) while the anti-flags form ONE")
say("        orbit of 28. No equivariant bijection can exist.")
say("     VERDICT: 28 = C(8,2) is a LOOK-ALIKE, not a structure. Do not use")
say("        it. The 21 inside it is the real one -- it is exactly the flag")
say("        set again, and the leftover 7 are the pairs {0, e_k}, i.e. the")
say("        real unit paired with each imaginary unit.")

say("")
say("[1c] what 28 IS, canonically: 7 lines x 4 affine points")
say("     An anti-flag is (a line, a point off it) = (a line at infinity, an")
say("     origin for the remaining affine plane AG(2,2)). 7 x 4 = 28.")
say("     In octonion terms: a quaternion subalgebra H = span(1, L) together")
say("     with a unit OUTSIDE it, i.e. a pointed Cayley-Dickson splitting")
say("     O = H + H e_p. So 28 = the number of pointed CD splittings.")
cnt = 0
for L in LINES:
    aff = [p for p in PTS if p not in L]
    cnt += len(aff)
say("     recount 7 x 4 = %d : %s" % (cnt, cnt == 28))
say("     and 21 = 7 lines x 3 points ON the line = (H, a unit INSIDE H).")
say("     -> per quaternion subalgebra the 7 imaginary units split 3 + 4:")
say("        3 inside H, 4 outside. THAT is the incidence 7 = 3 + 4.")

say("")
say("[1d] warning: sec 11's 7 = 4+3 is the SAME PARTITION on the doc table")
say("     Sec 11 derives 7 = 4+3 from the cocycle (line-positive set) and")
say("     says it equals the first F_2 coordinate. But 'first coordinate = 0'")
say("     IS the line (2,4,6). So the split is available from incidence alone")
say("     -- no cocycle needed -- and the cocycle reading of it dies on")
say("     repair (measured earlier: 7+0 or 0+7, never 4+3) while the")
say("     incidence reading survives trivially.")
say("     line (2,4,6) as a set        : %s" % (set([2, 4, 6]),))
say("     first-coordinate-zero points : %s"
    % {p for p in PTS if p & 1 == 0})
say("     same partition : %s" % ({2, 4, 6} == {p for p in PTS if p & 1 == 0}))
say("     -> sec 11 credits the cocycle with a split that incidence gives")
say("        for free. Same-source: the two are not two witnesses.")

say("")
say("[1e] the 3D reading of the same two numbers (cube {0,1}^3)")
by_d = {}
for (u, v) in pairs8:
    by_d.setdefault(bin(u ^ v).count("1"), []).append((u, v))
for d in sorted(by_d):
    nm = {1: "cube edges", 2: "face diagonals", 3: "body diagonals"}[d]
    say("     Hamming distance %d : %2d pairs   (%s)" % (d, len(by_d[d]), nm))
say("     total %d = 12 + 12 + 4" % len(pairs8))
say("     removing the origin removes the 7 pairs through it, leaving %d"
    % (len(pairs8) - 7))
say("     -> 3D: 28 = every vertex pair of the cube; 21 = the same after the")
say("        origin is deleted (W^2 sec 4.1 deletes exactly that vertex).")
say("     -> so 28 and 21 differ by the REAL UNIT in every reading: 1D as")
say("        the 7 pairs {0, e_k}, 3D as the 7 pairs through the origin.")
say("        This is the corpus line 'the real unit is not in the span of")
say("        the 7 imaginary units, it is cast out by closure'.")

say("")
say("[1f] the ratio 3/4 -- registered, NOT welded")
say("     21/28 = 3/4 because 21 = 7*3 and 28 = 7*4 (lines through a point")
say("     vs lines missing it). W^2 sec 3.4 also reports 3/4 as")
say("     star-angle-sum / circle-holonomy = |T_even| / |T_odd|.")
TE, TO = [3, 5, 6], [1, 2, 4, 7]
st7 = [L for L in LINES if 7 in L]
say("     star(e_7) = %s" % st7)
say("     each star line meets T_even = %s in exactly one point : %s"
    % (TE, [sorted(set(L) & set(TE)) for L in st7]))
say("     -> the correspondence is real but FRAME-DEPENDENT (T_even/T_odd is")
say("        defined by the R^3 embedding). The 3/4 of 21/28 is pure")
say("        incidence and frame-free. Same number, two objects. Do not")
say("        cite one as evidence for the other.")

# ================================================================== Q2
say("")
say("=" * 76)
say("Q2  THE SQUARE ROOT: sqrt(2), OR X^2 = X ?")
say("")
say("[2a] X^2 = X inside a group has only the trivial solution")
say("     If X^2 = X and X is invertible then X = 1. So in GL(3,2), in the")
say("     signed extension, and in any holonomy group, the idempotent")
say("     equation picks out the identity and nothing else.")
idem = [g for g in G if tuple(g[g[m]] for m in VEC) == g]
say("     elements of GL(3,2) with g^2 = g : %d  %s"
    % (len(idem), "identity only" if idem == [IDT] else "OTHER"))
say("     -> this matches sec 1b.14 verbatim: idempotence is the fourth")
say("        TAUTOLOGICAL probe, zero discriminating power, all the power in")
say("        the invertible half; and sec 1b.15, the only idempotent unit is")
say("        1. So sqrt(1) = 1 is TRUE but carries no information.")
say("     VERDICT on the conjecture: the coincidence solution exists but")
say("        cannot do the descent -- a zero-discrimination probe cannot")
say("        distinguish the closed case from the open one. The equation")
say("        that does the work is X^2 = epsilon (order 4), not X^2 = X.")

say("")
say("[2b] but sqrt(2) does not appear either, and for a sharper reason")
say("     char 2: the squaring map on F_2 is the Frobenius, x -> x^2 = x,")
say("     a BIJECTION. Every scalar has a unique square root and sqrt(1)=1.")
say("     There is no metric on F_2^3, hence no diagonal, hence no sqrt(2).")
say("     The corpus places sqrt(2) as a genuine cross-layer obstruction")
say("     (a continuous diagonal measured by a discrete unit edge) and i as")
say("     algebraic, one orthogonal rotation, NOT crossing that boundary.")
say("     scalars of F_2 and their squares : %s" % {x: x * x % 2 for x in (0, 1)})
say("     -> the 2D -> 1D descent here is not metric. Nothing is measured,")
say("        so nothing irrational is incurred.")

say("")
say("[2c] what the descent actually costs: the squaring map on the group")
sq = {}
for g in G:
    s = tuple(g[g[m]] for m in VEC)
    sq.setdefault(s, []).append(g)


def order(g):
    n, x = 1, g
    while x != IDT:
        x = tuple(g[x[m]] for m in VEC)
        n += 1
    return n


ords = {g: order(g) for g in G}
say("     |image of g -> g^2| = %d out of 168" % len(sq))
prof = {}
for s, roots in sq.items():
    prof.setdefault((ords[s], len(roots)), 0)
    prof[(ords[s], len(roots))] += 1
say("     (order of the square, number of square roots) -> how many targets:")
for k in sorted(prof):
    say("       order %-2d with %-3d square roots : %d targets" % (k[0], k[1], prof[k]))
say("     -> involutions ARE squares: each has 2 square roots, both of order")
say("        4. So on the 2-torsion side the square root never leaves the")
say("        group. The only place squaring is many-to-one is over the")
say("        identity, whose fibre is 1 + 21 = 22 (itself plus every")
say("        involution).")
say("     -> orders 3 and 7 are odd, so squaring is a bijection on them:")
say("        their square roots are free too, but they are just powers, not")
say("        an i. Free is not the same as informative.")

say("")
say("[2d] the named bridge candidate")
say("     Lifting a Z/2 datum to a Z/4 datum is exactly asking for an i,")
say("     since Z/4 = <i> and i^2 = the Z/2 generator = epsilon. The")
say("     obstruction to that lift is the mod-2 Bockstein of")
say("     0 -> Z/2 -> Z/4 -> Z/2 -> 0, which the corpus records as Sq^1,")
say("     with x cup x = Sq^1 for deg x = 1.")
say("     ==> 'can I take the square root' and 'is Sq^1 zero' are the same")
say("         question, and the cup square IS the squaring.")
say("     ⚠ v473 correction applies: the INTEGRAL Bockstein beta~ from")
say("       0 -> Z -> Z -> Z/2 -> 0 is a different operator. The Z/4 lifting")
say("       obstruction is Sq^1 = r . beta~, not beta~. Citing 'im beta~ =")
say("       2-torsion' here would be the wrong object.")
say("     ⚠ REGISTERED, NOT WELDED: the corpus i is a holonomy of loops in")
say("       W^3 sec 2; the i measured here is an element of a signed")
say("       extension of GL(3,2). Both have order 4 and both square to a")
say("       sign register. No map between them is constructed. i^2 = epsilon")
say("       reading identically on both sides is precisely the kind of")
say("       look-alike that has to be earned, not assumed.")

say("")
say("[3] NOT SETTLED HERE")
say("    - whether the 28 and the 21 are dual in some stronger sense than")
say("      'complementary torsion primes' is still open; this script only")
say("      killed one candidate (C(8,2)).")
say("    - sec 1b.29's 'a square root in the multiplicative layer is a")
say("      halving in the additive layer' is on file as shape-only and is")
say("      not used above.")
say("    - no claim is made about whether the holonomy i and the extension i")
say("      are the same object.")
say("")
say("=" * 76)

with io.open("twentyone_twentyeight_in_1d_and_sqrt_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
