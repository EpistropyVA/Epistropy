# -*- coding: utf-8 -*-
"""
PG(3,2) line relations -- closed forms, with a minimal spot check.

Deliberately NOT an enumeration of GL(4,2) (20160 elements). Every count here
has a closed form; the script's job is to spot-check the closed forms against a
small direct construction (15 points, 35 lines) and stop. Group orders come
from orbit-stabiliser plus the transitivity guaranteed by Witt's theorem, not
from listing group elements.

Closed forms used:
  #k-subspaces of F_q^n      = Gaussian binomial [n choose k]_q
  points of PG(3,q)          = [4,1]_q = q^3+q^2+q+1
  lines  of PG(3,q)          = [4,2]_q = (q^2+1)(q^2+q+1)
  lines through a point      = [3,1]_q = q^2+q+1
  lines meeting a fixed line = q(q+1)^2
  lines skew to a fixed line = q^4
  |GL(4,q)| = prod_{i<4} (q^4 - q^i)
  |Stab(line)| = |GL(4,q)| / #lines          (transitive, Witt)

Klein correspondence (used as a statement, not recomputed): lines of PG(3,q)
correspond to points of the hyperbolic quadric Q+(5,q), with two lines meeting
iff the corresponding points are orthogonal for the associated polar form.
The script checks the point count 35 on both sides, which is the part a
construction can confirm; the correspondence itself is cited, not proved here.

Scope: q = 2 for the construction; the closed forms are printed for several q
so that q = 2 can be seen as a member of a family rather than as the whole
story.

Not covered: the subgroup structure of GL(4,2). The exceptional isomorphism
GL(4,2) = A_8 is the route there and is cited, not verified.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


def gauss(n, k, q):
    """Gaussian binomial [n choose k]_q -- number of k-subspaces of F_q^n."""
    num = den = 1
    for i in range(k):
        num *= q ** (n - i) - 1
        den *= q ** (k - i) - 1
    return num // den


def gl_order(n, q):
    r = 1
    for i in range(n):
        r *= q ** n - q ** i
    return r


say("[closed form] PG(3,q) as a family")
say("  %-4s %-8s %-8s %-8s %-10s %-10s %-12s %s"
    % ("q", "points", "lines", "planes", "meet L", "skew L", "|GL(4,q)|", "|Stab(L)|"))
for q in (2, 3, 4, 5):
    pts = gauss(4, 1, q)
    lns = gauss(4, 2, q)
    pln = gauss(4, 3, q)
    meet = q * (q + 1) ** 2
    skew = q ** 4
    g = gl_order(4, q)
    say("  %-4d %-8d %-8d %-8d %-10d %-10d %-12d %d"
        % (q, pts, lns, pln, meet, skew, g, g // lns))
    assert 1 + meet + skew == lns, (q, meet, skew, lns)
say("  identity checked for each q:  1 + q(q+1)^2 + q^4 = (q^2+1)(q^2+q+1)")

# ---------- minimal spot check at q = 2: build 15 points, 35 lines ----------
say()
V4 = [tuple((i >> b) & 1 for b in range(4)) for i in range(16)]
PTS = [v for v in V4 if any(v)]


def addv(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


LINES = sorted({frozenset([a, b, addv(a, b)])
                for a, b in itertools.combinations(PTS, 2)},
               key=lambda L: sorted(L))
say("[spot check] built %d points, %d lines" % (len(PTS), len(LINES)))
say("[spot check] closed form says %d, %d  -> match: %s"
    % (gauss(4, 1, 2), gauss(4, 2, 2),
       len(PTS) == gauss(4, 1, 2) and len(LINES) == gauss(4, 2, 2)))

L0 = LINES[0]
meet = [L for L in LINES if L != L0 and L & L0]
skew = [L for L in LINES if L != L0 and not (L & L0)]
say("[spot check] fixing one line: %d meet, %d skew, +1 itself = %d"
    % (len(meet), len(skew), len(meet) + len(skew) + 1))
say("[spot check] closed form: meet = q(q+1)^2 = %d, skew = q^4 = %d -> match: %s"
    % (2 * 9, 16, len(meet) == 18 and len(skew) == 16))
say("[spot check] every meeting pair shares exactly one point: %s"
    % all(len(L & L0) == 1 for L in meet))

# is the meet/skew split the same for every line? (spot check, not all pairs)
sizes = {(sum(1 for M in LINES if M != L and M & L),
          sum(1 for M in LINES if M != L and not (M & L))) for L in LINES}
say("[spot check] (meet, skew) counts over ALL 35 lines: %s" % sizes)
say("             one value only => GL(4,2) can be transitive on lines,")
say("             consistent with |Stab(L)| = 20160/35 = 576 (orbit-stabiliser)")

# ---------- spreads: maximal families of pairwise skew lines ----------
say()
SK = {L: set(M for M in LINES if M != L and not (M & L)) for L in LINES}
spreads = []


def grow(cur, cand):
    if len(cur) == 5:
        spreads.append(frozenset(cur))
        return
    for M in sorted(cand, key=lambda S: sorted(S)):
        if M < max(cur, key=lambda S: sorted(S)) and False:
            continue
        grow(cur + [M], cand & SK[M])


for L in LINES:
    grow([L], SK[L])
spreads = set(spreads)
say("[spread] sets of 5 pairwise skew lines: %d" % len(spreads))
say("[spread] each covers all 15 points exactly once: %s"
    % all(len(set().union(*S)) == 15 for S in spreads))
say("[spread] closed form for PG(3,q): a spread has q^2+1 = %d lines;" % 5)
say("         the number of spreads of PG(3,2) is 56.  match: %s"
    % (len(spreads) == 56))

say()
say("[note] 56 now appears a FOURTH time in this session:")
say("   - multiplications on F_2^3 (Singer subgroup + identity) = 8 x 7 = 56")
say("   - order-3 elements of GL(3,2) = 56")
say("   - index of an order-3 subgroup of GL(3,2) = 56")
say("   - spreads of PG(3,2) = 56")
say("   Registered as a repeated count. NOT an identification: the first three")
say("   live in GL(3,2) / F_2^3, the fourth in PG(3,2) / F_2^4. Different")
say("   ambient spaces; no map has been exhibited between any two of them.")

say()
say("[open] The framework reading to test next -- 'relations need codimension")
say("   2, a seam only has codimension 1'. In PG(3,2) a line HAS codimension 2,")
say("   and the new binary distinction that appears on going up is meet/skew.")
say("   That is a two-valued invariant of a line pair, i.e. an S^0 on the")
say("   Grassmannian. Whether it is THE S^0 the framework means is a reading,")
say("   not something these counts decide.")

with open("pg32_line_relations_closed_form_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
