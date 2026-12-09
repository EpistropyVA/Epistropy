"""Is the 84 the signed count and the 42 the index count?

Context.  The previous run searched zero divisors of the form (e_i + e_j) only,
found 42 unordered index pairs, and flagged a mismatch against the 84 recorded
in 互洽矩阵 16D ("零因子 84 构形 ≅ Klein 四次曲线 84 边", "84对虚单位对消").
V's reading: 84 lines cancelling at 42 points -- that is, the 42 is a count of
index pairs and the 84 counts something carried on them, two per pair.

The obvious candidate is the SIGN: the previous search used e_i + e_j and never
tried e_i - e_j.  If both signs give zero divisors then each of the 42 index
pairs carries two elements and the signed count is exactly 84.

V also corrected the previous turn's inference: truncation need not come from a
group.  That is right and this run does not repeat the error.  Leaving Br(R)
means the PERIODICITY argument does not apply; it does not by itself prove that
the tower terminates.  Termination has its own proof (Hurwitz, Adams) and is
not established by the absence of a group.

Predictions registered before the run.
  P1  For every index pair {i,j} for which e_i + e_j is a zero divisor,
      e_i - e_j is also one.  Then the signed count is 2 x 42 = 84 and the tree's
      84 and this run's 42 are the same object in different units.  Failure:
      the minus sign gives a different number, in which case 84 is a third
      object and the mismatch is real.
  P2  The 42 index pairs form a graph on 14 vertices with e_8 isolated, as
      measured before; adding the minus sign must not change the GRAPH, only
      the count of elements sitting on each edge.  Failure would mean the sign
      changes which pairs are involved.
  P3  Each zero-divisor element x annihilates a fixed number of partners y; the
      distribution is reported, not assumed.
  P4  Klein quartic comparison is a shape match only: its 84 edges sit on 56
      vertices with 24 faces.  Our object has 84 elements on 42 index pairs on
      14 units.  56 and 14 differ, so the match is registered and NOT welded.

GATE G1 (measure).  Zero-divisor index pairs for e_i + e_j and separately for
e_i - e_j; the two sets compared as SETS, not just as counts.

GATE G2 (measure).  Total signed count, and whether it equals 84.

GATE G3 (measure).  For each zero-divisor element, how many partners annihilate
it, over the signed search space.

GATE G4 (control, must break).  The same signed search on O, which must return
nothing, and on H likewise.

GATE G5 (measure).  The graph on 15 imaginary units: vertices, edges, b_0, b_1
via union-find, and the identity b_0 - b_1 = V - E.

GATE G6 (measure).  Side-by-side numbers for the Klein quartic {7,3} tiling
(V=56, E=84, F=24, chi=-4) against this object, so the comparison can be judged
rather than asserted.

Scope.  Sedenions by Cayley-Dickson over R, exact integer arithmetic; zero
divisors searched among x = e_i +- e_j with i<j imaginary.  This is a lower
bound on the full zero-divisor set and is reported as such.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


def conj(x):
    n = len(x)
    if n == 1:
        return list(x)
    h = n // 2
    return conj(x[:h]) + [-t for t in x[h:]]


def cd_mul(x, y):
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return [p - q for p, q in zip(cd_mul(a, c), cd_mul(conj(d), b))] + \
           [p + q for p, q in zip(cd_mul(d, a), cd_mul(b, conj(c)))]


def elt(n, i, j, s):
    v = [0] * n
    v[i] = 1
    v[j] = s
    return v


def zero_divisor_elements(n):
    """All x = e_i + s e_j, i<j imaginary, s in {+1,-1}, that annihilate some y
    of the same form.  Returns list of (i, j, s) and the partner counts."""
    cand = [(i, j, s) for i, j in combinations(range(1, n), 2) for s in (1, -1)]
    vecs = {c: elt(n, c[0], c[1], c[2]) for c in cand}
    hits = {}
    for c in cand:
        x = vecs[c]
        partners = [d for d in cand if all(t == 0 for t in cd_mul(x, vecs[d]))]
        if partners:
            hits[c] = partners
    return cand, hits


say("=" * 74)
say("EIGHTY-FOUR LINES MEETING AT FORTY-TWO POINTS")
say("=" * 74)

say()
say("-" * 74)
say("GATE G1 (measure): the two signs, compared as sets")
say("-" * 74)
N = 16
cand, hits = zero_divisor_elements(N)
plus = set((i, j) for (i, j, s) in hits if s == 1)
minus = set((i, j) for (i, j, s) in hits if s == -1)
say("  index pairs with e_i + e_j a zero divisor : %d" % len(plus))
say("  index pairs with e_i - e_j a zero divisor : %d" % len(minus))
say("  the two sets are equal : %s" % (plus == minus))
say("  symmetric difference : %s" % sorted(plus ^ minus))
say("  => %s"
    % ("both signs live on the SAME index pairs, so each pair carries exactly"
       " two zero-divisor elements"
       if plus == minus else "the signs pick out different pairs, P1 fails"))

say()
say("-" * 74)
say("GATE G2 (measure): the signed count")
say("-" * 74)
say("  index pairs (points)      : %d" % len(plus))
say("  signed elements (lines)   : %d" % len(hits))
say("  2 x points                : %d" % (2 * len(plus)))
say("  互洽矩阵 16D records       : 84")
say("  => %s"
    % ("the 84 and the 42 are the SAME object in different units: 84 signed"
       " elements sitting two apiece on 42 index pairs.  V's reading holds."
       if len(hits) == 84 and len(plus) == 42
       else "the counts do not reconcile; 84 is a third object"))

say()
say("-" * 74)
say("GATE G3 (measure): how many partners each element annihilates")
say("-" * 74)
from collections import Counter
dist = Counter(len(v) for v in hits.values())
say("  partner-count distribution over the %d elements : %s"
    % (len(hits), dict(sorted(dist.items()))))
total_ordered = sum(len(v) for v in hits.values())
say("  ordered annihilating pairs (x,y) with xy = 0 : %d" % total_ordered)
say("  => uniform : %s" % (len(dist) == 1))

say()
say("-" * 74)
say("GATE G4 (control, must break): the same signed search lower down")
say("-" * 74)
for nm, n in (("H", 4), ("O", 8)):
    _, h = zero_divisor_elements(n)
    say("  %-2s : signed zero-divisor elements found : %d" % (nm, len(h)))
say("  => %s"
    % ("rejected : the signed search finds nothing on H or O"
       if not zero_divisor_elements(4)[1] and not zero_divisor_elements(8)[1]
       else "CONTROL FAILED"))

say()
say("-" * 74)
say("GATE G5 (measure): the graph on the imaginary units")
say("-" * 74)
E = sorted(plus)
verts = sorted(set(v for e in E for v in e))
V = len(verts)
idx = {v: i for i, v in enumerate(verts)}
parent = list(range(V))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for a, b in E:
    ra, rb = find(idx[a]), find(idx[b])
    if ra != rb:
        parent[ra] = rb
b0 = len(set(find(i) for i in range(V)))
b1 = len(E) - V + b0
deg = Counter()
for i in range(1, 16):
    deg[i] = 0
for a, b in E:
    deg[a] += 1
    deg[b] += 1
say("  vertices in the graph : %d ; isolated imaginary units : %s"
    % (V, sorted(i for i in range(1, 16) if deg[i] == 0)))
say("  edges : %d ; b_0 = %d ; b_1 = %d" % (len(E), b0, b1))
say("  identity b_0 - b_1 = V - E : %d = %d   %s"
    % (b0 - b1, V - len(E), "holds" if b0 - b1 == V - len(E) else "FAILS"))
say("  degree distribution over all 15 imaginary units : %s"
    % dict(sorted(Counter(deg.values()).items())))

say()
say("-" * 74)
say("GATE G6 (measure): side by side with the Klein quartic")
say("-" * 74)
say("  Klein quartic {7,3} tiling : V = 56, E = 84, F = 24, chi = %d"
    % (56 - 84 + 24))
say("  this object                : units = 15 (14 active), index pairs = %d,"
    " signed elements = %d" % (len(plus), len(hits)))
say("  the 84s agree; the 56 and the 14 do NOT, and there is no face count")
say("  here at all.  ⟹ shape match on one number, registered, NOT welded.")
say("  A weld would need a map sending the 84 signed elements to the 84 edges")
say("  and carrying the incidence structure; none is constructed here.")

say()
say("=" * 74)
say("READING")
say("=" * 74)
say("  %d signed zero-divisor elements sit two apiece on %d index pairs,"
    % (len(hits), len(plus)))
say("  on a graph with b_0 = %d and b_1 = %d over 14 active imaginary units,"
    % (b0, b1))
say("  with e_8 isolated.  84 and 42 are one object in two units.")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
