# -*- coding: utf-8 -*-
"""
The meet/skew bit: is it a bare sign, or a sign carrying a unit?

Reading under test (V): the meet/skew S^0 is +-1, but "in space" it carries a
unit of intersection -- +1 with an intersection, -1 without. And separately:
two lines that meet unfold ONE extra axis to record the meeting.

Both are dimension statements, so both are testable. For two lines L, M of
PG(3,2) (2-dimensional subspaces of F_2^4):

    dim(L) + dim(M) = dim(L cap M) + dim(L + M)          [Grassmann]
    =>  2 + 2 = dim(cap) + dim(span)
    =>  dim(cap) = 4 - dim(span) = codim(span)

so the SAME number is (a) how big the intersection is and (b) how much room is
left over to record it in. If that holds, the bit is not a bare sign: it is a
count that happens to take two values, and the two readings are the same
number rather than complements.

Script checks the identity on all 595 line pairs, tabulates the two readings
against each other, and checks the "one extra axis" claim as
codim(span) = 1 exactly when the lines meet.

Framework material this is being checked against (read, not recalled):
  S^0串联 §1b.27 ⟦锚:界面两造法 | 加轴免费 | 厚即余维零 | S0计数即界面维⟧
    "加轴时界面与环境同步升维、余维恒 1；加深时环境不动、界面吃掉余维"
    and "界面维数是 S^0 的计数，不是厚度"
  边界层析:395  "两个 Z_2 在 4D 独立、3D 塌成一个可见 Z_2"，
    "体心 = 第四个 S^0（4D 核方向双极 +-1）被商掉的影子"
  维度树:581    "分片平坦几何的曲率集中在余维 2 胞上"

Scope: q = 2, PG(3,2), all 595 line pairs, exact integer linear algebra over
F_2. No group enumeration.

Not covered: whether this S^0 is the SAME S^0 as any of the framework's named
ones. Equal dimension counts are not an identification; see the closing note.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


V4 = [tuple((i >> b) & 1 for b in range(4)) for i in range(16)]
PTS = [v for v in V4 if any(v)]


def addv(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


LINES = sorted({frozenset([a, b, addv(a, b)])
                for a, b in itertools.combinations(PTS, 2)},
               key=lambda L: sorted(L))
say("[setup] PG(3,2): %d points, %d lines" % (len(PTS), len(LINES)))


def span_dim(vs):
    basis = []
    for v in vs:
        w = v
        for b in basis:
            lead = next(i for i, x in enumerate(b) if x)
            if w[lead]:
                w = addv(w, b)
        if any(w):
            basis.append(w)
            basis.sort(key=lambda u: next(i for i, x in enumerate(u) if x))
    return len(basis)


def cap_dim(L, M):
    """dim of the intersection of the two 2-dim subspaces (as F_2-spaces)."""
    common = L & M
    return span_dim(list(common)) if common else 0


# ---------- the Grassmann identity, pair by pair ----------
rows = {}
bad = 0
for L, M in itertools.combinations(LINES, 2):
    dc = cap_dim(L, M)
    ds = span_dim(list(L | M))
    if 2 + 2 != dc + ds:
        bad += 1
    rows.setdefault((bool(L & M), dc, ds, 4 - ds), 0)
    rows[(bool(L & M), dc, ds, 4 - ds)] += 1
say("[grassmann] dim L + dim M = dim(cap) + dim(span) on all %d pairs,"
    " violations: %d" % (len(LINES) * (len(LINES) - 1) // 2, bad))

say()
say("[table] %-8s %-12s %-12s %-14s %s"
    % ("meets?", "dim(cap)", "dim(span)", "codim(span)", "count"))
for (meets, dc, ds, cs), n in sorted(rows.items()):
    say("        %-8s %-12d %-12d %-14d %d" % (meets, dc, ds, cs, n))

say()
say("[verdict] dim(cap) = codim(span) in every row -- the two readings are the")
say("  SAME number, not complements. So the meet/skew invariant is:")
say("     meeting : dim(cap) = 1 = codim(span) = 1")
say("     skew    : dim(cap) = 0 = codim(span) = 0")
say("  It takes two values, so it IS an S^0 worth of information. But it is")
say("  not a bare sign: the value is a DIMENSION. The 'unit' the sign carries")
say("  is one axis -- and it is the same one axis on both readings, namely")
say("  the quotient F_2^4 / <L,M>.")

say()
say("[one axis] the 'extra axis to record the meeting', tested directly:")
meet_cs = {4 - span_dim(list(L | M))
           for L, M in itertools.combinations(LINES, 2) if L & M}
skew_cs = {4 - span_dim(list(L | M))
           for L, M in itertools.combinations(LINES, 2) if not (L & M)}
say("  codim of the span, over meeting pairs: %s" % sorted(meet_cs))
say("  codim of the span, over skew pairs:    %s" % sorted(skew_cs))
say("  => meeting lines leave EXACTLY one dimension outside their span; skew")
say("     lines leave none. So 'an extra axis unfolds to record the meeting'")
say("     is exact in this form: the recording axis is the 1-dimensional")
say("     quotient, and it exists iff the lines meet.")
say("  Note the direction: the extra axis is what is LEFT OVER when two lines")
say("  meet, not something added. Skewness is not 'a further axis appears' --")
say("  it is 'the leftover axis is used up'.")

# ---------- the x,y -> z picture, checked in the small case ----------
say()
say("[xy->z] the two-axis picture, in F_2^4 with basis e1..e4:")
e = [tuple(1 if i == k else 0 for i in range(4)) for k in range(4)]
L1 = frozenset([e[0], e[1], addv(e[0], e[1])])
L2 = frozenset([e[0], e[2], addv(e[0], e[2])])
say("  L1 = <e1,e2>, L2 = <e1,e3> meet in <e1>:")
say("     dim(cap) = %d, dim(span) = %d, codim = %d"
    % (cap_dim(L1, L2), span_dim(list(L1 | L2)), 4 - span_dim(list(L1 | L2))))
say("     the leftover direction is e4 -- one axis, and it is the only one.")
L3 = frozenset([e[2], e[3], addv(e[2], e[3])])
say("  L1 = <e1,e2>, L3 = <e3,e4> are skew:")
say("     dim(cap) = %d, dim(span) = %d, codim = %d"
    % (cap_dim(L1, L3), span_dim(list(L1 | L3)), 4 - span_dim(list(L1 | L3))))
say("     nothing left over.")

# ---------- how the bit sits against the framework's codim-1 statement ----------
say()
say("[against §1b.27] the doc says '加轴时界面与环境同步升维、余维恒 1;")
say("  加深时环境不动、界面吃掉余维'. Both moves are visible here:")
say("  - two MEETING lines: their span is a hyperplane, codim 1. That is the")
say("    doc's 余维恒 1 case -- the interface (the plane they span) rose with")
say("    the ambient space and kept codimension 1.")
say("  - two SKEW lines: codim 0. That is the doc's 厚即余维零 -- the")
say("    configuration has eaten its codimension.")
say("  So meet/skew is, in the doc's own vocabulary, 缝 (codim 1) vs 厚 (codim")
say("  0). That is a MATCH OF VOCABULARY, and it is worth registering, but:")
say("  the doc's 缝/厚 is about interfaces in a cobordism, and this is about")
say("  a pair of lines in a projective space. No conversion quantity has been")
say("  exhibited between the two settings. 按住不焊.")

say()
say("[open] The framework's other codim-2 statements (维度树:581 curvature on")
say("  codim-2 cells; 协边表 3.1 '余维2全常性承载') concern a SINGLE line in")
say("  3-space, codim 2. The bit here is a property of a PAIR of lines and")
say("  lives in codim 0 or 1. Different objects; the shared word 余维 is not")
say("  a bridge. This is the same failure mode 边界层析:499 rejected for 奇偶.")

with open("intersection_bit_carries_a_unit_results.txt", "w",
          encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
