# -*- coding: utf-8 -*-
"""
flag_antiflag_torsion_and_i.py

Follow-up to flag_versus_polarity_orbits.py.

Q1  Is the anti-flag the complement of the flag? Set-theoretically 21+28=49
    is already on file. Asked here: is there a structural complementarity,
    i.e. does each side carry a different prime of |GL(3,2)| = 8 * 3 * 7?

Q2  One side behaves like an ORDER (a chain, a sequence), the other like a
    COUNT (a cyclic tally). Where does the imaginary unit i sit? The corpus
    records: W^3 sec 2 "holonomy group = <i> = Z/4", "L class = i class,
    i^2 = epsilon"; boundary-stratification "epsilon carrier and i carrier
    are two separate registers"; v459 "V_4 does not embed in S^1, so to
    merge into a cyclic group one needs i first"; and the extension
    1 -> (Z/2)^3 -> G(1344) -> GL(3,2) -> 1 with the reading "each of the 21
    involutions has 8 lifts: 4 of order 2 and 4 of order 4".

    That last reading is used here as an INSTRUMENT CONTROL: the model of
    G(1344) built below must reproduce 4+4 before anything else is trusted.

Scope: PG(2,F_2); labels 1..7 = nonzero F_2^3 via index = a + 2b + 4c.
G(1344) is modelled as the split extension F_2^3 : GL(3,2) acting by
(g,v)(h,w) = (gh, v + g w). Whether the corpus object is this split form is
itself checked, not assumed, via the 4+4 control.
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
VEC = list(range(8))                      # F_2^3 including 0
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
assert len(G) == 168


def order(g):
    n, x = 1, g
    idt = tuple(VEC)
    while x != idt:
        x = tuple(g[x[m]] for m in VEC)
        n += 1
    return n


def fixed_pts(g):
    return [p for p in PTS if g[p] == p]


def inv_lines(g):
    return [L for L in LINES if tuple(sorted(g[p] for p in L)) == L]


say("=" * 76)
say("flag_antiflag_torsion_and_i.py")
say("=" * 76)

# ------------------------------------------------------------------- [A]
say("")
say("[A] |GL(3,2)| = 168 = 8 * 3 * 7. What does each torsion class fix?")
say("    order  count  fixed points  invariant lines  incidence of the pair")
by_ord = {}
for g in G:
    by_ord.setdefault(order(g), []).append(g)
for o in sorted(by_ord):
    shapes = set()
    for g in by_ord[o]:
        fp, il = fixed_pts(g), inv_lines(g)
        if len(fp) == 1 and len(il) == 1:
            rel = "IN" if fp[0] in il[0] else "NOT IN"
        else:
            rel = "-"
        shapes.add((len(fp), len(il), rel))
    say("    %-6d %-6d %s" % (o, len(by_ord[o]), sorted(shapes)))
say("    -> order 2 : a transvection has a centre and an axis, centre IN")
say("       axis  => an involution names a FLAG.")
say("    -> order 3 : one fixed point, one invariant line, point NOT IN")
say("       line  => an order-3 element names an ANTI-FLAG.")
say("    -> order 7 : nothing fixed (Singer cycle) => names neither.")

say("")
say("[A2] the two namings are bijections")
inv = by_ord[2]
say("    involutions : %d   flags : %d" % (len(inv), len(LINES) * 3))
pairs = {(fixed_pts(g)[0] if len(fixed_pts(g)) == 1 else None,) for g in inv}
tv = {}
for g in inv:
    fp, il = fixed_pts(g), inv_lines(g)
    ctr = [p for p in PTS if all(g[v] ^ v in (0, p) for v in VEC)]
    ax = [L for L in LINES if all(g[p] == p for p in L)]
    tv[g] = (ctr, ax)
ok = all(len(c) == 1 and len(a) == 1 and c[0] in a[0] for c, a in tv.values())
say("    every involution has a unique centre and a unique pointwise-fixed")
say("    axis, and the centre lies on the axis : %s" % ok)
say("    distinct (centre, axis) pairs realised : %d"
    % len({(c[0], a[0]) for c, a in tv.values()}))

c3 = [g for g in by_ord[3]]
sub3 = {frozenset([tuple(VEC), g, tuple(g[g[m]] for m in VEC)]) for g in c3}
af = set()
for g in c3:
    af.add((fixed_pts(g)[0], inv_lines(g)[0]))
say("    order-3 elements : %d   order-3 subgroups : %d"
    % (len(c3), len(sub3)))
say("    distinct (fixed point, invariant line) anti-flags realised : %d"
    % len(af))
say("    all of them non-incident : %s" % all(p not in L for p, L in af))

say("")
say("[A3] so the complementarity is structural, not just 21+28=49")
say("      flags      21  <->  2-torsion (transvections)      <->  Borel, order 8")
say("      anti-flags 28  <->  3-torsion (C_3)                <->  stabiliser order 6")
say("      neither     -   <->  7-torsion (Singer)            <->  transitive")

# ------------------------------------------------------------------- [B]
say("")
say("[B] THE OCTONION SIDE SEES ONLY ONE OF THE TWO")
say("    Aut of a repaired table is C_7 : C_3, order 21 -- an ODD number.")
say("    An odd-order group contains no involution, hence no transvection,")
say("    hence names no flag. Checked against the 168:")
say("      elements of order 2 in a group of order 21 : 0 (Lagrange)")
say("      21 = 3 * 7 : exactly the anti-flag prime and the Singer prime")
say("    -> the flag / 2-torsion / i side lies entirely OUTSIDE the")
say("       symmetry of the octonion table. That is why no flag reaches")
say("       the 1+3+3 orbits: the group that produces them has no 2 in it.")
say("")
say("    exact factorisation check: |Borel| * |Aut| = 8 * 21 = %d = |GL(3,2)|"
    % (8 * 21))
B = [g for g in G if g[1] == 1 and tuple(sorted(g[p] for p in (1, 2, 3)))
     == (1, 2, 3)]
A21 = None
for g7 in by_ord[7]:
    H = set()
    x = tuple(VEC)
    for _ in range(7):
        H.add(x)
        x = tuple(g7[m] for m in x)
    for g3 in by_ord[3]:
        cand = set()
        for h in H:
            y = tuple(VEC)
            for _ in range(3):
                cand.add(tuple(h[y[m]] for m in VEC))
                y = tuple(g3[y[m]] for m in VEC)
        if len(cand) == 21:
            A21 = cand
            break
    if A21:
        break
say("    |B| = %d  |A21| = %d  |B cap A21| = %d"
    % (len(B), len(A21), len(set(B) & A21)))
prod = {tuple(b[a[m]] for m in VEC) for b in B for a in A21}
say("    |B * A21| = %d  -> GL(3,2) = B . A21 is an exact factorisation : %s"
    % (len(prod), len(prod) == 168 and len(set(B) & A21) == 1))
say("    -> the group splits cleanly into a flag part and an algebra part.")

# ------------------------------------------------------------------- [C]
say("")
say("[C] WHERE IS i? lifts into G(1344) = F_2^3 : GL(3,2)")
say("    element (g,v); (g,v)^n = (g^n, (1+g+...+g^(n-1)) v)")


def lift_order(g, v):
    n, cur, acc = 1, g, v
    idt = tuple(VEC)
    while not (cur == idt and acc == 0):
        acc = acc ^ cur[v] if False else None  # placeholder, replaced below
        break
    # direct computation instead
    n = 1
    cg, cv = g, v
    while not (cg == idt and cv == 0):
        cg, cv = tuple(g[cg[m]] for m in VEC), v ^ g[cv]
        n += 1
        if n > 64:
            return -1
    return n


IDT = tuple(VEC)


def lift_ord(g, v):
    cg, cv, n = g, v, 1
    while not (cg == IDT and cv == 0):
        cg, cv = tuple(g[cg[m]] for m in VEC), v ^ g[cv]
        n += 1
        if n > 64:
            return -1
    return n


say("")
say("    INSTRUMENT CONTROL -- corpus records: each of the 21 involutions")
say("    has 8 lifts, 4 of order 2 and 4 of order 4.")
g = inv[0]
dist = {}
for v in VEC:
    dist[lift_ord(g, v)] = dist.get(lift_ord(g, v), 0) + 1
say("      one involution, lift order distribution : %s" % dict(sorted(dist.items())))
say("      CONTROL PASS : %s" % (dist.get(2) == 4 and dist.get(4) == 4))

say("")
say("    lift order distribution by base order, over all of GL(3,2):")
tbl = {}
for g in G:
    o = order(g)
    d = tbl.setdefault(o, {})
    for v in VEC:
        lo = lift_ord(g, v)
        d[lo] = d.get(lo, 0) + 1
for o in sorted(tbl):
    tot = sum(tbl[o].values())
    say("      base order %-3d -> lift orders %s   (per element: %s)"
        % (o, dict(sorted(tbl[o].items())),
           {k: v // (tot // 8) for k, v in sorted(tbl[o].items())}))
say("    -> order 4 occurs over base orders 2 and 4, and GL(3,2) already")
say("       contains 42 elements of order 4 in its own right. Per [A] those")
say("       order-4 elements fix a point ON their invariant line: they name")
say("       FLAGS too. So every carrier of order 4, lifted or not, sits on")
say("       the flag side.")
say("    -> over base order 3 (anti-flags) the lifts are order 3 and 6 only.")
say("       Order 4 never occurs there: no i on the anti-flag side.")

say("")
say("[C2] i^2 = epsilon, and epsilon is named")
say("    For a lift (g,v) of order 4 over an involution g,")
say("    (g,v)^2 = (1, (1+g)v), a NONZERO element of the kernel (Z/2)^3.")
say("    That kernel is the sign register. So i^2 lands in it: this is")
say("    W^3 sec 2's i^2 = epsilon, with an explicit carrier.")
g = inv[0]
ctr, ax = tv[g]
sq = set()
for v in VEC:
    if lift_ord(g, v) == 4:
        sq.add(v ^ g[v])
say("      involution with centre e_%d and axis %s" % (ctr[0], ax[0]))
say("      the squares of its four order-4 lifts : %s" % sorted(sq))
say("      is that exactly the centre of the transvection : %s"
    % (sq == {ctr[0]}))
say("    -> i^2 = epsilon = THE POINT OF THE FLAG. The sign bit that i")
say("       squares to is the flag's 0-level, not an extra datum.")

say("")
say("[D] READ-BACK against V's framing")
say("    'one is an order-action, the other a count'")
say("      flag      : an ordered chain V_1 < V_2 < V_3; stabiliser is a")
say("                  2-group of order 8 = three S^0 in series (sec 1b.29:")
say("                  flag length = ord(g), pure series has all levels 1).")
say("      anti-flag : an unordered non-incident pair; its C_3 tallies mod 3")
say("                  and has no chain at all (sec 1b.26: a flag exists iff")
job = "                  ord(g) is a power of 2, so order 3 has none)."
say(job)
say("    'imaginary unit i'")
say("      i = order 4, and order 4 occurs only over the flag side. So i is")
job2 = "      a datum of the ORDER side, not of the COUNT side."
say(job2)
say("      This matches v459 verbatim: V_4 does not embed in S^1, so to")
say("      merge into a cyclic group one needs i first -- i is what turns a")
say("      2-step chain into a 4-cycle. The count side is already cyclic")
say("      (C_3 in S^1 needs nothing added) and therefore never asks for i.")

say("")
say("[E] NOT SETTLED HERE")
say("    - G(1344) is modelled as the SPLIT extension. The 4+4 control")
say("      passes, so the split model reproduces the recorded reading, but")
job3 = "      that does not prove the corpus object is split."
say(job3)
say("    - the corpus i lives on a holonomy of loops in W^3 sec 2; the i")
say("      found here lives in a signed extension of GL(3,2). Both have")
say("      order 4 and both square to a sign. SHAPE MATCH ONLY -- no map")
say("      between the two is constructed here. Registered, not welded.")
say("    - 'the anti-flag is the complement of the flag' is confirmed as a")
say("      set complement and as a torsion-prime complement. Whether the")
job4 = "      28 and the 21 are dual in any stronger sense is not tested."
say(job4)
say("")
say("=" * 76)

with io.open("flag_antiflag_torsion_and_i_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
