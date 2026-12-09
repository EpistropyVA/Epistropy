# -*- coding: utf-8 -*-
"""
s13_pi_flip_frame_and_sixth.py

Follow-up to s13_singlet_after_repair.py. Three questions, one object.

Q1  Why does chi at the marked point read 3 on the document / branch-1 table
    and 0 on branch 2? Conjecture under test: the two are related by the
    antipode on the singlet axis, e_s -> -e_s, i.e. a rotation by pi of that
    one axis. Prediction if true: e_s -> -e_s must flip exactly the three
    lines through s and nothing else, hence be a weight-3 element of the
    repair code, and the code's weight spectrum {0,3,4,7} must contain
    exactly 7 weight-3 words, one per point.

Q2  W^2 sec 3.2 uses the frame (d1,d2,d3) = (e_1,e_2,e_4). The algebra
    distinguishes (e_1,e_3,e_5) instead (singleton orbit under Stab_Aut(e_7)).
    Which structures see which frame? Measured here: matter/force balance,
    R^3 orthogonality, the kernel lines ker(l_d) of W^2 L480, whether L_inf
    is a coordinate plane, and what the circle of W^2 sec 3.3 becomes.

Q3  Sec 12's 1/6 filter: "positive AND on a line through the anchor,
    necessarily 1". Under test: is this orientation-dependent at all, and
    what are the marked point's positive partners after the repair?

Scope: PG(2,F_2) on labels 1..7 = nonzero F_2^3 via index = a + 2b + 4c,
so e_a * e_b = +/- e_(a xor b). Orientation = one sign per unordered line.
Functionals l_a(v) = <a,v> over F_2, per W^2 L480.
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
LINES = sorted({tuple(sorted((a, b, a ^ b)))
                for a, b in combinations(PTS, 2) if a ^ b != 0})
DOC_TRIPLES = [(1, 2, 3), (1, 4, 5), (2, 4, 6),
               (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
LINF = (2, 4, 6)
HUB = 7


def table_from_cycles(cycles):
    tab = {}
    for (a, b, c) in cycles:
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)]:
            tab[(x, y)] = (+1, z)
            tab[(y, x)] = (-1, z)
    return tab


def flip(cycles, lines_to_flip):
    tgt = {tuple(sorted(u)) for u in lines_to_flip}
    return [(t[0], t[2], t[1]) if tuple(sorted(t)) in tgt else t
            for t in cycles]


def orientation_vector(cycles):
    """0/1 per line, in LINES order, relative to the document orientation."""
    doc = {tuple(sorted(t)): t for t in DOC_TRIPLES}
    cur = {tuple(sorted(t)): t for t in cycles}
    return tuple(0 if cur[L] == doc[L] else 1 for L in LINES)


def assoc_violations(tab):
    def mul(sx, x, sy, y):
        if x == y:
            return (-sx * sy, 0)
        s, z = tab[(x, y)]
        return (sx * sy * s, z)

    def assoc(x, y, z):
        s1, u = mul(1, x, 1, y)
        a = (0, 0) if u == 0 else mul(s1, u, 1, z)
        s2, v = mul(1, y, 1, z)
        b = (0, 0) if v == 0 else mul(1, x, s2, v)
        return (a, b)

    bad = 0
    for x, y, z in permutations(PTS, 3):
        (a1, u1), (a2, u2) = assoc(x, y, z)
        (b1, v1), (b2, v2) = assoc(y, x, z)
        if ((a1, u1), (-a2, u2)) != ((-b1, v1), (b2, v2)):
            bad += 1
    return bad


def pos_partners(tab, p):
    """Document convention: partners q with e_p * e_q = + e_(p xor q)."""
    return {q for q in PTS if q != p and tab[(p, q)][0] > 0}


def chi_of(tab, Linf):
    return {p: len(pos_partners(tab, p) & set(Linf))
            for p in PTS if p not in Linf}


def negate_basis_element(cycles, s):
    """Apply e_s -> -e_s and re-read the resulting structure constants."""
    tab = table_from_cycles(cycles)
    out = []
    for (a, b, c) in cycles:
        sg = tab[(a, b)][0]
        # sign of e_a * e_b in the new basis: one factor of -1 for each of
        # a, b, c that equals s
        n = sum(1 for t in (a, b, c) if t == s)
        sg2 = sg * ((-1) ** n)
        out.append((a, b, c) if sg2 > 0 else (a, c, b))
    return out


def star(p):
    return [L for L in LINES if p in L]


def ker_line(a):
    """W^2 L480: ker of l_a(v) = <a,v> over F_2 is a Fano line."""
    return tuple(sorted(v for v in PTS if bin(a & v).count("1") % 2 == 0))


BRANCHES = [("doc", DOC_TRIPLES),
            ("b1{(246)}", flip(DOC_TRIPLES, [(2, 4, 6)])),
            ("b2{(123),(257)}", flip(DOC_TRIPLES, [(1, 2, 3), (2, 5, 7)])),
            ("b3{(167),(356)}=CD", flip(DOC_TRIPLES, [(1, 6, 7), (3, 5, 6)])),
            ("b4{(145),(347)}", flip(DOC_TRIPLES, [(1, 4, 5), (3, 4, 7)]))]
BR = dict(BRANCHES)
B2 = table_from_cycles(BR["b2{(123),(257)}"])

say("=" * 76)
say("s13_pi_flip_frame_and_sixth.py")
say("=" * 76)

# =========================================================== Q1
say("")
say("Q1  IS THE CHI 3 <-> 0 FLIP THE ANTIPODE e_s -> -e_s ?")
say("")
say("[1a] e_s -> -e_s flips exactly star(s) and nothing else")
for s in PTS:
    neg = negate_basis_element(DOC_TRIPLES, s)
    diff = [LINES[i] for i, b in enumerate(
        tuple(x ^ y for x, y in zip(orientation_vector(DOC_TRIPLES),
                                    orientation_vector(neg)))) if b]
    say("      s=e_%d : flipped lines %s   == star(e_%d) : %s"
        % (s, diff, s, sorted(diff) == sorted(star(s))))

say("")
say("[1b] the repair code: which orientation differences preserve")
say("     alternativity, and what are the weight-3 words?")
alt = []
for mask in range(128):
    tri = flip(DOC_TRIPLES, [LINES[i] for i in range(7) if mask >> i & 1])
    if assoc_violations(table_from_cycles(tri)) == 0:
        alt.append(mask)
base = alt[0]
code = sorted(m ^ base for m in alt)
spec = {}
for w in code:
    spec.setdefault(bin(w).count("1"), []).append(w)
say("      |alternative orientations| = %d" % len(alt))
say("      weight spectrum of the difference code : %s"
    % {k: len(v) for k, v in sorted(spec.items())})
w3 = [tuple(LINES[i] for i in range(7) if w >> i & 1) for w in spec[3]]
stars = {frozenset(star(p)) for p in PTS}
say("      the 7 weight-3 words are exactly the 7 stars : %s"
    % (all(frozenset(t) in stars for t in w3) and len(w3) == 7))
say("      -> the weight-3 layer of the code IS the set of single-axis")
say("         antipodes e_p -> -e_p. Sign choice per axis = 3 bits of the")
say("         4 gauge bits; the remaining layers (4 and 7) are the")
say("         complements and the total reversal.")

say("")
say("[1c] pairwise differences between the four minimal repairs")
for (na, ca), (nb, cb) in combinations(
        [b for b in BRANCHES if b[0] != "doc"], 2):
    d = tuple(x ^ y for x, y in zip(orientation_vector(ca),
                                    orientation_vector(cb)))
    dl = [LINES[i] for i in range(7) if d[i]]
    hit = [p for p in PTS if sorted(dl) == sorted(star(p))]
    say("      %-19s vs %-19s diff=%s  = star(e_%s)"
        % (na, nb, dl, hit[0] if hit else "-"))
say("      -> branch 1 differs from branches 2,3,4 by negating e_2, e_6, e_4")
say("         respectively: the three matter axes. The four minimal repairs")
say("         are one octonion table read in four sign gauges of L_inf.")

say("")
say("[1d] what the antipode does to chi at the marked point")
for nm, cyc in BRANCHES:
    tab = table_from_cycles(cyc)
    c = chi_of(tab, LINF)
    odd = [p for p in c if list(c.values()).count(c[p]) == 1]
    if odd:
        p = odd[0]
        say("      %-19s marked e_%d  chi=%d  pos(e_%d) & L_inf = %s"
            % (nm, p, c[p], p, sorted(pos_partners(tab, p) & set(LINF))))
say("      chi(s)=3 <=> all three star lines through s oriented one way")
say("      chi(s)=0 <=> all three oriented the other way")
say("      the two states differ by exactly one weight-3 word = star(s)")
say("      = the pi rotation of the single axis e_s. CONFIRMED.")
say("      Physically: it reverses which half of the 7 the singlet couples")
say("      to positively, and reverses the U(1) phase direction (J -> -J).")

# =========================================================== Q2
say("")
say("=" * 76)
say("Q2  THE TWO FRAMES WITH HUB e_7")
say("")
frames = [B for B in combinations(PTS, 3)
          if B[0] ^ B[1] != B[2] and B[0] ^ B[1] ^ B[2] == HUB]
TRIP = [p for p in PTS if p not in LINF and p != HUB]
say("    L_inf (matter, = polar of e_7 on branch 2) = %s" % (LINF,))
say("    triplet (force)                            = %s" % (TRIP,))
say("")
hdr = ("    frame      matter/force  R^3-orthonormal  L_inf is a coord plane"
       "  circle=line disjoint from star-verts  circle==L_inf")
say(hdr)
for B in frames:
    nm = str(B)
    m = sum(1 for x in B if x in LINF)
    f = 3 - m
    orth = all((a & b) == 0 for a, b in combinations(B, 2))
    coordplane = any(sorted((B[i] ^ B[j],) + (B[i], B[j])) == list(LINF)
                     for i, j in combinations(range(3), 2))
    verts = set(B) | {HUB}
    circ = [L for L in LINES if not (set(L) & verts)]
    circ = circ[0] if len(circ) == 1 else circ
    say("    %-10s %dM+%dF        %-16s %-22s %-38s %s"
        % (nm, m, f, orth, coordplane, str(circ), circ == LINF))
say("")
say("    -> exactly one frame is R^3-orthonormal, and it is W^2's (1,2,4):")
say("       orthonormality in the {0,1}^3 embedding requires pairwise")
say("       disjoint supports, which forces the three weight-1 vectors.")
say("       So sec 3.2's d_i . d_j = delta_ij and its Cl(0,3) reading are")
say("       statements about THIS frame, not about the algebra.")
say("    -> the algebra-distinguished frame (1,3,5) is the all-force one,")
say("       and it makes circle = L_inf, which W^2 sec 4.6 already excludes")
say("       (single crossing point lost, Hopf link has nowhere to land;")
say("       recorded in sec 12 note 3 as the reason Mid drops out).")
say("    -> so the two selectors point at different frames, and the")
say("       cobordism side has already vetoed the algebraic one. The frame")
say("       is settled by geometry, not by the table.")

say("")
say("[2b] kernel lines ker(l_d) of the frame elements (W^2 L480)")
for B in frames:
    ks = [ker_line(d) for d in B]
    say("    frame %-10s ker lines %s" % (str(B), ks))
    say("             ker lines meet pairwise in : %s"
        % [sorted(set(ks[i]) & set(ks[j]))
           for i, j in combinations(range(3), 2)])
    say("             is L_inf among them: %s | is circle among them: %s"
        % (LINF in ks,
           [L for L in LINES if not (set(L) & (set(B) | {HUB}))][0] in ks))
say("    W^2 L480 calls ker l_{e_7} the circle. That")
say("    identification holds in the frame where e_7=(111), so it is again")
say("    frame data. Note in W^2's frame (1,2,4) the FIRST kernel line is")
say("    L_inf itself: L_inf = ker l_{d_1}. The matter plane is the kernel")
say("    of the first geometric axis.")
say("      ker l_{e_7} = %s" % (ker_line(7),))

# =========================================================== Q3
say("")
say("=" * 76)
say("Q3  THE 1/6 FILTER")
say("")
say("[3a] claim: for every point p and every line through p, exactly one of")
say("     the two other points is a positive partner of p.")
worst = []
for nm, cyc in BRANCHES:
    tab = table_from_cycles(cyc)
    counts = set()
    for p in PTS:
        pp = pos_partners(tab, p)
        for L in star(p):
            counts.add(len([q for q in L if q != p and q in pp]))
    worst.append((nm, sorted(counts)))
for nm, c in worst:
    say("      %-19s counts observed over all 21 (point,line) pairs : %s"
        % (nm, c))
say("      -> always exactly 1, on every orientation including the broken")
say("         document table. The 1/6 filter is a CONSEQUENCE OF CYCLICITY")
say("         (a*b=+c forces a*c=-b), not of any orientation choice. It")
say("         therefore survives the repair verbatim, for ANY marked point.")
say("      -> restated: e_7 handshakes positively exactly once inside each")
say("         of its three star lines. |pos(p)| = 3 = 6/2, and one per line.")

say("")
say("[3b] but WHICH one it shakes hands with is orientation data")
for nm, cyc in BRANCHES:
    tab = table_from_cycles(cyc)
    pp = sorted(pos_partners(tab, HUB))
    say("      %-19s pos(e_7) = %-12s all matter: %-6s all force: %s"
        % (nm, str(pp), set(pp) == set(LINF), set(pp) == set(TRIP)))
say("      -> on branch 2 the marked point's three positive handshakes are")
say("         exactly the three FORCE units, and its three negative ones are")
say("         exactly the three MATTER units. That is the same fact as")
say("         chi(e_7)=0, seen one line at a time.")
say("      -> sec 12's sentence 'U(1) visible neighbour := positive AND on a")
say("         line through the anchor, necessarily 1' survives verbatim.")
say("         What must change is the gloss: on the document table that one")
say("         neighbour was the matter unit; after the branch-2 repair it is")
say("         the force unit.")

say("")
say("=" * 76)
say("Q4  FALLOUT: sec 11's 7 = 4+3 SPLIT")
say("")
say("    Sec 11 splits the 7 points by whether pos(p) forms a Fano line:")
say("    line-positive {1,3,5,7} vs non-line-positive {2,4,6}, and reads")
say("    7 = 4+3 off that. But Aut of a repaired table is transitive on the")
say("    7 points, and 'pos(p) is a line' is Aut-invariant, so after repair")
say("    the property must hold for all 7 or for none. Measured:")
for nm, cyc in BRANCHES:
    tab = table_from_cycles(cyc)
    lp = [p for p in PTS if tuple(sorted(pos_partners(tab, p))) in LINES]
    bs = [p for p in PTS
          if (lambda t: t[0] ^ t[1] != t[2])(sorted(pos_partners(tab, p)))]
    say("      %-19s pos(p) is a line for %s  | is a basis for %s"
        % (nm, lp if lp else "none", bs if bs else "none"))
say("      -> doc table: 4 + 3, matching sec 11.")
say("      -> every repaired table: 7 + 0 or 0 + 7, never 4 + 3. Which of")
say("         the two depends on the branch: the weight-1 repair (b1) makes")
say("         pos(p) a line for all seven; the three weight-2 repairs make")
say("         it a basis for all seven. Either way the split is gone.")
say("      -> so sec 11's 7 = 4+3 is, like sec 12's unique 1+3 line, a")
say("         CERTIFICATE OF NON-ALTERNATIVITY, not a feature of O. Both")
say("         die on the same repair, for the same reason (transitivity of")
say("         the order-21 automorphism group).")
say("      -> and the two readings are the same object seen twice:")
say("         chi(marked)=3 <=> pos(marked) is a line (and equals L_inf)")
say("         chi(marked)=0 <=> pos(marked) is the algebra-distinguished")
say("                           frame, i.e. the force triplet.")
say("         The pi flip of Q1 is exactly the move from line to basis.")

say("")
say("[5] NOT SETTLED HERE")
say("    - 'balanced' is read here as the matter/force split of the frame")
say("      (2M+1F for the three geometric frames, 0M+3F for the algebraic")
say("      one). No other metric of balance was tested.")
say("    - the im/ker reading of the d_i is only partly measured: [2b] gives")
say("      the kernel lines, but no map from geometry's image to topology's")
say("      kernel is constructed here. Shape only, no weld.")
say("    - whether reversing the U(1) phase direction has any downstream")
say("      consequence in the physics documents is not checked.")
say("")
say("=" * 76)

with io.open("s13_pi_flip_frame_and_sixth_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
