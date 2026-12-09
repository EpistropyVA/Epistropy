# -*- coding: utf-8 -*-
"""
s13_singlet_after_repair.py

Scope: PG(2,F_2) on labels 1..7 identified with the nonzero vectors of F_2^3
via index = a + 2b + 4c, so that e_a * e_b = +/- e_(a xor b).
Orientation data = one sign per unordered line (2^7 orientations).
Document orientation = the seven ordered triples printed in
"F2^3 projective geometry ... Fano mechanism" section 11.
Branch-2 repair = flip the orientation of lines (1,2,3) and (2,5,7).

Question under audit: section 13 builds U(1) x SU(3) x SU(2) from a singlet.
On the document (non-alternative) table that singlet is e_1. After the
branch-2 repair the singlet must be recomputed, and the resulting point must
be compared with the e_7 that W^2 sections 3.2-3.4 uses as the star hub /
circle normal / SC marked centre v_0.

Independence is the load-bearing part: two selectors agreeing is evidence
only if they are functions of different data.
  selector A (algebra side) : polar point of L_inf under the repaired table
  selector B (chi side)     : argmax of the positive-adjacency degree chi
  selector C (frame side)   : hub of the R^3 embedding = sum of the basis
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
assert len(LINES) == 7

DOC_TRIPLES = [(1, 2, 3), (1, 4, 5), (2, 4, 6),
               (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
assert sorted(tuple(sorted(t)) for t in DOC_TRIPLES) == LINES


def table_from_cycles(cycles):
    """cycles: ordered triples (a,b,c) meaning ab=+c, bc=+a, ca=+b."""
    tab = {}
    for (a, b, c) in cycles:
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)]:
            tab[(x, y)] = (+1, z)
            tab[(y, x)] = (-1, z)
    assert len(tab) == 42
    return tab


def flip(cycles, lines_to_flip):
    tgt = {tuple(sorted(u)) for u in lines_to_flip}
    return [(t[0], t[2], t[1]) if tuple(sorted(t)) in tgt else t
            for t in cycles]


def assoc_violations(tab):
    """Ordered basis triples where the associator fails antisymmetry."""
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


def perm_auts(tab):
    """Pure index permutations of 1..7 preserving the signed table."""
    res = []
    for p in permutations(PTS):
        g = {i + 1: p[i] for i in range(7)}
        ok = True
        for (x, y), (s, z) in tab.items():
            s2, z2 = tab[(g[x], g[y])]
            if s2 != s or z2 != g[z]:
                ok = False
                break
        if ok:
            res.append(g)
    return res


def act_line(g, L):
    return tuple(sorted(g[p] for p in L))


def polarity(tab, auts):
    """line -> the unique point fixed by Stab_Aut(line)."""
    pol = {}
    for L in LINES:
        S = [g for g in auts if act_line(g, L) == L]
        fx = [p for p in PTS if all(g[p] == p for g in S)]
        pol[L] = fx[0] if len(fx) == 1 else fx
    return pol


def pos_set(tab, p):
    """Document convention (sec 11 / sec 12): the positive set of p is the set
    of PARTNERS q with e_p*e_q = +e_(p xor q), NOT the set of products.
    The two differ: {p xor q : q in pos} is exactly the complement of pos,
    because p*q=+(p xor q) forces p*(p xor q) = -q by cyclicity. Taking the
    products instead replaces chi by 3-chi, which preserves the 1+3 / 2+2
    type but INVERTS which point is singled out. Instrument control [0] is
    what catches this."""
    return {q for q in PTS if q != p and tab[(p, q)][0] > 0}


def chi_of(tab, Linf):
    aff = [p for p in PTS if p not in Linf]
    return {p: len(pos_set(tab, p) & set(Linf)) for p in aff}


def chi_type(vals):
    cnt = sorted([list(vals).count(v) for v in set(vals)])
    if len(set(vals)) == 4:
        return "all-different"
    return "1+3" if cnt == [1, 3] else "2+2" if cnt == [2, 2] else "other"


DOC = table_from_cycles(DOC_TRIPLES)
B1 = table_from_cycles(flip(DOC_TRIPLES, [(2, 4, 6)]))
B2 = table_from_cycles(flip(DOC_TRIPLES, [(1, 2, 3), (2, 5, 7)]))
B3 = table_from_cycles(flip(DOC_TRIPLES, [(1, 6, 7), (3, 5, 6)]))
B4 = table_from_cycles(flip(DOC_TRIPLES, [(1, 4, 5), (3, 4, 7)]))
BRANCH = [("doc", DOC), ("b1{(246)}", B1), ("b2{(123),(257)}", B2),
          ("b3{(167),(356)}=CD", B3), ("b4{(145),(347)}", B4)]
LINF = (2, 4, 6)

say("=" * 76)
say("s13_singlet_after_repair.py")
say("=" * 76)

# ------------------------------------------------------------- [0] control
say("")
say("[0] INSTRUMENT CONTROL -- reproduce the section 12 chi table on the")
say("    document orientation before using chi on anything else.")
say("    expected from doc sec 12: (2,4,6) is the unique 1+3 line, and with")
say("    L_inf=(2,4,6) the chi=3 point is e_1")
doc_types = {}
for L in LINES:
    c = chi_of(DOC, L)
    vals = tuple(c[p] for p in sorted(c))
    doc_types[L] = (vals, chi_type(vals))
    say("      L_inf=%-10s aff=%s chi=%s  %s"
        % (str(L), sorted(c), vals, chi_type(vals)))
u13 = [L for L, (v, t) in doc_types.items() if t == "1+3"]
hi_doc = [p for p, v in chi_of(DOC, LINF).items() if v == 3]
say("    unique 1+3 line on doc table : %s" % (u13,))
say("    chi=3 point at L_inf=(2,4,6) : %s" % hi_doc)
say("    CONTROL PASS : %s" % (u13 == [LINF] and hi_doc == [1]))

# --------------------------------------------------------- [1] the singlet
say("")
say("[1] THE SINGLET MOVES -- chi at L_inf=(2,4,6), per branch")
say("    branch              alternative  chi(e1,e3,e5,e7)  type  odd-one-out  polar(L_inf)")
for nm, tb in BRANCH:
    viol = assoc_violations(tb)
    c = chi_of(tb, LINF)
    vals = tuple(c[p] for p in [1, 3, 5, 7])
    odd = [p for p in c if list(vals).count(c[p]) == 1]
    au = perm_auts(tb)
    pol = polarity(tb, au) if len(au) == 21 else None
    say("    %-19s %-12s %-17s %-5s %-12s %s"
        % (nm, "yes" if viol == 0 else "no(%d)" % viol, str(vals),
           chi_type(vals), str(odd),
           str(pol[LINF]) if pol else "n/a |Aut|=%d" % len(au)))
say("    -> sec 13 was built on the DOC row, whose odd-one-out is e_1 with")
say("       chi=3 (maximally coherent, the word 'singlet' in sec 13).")
say("    -> on branch 2 the odd-one-out is e_7, and its chi is 0, NOT 3.")
say("       So the marked point after repair is maximally INCOHERENT with")
say("       L_inf. The 1+3 shape survives; the sign of the reading inverts.")
say("    -> branch 1 (the single flip) is the only repair keeping chi=3.")

# ------------------------------------ [2] are chi and polarity independent?
say("")
say("[2] INDEPENDENCE TEST A -- is chi-argmax an independent selector, or is")
say("    it forced to equal the polar point?")
say("    Mechanism to beat: chi is a function of (table, L_inf) alone, hence")
say("    invariant under Stab_Aut(L_inf); that subgroup has point orbits")
say("    1+3+3, so a chi-argmax consisting of a single point MUST be the")
say("    fixed point, i.e. the polar point. Checked over branches x lines:")
agree = 0
total = 0
for nm, tb in BRANCH:
    au = perm_auts(tb)
    if len(au) != 21:
        say("      %-19s |Aut|=%d -> no polarity, skipped" % (nm, len(au)))
        continue
    pol = polarity(tb, au)
    for L in LINES:
        c = chi_of(tb, L)
        vals = [c[p] for p in sorted(c)]
        odd = [p for p in sorted(c) if vals.count(c[p]) == 1]
        total += 1
        if odd == [pol[L]]:
            agree += 1
say("      chi odd-one-out == polar point : %d / %d" % (agree, total))
say("      (the 7 non-matches are the all-different lines, where no point is")
say("       the odd one out; on every 1+3 line the match is forced)")
say("    VERDICT: chi and polarity are NOT two independent witnesses.")
say("             They are two readings of one object (same-source).")

# ----------------------------------------------- [3] the frame-side selector
say("")
say("[3] INDEPENDENCE TEST B -- where does the e_7 of W^2 come from?")
say("    W^2 sec 3.2-3.4 uses the embedding F_2^3 -> {0,1}^3 in R^3, in which")
say("    e_7=(111) is the unique odd-weight degree-3 hub. That embedding needs")
say("    a BASIS. Enumerate all unordered bases and their hub = xor of basis:")
frames = {}
for B in combinations(PTS, 3):
    a, b, c = B
    if a ^ b == c:
        continue          # collinear, hence dependent
    frames.setdefault(a ^ b ^ c, []).append(B)
for h in sorted(frames):
    say("        hub e_%d : %d bases %s" % (h, len(frames[h]), frames[h]))
say("    -> every point is the hub of exactly 4 bases; the hub is pure frame")
say("       data and carries no information about the multiplication table.")
say("    -> so 'W^2 says e_7' is by itself a LABELLING CONVENTION, not a")
say("       derivation. It is the SC marked centre v_0 of the sec 11 label")
say("       table, entering from the cobordism side, as sec 12 note 3 states.")

# --------------------------- [4] does the algebra distinguish one frame?
say("")
say("[4] Given the branch-2 table AND hub e_7, how do the 4 bases with hub")
say("    e_7 split under Stab_Aut(e_7)?")
A2 = perm_auts(B2)
S7 = [g for g in A2 if g[7] == 7]
say("      |Aut(B2)| = %d   |Stab(e_7)| = %d" % (len(A2), len(S7)))
say("      Stab(e_7) point orbits : %s"
    % sorted([sorted(o) for o in
              {frozenset(g[p] for g in S7) for p in PTS}], key=len))
seen = set()
orbs = []
for B in frames[7]:
    key = frozenset(tuple(sorted(g[p] for p in B)) for g in S7)
    if key not in seen:
        seen.add(key)
        orbs.append(sorted(key))
for o in orbs:
    say("      orbit size %d : %s" % (len(o), o))
say("    W^2 sec 3.2 uses basis (1,2,4). Its orbit size:")
for o in orbs:
    if (1, 2, 4) in o:
        say("      -> %d" % len(o))
say("    the singleton orbit, if any, is the one frame the algebra itself")
say("    distinguishes:")
for o in orbs:
    if len(o) == 1:
        say("      -> %s" % (o[0],))

# ------------------------------------- [5] section 13 rebuilt on singlet e_7
say("")
say("[5] SECTION 13 REBUILT WITH singlet = e_7 ON THE BRANCH-2 TABLE")
s = 7
say("    5a. complex coordinates C_k = (matter m in L_inf, force f = s xor m)")
trip = []
for m in sorted(LINF):
    f = s ^ m
    trip.append(f)
    say("        matter e_%d  force e_%d = e_%d xor e_%d  {%d,%d,%d} is a line: %s"
        % (m, f, s, m, m, f, s, tuple(sorted((m, f, s))) in LINES))
say("        triplet = %s   (old sec 13 triplet on singlet e_1 was [3,5,7])"
    % sorted(trip))
say("        triplet == the non-L_inf, non-e_7 Stab_Aut(L_inf) orbit : %s"
    % (sorted(trip) == sorted([p for p in PTS if p not in LINF and p != 7])))
say("        NOTE: {m, s xor m, s} is a Fano line BY CONSTRUCTION, so 'the")
say("              C_k are the star lines through the singlet' is a tautology,")
say("              not a check. It held equally for the old singlet e_1. What")
say("              is new: star(singlet) now COINCIDES with star(e_7) of W^2")
say("              sec 3.2; under singlet e_1 they were two different stars.")

say("")
say("    5a2. CD split O = H + H*e_s needs H = span(1, L_inf) closed.")
closed = all(B2[(a, b)][1] in LINF
             for a in LINF for b in LINF if a != b)
say("        {0} u L_inf closed under branch-2 multiplication : %s" % closed)
say("        s = e_%d lies outside H : %s" % (s, s not in LINF))
say("        dim H + dim H*e_s = 4 + 4 = 8 : %s" % (closed and s not in LINF))

say("")
say("    5b. is J(x) = e_s * x a complex structure on the other 6 units?")
ok = True
for x in PTS:
    if x == s:
        continue
    s1, u = B2[(s, x)]
    s2, v = B2[(s, u)]
    if not (v == x and s1 * s2 == -1):
        ok = False
        say("        FAIL at x=e_%d : J^2 gives %+d e_%d" % (x, s1 * s2, v))
say("        J^2 = -Id on the 6-dim complement : %s" % ok)

say("")
say("    5c. SU(2) from L_inf: are the commutators cyclic?")
for (a, b) in [(2, 4), (4, 6), (6, 2)]:
    sg, c = B2[(a, b)]
    say("        [e_%d,e_%d] = 2*(%+d) e_%d" % (a, b, sg, c))
say("        branch 2 does not flip the line (2,4,6), so these signs are")
say("        unchanged from the document; the su(2) claim survives verbatim.")

say("")
say("    5d. triplet overflow: do triplet products land in L_inf?")
for (a, b) in combinations(sorted(trip), 2):
    sg, c = B2[(a, b)]
    say("        e_%d * e_%d = %+d e_%d   in L_inf: %s"
        % (a, b, sg, c, c in LINF))
say("        doc sec 13 printed e3*e5=+e6, e5*e7=+e2, e3*e7=-e4 for the OLD")
say("        triplet {3,5,7}; the new triplet {1,3,5} needs the row above.")

# --------------------------------------------------- [6] what is not settled
say("")
say("[6] NOT SETTLED BY THIS SCRIPT")
say("    - Stab_{G_2}(e_s) = SU(3) is Guenaydin-Gursey and holds for ANY unit")
say("      imaginary of a genuine octonion algebra. It is void on the document")
say("      table (not octonion) and valid on any repaired table. The repair")
say("      therefore RESTORES sec 13 rather than altering its group content.")
say("      This script checks only the F_2 skeleton; it does not build G_2.")
say("    - Whether the SC side independently forces hub = v_0 = e_7, as")
say("      opposed to fixing it by convention, is a question about W^2/SC.")
say("      Section [3] shows this table cannot answer it.")
say("    - Branch 2 was SELECTED because it makes polar(L_inf) = e_7. That")
say("      same coincidence cannot then be cited as evidence for branch 2.")

say("")
say("=" * 76)

with io.open("s13_singlet_after_repair_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
