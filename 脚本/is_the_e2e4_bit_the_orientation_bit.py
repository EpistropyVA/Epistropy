"""Decides whether two Z/2 "free bits" in the framework are the same bit:

  (A) orientation bit: choice of o vs -o on a 14-face closed surface built
      from two block-disjoint Steiner triple systems (STS(7)) on 7 points
      (`staged_parity_and_Z_check.py`).
  (B) sigma bit: e2-before-e4 vs e4-before-e2, i.e. the point permutation
      sigma = (e2 e4)(e3 e5), fixing e1, e6, e7, that lifts to a signed
      automorphism of the second-branch octonion table when L_inf =
      {e2,e4,e6}, circle = {e3,e5,e6}, e7, e1 are each fixed as sets/points
      (`does_the_octonion_table_order_e2_before_e4.py`, its block C).

Relabelling check (done first, not assumed): the octonion script's Fano
plane A uses point labels 1..7; subtracting 1 from every label gives a
7-point (0..6) triple system. This script rebuilds `staged_parity_and_
Z_check.py`'s own STS(7)-enumeration (verbatim algorithm, same TRIPLES
order) and confirms by direct set equality that staged_parity's base
plane A (the first STS(7) produced by that backtracking) is exactly the
octonion table's Fano plane under this label shift. So no further
relabelling is needed to compare the two: octonion label i <-> point
i-1. `handshake_edge_sets_all_partners.py`'s "standard" Fano plane is
DIFFERENT (a distinct labelled STS(7), built by the {i,i+1,i+3} mod 7
cyclic formula on points 0..6); it is one of A's 8 no-common-block
partners (found here to be partner index 1 in this script's own listing)
but it is not A itself, so its own list of "8 handshake partners" is not
directly reusable here -- this script recomputes the 8 no-common-block
partners of A from scratch.

Scope: the octonion table's own Fano plane A (points 0..6 after the
label shift) and its 8 no-common-block partners B_0..B_7, each combined
with A into a 14-face closed surface exactly as in
`staged_parity_and_Z_check.py` (same dZ convention: face (v0<v1<v2)
boundary = [v1v2] - [v0v2] + [v0v1]); Z coefficients only (no F2).

Readings, one per question in the task:
  Q1: for each B_i, does sigma (as a point permutation, ignoring
      octonion signs) map A's line set to itself AND B_i's line set to
      itself? If not, which partner does it send B_i to?
  Q2: for every sigma-stable surface, push the Z-cycle o forward under
      sigma and check the result is +o or -o (asserted to be one of the
      two; anything else is a bug).
  Q3: is the octonion table's own cyclic orientation of A's 7 lines
      (e_a e_b = +e_c => ordered triple (a,b,c), already increasing for
      every one of A's 7 lines in this table) equal to o restricted to
      A's 7 faces, to -o restricted, or neither (mixed), on each of the
      8 surfaces?
  Q4: do the 8 sign-pattern lifts with point-permutation = identity
      (the "id" branch of the 16 = 8 x {id, sigma} fixers found by the
      octonion script's block C) act on the surface at all?

Controls: identity permutation is checked to give +o. The full
setwise stabilizer in S_7 of each 14-face surface (mixing A's and B_i's
triangles freely, i.e. not required to preserve the A/B split) is
enumerated by brute force over all 5040 permutations, and its
orientation character (how many elements send o to +o vs -o) is
reported, to see whether an orientation-reversing simplicial
automorphism exists anywhere in that group (context for where sigma's
verdict sits, since sigma itself is checked separately for membership
in this stabilizer).

Output: printed table plus
`is_the_e2e4_bit_the_orientation_bit_results.txt` (UTF-8, third person,
no personal pronouns).
"""

from itertools import combinations, permutations, product

PTS = list(range(7))
TRIPLES = list(combinations(PTS, 3))


def all_sts():
    """All Steiner triple systems on 7 points, verbatim algorithm and
    TRIPLES order from staged_parity_and_Z_check.py's all_sts(), so that
    "the first one found" is reproducible and comparable."""
    out = []

    def rec(chosen, used, start):
        if len(chosen) == 7:
            out.append(frozenset(frozenset(t) for t in chosen))
            return
        for i in range(start, len(TRIPLES)):
            t = TRIPLES[i]
            pairs = set(combinations(t, 2))
            if pairs & used:
                continue
            rec(chosen + [t], used | pairs, i + 1)

    rec([], set(), 0)
    return out


# --- relabelling check -------------------------------------------------

OCTONION_LINES_1INDEXED = [
    (1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6),
]
A_LINES_0INDEXED = [tuple(x - 1 for x in t) for t in OCTONION_LINES_1INDEXED]
A = frozenset(frozenset(t) for t in A_LINES_0INDEXED)

S = all_sts()
staged_parity_A = S[0]  # first STS(7) produced by staged_parity's own loop order

relabelling_confirmed = (staged_parity_A == A)


def standard_cyclic_fano():
    return frozenset(
        frozenset({i % 7, (i + 1) % 7, (i + 3) % 7}) for i in range(7)
    )


HANDSHAKE_STANDARD = standard_cyclic_fano()
handshake_standard_is_A = (HANDSHAKE_STANDARD == A)

partners = [X for X in S if X != A and len(X & A) == 0]
handshake_standard_partner_index = None
for i, B in enumerate(partners):
    if B == HANDSHAKE_STANDARD:
        handshake_standard_partner_index = i
        break

# --- sigma as a point permutation on 0-indexed points -------------------
# 1-indexed: sigma fixes e1, e6, e7; swaps e2<->e4, e3<->e5.
# 0-indexed (point = label - 1): fixes 0, 5, 6; swaps 1<->3, 2<->4.
SIGMA = {0: 0, 1: 3, 2: 4, 3: 1, 4: 2, 5: 5, 6: 6}


def apply_perm_to_sts(sts, perm):
    return frozenset(frozenset(perm[x] for x in block) for block in sts)


sigma_fixes_A = (apply_perm_to_sts(A, SIGMA) == A)

# --- Z-boundary machinery, identical convention to staged_parity_and_Z_check.py
E = sorted(combinations(PTS, 2))
EI = {e: i for i, e in enumerate(E)}


def dZ(tri):
    v0, v1, v2 = tri
    out = [0] * 21
    out[EI[(v1, v2)]] += 1
    out[EI[(v0, v2)]] -= 1
    out[EI[(v0, v1)]] += 1
    return out


def z_cycles_for_surface(faces):
    """faces: list of 14 sorted triples. Returns list of Z-solutions
    (each a length-14 tuple of +-1) with zero boundary."""
    D = [dZ(f) for f in faces]
    sols = []
    for signs in product((1, -1), repeat=len(faces)):
        acc = [0] * 21
        for s, d in zip(signs, D):
            for i, x in enumerate(d):
                acc[i] += s * x
        if not any(acc):
            sols.append(signs)
    return sols


def push_face(perm, face):
    """Push a signed face forward under a point permutation; returns
    (new sorted face, sign relative to that face's reference orientation)."""
    a, b, c = face
    pa, pb, pc = perm[a], perm[b], perm[c]
    ordered = [pa, pb, pc]
    ref = tuple(sorted(ordered))
    pos = {v: i for i, v in enumerate(ref)}
    order = [pos[v] for v in ordered]
    inversions = sum(1 for i in range(3) for j in range(i + 1, 3) if order[i] > order[j])
    sign = 1 if inversions % 2 == 0 else -1
    return ref, sign


def push_cycle(perm, faces, coeffs):
    acc = {}
    for f, c in zip(faces, coeffs):
        nf, sgn = push_face(perm, f)
        acc[nf] = acc.get(nf, 0) + sgn * c
    return tuple(acc.get(f, 0) for f in faces)


def full_stabilizer(faces):
    """All permutations of the 7 points that map the 14-face set to
    itself, mixing A's and B's triangles freely (not required to
    preserve the A/B split)."""
    face_set = set(faces)
    stab = []
    for p in permutations(PTS):
        perm = {i: p[i] for i in PTS}
        mapped = set(tuple(sorted(perm[x] for x in f)) for f in faces)
        if mapped == face_set:
            stab.append(perm)
    return stab


def orientation_character(stab, faces, o):
    preserve = reverse = neither = 0
    reverser_example = None
    for perm in stab:
        res = push_cycle(perm, faces, o)
        if res == o:
            preserve += 1
        elif res == tuple(-x for x in o):
            reverse += 1
            if reverser_example is None:
                reverser_example = perm
        else:
            neither += 1
    return preserve, reverse, neither, reverser_example


A_SORTED = sorted(tuple(sorted(b)) for b in A)
TABLE_ORIENTATION_ON_A = (1,) * 7  # every one of A's 7 lines is already listed
                                    # increasing in OCTONION_LINES_1INDEXED / A_LINES_0INDEXED,
                                    # i.e. coefficient +1 in the dZ reference (sorted) convention

lines = []


def log(s=""):
    print(s)
    lines.append(s)


log("=== Relabelling check: octonion Fano (label i -> point i-1) vs staged_parity's own A ===")
log(f"octonion A (0-indexed): {A_SORTED}")
log(f"staged_parity's own first-found STS(7) == octonion A: {relabelling_confirmed}")
log(f"handshake_edge_sets_all_partners.py's cyclic standard Fano == octonion A: {handshake_standard_is_A}")
log(f"handshake's cyclic standard Fano is A's partner index: {handshake_standard_partner_index} "
    f"(so handshake's own 8-partner list is partners of a DIFFERENT base plane and is not reused here)")
log("")

log("=== sigma as a point permutation (0-indexed: fixes 0,5,6; swaps 1<->3, 2<->4) ===")
log(f"sigma(A) == A: {sigma_fixes_A}")
log("")

log("=== Q1: for each of A's 8 no-common-block partners B_i, is A u B_i sigma-stable "
    "(sigma maps A's lines to A's lines AND B_i's lines to B_i's lines)? ===")
partner_info = []
sigma_stable_indices = []
for i, B in enumerate(partners):
    sigB = apply_perm_to_sts(B, SIGMA)
    stable = (sigB == B)
    moved_to = None
    if not stable:
        for j, B2 in enumerate(partners):
            if sigB == B2:
                moved_to = j
                break
    partner_info.append({"index": i, "B": sorted(tuple(sorted(b)) for b in B),
                          "sigma_stable": stable, "moved_to": moved_to})
    if stable:
        sigma_stable_indices.append(i)
    log(f"partner {i}: B_i = {sorted(tuple(sorted(b)) for b in B)}")
    log(f"  sigma(B_i) == B_i (surface sigma-stable): {stable}"
        + ("" if stable else f"  -> sigma sends B_{i} to partner index {moved_to}"))
log(f"sigma-stable partners: {sigma_stable_indices} (empty means no surface in this set is sigma-stable)")
log("")

log("=== Q2 (only meaningful on sigma-stable surfaces; none exist here per Q1) ===")
if not sigma_stable_indices:
    log("no sigma-stable surface among the 8 -> Q2 is vacuous for this set (nothing to push forward on)")
else:
    for i in sigma_stable_indices:
        B = partners[i]
        faces = A_SORTED + sorted(tuple(sorted(b)) for b in B)
        sols = z_cycles_for_surface(faces)
        o = sols[0]
        pushed = push_cycle(SIGMA, faces, o)
        verdict = "+o" if pushed == o else ("-o" if pushed == tuple(-x for x in o) else "NEITHER (bug)")
        log(f"partner {i}: sigma . o = {verdict}")
        assert pushed == o or pushed == tuple(-x for x in o), "bug: sigma . o is neither +o nor -o"
log("")

log("=== Q3: table orientation of A's 7 lines vs o|_A on each of the 8 surfaces ===")
q3_results = []
for i, B in enumerate(partners):
    faces = A_SORTED + sorted(tuple(sorted(b)) for b in B)
    sols = z_cycles_for_surface(faces)
    o = sols[0]
    oA = o[:7]
    neg_oA = tuple(-x for x in oA)
    if oA == TABLE_ORIENTATION_ON_A:
        verdict = "+o"
    elif neg_oA == TABLE_ORIENTATION_ON_A:
        verdict = "-o"
    else:
        verdict = "mixed"
    q3_results.append(verdict)
    log(f"partner {i}: num Z-solutions={len(sols)}, o|_A={oA}, table orientation on A = {verdict}")
log("")

log("=== Q4: do the 8 sign-pattern lifts with point-permutation = identity act on the surface? ===")
log("point-permutation = identity means these 8 lifts move no point and no face at all; "
    "action on any surface's faces is the identity map, trivially +o")
identity_perm = {p: p for p in PTS}
test_faces = A_SORTED + sorted(tuple(sorted(b)) for b in partners[0])
test_o = z_cycles_for_surface(test_faces)[0]
pushed_id = push_cycle(identity_perm, test_faces, test_o)
log(f"identity push-forward of o on partner 0's surface == o: {pushed_id == test_o} (control)")
log("")

log("=== Controls: full setwise stabilizer in S_7 and its orientation character, one surface per partner ===")
any_reverser_found = False
for i, B in enumerate(partners):
    faces = A_SORTED + sorted(tuple(sorted(b)) for b in B)
    sols = z_cycles_for_surface(faces)
    o = sols[0]
    stab = full_stabilizer(faces)
    preserve, reverse, neither, reverser = orientation_character(stab, faces, o)
    in_stab = SIGMA in stab
    log(f"partner {i}: |full stabilizer in S_7| = {len(stab)}, preserve={preserve}, reverse={reverse}, "
        f"neither(bug)={neither}, sigma in this stabilizer: {in_stab}")
    if reverse > 0:
        any_reverser_found = True
        log(f"    orientation-reversing example on partner {i}: {reverser}")
log(f"orientation-reversing simplicial automorphism found anywhere in the 8 stabilizers: {any_reverser_found}")
if not any_reverser_found:
    log("none found (all 8 full stabilizers, size 42 each, preserve o on every element)")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
