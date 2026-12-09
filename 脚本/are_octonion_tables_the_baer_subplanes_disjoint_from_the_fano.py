"""Are octonionic orientations of a Fano plane exactly the Baer subplanes of PG(2,4) disjoint from it?

Scope: q=4, one Fano A = lines of PG(2,2) sitting in PG(2,4) as the point set B with F2
coordinates (7 of the 21 points). F4 = {0,1,w,w^2}, w^2 = w+1, represented as ints 0,1,2,3
with addition = XOR and multiplication table 2*2=3, 2*3=1, 3*3=2 (w*w=w^2, w*w^2=1, w^2*w^2=w).
Point labels for A reuse label(v) = v0 + 2*v1 + 4*v2 for v = (v0,v1,v2) in F2^3, matching the
LINES list and is_alternative()/mult_table() alternativity test of
is_octonionic_the_same_as_torus_extendable.py (label n <-> its 3-bit vector, XOR-closed lines).
which_handshake_torus_does_the_octonion_sign_choose.py supplies the pure-automorphism ->
no-common-block-partner logic reused for M4.

Readings: M1 GL(3,2) orbits on the 21 points/lines/edges; M2 phi = (p,q) -> [p+wq] properties;
M3 count of all Baer subplanes of PG(2,4), of the ones disjoint from B, and their conversion
via phi to line orientations of A, checked element by element against the octonionic set;
M4 which no-common-block partner each octonionic orientation's 21 pure automorphisms fix, and
whether paired disjoint Baer subplanes map to the same partner.
"""
import itertools

# ---------- F4 arithmetic: ints 0,1,2,3 <-> 0,1,w,w^2. Addition = XOR. ----------
F4_MUL = {
    (0, 0): 0, (0, 1): 0, (0, 2): 0, (0, 3): 0,
    (1, 0): 0, (1, 1): 1, (1, 2): 2, (1, 3): 3,
    (2, 0): 0, (2, 1): 2, (2, 2): 3, (2, 3): 1,
    (3, 0): 0, (3, 1): 3, (3, 2): 1, (3, 3): 2,
}


def f4mul(a, b):
    return F4_MUL[(a, b)]


def f4add(a, b):
    return a ^ b


def vec_add(u, v):
    return tuple(f4add(a, b) for a, b in zip(u, v))


def vec_scale(c, v):
    return tuple(f4mul(c, x) for x in v)


def dot(u, v):
    s = 0
    for a, b in zip(u, v):
        s = f4add(s, f4mul(a, b))
    return s


def canon(v):
    for x in v:
        if x != 0:
            inv = {1: 1, 2: 3, 3: 2}[x]
            return vec_scale(inv, v)
    raise ValueError("zero vector has no canonical form")


ALL_F4_VECS = [t for t in itertools.product(range(4), repeat=3) if any(t)]
POINTS = sorted({canon(v) for v in ALL_F4_VECS})
assert len(POINTS) == 21

LINES_PG24 = []
for n in POINTS:
    L = frozenset(x for x in POINTS if dot(x, n) == 0)
    assert len(L) == 5
    LINES_PG24.append(L)
LINES_PG24 = list({L for L in LINES_PG24})
assert len(LINES_PG24) == 21

# ---------- Fano A: F2^3 nonzero vectors, label(v) = v0+2v1+4v2, matching reused LINES ----------
F2_VECS = [t for t in itertools.product((0, 1), repeat=3) if any(t)]


def label(v):
    return v[0] + 2 * v[1] + 4 * v[2]


def vector_of(n):
    return (n & 1, (n >> 1) & 1, (n >> 2) & 1)


LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
PTS = range(1, 8)
A = {frozenset(l) for l in LINES}
# sanity: reused LINES are XOR-closed on the label<->vector map defined above
for a, b, c in LINES:
    va, vb, vc = vector_of(a), vector_of(b), vector_of(c)
    assert tuple(x ^ y for x, y in zip(va, vb)) == vc

B = frozenset(tuple(v) for v in F2_VECS)
assert len(B) == 7
assert B <= set(POINTS)

# ---------- GL(3,2): all invertible 3x3 F2 matrices, acting F2-linearly on F4^3 ----------
def matvec_f2(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


def is_invertible_f2(M):
    # brute force: matrix invertible over F2 iff the induced map on F2^3 is a bijection
    seen = set()
    for x in itertools.product((0, 1), repeat=3):
        y = matvec_f2(M, x)
        seen.add(y)
    return len(seen) == 8


GL32 = []
for entries in itertools.product((0, 1), repeat=9):
    M = [list(entries[0:3]), list(entries[3:6]), list(entries[6:9])]
    if is_invertible_f2(M):
        GL32.append(M)
assert len(GL32) == 168


def act_point_f4(M, x):
    # x in F4^3; M has F2 (0/1) entries acting as F4 scalars 0/1
    y = tuple(0 for _ in range(3))
    for i in range(3):
        s = 0
        for j in range(3):
            if M[i][j] == 1:
                s = f4add(s, x[j])
        y = y[:i] + (s,) + y[i + 1:]
    return canon(y)


def act_f2vec(M, v):
    return matvec_f2(M, v)


# =====================================================================
# M1: orbits of GL(3,2) on 21 points, 21 lines, 21 edges of Fano A
# =====================================================================
def orbits_of(elements, act, group):
    remaining = set(elements)
    sizes = []
    while remaining:
        seed = next(iter(remaining))
        orb = {act(g, seed) for g in group}
        assert orb <= set(elements)
        sizes.append(len(orb))
        remaining -= orb
    return sorted(sizes)


pt_orbits = orbits_of(POINTS, act_point_f4, GL32)


def act_line(M, L):
    return frozenset(act_point_f4(M, x) for x in L)


line_orbits = orbits_of(LINES_PG24, act_line, GL32)

EDGES = [frozenset(e) for e in itertools.combinations(F2_VECS, 2)]


def act_edge(M, e):
    return frozenset(act_f2vec(M, v) for v in e)


edge_orbits = orbits_of(EDGES, act_edge, GL32)

# =====================================================================
# M2: phi(p,q) = [p + w q], ordered pairs of distinct nonzero F2^3 vectors
# =====================================================================
ordered_pairs = [(p, q) for p in F2_VECS for q in F2_VECS if p != q]
assert len(ordered_pairs) == 42


def embed(v):
    return tuple(v)


def phi(p, q):
    return canon(vec_add(embed(p), vec_scale(2, embed(q))))


phi_vals = {pair: phi(*pair) for pair in ordered_pairs}
image = set(phi_vals.values())
outside_B = set(POINTS) - B

check_image_eq_outside = (image == outside_B)

fibres = {}
for pair, val in phi_vals.items():
    fibres.setdefault(val, []).append(pair)
check_fibre_size3 = all(len(v) == 3 for v in fibres.values())

check_cyclic = True
for val, pairs in fibres.items():
    (p0, q0) = pairs[0]
    r0 = tuple(a ^ b for a, b in zip(p0, q0))
    expected = {(p0, q0), (q0, r0), (r0, p0)}
    if set(pairs) != expected:
        check_cyclic = False
        break

check_commutes = True
for M in GL32:
    for (p, q), val in phi_vals.items():
        gp, gq = act_f2vec(M, p), act_f2vec(M, q)
        if phi(gp, gq) != act_point_f4(M, val):
            check_commutes = False
            break
    if not check_commutes:
        break

# =====================================================================
# M3: enumerate Baer subplanes of PG(2,4)
# =====================================================================
PT_INDEX = {pt: i for i, pt in enumerate(POINTS)}
LINES_IDX = [frozenset(PT_INDEX[p] for p in L) for L in LINES_PG24]
B_IDX = frozenset(PT_INDEX[p] for p in B)


def is_sts7(triples):
    pairs = set()
    for t in triples:
        for pr in itertools.combinations(sorted(t), 2):
            if pr in pairs:
                return False
            pairs.add(pr)
    return len(pairs) == 21


baer_subplanes = []
for S in itertools.combinations(range(21), 7):
    Sset = frozenset(S)
    triples = []
    ok = True
    for L in LINES_IDX:
        k = len(L & Sset)
        if k not in (1, 3):
            ok = False
            break
        if k == 3:
            triples.append(L & Sset)
    if not ok or len(triples) != 7:
        continue
    if is_sts7(triples):
        baer_subplanes.append(Sset)

n_baer = len(baer_subplanes)
control_B_is_baer = B_IDX in baer_subplanes

disjoint_baer = [S for S in baer_subplanes if not (S & B_IDX)]
n_disjoint = len(disjoint_baer)

# for each Fano line (a,b,c) of A, the extended PG(2,4) line and its 2 outside points
extended = {}
for (a, b, c) in LINES:
    va, vb, vc = vector_of(a), vector_of(b), vector_of(c)
    b3 = frozenset(PT_INDEX[embed(v)] for v in (va, vb, vc))
    match = [L for L in LINES_IDX if (L & B_IDX) == b3]
    assert len(match) == 1
    L = match[0]
    outside2 = L - B_IDX
    assert len(outside2) == 2
    r_fwd = PT_INDEX[phi(va, vb)]
    r_rev = PT_INDEX[phi(vb, va)]
    assert {r_fwd, r_rev} == outside2
    extended[(a, b, c)] = (outside2, r_fwd, r_rev)

check_exactly_one_outside_per_line = True
for S in disjoint_baer:
    for key, (outside2, r_fwd, r_rev) in extended.items():
        if len(S & outside2) != 1:
            check_exactly_one_outside_per_line = False


def orientation_of(S):
    """Return flips tuple (0/1 per LINES entry): 0 = (a,b,c) forward, 1 = (a,c,b) reversed."""
    flips = []
    for (a, b, c) in LINES:
        outside2, r_fwd, r_rev = extended[(a, b, c)]
        hit = S & outside2
        assert len(hit) == 1
        r = next(iter(hit))
        if r == r_fwd:
            flips.append(0)
        elif r == r_rev:
            flips.append(1)
        else:
            raise AssertionError("outside point not in expected pair")
    return tuple(flips)


disjoint_orientations = {S: orientation_of(S) for S in disjoint_baer}

# ---------- reuse mult_table / is_alternative from is_octonionic_the_same_as_torus_extendable.py ----------
import numpy as np


def mult_table(oriented):
    M = np.zeros((8, 8, 8))
    for a in range(8):
        M[0, a, a] = M[a, 0, a] = 1
    for a in range(1, 8):
        M[a, a, 0] = -1
    for x, y, z in oriented:
        for p, q, r in ((x, y, z), (y, z, x), (z, x, y)):
            M[p, q, r] = 1
            M[q, p, r] = -1
    return M


def is_alternative(M):
    def mul(u, v):
        return np.einsum('i,j,ijk->k', u, v, M)

    E = np.eye(8)
    assoc = np.zeros((8, 8, 8, 8))
    for i, j, k in itertools.product(range(8), repeat=3):
        assoc[i, j, k] = mul(mul(E[i], E[j]), E[k]) - mul(E[i], mul(E[j], E[k]))
    ok1 = np.allclose(assoc + assoc.transpose(1, 0, 2, 3), 0)
    ok2 = np.allclose(assoc + assoc.transpose(0, 2, 1, 3), 0)
    return ok1 and ok2


def perm_sign(seq):
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def flips_to_oriented(flips):
    return [(a, c, b) if f else (a, b, c) for (a, b, c), f in zip(LINES, flips)]


octonionic = set()
for flips in itertools.product((0, 1), repeat=7):
    oriented = flips_to_oriented(flips)
    if is_alternative(mult_table(oriented)):
        octonionic.add(tuple(perm_sign(o) for o in oriented))

disjoint_baer_octonionic = {}
for S, flips in disjoint_orientations.items():
    oriented = flips_to_oriented(flips)
    sign_key = tuple(perm_sign(o) for o in oriented)
    disjoint_baer_octonionic[S] = (flips, sign_key, sign_key in octonionic)

n_disjoint_octonionic = sum(1 for v in disjoint_baer_octonionic.values() if v[2])
hit_signs = {v[1] for v in disjoint_baer_octonionic.values() if v[2]}
n_octonionic_not_hit = len(octonionic - hit_signs)

# partitions B u B' u B'' of all 21 points, with B', B'' disjoint from B and each other
partitions = []
disjoint_list = list(disjoint_baer)
for i in range(len(disjoint_list)):
    for j in range(i + 1, len(disjoint_list)):
        Bp, Bpp = disjoint_list[i], disjoint_list[j]
        if not (Bp & Bpp) and (Bp | Bpp | B_IDX) == frozenset(range(21)):
            partitions.append((Bp, Bpp))

partition_reversed_check = []
for Bp, Bpp in partitions:
    fp = disjoint_orientations[Bp]
    fpp = disjoint_orientations[Bpp]
    is_full_reverse = all(x != y for x, y in zip(fp, fpp))
    partition_reversed_check.append((fp, fpp, is_full_reverse))

# =====================================================================
# M4: for each octonionic orientation among the disjoint Baer subplanes, which
# no-common-block partner is fixed by its 21 pure automorphisms
# =====================================================================
triples7 = [frozenset(t) for t in itertools.combinations(PTS, 3)]


def is_sts(blocks):
    pairs = set()
    for b in blocks:
        for pr in itertools.combinations(sorted(b), 2):
            if pr in pairs:
                return False
            pairs.add(pr)
    return len(pairs) == 21


fanos = [frozenset(c) for c in itertools.combinations(triples7, 7) if is_sts(c)]
partners = [F for F in fanos if not (F & A)]


def img(F, p):
    return frozenset(frozenset(p[x] for x in b) for b in F)


def pure_autos_for(oriented):
    cyc = set()
    for x, y, z in oriented:
        cyc |= {(x, y, z), (y, z, x), (z, x, y)}
    autA = [dict(zip(PTS, q)) for q in itertools.permutations(PTS) if img(A, dict(zip(PTS, q))) == A]
    G = [p for p in autA if all((p[x], p[y], p[z]) in cyc for x, y, z in oriented)]
    return G


def fixed_partner_index(G):
    fixed = [i for i, Bp in enumerate(partners) if all(img(Bp, p) == Bp for p in G)]
    return fixed


m4_rows = []
for S, (flips, sign_key, is_oct) in disjoint_baer_octonionic.items():
    if not is_oct:
        continue
    oriented = flips_to_oriented(flips)
    G = pure_autos_for(oriented)
    fixed = fixed_partner_index(G)
    m4_rows.append((S, len(G), fixed))

m4_partition_same_partner = []
for Bp, Bpp in partitions:
    if Bp in disjoint_baer_octonionic and Bpp in disjoint_baer_octonionic:
        octp = disjoint_baer_octonionic[Bp][2]
        octpp = disjoint_baer_octonionic[Bpp][2]
        if octp and octpp:
            Gp = pure_autos_for(flips_to_oriented(disjoint_baer_octonionic[Bp][0]))
            Gpp = pure_autos_for(flips_to_oriented(disjoint_baer_octonionic[Bpp][0]))
            fp = fixed_partner_index(Gp)
            fpp = fixed_partner_index(Gpp)
            m4_partition_same_partner.append((fp, fpp, fp == fpp))

# =====================================================================
# report
# =====================================================================
with open("are_octonion_tables_the_baer_subplanes_disjoint_from_the_fano_results.txt", "w",
          encoding="utf-8") as f:
    def p(*args):
        line = " ".join(str(a) for a in args)
        print(line)
        f.write(line + "\n")

    p("=== M1: GL(3,2) orbits ===")
    p("orbits on 21 points:", pt_orbits)
    p("orbits on 21 lines:", line_orbits)
    p("orbits on 21 edges of Fano A:", edge_orbits)

    p()
    p("=== M2: phi(p,q) = [p + w q] ===")
    p("image equals 14 points outside B:", check_image_eq_outside,
      "| |image|=", len(image), "| |outside_B|=", len(outside_B))
    p("all fibres size 3:", check_fibre_size3)
    p("each fibre = cyclic class {(p,q),(q,p+q),(p+q,p)}:", check_cyclic)
    p("phi commutes with GL(3,2):", check_commutes)

    p()
    p("=== M3: Baer subplanes of PG(2,4) ===")
    p("total Baer subplanes found:", n_baer)
    p("control: B itself is among them:", control_B_is_baer)
    p("Baer subplanes disjoint from B:", n_disjoint)
    p("each disjoint Baer subplane meets every extended B-line outside-pair exactly once:",
      check_exactly_one_outside_per_line)
    p("octonionic orientations total (from is_alternative over all 2^7):", len(octonionic))
    p("disjoint Baer subplanes whose induced orientation is octonionic:", n_disjoint_octonionic,
      "of", n_disjoint)
    p("distinct octonionic sign-patterns hit by disjoint Baer subplanes:", len(hit_signs))
    p("octonionic orientations not hit by any disjoint Baer subplane:", n_octonionic_not_hit)
    p("partitions B u B' u B'' found among pairs of disjoint Baer subplanes:", len(partitions))
    for k, (fp, fpp, rev) in enumerate(partition_reversed_check):
        p(f"  partition {k}: flips(B')={fp} flips(B'')={fpp} B''=full-reverse-of-B':", rev)

    p()
    p("=== M4: octonionic orientation -> fixed no-common-block partner ===")
    p("no-common-block partners of A:", len(partners))
    for S, ngen, fixed in m4_rows:
        p("disjoint Baer subplane (point idx set):", sorted(S), "| |pure autos|=", ngen,
          "| fixed partner idx (should be singleton):", fixed)
    for k, (fp, fpp, same) in enumerate(m4_partition_same_partner):
        p(f"  partition {k}: B' fixes partner(s)", fp, "B'' fixes partner(s)", fpp,
          "| same partner:", same)

    p()
    p("=== element-by-element correspondence check ===")
    p("all disjoint Baer subplanes give octonionic orientations:", n_disjoint_octonionic == n_disjoint)
    p("all octonionic orientations are hit by some disjoint Baer subplane:", n_octonionic_not_hit == 0)
    p("bijection disjoint-Baer <-> octonionic-orientation (set equality, not just count match):",
      n_disjoint_octonionic == n_disjoint and n_octonionic_not_hit == 0 and
      len(hit_signs) == len(octonionic) == n_disjoint)
