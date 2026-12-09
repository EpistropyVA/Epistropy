"""Is a line orientation of the Fano plane octonionic iff it extends to an orientation of a handshake torus?

Scope: one Fano A on points 1..7 (lines as in does_the_octonion_table_order_e2_before_e4.py), its 8
no-common-block partners B (torus A u B, 14 faces), Z coefficients for face orientation, real
coefficients for the algebra. All 2^7 orientations of A's lines are enumerated.

Arm (independent of which_handshake_torus_does_the_octonion_sign_choose.py): "octonionic" is decided
by the associator being alternating (algebraic test, no re-signing orbit, no literature count);
"torus-extendable" is decided by Z-cycles on each A u B. The two sets are compared element by element.
Also: orbit types of Aut(A) (168) on the 8 partners and on the 8 even-on-every-line sign patterns,
and whether Aut(table) equals (not just lies in) Stab(B) for the chosen table.
"""
import itertools
import numpy as np

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
PTS = range(1, 8)
A = {frozenset(l) for l in LINES}


def perm_sign(seq):
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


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
    ok1 = np.allclose(assoc + assoc.transpose(1, 0, 2, 3), 0)  # (x,y,z) = -(y,x,z)
    ok2 = np.allclose(assoc + assoc.transpose(0, 2, 1, 3), 0)  # (x,y,z) = -(x,z,y)
    return ok1 and ok2


triples = [frozenset(t) for t in itertools.combinations(PTS, 3)]


def is_sts(blocks):
    pairs = set()
    for b in blocks:
        for pr in itertools.combinations(sorted(b), 2):
            if pr in pairs:
                return False
            pairs.add(pr)
    return len(pairs) == 21


fanos = [frozenset(c) for c in itertools.combinations(triples, 7) if is_sts(c)]
partners = [F for F in fanos if not (F & A)]


def z_cycles(faces):
    faces = [tuple(sorted(f)) for f in faces]
    out = []
    for s in itertools.product((1, -1), repeat=len(faces)):
        bd = {}
        for sg, (a, b, c) in zip(s, faces):
            for e, co in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
                bd[e] = bd.get(e, 0) + sg * co
        if all(v == 0 for v in bd.values()):
            out.append(dict(zip(faces, s)))
    return out


A_sorted = [tuple(sorted(l)) for l in LINES]
torus_restrictions = {}
for k, B in enumerate(partners):
    for o in z_cycles(list(A) + list(B)):
        torus_restrictions.setdefault(tuple(o[f] for f in A_sorted), []).append(k)

octonionic = set()
for flips in itertools.product((0, 1), repeat=7):
    oriented = [(a, c, b) if f else (a, b, c) for (a, b, c), f in zip(LINES, flips)]
    if is_alternative(mult_table(oriented)):
        octonionic.add(tuple(perm_sign(o) for o in oriented))

T = set(torus_restrictions)
print("orientations enumerated: 128")
print("octonionic (alternating associator):", len(octonionic))
print("torus restrictions (distinct):", len(T), "| partners per restriction:",
      sorted({len(v) for v in torus_restrictions.values()}))
print("octonionic == torus-extendable:", octonionic == T,
      "| oct - T:", len(octonionic - T), "| T - oct:", len(T - octonionic))

# Aut(A) as point permutations, orbit types
def img(F, p):
    return frozenset(frozenset(p[x] for x in b) for b in F)
autA = [dict(zip(PTS, q)) for q in itertools.permutations(PTS) if img(A, dict(zip(PTS, q))) == A]
print("|Aut(A)|:", len(autA))
orb = set(tuple(sorted(partners.index(img(B, p)) for p in autA)) for B in partners)
print("orbits on 8 partners:", sorted(len(set(o)) for o in orb))
even = [s for s in itertools.product((1, -1), repeat=7)
        if all(s[x - 1] * s[y - 1] * s[z - 1] == 1 for x, y, z in LINES)]
def act_sign(s, p):  # (p.s)_{p(i)} = s_i
    t = [0] * 7
    for i in PTS:
        t[p[i] - 1] = s[i - 1]
    return tuple(t)
seen, orbit_sizes = set(), []
for s in even:
    if s in seen:
        continue
    o = {act_sign(s, p) for p in autA}
    seen |= o
    orbit_sizes.append(len(o))
print("even sign patterns:", len(even), "| orbits under Aut(A):", sorted(orbit_sizes))

# Aut(table) vs Stab(B) for the second-branch table
FL = (1, 0, 0, 1, 0, 0, 0)
ORI = [(a, c, b) if f else (a, b, c) for (a, b, c), f in zip(LINES, FL)]
cyc = set()
for x, y, z in ORI:
    cyc |= {(x, y, z), (y, z, x), (z, x, y)}
aut_tab = [p for p in autA if all((p[x], p[y], p[z]) in cyc for x, y, z in ORI)]
key = lambda p: tuple(p[i] for i in PTS)
for k, B in enumerate(partners):
    stab = [p for p in autA if img(B, p) == B]
    if {key(p) for p in aut_tab} <= {key(p) for p in stab}:
        print(f"partner {k}: |Stab_AutA(B)|={len(stab)} |Aut(table)|={len(aut_tab)} equal:",
              {key(p) for p in stab} == {key(p) for p in aut_tab})
