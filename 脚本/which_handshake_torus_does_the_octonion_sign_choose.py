"""Spot-check (independent implementation) of is_the_e2e4_bit_the_orientation_bit.py Q1/Q3.
Prediction under test: the 21-element pure-permutation automorphism group of the second-branch
octonion table fixes exactly one no-common-block partner B_k, and on A u B_k the table's line
orientation equals +/- o|_A (not mixed). Points 1..7, labels as in does_the_octonion_table_order_e2_before_e4.py.
Readings: pure autos 21; fixed partner exactly one (index 5), table = +o there, mixed on the other 7;
sigma (e2<->e4, e3<->e5) fixes A and no partner; all 2^7 basis re-signings land 16 per partner
(8 partners x 2 orientations x 8 re-signings that fix the oriented triple set).
Scope: one Fano A (second-branch octonion table), its 8 no-common-block partners, Z coefficients.
Second arm for is_the_e2e4_bit_the_orientation_bit.py (independent implementation; its Q3 is refuted here).
"""
import itertools

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
FLIPS = (1, 0, 0, 1, 0, 0, 0)
ORIENTED = [(a, c, b) if f else (a, b, c) for (a, b, c), f in zip(LINES, FLIPS)]
A = {frozenset(l) for l in LINES}
PTS = range(1, 8)

def perm_sign(seq):
    s, seq = 1, list(seq)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s

cyc = set()
for x, y, z in ORIENTED:
    cyc |= {(x, y, z), (y, z, x), (z, x, y)}

def pure_auto(p):  # p: dict point->point, preserves oriented triples
    return all((p[x], p[y], p[z]) in cyc for x, y, z in ORIENTED)

G = [dict(zip(PTS, q)) for q in itertools.permutations(PTS) if pure_auto(dict(zip(PTS, q)))]
print("pure autos:", len(G))

# all Fano planes on 1..7, then partners with no common block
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
print("fanos:", len(fanos), "partners:", len(partners))

def img(F, p):
    return frozenset(frozenset(p[x] for x in b) for b in F)
stable = [i for i, B in enumerate(partners) if all(img(B, p) == B for p in G)]
print("partners fixed by all of G:", stable)
sig = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6, 7: 7}
print("sigma fixes A:", img(A, sig) == A, "| sigma fixes some partner:",
      [i for i, B in enumerate(partners) if img(B, sig) == B])

def z_cycles(faces):
    faces = [tuple(sorted(f)) for f in faces]
    sols = []
    for s in itertools.product((1, -1), repeat=len(faces)):
        bd = {}
        for sg, (a, b, c) in zip(s, faces):
            for e, co in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
                bd[e] = bd.get(e, 0) + sg * co
        if all(v == 0 for v in bd.values()):
            sols.append(dict(zip(faces, s)))
    return sols

def resign(oriented, s):  # basis change e_i -> s_i e_i reverses line (x,y,z) iff s_x s_y s_z = -1
    return [(x, y, z) if s[x] * s[y] * s[z] == 1 else (x, z, y) for x, y, z in oriented]

from collections import Counter
tally = Counter()
for sv in itertools.product((1, -1), repeat=7):
    s = dict(zip(PTS, sv))
    orl = resign(ORIENTED, s)
    cy = set()
    for x, y, z in orl:
        cy |= {(x, y, z), (y, z, x), (z, x, y)}
    Gs = [dict(zip(PTS, q)) for q in itertools.permutations(PTS)
          if all((dict(zip(PTS, q))[x], dict(zip(PTS, q))[y], dict(zip(PTS, q))[z]) in cy for x, y, z in orl)]
    fixed = tuple(i for i, B in enumerate(partners) if all(img(B, p) == B for p in Gs))
    tally[(len(Gs), fixed)] += 1
print("sign patterns -> (|pure autos|, fixed partners):", sorted(tally.items()))

t = {tuple(sorted(o)): perm_sign(o) for o in ORIENTED}  # table orientation vs sorted reference
for i, B in enumerate(partners):
    sols = z_cycles(list(A) + list(B))
    o = sols[0]
    rel = [o[f] * t[f] for f in t]
    verdict = "+o" if all(r == 1 for r in rel) else "-o" if all(r == -1 for r in rel) else "mixed"
    print(f"partner {i}: Z-cycles={len(sols)} fixed_by_G={i in stable} table vs o|_A: {verdict}")
