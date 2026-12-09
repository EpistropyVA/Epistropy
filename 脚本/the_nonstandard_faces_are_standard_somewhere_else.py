"""The non-standard faces, read in the geometry where they are standard.

Claim under test: a triple that is not a Fano line is still a legitimate
2-cell, and it is non-standard only relative to PG(2,2).  In some other
geometry on the same 8 addresses it is a standard object.

The candidate geometry is the affine one.  F_2^3 carries 2-flats: 4-point
subsets that are cosets of a 2-dimensional linear subspace, equivalently
4-point subsets whose XOR-sum is zero.  Those through the origin have a
3-point nonzero part; those not through the origin have all four points
nonzero.

Measured:
  1. the 2-flat census, split by whether the origin is in the flat
  2. for origin-flats: is the nonzero part a Fano line
  3. for non-origin flats: the triples obtained by dropping one point, and
     whether those exhaust the non-Fano triples
  4. the map "non-origin flat -> the linear subspace it is a coset of", and
     whether it is a bijection onto the Fano lines
  5. where T_odd sits in this census
  6. homology of the complex under three face sets: standard only, handshake,
     everything; plus how many non-standard faces are needed before the
     homology can be driven to zero at all

GATE G1 is a search: 2-flats are found by scanning 4-subsets for XOR-sum
zero and then verified to be cosets, rather than constructed from a formula.
The verification can fail.
GATE G2 is a search: the triples of the non-origin flats are collected and
compared against the independently computed set of non-Fano triples.  A
mismatch is reported.
GATE G3 is a rank computation with a live failure mode: the boundary rank of
the standard faces alone is compared against the rank needed to kill H_1.  If
the standard faces already suffice the program says so.

Scope: F2 coefficients.  Simplicial complex on the 7 nonzero points with the
full 1-skeleton (K_7) throughout; only the face set varies.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


def rref(rows):
    basis, pivots = [], []
    for r in rows:
        cur = r
        for b, p in zip(basis, pivots):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            basis.append(cur)
            pivots.append(cur.bit_length() - 1)
            order = sorted(range(len(basis)), key=lambda i: -pivots[i])
            basis = [basis[i] for i in order]
            pivots = [pivots[i] for i in order]
    return basis, pivots


def rank(rows):
    return len(rref(rows)[0])


def wt(v):
    return bin(v).count("1")


V8 = list(range(8))
V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
EIDX = {e: i for i, e in enumerate(EDGES)}
ALLT = list(combinations(V7, 3))
FANO = [t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0]
NONFANO = [t for t in ALLT if t[0] ^ t[1] ^ t[2] != 0]

say("=" * 74)
say("THE NON-STANDARD FACES, READ WHERE THEY ARE STANDARD")
say("=" * 74)
say(f"[setup] 7 nonzero points, {len(ALLT)} triples = "
    f"{len(FANO)} Fano lines + {len(NONFANO)} non-Fano")
say()

# ---------- GATE G1: 2-flat census ----------
say("-" * 74)
say("GATE G1 (search): 2-flats of F_2^3, and are they really cosets?")
say("-" * 74)
flats = []
for q in combinations(V8, 4):
    if q[0] ^ q[1] ^ q[2] ^ q[3] == 0:
        flats.append(q)
say(f"[G1] 4-subsets with XOR-sum zero: {len(flats)}")

coset_ok = 0
for q in flats:
    a = q[0]
    diffs = sorted(a ^ x for x in q)
    closed = all((d1 ^ d2) in diffs for d1 in diffs for d2 in diffs)
    if closed and diffs[0] == 0:
        coset_ok += 1
say(f"[G1] of those, verified cosets of a 2-dim subspace: {coset_ok}   "
    f"{'PASS' if coset_ok == len(flats) else 'FAIL'}")

thru = [q for q in flats if 0 in q]
away = [q for q in flats if 0 not in q]
say(f"[G1] through the origin: {len(thru)}   away from the origin: "
    f"{len(away)}")
say()

# ---------- origin flats vs Fano lines ----------
say("-" * 74)
say("Origin-flats: is the nonzero part a Fano line?")
say("-" * 74)
hits = 0
for q in thru:
    nz = tuple(sorted(x for x in q if x))
    if nz in FANO:
        hits += 1
say(f"  origin-flats whose nonzero part is a Fano line: {hits} of "
    f"{len(thru)}")
say(f"  => the 7 Fano lines ARE the 7 linear 2-subspaces, minus the origin")
say()

# ---------- GATE G2: non-origin flats generate the non-Fano triples ----------
say("-" * 74)
say("GATE G2 (search): do the non-origin flats generate all 28 non-Fano")
say("triples, and only those?")
say("-" * 74)
gen = set()
for q in away:
    for t in combinations(q, 3):
        gen.add(tuple(sorted(t)))
say(f"  triples obtained by dropping one point from a non-origin flat: "
    f"{len(gen)}   ({len(away)} flats x 4 = {len(away) * 4})")
say(f"  equals the set of non-Fano triples: {gen == set(NONFANO)}")
say(f"  any Fano line among them: "
    f"{len(gen & set(FANO))}")
say()

# ---------- the bijection ----------
say("-" * 74)
say("Each non-origin flat is a coset of exactly one linear 2-subspace")
say("-" * 74)
say(f"  {'affine plane (4 nonzero pts)':<30}{'its subspace':<22}"
    f"{'= Fano line':<14}")
pairs = {}
for q in sorted(away):
    a = q[0]
    sub = tuple(sorted(a ^ x for x in q))
    nz = tuple(sorted(x for x in sub if x))
    pairs[q] = nz
    say(f"  {str(q):<30}{str(sub):<22}{str(nz):<14}"
        f"{'  Fano' if nz in FANO else '  NOT Fano'}")
say(f"  distinct subspaces used: {len(set(pairs.values()))} of "
    f"{len(FANO)}   bijection: "
    f"{len(set(pairs.values())) == len(away) == len(FANO)}")
say()

T_ODD = tuple(sorted(v for v in V7 if wt(v) % 2 == 1))
say(f"  T_odd = {T_ODD}   XOR-sum = "
    f"{T_ODD[0] ^ T_ODD[1] ^ T_ODD[2] ^ T_ODD[3]}")
say(f"  T_odd is one of the {len(away)} affine planes: {T_ODD in away}")
say(f"  its underlying subspace: {pairs.get(T_ODD)}   "
    f"(the all-even Fano line, circle)")
say()

# ---------- homology under three face sets ----------
say("-" * 74)
say("GATE G3: homology, and how much non-standard content termination needs")
say("-" * 74)


def d2rows(faces):
    return [sum(1 << EIDX[tuple(sorted(e))] for e in combinations(f, 2))
            for f in faces]


def homology(faces):
    r2 = rank(d2rows(faces))
    b1 = 15 - r2                      # ker d1 has dim 21 - 6 = 15
    b2 = len(faces) - r2
    return 1, b1, b2


for nm, fs in (("standard only (7 Fano lines)", FANO),
               ("all 35 triples", ALLT)):
    b = homology(fs)
    say(f"  {nm:<34} faces {len(fs):>3}   rank d2 {rank(d2rows(fs)):>3}   "
        f"betti {list(b)}")

# handshake
base = {e: 1 for e in EDGES}
DUAL = None
for combo in combinations(NONFANO, 7):
    cov = dict(base)
    ok = True
    for t in combo:
        for e in combinations(t, 2):
            cov[e] += 1
            if cov[e] > 2:
                ok = False
                break
        if not ok:
            break
    if ok and all(v == 2 for v in cov.values()):
        DUAL = list(combo)
        break
hs = FANO + DUAL
b = homology(hs)
say(f"  {'handshake (7 + 7 dual)':<34} faces {len(hs):>3}   "
    f"rank d2 {rank(d2rows(hs)):>3}   betti {list(b)}")
say()

r_std = rank(d2rows(FANO))
say(f"  rank of the standard faces alone: {r_std}")
say(f"  rank needed to reach b1 = 0:      15")
say(f"  shortfall carried by non-standard faces: {15 - r_std}")
say(f"  => termination (b1 = b2 = 0) is unreachable without at least "
    f"{15 - r_std} non-standard faces   "
    f"{'CONFIRMED' if r_std < 15 else 'standard faces already suffice'}")
say()
say("  and adding ALL of them overshoots: with 35 faces b2 = "
    f"{homology(ALLT)[2]}, not 0.")
say("  b1 = b2 = 0 needs a face set of size exactly 15 with independent")
say("  boundaries -- a basis, not a union.")

with open("the_nonstandard_faces_are_standard_somewhere_else_results.txt",
          "w", encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
