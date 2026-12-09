"""Where do the eight absent origins sit?  Four gluings of 8 handshake tori.

Every copy of the handshake torus T (Fano lines ∪ inversion twin, `W² §4.5c(3)`) carries
8 labels of F2^3 but only 7 are vertices of T: label 000 is absent.  Eight copies give
8 x 8 = 64 label-incidences, of which 8 x 7 = 56 are visible and 8 are absences.
The four gluings below are the framework's own realizations; they differ only in where
each label of each copy is placed.
  A  complete cube about its centre (`W² §4.2`): label x of copy b at x xor b.
     (= sign flips about (1/2)(1,1,1); `shared_origin_or_shared_axis.py`)
  B  `W² §4.5a` S² rigid table, copies placed as in `W³ §1.6` (midpoints on face axes).
  C  `W³ §0` coordinate convention ("观察原点=Fano顶点", shells 6/12/8, r² = Hamming
     weight): copy sigma = the cube sigma ⊙ {0,1}^3, all 000 at the shared corner.
  D  `W³ §1` 57-branch ("57 = 1 + 8 x 7", pencil through the origin): copies identified
     only at their 000 (wedge at one point).

Predictions registered before the run.
  Q1  in all four, visible incidences = 56 and absences = 8 (label count; liveness).
  Q2  where the 8 absences sit: A, B -> 8 distinct locations, one per location;
      C, D -> all 8 at one location, and that location carries no visible vertex
      (the shared origin is invisible in the vertex count).
  Q3  C: locations = 27 (3x3x3 block), visible vertex locations = 26 = 6 + 12 + 8, and
      squared distance from the corner = Hamming weight of the label (the §0 convention).
  Q4  D: visible vertex locations = 56, plus the invisible origin = 57.
  Q5  in A, every absence location is occupied by a visible vertex of exactly 7 other
      copies (one of them the antipode's e7); in C and D the absence location is occupied
      by no visible vertex.
  Q6  closure of the 8 T (every face of even multiplicity): A yes; B, C, D no.
      C argument: a face containing e7 of copy sigma contains the location sigma, which
      only copy sigma reaches -> multiplicity 1.
Control.  Q6's counter must return "closed" somewhere (A) and "not closed" somewhere.
"""
import sys
import io
import itertools
from collections import Counter
import sympy as sp

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
beta = 0b010
nb = [beta, mul(beta, beta), mul(mul(beta, beta), mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
wt = lambda x: sum(lab[x])
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_A(b, x):
    return ('d', tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b]))))


def loc_B(b, x):
    if wt(x) != 2:
        return loc_A(b, x)
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a', tuple(v))


def loc_C(b, x):
    return ('z', tuple(s * xi for s, xi in zip(sgn(lab[b]), lab[x])))


def loc_D(b, x):
    return ('o',) if x == 0 else ('w', b, x)


REAL = {"A": loc_A, "B": loc_B, "C": loc_C, "D": loc_D}
closed_of = {}
for tag, loc in REAL.items():
    print(f"\n  --- {tag} ---")
    inc = [(b, x, loc(b, x)) for b in range(8) for x in range(8)]
    vis = [(b, x, L) for b, x, L in inc if x != 0]
    ab = [(b, x, L) for b, x, L in inc if x == 0]
    locs = {L for _, _, L in inc}
    vis_locs = {L for _, _, L in vis}
    ab_locs = Counter(L for _, _, L in ab)
    gate(f"Q1 {tag}: 56 visible incidences, 8 absences", (len(vis), len(ab)) == (56, 8))
    occ = {L: sorted(b for b, x, L2 in vis if L2 == L) for L in ab_locs}
    measured(f"Q2 {tag}: locations / visible vertex locations / absence locations (multiplicities)",
             f"{len(locs)} / {len(vis_locs)} / {dict(Counter(ab_locs.values()))}")
    measured(f"Q5 {tag}: visible occupants per absence location",
             f"{dict(Counter(len(v) for v in occ.values()))}")
    if tag in "AB":
        gate(f"Q2 {tag}: 8 absence locations, one each", sorted(ab_locs.values()) == [1] * 8)
    else:
        gate(f"Q2 {tag}: all 8 absences at one location with no visible vertex there",
             list(ab_locs.values()) == [8] and not (set(ab_locs) & vis_locs))
    if tag == "A":
        antipode_e7 = all(any(b2 == b ^ 1 and x == 1 for b2, x, L2 in vis if L2 == L)
                          for b, _, L in ab)
        gate("Q5 A: each absence location is occupied by 7 visible vertices, one being the antipode's e7",
             all(len(v) == 7 for v in occ.values()) and antipode_e7)
    if tag == "C":
        shells = Counter(sum(abs(c) for c in L[1]) for L in vis_locs)
        gate("Q3 C: 27 locations, 26 visible = 6 + 12 + 8 by squared distance 1, 2, 3",
             len(locs) == 27 and dict(shells) == {1: 6, 2: 12, 3: 8})
        gate("Q3 C: squared distance from the corner = Hamming weight of the label",
             all(sum(abs(c) for c in L[1]) == wt(x) for _, x, L in inc))
    if tag == "D":
        gate("Q4 D: 56 visible locations + 1 invisible origin = 57", len(vis_locs) == 56 and len(locs) == 57)
    faces = Counter(frozenset(loc(b, x) for x in f) for b in range(8) for f in T)
    odd = sum(1 for m in faces.values() if m % 2)
    closed_of[tag] = odd == 0
    measured(f"Q6 {tag}: distinct faces / multiplicities / odd faces",
             f"{len(faces)} / {dict(sorted(Counter(faces.values()).items()))} / {odd}")

# ---- arm registered after the first reading: the translation gluing BEFORE reduction.
# A' : 8 unit cubes -b + {0,1}^3 in Z^3 sharing the corner 0 (the 3x3x3 block of C), each
#      labelled by its own local coordinate (translation, no reflection).  The shared corner
#      is label b of copy b.  `W² §4.5` direction Z^3 -> F2^3 = Z^3 / 2Z^3.
# R1  A' mod 2 is A, location by location (64/64).
# R2  A' is not closed (faces meet only across common cube faces); closure appears only
#     after the reduction.
# R3  in A' the shared corner carries 7 visible vertices and 1 absence (copy 000's).
print("\n  --- A' (translation gluing in Z^3, before mod 2) ---")
loc_Ap = lambda b, x: ('z', tuple(xi - bi for xi, bi in zip(lab[x], lab[b])))
gate("R1 A' mod 2 = A at every label of every copy",
     all(tuple(c % 2 for c in loc_Ap(b, x)[1]) == lab[x ^ b] for b in range(8) for x in range(8)))
facesAp = Counter(frozenset(loc_Ap(b, x) for x in f) for b in range(8) for f in T)
oddAp = sum(1 for m in facesAp.values() if m % 2)
measured("R2 A': distinct faces / multiplicities / odd faces",
         f"{len(facesAp)} / {dict(sorted(Counter(facesAp.values()).items()))} / {oddAp}")
gate("R2 A' is not closed", oddAp > 0)
at0 = [(b, x) for b in range(8) for x in range(8) if loc_Ap(b, x)[1] == (0, 0, 0)]
gate("R3 A': the shared corner is label b of copy b -- 7 visible, 1 absence",
     sorted(at0) == [(b, b) for b in range(8)], str(sorted(at0)))
locsAp = {loc_Ap(b, x) for b in range(8) for x in range(8)}
measured("A': locations / absence locations (multiplicities)",
         f"{len(locsAp)} / {dict(Counter(Counter(loc_Ap(b, 0) for b in range(8)).values()))}")

gate("Q6 closure of the 8 T: A closed; B, C, D not closed",
     closed_of == {"A": True, "B": False, "C": False, "D": False}, str(closed_of))
gate("control: the closure counter returns both answers", len(set(closed_of.values())) == 2)

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
