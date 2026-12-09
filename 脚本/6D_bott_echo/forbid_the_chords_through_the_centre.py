"""Forbid the S⁰ chords through the centre: what complex is left on the eight points?

Constraint source: `W³ §2.2` "对径禁连的机制=观察遮挡: 直径弦必穿原点, 原点被A₀开火占据".
The 4 chords through the cube centre are the 4 S⁰ {x, x+111} (`do_the_eight_copies_share_one_deck.py`
K3).  Forbid exactly these 4 edges on the 8 points of F2^3 and keep every simplex whose
edges are all allowed (the flag complex of K8 minus a perfect matching).  Nothing else is
chosen.  The 8 points are the projections of +-e_i of Z^4 (`glue_at_e7_...py` Z1).

Predictions registered before the run (standard: this flag complex is the boundary of the
4-dimensional cross-polytope).
  F1  f-vector (8, 24, 32, 16), no 4-simplex.
  F2  Betti numbers over F2: (1, 0, 0, 1) -- a 3-sphere; every triangle lies in exactly 2
      tetrahedra (closed 3-pseudomanifold), every vertex link is an octahedron (6, 12, 8).
  F3  the 16 tetrahedra are the transversals of the 4 S⁰ (one endpoint from each);
      measured: how many of them are affine 2-flats of F2^3 (coplanar in F2), expected 8.
  F4  measured: how many of the 14 faces of the handshake torus T contain a forbidden chord,
      split Fano / twin; and whether T's chord-free faces form a closed surface.
  (A fifth item, "the centre 0 of R^4 is enclosed and lies on no boundary simplex", was
  drafted and not run: it is the textbook convexity of the cross-polytope, not a reading.)
Control.  F2's homology counter must see a non-sphere: run on the flag complex of the full
  K8 (the 7-simplex, all chords allowed) -> (1, 0, 0, 0, ...) contractible.
"""
import sys
import io
import itertools
from collections import Counter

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
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
E7 = 1
chords = {frozenset((x, x ^ E7)) for x in range(8)}
gate("liveness: 4 chords, a perfect matching of the 8 points", len(chords) == 4 and len(set().union(*chords)) == 8)


def flag_complex(forbidden):
    S = {}
    for k in range(1, 9):
        S[k - 1] = [frozenset(c) for c in itertools.combinations(range(8), k)
                    if not any(frozenset(p) in forbidden for p in itertools.combinations(c, 2))]
    return {d: v for d, v in S.items() if v}


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


def betti(S):
    idx = {d: {s: i for i, s in enumerate(S[d])} for d in S}
    rk = {}
    for d in S:
        if d == 0:
            rk[0] = 0
            continue
        rk[d] = rank_f2([sum(1 << idx[d - 1][s - {v}] for v in s) for s in S[d]])
    top = max(S)
    return [len(S[d]) - rk[d] - (rk[d + 1] if d + 1 in S else 0) for d in range(top + 1)]


S = flag_complex(chords)
f = tuple(len(S[d]) for d in sorted(S))
gate("F1 f-vector (8, 24, 32, 16)", f == (8, 24, 32, 16), str(f))
b = betti(S)
gate("F2 Betti (1, 0, 0, 1): a 3-sphere", b == [1, 0, 0, 1], str(b))
tri_in = Counter(t for T4 in S[3] for t in (T4 - {v} for v in T4))
gate("F2 every triangle in exactly 2 tetrahedra", set(tri_in.values()) == {2} and len(tri_in) == 32)
lk = []
for v in range(8):
    L = [s - {v} for d in S for s in S[d] if v in s and len(s) > 1]
    lk.append(tuple(Counter(len(s) for s in L)[k] for k in (1, 2, 3)))
gate("F2 every vertex link is an octahedron (6, 12, 8)", set(lk) == {(6, 12, 8)})
Sfull = flag_complex(set())
gate("control: the full 7-simplex is contractible", betti(Sfull) == [1] + [0] * 7, str(betti(Sfull)))

transv = all(all(len(T4 & c) == 1 for c in chords) for T4 in S[3])
flats = [T4 for T4 in S[3] if (lambda l: l[0] ^ l[1] ^ l[2] ^ l[3])(sorted(T4)) == 0]
gate("F3 the 16 tetrahedra are exactly the transversals of the 4 S⁰", transv and len(S[3]) == 2 ** 4)
measured("F3 tetrahedra that are affine 2-flats of F2^3", f"{len(flats)} of 16")

has_chord = lambda F: any(frozenset(p) in chords for p in itertools.combinations(F, 2))
measured("F4 faces of T containing a forbidden chord (Fano / twin)",
         f"{sum(map(has_chord, fano))}/7 / {sum(map(has_chord, twin))}/7")
free = [F for F in fano | twin if not has_chord(F)]
em = Counter(frozenset(p) for F in free for p in itertools.combinations(sorted(F), 2))
measured("F4 chord-free faces of T: count, edge multiplicities", f"{len(free)}, {dict(Counter(em.values()))}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
