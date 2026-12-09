"""What a closed self-avoiding walk realises, as a ledger.

The reading being built: a closed walk on the cube is a 1-cycle; a 1-cycle
bounds; the bounding surface is a set of 2-cells; a set of 2-cells that closes
is a 3-cell.  So a walk registers an entry at each level, and the entry at a
higher level certifies the entries below it.  The question is what actually
gets registered.

Objects on the 8 vertices of F_2^3:
  T_odd  = weight-odd vertices, a regular tetrahedron
  T_even + origin = weight-even vertices, the dual tetrahedron
  the two are dual and together give the cube back (W2 4.5)

Measured:
  1. every closed self-avoiding walk on the cube graph, by length
  2. for the Hamiltonian ones: which vertices of which tetrahedron are visited,
     in what order
  3. the 6 edges of T_odd, read as XOR values -- what set do they land in
  4. the 4 faces of T_odd, read as XOR values -- are any of them Fano lines
  5. whether the 4 faces of T_odd occur together inside any of the 8 handshake
     solutions, i.e. whether the tetrahedron's boundary can be realised as
     2-cells of a closed Fano surface

GATE G1 is a search: closed walks are enumerated, not counted from a formula.
GATE G2 is a search: the 8 handshake solutions are re-derived by enumeration
and then scanned for the 4 tetrahedron faces.  The answer is not written in;
the scan can return zero.
GATE G3 is a check with a live failure mode: the walk census is cross-read
against the bipartite parity of the cube -- a closed walk on a bipartite graph
must have even length and must alternate sides.  A violation is printed.

Scope: cube graph Q_3, unit steps only (Hamming distance 1).  Tetrahedron
edges are Hamming distance 2 and are therefore NOT walkable in one step; the
walk must pass through an intermediate vertex.  That detour is the object of
interest, not an artefact.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


V8 = list(range(8))
V7 = list(range(1, 8))
FANO = [t for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] == 0]
NONFANO = [t for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] != 0]
EDGES7 = list(combinations(V7, 2))


def wt(v):
    return bin(v).count("1")


T_ODD = tuple(sorted(v for v in V8 if v and wt(v) % 2 == 1))
T_EVEN0 = tuple(sorted(v for v in V8 if wt(v) % 2 == 0))
CIRCLE = tuple(sorted(v for v in V7 if wt(v) % 2 == 0))

say("=" * 74)
say("WHAT A CLOSED SELF-AVOIDING WALK REALISES")
say("=" * 74)
say(f"T_odd          = {T_ODD}   (weight odd, nonzero)")
say(f"T_even + 000   = {T_EVEN0}   (weight even, includes the origin)")
say(f"circle         = {CIRCLE}   (the unique all-even Fano line)")
say(f"Fano lines     = {FANO}")
say()

# ---------- 1. closed self-avoiding walks on Q_3 ----------
say("-" * 74)
say("GATE G1 (search): every closed self-avoiding walk on the cube graph")
say("-" * 74)

nbr = {v: [v ^ (1 << k) for k in range(3)] for v in V8}


def closed_saws(start=0):
    out = []

    def rec(path, seen):
        cur = path[-1]
        for w in nbr[cur]:
            if w == start and len(path) >= 4:
                out.append(tuple(path))
            elif w not in seen and w > start:
                seen.add(w)
                path.append(w)
                rec(path, seen)
                path.pop()
                seen.remove(w)
    rec([start], {start})
    return out


walks = closed_saws(0)
bylen = {}
for w in walks:
    bylen.setdefault(len(w), []).append(w)
say(f"[G1] closed walks through vertex 0 (up to starting point, both "
    f"directions counted): {len(walks)}")
for L in sorted(bylen):
    say(f"     length {L}: {len(bylen[L])}")

# GATE G3 parity check
bad = [w for w in walks if len(w) % 2 == 1
       or any(wt(w[i]) % 2 == wt(w[(i + 1) % len(w)]) % 2
              for i in range(len(w)))]
say(f"[G3] walks violating bipartite alternation or odd length: {len(bad)}   "
    f"{'PASS' if not bad else 'FAIL'}")
say()

# ---------- 2. Hamiltonian walks and the two tetrahedra ----------
say("-" * 74)
say("Hamiltonian closed walks: which tetrahedron does each step sit in?")
say("-" * 74)
ham = bylen.get(8, [])
say(f"  Hamiltonian closed walks found: {len(ham)}  "
    f"(each visits all 8 vertices)")
for w in ham[:3]:
    tag = "".join("O" if v in T_ODD else "E" for v in w)
    say(f"    {list(w)}   parity pattern {tag}")
if ham:
    allalt = all("".join("O" if v in T_ODD else "E" for v in w)
                 in ("OEOEOEOE", "EOEOEOEO") for w in ham)
    say(f"  every Hamiltonian walk alternates T_odd / T_even+0: {allalt}")
    say("  => the walk visits all 4 vertices of BOTH dual tetrahedra,")
    say("     one from each, alternately.  Neither tetrahedron's own edges")
    say("     are ever traversed (they are Hamming distance 2).")
say()

# ---------- 3. the 6 edges of T_odd, as XOR values ----------
say("-" * 74)
say("The tetrahedron read through XOR")
say("-" * 74)
edge_xor = {}
for a, b in combinations(T_ODD, 2):
    x = a ^ b
    edge_xor.setdefault(x, []).append((a, b))
say(f"  6 edges of T_odd -> XOR values: "
    f"{ {k: len(v) for k, v in sorted(edge_xor.items())} }")
say(f"  those XOR values as a set: {tuple(sorted(edge_xor))}")
say(f"  equals circle {CIRCLE}: {tuple(sorted(edge_xor)) == CIRCLE}")
say(f"  is circle a Fano line: {tuple(sorted(CIRCLE)) in FANO}")
say()

faces = list(combinations(T_ODD, 3))
say(f"  4 faces of T_odd: {faces}")
for f in faces:
    x = f[0] ^ f[1] ^ f[2]
    say(f"    {f}  XOR = {x}   Fano line: {x == 0}")
fano_faces = [f for f in faces if f[0] ^ f[1] ^ f[2] == 0]
say(f"  faces that are Fano lines: {len(fano_faces)} of 4")
say()

# ---------- 4. handshake solutions, and the tetrahedron faces ----------
say("-" * 74)
say("GATE G2 (search): do the 4 tetrahedron faces live in a closed surface?")
say("-" * 74)
base = {e: 1 for e in EDGES7}
solutions = []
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
        solutions.append(set(combo))
say(f"  handshake solutions re-derived: {len(solutions)}")
face_set = set(faces)
hits = [i for i, s in enumerate(solutions) if face_set <= s]
say(f"  solutions containing ALL 4 tetrahedron faces: {len(hits)}  {hits}")
partial = {}
for i, s in enumerate(solutions):
    partial[len(face_set & s)] = partial.get(len(face_set & s), 0) + 1
say(f"  how many of the 4 faces each solution contains: "
    f"{dict(sorted(partial.items()))}")
say()

# why: the 4 faces share edges among themselves
own = {}
for f in faces:
    for e in combinations(f, 2):
        own[e] = own.get(e, 0) + 1
say(f"  edge multiplicity WITHIN the 4 tetrahedron faces: "
    f"{ {k: sum(1 for v in own.values() if v == k) for k in sorted(set(own.values()))} }")
say("  reading: in a closed Fano surface every edge already carries one Fano")
say("  face, so a dual face may add at most one more.  An edge carried twice")
say("  by the tetrahedron alone is already saturated before the Fano face is")
say("  counted.")
say()

say("-" * 74)
say("LEDGER")
say("-" * 74)
say(f"  E^0  vertices realised by a Hamiltonian walk : 8 of 8")
say(f"  E^1  edges  walked                           : 8 of 12 cube edges")
say(f"  E^1  tetrahedron edges walked                : 0 of 6 "
    f"(distance 2, never a single step)")
say(f"  E^2  tetrahedron faces that are Fano lines   : {len(fano_faces)} of 4")
say(f"  E^2  tetrahedron faces inside a closed surface: "
    f"{'yes' if hits else 'no'}")
say(f"  E^3  tetrahedron as a filled 3-cell          : "
    f"requires all 4 faces present simultaneously -> "
    f"{'available' if hits else 'NOT available in any handshake'}")

with open("what_a_closed_walk_realises_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
