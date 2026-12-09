"""What the virtual-point handshake buys, measured as a symmetry group.

Context.  '边界层析 v419' records the second of the four handshakes: copy 2 is
the antipodal image, each copy's e7 drops into the other's virtual (000) slot,
the absences fill each other both ways, and the union of eight points is the
exact cube, with C3v(6) rising to Oh(48).  A companion run measured the FIRST
handshake instead (two Steiner systems, every edge at multiplicity two, closure,
T^2); this run measures the second, which is the one that opens three
dimensions.

The seven points of a Fano plane are the seven non-zero vectors of F2^3.  Placed
on the cube {0,1}^3 they are the eight cube vertices minus the vertex 000.  So
one copy is a cube with one vertex missing, and the handshake is the filling of
that missing vertex by the other copy.

GATE G1 (control, must reproduce a classical value).  The symmetry group of the
eight-vertex cube is computed from scratch as the distance-preserving
permutations of the vertex set, and must come out at order 48.  That value is
classical and is not derived elsewhere in this file.

GATE G2 (search).  The subgroup fixing one vertex is computed.  The arm reports
its order; the recorded reading is C3v of order 6, and the machine is not told
so.

GATE G3 (search).  The seven non-zero points alone, as a subset of the cube, are
given their own symmetry group inside the cube group.  The arm can report that
it equals the vertex stabiliser, that it is larger, or that it is smaller.

GATE G4 (search).  The index of the stabiliser in the full group is computed and
compared against the number of vertices, so that '48 / 6' can be read as an
orbit count rather than quoted.

GATE G5 (control, must break).  A seven-point subset of the cube that is NOT a
vertex complement -- there is none, since every 7-subset omits exactly one
vertex -- is replaced by the strongest available control: a six-point subset
(the cube minus an edge's two ends) is fed to the same routine.  Its group must
differ from 6, or the routine is reporting the same number regardless of input.

GATE G6 (search).  The linear structure is checked against the geometric one:
the subgroup of the cube group that fixes 000 and acts F2-linearly on the other
seven is computed and compared with GL(3,2) of order 168.  The arm can report
agreement, containment either way, or disagreement -- the point being that the
geometric cube group and the algebraic Fano group are different objects.

Scope.  The cube {0,1}^3 in R^3 with the Euclidean metric, and F2^3 with its
linear structure.  Symmetries are taken as permutations of the eight vertices.
"""

import sys
from itertools import combinations, permutations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


VERTS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
IDX = {v: i for i, v in enumerate(VERTS)}


def code(v):
    return v[0] * 1 + v[1] * 2 + v[2] * 4


def d2(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def cube_group():
    """Distance-preserving permutations of the eight cube vertices."""
    out = []
    v0 = VERTS[0]
    for images in permutations(VERTS):
        ok = True
        for i in range(8):
            for j in range(i + 1, 8):
                if d2(VERTS[i], VERTS[j]) != d2(images[i], images[j]):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple(images))
    return out


say("=" * 74)
say("WHAT THE VIRTUAL-POINT HANDSHAKE BUYS")
say("=" * 74)
say()

say("-" * 74)
say("GATE G1 (control, must reproduce the classical cube group order)")
say("-" * 74)
G = cube_group()
say("  distance-preserving permutations of the eight vertices: %d" % len(G))
say("  classical order of Oh: 48")
g1_ok = (len(G) == 48)
say("G1: %s" % ("PASS" if g1_ok else "FAIL"))
say()

say("-" * 74)
say("GATE G2 (search): the subgroup fixing one vertex")
say("-" * 74)
origin = (0, 0, 0)
stab = [g for g in G if g[IDX[origin]] == origin]
say("  permutations fixing the vertex 000: %d" % len(stab))
say("  recorded reading: C3v, order 6")
say()

say("-" * 74)
say("GATE G3 (search): the group of the seven non-zero points inside the cube group")
say("-" * 74)
seven = set(VERTS) - {origin}
setwise = [g for g in G
           if {g[IDX[v]] for v in seven} == seven]
say("  cube symmetries preserving the seven-point set: %d" % len(setwise))
say("  equals the vertex stabiliser: %s" % (len(setwise) == len(stab)))
say("  mechanism if equal: preserving the seven forces fixing the eighth")
say()

say("-" * 74)
say("GATE G4 (search): index of the stabiliser, read as an orbit count")
say("-" * 74)
say("  |G| / |stab| = %d / %d = %d" % (len(G), len(stab), len(G) // len(stab)))
orb = {g[IDX[origin]] for g in G}
say("  orbit of the vertex 000 under G: %d vertices" % len(orb))
say("  index equals the orbit size: %s" % (len(G) // len(stab) == len(orb)))
say("  so the handshake -- filling the missing vertex -- multiplies the group by %d"
    % (len(G) // len(stab)))
say()

say("-" * 74)
say("GATE G5 (control, must break: a six-point subset must not give 6 as well)")
say("-" * 74)
six = set(VERTS) - {(0, 0, 0), (1, 0, 0)}
setwise6 = [g for g in G if {g[IDX[v]] for v in six} == six]
say("  cube symmetries preserving a six-point subset (cube minus an edge): %d"
    % len(setwise6))
g5_ok = (len(setwise6) != len(stab))
say("G5: %s" % ("PASS -- the routine responds to the input"
               if g5_ok else "FAIL -- routine returns the same number regardless"))
say()

say("-" * 74)
say("GATE G6 (search): the geometric group against the algebraic one")
say("-" * 74)


def is_linear(g):
    m = {}
    for v in VERTS:
        m[code(v)] = code(g[IDX[v]])
    if m[0] != 0:
        return False
    for a in range(8):
        for b in range(8):
            if m[a ^ b] != (m[a] ^ m[b]):
                return False
    return True


lin = [g for g in G if is_linear(g)]
say("  cube symmetries that are also F2-linear on the coordinates: %d" % len(lin))
say("  |GL(3,2)| = 168")
say("  the geometric cube group has order %d, the algebraic Fano group 168" % len(G))
say("  neither contains the other by order alone: 48 < 168, and the linear")
say("  overlap measured here is %d" % len(lin))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 %s | G5 %s" % ("PASS" if g1_ok else "FAIL", "PASS" if g5_ok else "FAIL"))
say("  one copy (cube minus a vertex): group order %d" % len(setwise))
say("  after the handshake (full cube) : group order %d" % len(G))
say("  the factor bought is %d, equal to the number of vertices"
    % (len(G) // len(stab)))

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
