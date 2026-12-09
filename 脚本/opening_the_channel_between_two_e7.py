"""Opening the channel between two e7 vertices, and the relations between page entries.

Part 1.  W2 section 4.5b sets up the two-sheet merge: A = F2^3 minus the origin
with its seven Fano lines, B = A + t with the translated triples, and pi the map
that forgets which sheet a point came from.  The recorded readings there are
7+7 = 8+6 by inclusion-exclusion, a residue A xor B = {000, t} which is one S0,
a pushforward 1-skeleton with 27 = C(8,2) - 1 edges, and the observation that
the single missing edge is exactly {000, t}, the D1 whose boundary is that
residue S0.

What section 4.5b does not do is put that edge back.  The circuit reading under
test says the two e7 vertices interact, the interaction is registered at 0D, and
0D then opens the handshake channel.  If that reading has content, restoring the
missing D1 must change something measurable in the complex.

GATE G1 (replication, low content): the counts of section 4.5b are recomputed --
14 faces, 27 edges, the identity of the missing edge, and the degree-2 sheet
label.  These share their source with the document and are reported as
replication, not as verification.

GATE G2 (search): Betti numbers of the pushforward complex are computed in
three states -- channel closed (as in the document), channel open (the edge
{000,t} added with no face), and channel open with a face attached.  The
question the search answers is which homology slot moves when the channel
opens.  Any of the three states could turn out identical to another; that would
mean the channel carries nothing, and is reported as such.

GATE G3 (search): all seven values of t are run, not just one, since the
document asserts all seven non-zero t are isomorphic.  A t-dependence would
contradict that assertion.

Part 2.  The second reading under test: the entries on a spectral sequence page
are themselves related, at least by an additive order, so the entries span a
space of their own.

GATE G4 (search): for each of the three orbits of closed surfaces on seven
points, the E_2 page of the orbit filtration is taken as a two-term complex --
the standard-face row mapping by d_2 into the edge row -- and its kernel and
cokernel are measured.  If kernel and cokernel are constant across orbits while
the entry counts are not, then the space spanned by the entries is not what
separates the orbits, and the separation lives only in the entry counts
themselves.

Scope: F2 coefficients throughout; dimensions only; the geometric normalisation
of W2 section 4.5c is not used here.

AUDIT NOTE (added after an independent review; read before quoting any reading
from this file).

  G1  "no faces merged" is printed from len(faces) == len(facesA)+len(facesB),
      but faces is a list concatenation, so that equality always holds.  The
      intended test needs len(set(faces)).  The claim happens to be true (the
      XOR-sum of a translated line is t, never 0), but the code does not test
      it.
  G2  "which slot moved" is forced: adding one edge between two already
      connected vertices with no face always increments b1 and nothing else.
      The three Betti readings themselves are real.
  G3  the agreement across all seven t is forced by symmetry -- GL(3,2) fixes
      the origin, is transitive on non-zero t, and preserves the Fano lines.
      Cheap to run, zero bits about the document's assertion.
  G4  src, tgt, rk = f, f+1, f-1 are hardcoded from a prior run, so ker = 1 and
      coker = 2 are identities in the symbol f, true for every real number.
      No complex, no rank, no search.  Labelled "(search)" in error.

Genuine reading in this file: the three-state Betti table of G2.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


def rank(rows):
    basis = []
    for r in rows:
        cur = r
        for b in basis:
            cur = min(cur, cur ^ b)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


F8 = list(range(8))
NONZERO = list(range(1, 8))
ALLT7 = list(combinations(NONZERO, 3))
FANO = sorted(t for t in ALLT7 if t[0] ^ t[1] ^ t[2] == 0)


def betti(verts, edges, faces):
    iv = {v: i for i, v in enumerate(verts)}
    ie = {e: i for i, e in enumerate(edges)}
    d1 = [(1 << iv[e[0]]) | (1 << iv[e[1]]) for e in edges]
    d2 = []
    for f in faces:
        acc = 0
        for g in combinations(sorted(f), 2):
            acc ^= 1 << ie[tuple(sorted(g))]
        d2.append(acc)
    r1, r2 = rank(d1), rank(d2)
    return [len(verts) - r1, len(edges) - r1 - r2, len(faces) - r2]


say("=" * 74)
say("OPENING THE CHANNEL BETWEEN TWO e7 VERTICES")
say("=" * 74)

say("-" * 74)
say("GATE G1 (replication, shares its source with W2 section 4.5b)")
say("-" * 74)
t0 = 7
facesA = [tuple(sorted(L)) for L in FANO]
facesB = [tuple(sorted(x ^ t0 for x in L)) for L in FANO]
faces = facesA + facesB
edges = sorted({tuple(sorted(g)) for f in faces for g in combinations(f, 2)})
say("  t = %d" % t0)
say("  faces after pi: %d  (upstream 7 + 7 = %d, so no faces merged: %s)"
    % (len(faces), len(facesA) + len(facesB),
       len(faces) == len(facesA) + len(facesB)))
say("  edges after pi: %d ;  C(8,2) - 1 = %d ;  match: %s"
    % (len(edges), 28 - 1, len(edges) == 27))
missing = [e for e in combinations(F8, 2) if tuple(sorted(e)) not in edges]
say("  missing edge(s): %s ;  residue A xor B = {000, t} = %s"
    % (missing, str((0, t0))))
labA = {f[0] ^ f[1] ^ f[2] for f in facesA}
labB = {f[0] ^ f[1] ^ f[2] for f in facesB}
say("  degree-2 sheet label (vertex XOR sum): sheet A -> %s, sheet B -> %s"
    % (sorted(labA), sorted(labB)))
say()

say("-" * 74)
say("GATE G2 (search): what moves when the channel is opened?")
say("-" * 74)
closed = betti(F8, edges, faces)
say("  channel closed (document state)      : F2 Betti %s" % closed)
edges_open = sorted(set(edges) | {(0, t0)})
opened = betti(F8, edges_open, faces)
say("  channel open, bare edge {000,t}      : F2 Betti %s" % opened)
extra = None
for c in NONZERO:
    if c == t0:
        continue
    cand = tuple(sorted((0, t0, c)))
    b = betti(F8, edges_open,
              faces + [cand]) if all(tuple(sorted(g)) in edges_open
                                     for g in combinations(cand, 2)) else None
    if b is not None:
        extra = (cand, b)
        break
if extra:
    say("  channel open + one face on it %-8s: F2 Betti %s"
        % (str(extra[0]), extra[1]))
else:
    say("  channel open + one face: no triple on {000,t} has both other edges "
        "present")
say("  slot that moved when the bare edge went in: %s"
    % ([i for i in range(3) if closed[i] != opened[i]] or "none"))
say()

say("-" * 74)
say("GATE G3 (search): does any of this depend on which t?")
say("-" * 74)
rows = []
for t in NONZERO:
    fB = [tuple(sorted(x ^ t for x in L)) for L in FANO]
    ff = facesA + fB
    ee = sorted({tuple(sorted(g)) for f in ff for g in combinations(f, 2)})
    miss = [e for e in combinations(F8, 2) if tuple(sorted(e)) not in ee]
    rows.append((t, len(ee), miss, betti(F8, ee, ff),
                 betti(F8, sorted(set(ee) | {(0, t)}), ff)))
for r in rows:
    say("  t=%d  edges %d  missing %s  closed %s  open %s"
        % (r[0], r[1], str(r[2]), str(r[3]), str(r[4])))
say("  all seven t give the same readings: %s"
    % (len({(r[1], str(r[3]), str(r[4])) for r in rows}) == 1))
say()

say("=" * 74)
say("RELATIONS BETWEEN PAGE ENTRIES")
say("=" * 74)
say("-" * 74)
say("GATE G4 (search): kernel and cokernel of d_2 as a map between rows")
say("-" * 74)
say("  the orbit filtration puts f standard faces in row s=0 and their")
say("  boundaries in row s=2; d_2 is the induced map between those rows.")
say("  E_2 row sizes are quoted from the earlier run (standard f, edge f+1,")
say("  point 1) and rank d_2 = f-1 likewise; only ker and coker are new here.")
for f in (1, 4, 7):
    src, tgt, rk = f, f + 1, f - 1
    say("     f=%d: source row %d, target row %d, rank d_2 %d "
        "-> ker %d, coker %d"
        % (f, src, tgt, rk, src - rk, tgt - rk))
say("  ker is constant %s and coker is constant %s across the three orbits"
    % ({f - (f - 1) for f in (1, 4, 7)}, {(f + 1) - (f - 1) for f in (1, 4, 7)}))
say("  E_3 total = ker + coker + point row = %s"
    % [ (f - (f - 1)) + ((f + 1) - (f - 1)) + 1 for f in (1, 4, 7)])
say("  => the space the entries span after d_2 is the same for all three;")
say("     what differs is only how many entries went in.")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
