"""Is the six-neighbour loop (the_hole_around_the_occupant.py) a non-bounding cycle, and
does it sit on the 1D/2D interface?

Objects.  Points of the Fano plane = nonzero vectors of F2^3 in the SC labels of
`Fano机制 §9` (x+=100 y+=010 z+=001, x-=011 y-=101 z-=110, e7=v0=111).
The loop: x+ -a- x- -m- y+ -a- y- -m- z+ -a- z- -m- x+
  a = translation by the occupant 111 (axis antipode), m = field inversion in F8.
Interface reading used: `fano-viz` "circle S^1 closure (1D<->2D interface) ... e7 (2D<->3D
anchor)", circle = {110,101,011} (`W² §3.3`), star(e7) = the 3 lines through 111.
(`§1b.15` has a different operationalisation of "1D∩2D"; it is NOT the one tested here.)

Predictions registered before the run.
  I1  the loop's minus-vertices are exactly the circle; plus-vertices are the 3 axes.
  I2  every a-edge lies on a star line (third point e7); every m-edge lies on one of the
      3 remaining lines (third point = an axis point ON the loop); no loop edge lies on
      the circle line.  => e7 is the only point off the loop that completes a loop edge.
  I3  in W2 = K7 + the 7 Fano triangles (F2): the loop is a 1-cycle NOT in im d2, i.e. a
      nonzero class of H1(W2;F2) (dim H1 = 8 registered from `维度树 H.7`).
  I4  in the handshake torus (K7 + Fano + its inversion twin, 14 triangles, every edge in
      2 faces): the loop's class -- no prediction, measured.
  I5  in the SC "three coordinate discs" complex (hub e7 + 6 neighbours, the 4 triangles
      of each coordinate square through the hub, no 3-cells): the loop bounds, the
      spanning 2-chain is unique, and it is 3 triangles that meet ONLY at e7 (the link of
      e7 in the chain is 3 disjoint arcs: pinched, not a disc).
Controls.
  C1 (must bound)   the boundary of one Fano triangle in W2.
  C2 (must not be a cycle) a path that is not closed must fail the d1 = 0 test.
  C3 (liveness)     H1 dimensions of W2 and the torus are reported, torus must give 2.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


# ---- F8 in the normal basis of t^3+t^2+1 (111 = 1), as in the_hole_around_the_occupant.py
def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


def pw(a, n):
    r = 1
    for _ in range(n):
        r = mul(r, a)
    return r


beta = 0b010
basis = [beta, pw(beta, 2), pw(beta, 4)]
coord = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, basis):
        if ci:
            v ^= b
    coord[v] = ''.join(map(str, c))
elem = {s: v for v, s in coord.items()}
inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
SC = {'x+': '100', 'x-': '011', 'y+': '010', 'y-': '101', 'z+': '001', 'z-': '110', 'e7': '111'}
P = {n: elem[s] for n, s in SC.items()}
nm = {v: n for n, v in P.items()}
pts = sorted(P.values())

lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
assert len(lines) == 7
circle = frozenset(P[n] for n in ('x-', 'y-', 'z-'))
gate("liveness: circle {110,101,011} is a Fano line", circle in lines)

loop = [P['x+']]
for step in range(6):
    cur = loop[-1]
    loop.append(cur ^ P['e7'] if step % 2 == 0 else inv(cur))
edges = [frozenset((loop[i], loop[i + 1])) for i in range(6)]
gate("liveness: the loop closes after 6 steps", loop[0] == loop[6])
print("  loop: " + " -> ".join(nm[v] for v in loop))

minus = {loop[i] for i in range(1, 6, 2)}
gate("I1 minus-vertices of the loop = the circle", minus == set(circle), str(sorted(nm[v] for v in minus)))

line_of = lambda e: next(L for L in lines if e <= L)
third = lambda e: next(iter(line_of(e) - e))
a_edges, m_edges = edges[0::2], edges[1::2]
gate("I2 every a-edge lies on a star line (third point e7)", all(third(e) == P['e7'] for e in a_edges))
gate("I2 every m-edge's third point is an axis point on the loop",
     all(third(e) in {P['x+'], P['y+'], P['z+']} for e in m_edges),
     str([nm[third(e)] for e in m_edges]))
gate("I2 no loop edge lies on the circle line", all(line_of(e) != circle for e in edges))
off = {third(e) for e in edges} - set(loop)
gate("I2 e7 is the only off-loop point completing a loop edge", off == {P['e7']}, str([nm[v] for v in off]))


# ---- F2 chain complexes
def rank_f2(rows):
    rows = [r for r in rows if r]
    rank, bit = 0, 0
    rows = list(rows)
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [r ^ piv if (r >> top) & 1 else r for r in rows if r != piv]
        rows = [r for r in rows if r]
        rank += 1
    return rank


def complex_readings(verts, faces, name):
    E = sorted({frozenset(p) for f in faces for p in itertools.combinations(f, 2)} |
               {frozenset(p) for p in itertools.combinations(verts, 2)} if name != "discs" else
               {frozenset(p) for f in faces for p in itertools.combinations(f, 2)}, key=sorted)
    eidx = {e: i for i, e in enumerate(E)}
    vidx = {v: i for i, v in enumerate(verts)}
    d1 = [sum(1 << vidx[v] for v in e) for e in E]                     # edge -> vertex mask
    d2 = [sum(1 << eidx[frozenset(p)] for p in itertools.combinations(f, 2)) for f in faces]
    r1 = rank_f2(d1)
    r2 = rank_f2(d2)
    h1 = len(E) - r1 - r2
    return E, eidx, d1, d2, r1, r2, h1


def chain(E_list, eidx):
    return sum(1 << eidx[e] for e in E_list)


def is_cycle(c, E, d1):
    acc = 0
    for i, e in enumerate(E):
        if (c >> i) & 1:
            acc ^= d1[i]
    return acc == 0


def in_image(c, d2):
    return rank_f2(d2 + [c]) == rank_f2(d2)


# W2: K7 + 7 Fano triangles
W2_faces = [tuple(L) for L in lines]
E, eidx, d1, d2, r1, r2, h1 = complex_readings(pts, W2_faces, "W2")
cW = chain(edges, eidx)
gate("C3 liveness: W2 has 21 edges, H1 dim reported", len(E) == 21, f"rank d1 {r1}, rank d2 {r2}, dim H1 = {h1}")
gate("I3 registered dim H1(W2;F2) = 8", h1 == 8)
gate("I3 the loop is a 1-cycle in W2", is_cycle(cW, E, d1))
gate("I3 the loop is NOT a boundary in W2 (nonzero class)", not in_image(cW, d2))
tri = W2_faces[0]
cT = chain([frozenset(p) for p in itertools.combinations(tri, 2)], eidx)
gate("C1 control: a Fano triangle's boundary IS a boundary in W2", in_image(cT, d2))
cOpen = chain(edges[:5], eidx)
gate("C2 control: the open 5-edge path is NOT a cycle", not is_cycle(cOpen, E, d1))

# handshake torus: Fano + inversion twin
twin = {frozenset(inv(x) for x in L) for L in lines}
gate("liveness: the inversion twin is a Fano plane on the same 7 points (each pair once)",
     all(sum(1 for L in twin if set(p) <= L) == 1 for p in itertools.combinations(pts, 2)))
gate("liveness: twin shares no line with the original", not (twin & lines))
T_faces = W2_faces + [tuple(L) for L in twin]
Et, eidxt, d1t, d2t, r1t, r2t, h1t = complex_readings(pts, T_faces, "torus")
per_edge = [sum(1 for f in T_faces if set(e) <= set(f)) for e in Et]
gate("C3 liveness: every edge in exactly 2 faces, chi = 0, dim H1 = 2 (torus)",
     set(per_edge) == {2} and 7 - len(Et) + len(T_faces) == 0 and h1t == 2, f"dim H1 = {h1t}")
cTor = chain(edges, eidxt)
nb = not in_image(cTor, d2t)
# I4 carried no prediction: it is a MEASUREMENT, reported on its own channel, not a gate
# (first run wrote it as a gate named "nonzero" and the summary counted one spurious FAIL).
MEASURED = [("I4 loop's class in the handshake torus", "nonzero" if nb else "ZERO -- the loop bounds on the torus")]
print(f"  [MEASURED] {MEASURED[0][0]} -- {MEASURED[0][1]}")
if not nb:
    # find the spanning chain(s)
    spans = [s for s in range(1 << len(T_faces)) if
             (lambda s: (lambda acc: acc == cTor)(
                 __import__('functools').reduce(lambda a, i: a ^ d2t[i], [i for i in range(len(T_faces)) if (s >> i) & 1], 0)))(s)]
    for s in spans:
        fs = [T_faces[i] for i in range(len(T_faces)) if (s >> i) & 1]
        print(f"    spanning chain: {len(fs)} faces, {[sorted(nm[v] for v in f) for f in fs]}")

# SC three coordinate discs: hub + 6 neighbours, each coordinate square coned from the hub
hub = 'h'
geo = {'x+': (1, 0, 0), 'x-': (-1, 0, 0), 'y+': (0, 1, 0), 'y-': (0, -1, 0), 'z+': (0, 0, 1), 'z-': (0, 0, -1)}
disc_faces = []
for u, v in itertools.combinations(geo, 2):
    dot = sum(p * q for p, q in zip(geo[u], geo[v]))
    if dot == 0:                       # perpendicular neighbours: a quarter-turn chord
        disc_faces.append((hub, u, v))
gate("liveness: 12 hub triangles = 3 coordinate squares x 4", len(disc_faces) == 12)
verts = [hub] + list(geo)
Ed, eidxd, d1d, d2d, r1d, r2d, h1d = complex_readings(verts, disc_faces, "discs")
loop_geo = []
for i in range(6):
    u, v = nm[loop[i]], nm[loop[i + 1]]
    if i % 2 == 0:                     # a-edge: through the hub
        loop_geo += [frozenset((u, hub)), frozenset((hub, v))]
    else:
        loop_geo.append(frozenset((u, v)))
cD = chain(loop_geo, eidxd)
gate("I5 the loop (a-edges routed through the hub) is a cycle in the disc complex", is_cycle(cD, Ed, d1d))
spans = []
for s in range(1 << len(disc_faces)):
    acc = 0
    for i in range(len(disc_faces)):
        if (s >> i) & 1:
            acc ^= d2d[i]
    if acc == cD:
        spans.append([disc_faces[i] for i in range(len(disc_faces)) if (s >> i) & 1])
gate("I5 the loop bounds, with a unique spanning 2-chain", len(spans) == 1, f"{len(spans)} spanning chains")
if spans:
    S = spans[0]
    print(f"    spanning chain: {[sorted(f[1:]) for f in S]}")
    link = [frozenset(f[1:]) for f in S]
    link_verts = [v for e in link for v in e]
    gate("I5 the spanning chain meets itself only at the hub: link of hub = 3 disjoint arcs",
         len(S) == 3 and len(set(link_verts)) == 6, f"{len(S)} triangles, link vertices {len(set(link_verts))}")
    planes = [tuple(sorted({'xyz'[k] for n in f[1:] for k in range(3) if geo[n][k] != 0})) for f in S]
    gate("I5 the three triangles lie in three different coordinate planes", len(set(planes)) == 3, str(planes))

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
