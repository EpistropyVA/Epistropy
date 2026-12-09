"""
does_the_sixteen_cell_split_into_two_solid_tori_each_killing_one_z.py

What it computes
  The 16-cell boundary S^3 = A * B, where A = (a0 a1 a2 a3) and B = (b0 b1 b2 b3)
  are two 4-cycles (orbits of a quarter-turn in two orthogonal planes).
  Its 16 tetrahedra are {a_k, a_k+1, b_l, b_l+1}.  In each tetrahedron the normal
  quad separating edge a_k a_k+1 from edge b_l b_l+1 is taken; its vertices are the
  midpoints m(a,b) of the four a-b edges, and two midpoints are joined iff they lie
  on a common triangle of the tetrahedron.  The union of the 16 quads is a closed
  surface T.  T splits S^3 into V_A (a-side) and V_B (b-side); V_A retracts onto A
  by m(a,b) -> a, V_B onto B by m(a,b) -> b (standard normal-surface retraction).

  Psi = (phi_A, phi_B) : H_1(T) -> H_1(A) + H_1(B) = Z^2, computed on the Z-basis
  of fundamental cycles of a spanning tree of T's 1-skeleton.

  Genus-1 Heegaard criterion (standard):  K_A = ker phi_A, K_B = ker phi_B each have
  rank 1 and K_A + K_B = H_1(T)  <=>  Psi is an isomorphism over Z
  <=>  rank Psi = 2 and gcd of its 2x2 minors = 1 (given H_1(T) = Z^2).

Scope
  MACHINERY CONTROL ONLY.  On the join the answer is structural: T is built from A
  and B, so a PASS here is not evidence about any other carrier.  It tests the
  chain-level code (cycle basis, induced maps, minors) that a non-structural carrier
  will reuse.  Z coefficients, exact integer arithmetic.

Gates (pre-registered)
  G1  H_1(T) = Z^2, no torsion (T is a torus): Euler char 0, rank 2, SNF of d2 all units.
  G2  rank K_A = rank K_B = 1.
  G3  Psi is a Z-isomorphism (gcd of 2x2 minors = 1).
  G4  negative control: Psi' = (phi_A, phi_A) must FAIL G3 (minors gcd = 0),
      i.e. the gate can fail.
"""
from itertools import combinations
from math import gcd
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

N = 4
A = [("a", k) for k in range(N)]
B = [("b", l) for l in range(N)]
tets = [(("a", k), ("a", (k + 1) % N), ("b", l), ("b", (l + 1) % N))
        for k in range(N) for l in range(N)]

# ---- build T from the tetrahedra -------------------------------------------
verts, edges, faces = set(), set(), []
for t in tets:
    a_side = [x for x in t if x[0] == "a"]
    b_side = [x for x in t if x[0] == "b"]
    mids = [(a, b) for a in a_side for b in b_side]
    verts.update(mids)
    for p, q in combinations(mids, 2):
        if p[0] == q[0] or p[1] == q[1]:          # share a vertex => common triangle
            edges.add(frozenset((p, q)))
    a0, a1 = a_side
    b0, b1 = b_side
    faces.append([(a0, b0), (a1, b0), (a1, b1), (a0, b1)])  # cyclic order

V = sorted(verts)
E = sorted(tuple(sorted(e)) for e in edges)
vid = {v: i for i, v in enumerate(V)}
eid = {e: i for i, e in enumerate(E)}

d1 = Matrix.zeros(len(V), len(E))
for j, (p, q) in enumerate(E):
    d1[vid[p], j] -= 1
    d1[vid[q], j] += 1

def edge_coeff(p, q):
    e = tuple(sorted((p, q)))
    return eid[e], (1 if e == (p, q) else -1)

d2 = Matrix.zeros(len(E), len(faces))
for f, cyc in enumerate(faces):
    for i in range(len(cyc)):
        j, s = edge_coeff(cyc[i], cyc[(i + 1) % len(cyc)])
        d2[j, f] += s

assert (d1 * d2).is_zero_matrix, "d1 d2 != 0"

chi = len(V) - len(E) + len(faces)
rank_d1, rank_d2 = d1.rank(), d2.rank()
b1 = (len(E) - rank_d1) - rank_d2
snf = smith_normal_form(d2)
inv = [abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] != 0]
torsion = [x for x in inv if x != 1]

# ---- Z-basis of Z_1(T): fundamental cycles of a spanning tree -------------
adj = {v: [] for v in V}
for (p, q) in E:
    adj[p].append(q)
    adj[q].append(p)
parent, order, seen = {V[0]: None}, [V[0]], {V[0]}
for v in order:
    for w in adj[v]:
        if w not in seen:
            seen.add(w); parent[w] = v; order.append(w)
tree = {tuple(sorted((w, parent[w]))) for w in V if parent[w] is not None}

def path_to_root(v):
    out = [v]
    while parent[out[-1]] is not None:
        out.append(parent[out[-1]])
    return out

def cycle_vector(p, q):
    """chain of the fundamental cycle of non-tree edge p->q, as vertex walk."""
    pp, qq = path_to_root(p), path_to_root(q)
    common = next(x for x in pp if x in set(qq))
    # walk: p -> q -> ... -> common -> ... -> p (closed)
    walk = [p, q] + qq[1:qq.index(common) + 1] + list(reversed(pp[:pp.index(common)]))
    vec = [0] * len(E)
    for i in range(len(walk) - 1):
        j, s = edge_coeff(walk[i], walk[i + 1])
        vec[j] += s
    return vec

cycles = [cycle_vector(p, q) for (p, q) in E if (p, q) not in tree]
for c in cycles:
    assert (d1 * Matrix(c)).is_zero_matrix, "fundamental cycle not closed"

# ---- induced maps to H_1(A), H_1(B) ----------------------------------------
def winding(vec, side):
    """image under m(a,b) -> a (side 0) or -> b (side 1); returns multiple of [cycle]."""
    w = 0
    for j, (p, q) in enumerate(E):
        if vec[j] == 0:
            continue
        x, y = p[side], q[side]
        if x == y:
            continue                          # degenerate edge -> 0
        step = (y[1] - x[1]) % N              # +1 or N-1
        w += vec[j] * (1 if step == 1 else -1)
    return w  # counts oriented edges of the 4-cycle; divide by N below

def psi_matrix(sides):
    rows = []
    for c in cycles:
        row = []
        for s in sides:
            w = winding(c, s)
            assert w % N == 0, "image is not a multiple of the generator"
            row.append(w // N)
        rows.append(row)
    return Matrix(rows)

def minors_gcd(M):
    g = 0
    for i, j in combinations(range(M.rows), 2):
        g = gcd(g, abs(int(M[i, 0] * M[j, 1] - M[i, 1] * M[j, 0])))
    return g

Psi = psi_matrix([0, 1])
Psi_neg = psi_matrix([0, 0])

rank_KA = 2 - Matrix(Psi[:, 0]).rank()
rank_KB = 2 - Matrix(Psi[:, 1]).rank()
g_pos, g_neg = minors_gcd(Psi), minors_gcd(Psi_neg)

G1 = (chi == 0 and b1 == 2 and not torsion)
G2 = (rank_KA == 1 and rank_KB == 1)
G3 = (Psi.rank() == 2 and g_pos == 1)
G4 = (g_neg == 0)

print(f"T: V={len(V)} E={len(E)} F={len(faces)} chi={chi} b1={b1} torsion={torsion}")
print(f"fundamental cycles: {len(cycles)}")
print(f"rank K_A={rank_KA}  rank K_B={rank_KB}")
print(f"Psi rank={Psi.rank()}  gcd 2x2 minors={g_pos}")
print(f"negative control (phi_A, phi_A): rank={Psi_neg.rank()}  gcd={g_neg}")
for name, ok in [("G1 torus", G1), ("G2 each side kills rank 1", G2),
                 ("G3 kernels span H_1 over Z", G3), ("G4 negative control fails G3", G4)]:
    print(f"{name}: {'PASS' if ok else 'FAIL'}")
