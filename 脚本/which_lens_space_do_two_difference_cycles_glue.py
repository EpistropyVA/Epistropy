"""
which_lens_space_do_two_difference_cycles_glue.py

What it computes:
  On the 7-vertex torus T = A ∪ B (vertices Z/7, A faces {i,i+1,i+3}, B faces {i,i+2,i+3}),
  the three difference 7-cycles C_d = (0, d, 2d, ..., 6d), d in {1,2,3}.
  1. An integer basis (a,b) of H_1(T;Z) = Z^2 via Smith normal form (ker d1 / im d2),
     coordinates of C_1, C_2, C_3, pairwise determinants (= algebraic intersection up to one global sign).
  2. For each ordered pair (mu1, mu2) = (C_d, C_d'): Heegaard gluing of two solid tori with meridians
     mu1, mu2 gives L(p,q), p = |mu1 . mu2|; with lambda1 s.t. mu1 . lambda1 = 1 and
     mu2 = p*lambda1 + q*mu1  (orientation of (a,b) flipped if needed so that det(mu1,mu2) = +p),
     q = det(mu2, lambda1) mod p. Homeomorphism-class representative = min{±q^{±1} mod p}.
  3. Whether C_1, C_2, C_3 mod 2 are pairwise distinct and nonzero (span H_1(T;F_2)).
Scope: exact integer arithmetic only; homology-level data of the curves (no isotopy check beyond
  the curves being embedded 7-cycles of the triangulation graph). No interpretation.
Gates (must pass before T is computed):
  G1: mu1 = a, mu2 = b            -> p = 1 (S^3).
  G2: mu1 = a, mu2 = 5b + 2a      -> L(5,2).
Falsification arm: replace C_2 by the A-face 3-cycle 0->1->3->0; expected: det with C_1, C_3 is not ±7.
"""
import os
from math import gcd

N = 7
OUT = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
lines = []
def out(s=""):
    print(s); lines.append(s)

# ---------- complex ----------
edges = sorted({(min(i, j), max(i, j)) for i in range(N) for d in (1, 2, 3) for j in [(i + d) % N]})
assert len(edges) == 21
eidx = {e: k for k, e in enumerate(edges)}

def edge_vec(u, v):
    """chain vector of oriented edge u->v"""
    vec = [0] * len(edges)
    if u < v: vec[eidx[(u, v)]] += 1
    else: vec[eidx[(v, u)]] -= 1
    return vec

def path_vec(verts):
    vec = [0] * len(edges)
    for k in range(len(verts)):
        u, v = verts[k], verts[(k + 1) % len(verts)]
        ev = edge_vec(u, v)
        vec = [x + y for x, y in zip(vec, ev)]
    return vec

# oriented triangles: A as (i,i+1,i+3), B as (i,i+3,i+2) (coherent orientation; verified below)
tris = [(i, (i + 1) % N, (i + 3) % N) for i in range(N)] + [(i, (i + 3) % N, (i + 2) % N) for i in range(N)]
assert len({frozenset(t) for t in tris}) == 14

def tri_boundary(t):
    return path_vec(list(t))

d1 = [[0] * len(edges) for _ in range(N)]
for k, (u, v) in enumerate(edges):
    d1[u][k] -= 1; d1[v][k] += 1
d2cols = [tri_boundary(t) for t in tris]
d2 = [[d2cols[j][i] for j in range(14)] for i in range(21)]

# d1 d2 = 0
for r in range(N):
    for c in range(14):
        assert sum(d1[r][k] * d2[k][c] for k in range(21)) == 0
# coherent orientation: sum of all 14 oriented triangles is a cycle (fundamental class)
fund = [sum(row) for row in d2]
assert all(x == 0 for x in fund), "orientation not coherent"
# each edge in exactly two triangles
assert all(sum(abs(x) for x in row) == 2 for row in d2)

# ---------- Smith normal form with transforms ----------
def snf(A):
    """returns (U, D, V, Vinv) with U*A*V = D diagonal, U,V unimodular"""
    m, n = len(A), len(A[0])
    D = [row[:] for row in A]
    U = [[int(i == j) for j in range(m)] for i in range(m)]
    V = [[int(i == j) for j in range(n)] for i in range(n)]
    Vi = [[int(i == j) for j in range(n)] for i in range(n)]
    def rowop(i, j, k):  # row i += k row j
        D[i] = [a + k * b for a, b in zip(D[i], D[j])]
        U[i] = [a + k * b for a, b in zip(U[i], U[j])]
    def rowswap(i, j):
        D[i], D[j] = D[j], D[i]; U[i], U[j] = U[j], U[i]
    def colop(i, j, k):  # col i += k col j
        for r in range(m): D[r][i] += k * D[r][j]
        for r in range(n): V[r][i] += k * V[r][j]
        Vi[j] = [a - k * b for a, b in zip(Vi[j], Vi[i])]
    def colswap(i, j):
        for r in range(m): D[r][i], D[r][j] = D[r][j], D[r][i]
        for r in range(n): V[r][i], V[r][j] = V[r][j], V[r][i]
        Vi[i], Vi[j] = Vi[j], Vi[i]
    t = 0
    while t < min(m, n):
        nz = [(abs(D[i][j]), i, j) for i in range(t, m) for j in range(t, n) if D[i][j] != 0]
        if not nz: break
        _, i, j = min(nz)
        rowswap(t, i); colswap(t, j)
        while True:
            done = True
            for i in range(t + 1, m):
                if D[i][t]:
                    q = D[i][t] // D[t][t]; rowop(i, t, -q)
                    if D[i][t]: rowswap(t, i); done = False
            for j in range(t + 1, n):
                if D[t][j]:
                    q = D[t][j] // D[t][t]; colop(j, t, -q)
                    if D[t][j]: colswap(t, j); done = False
            if done:
                bad = [(i, j) for i in range(t + 1, m) for j in range(t + 1, n) if D[i][j] % D[t][t]]
                if bad:
                    rowop(t, bad[0][0], 1); continue
                break
        if D[t][t] < 0:
            D[t] = [-x for x in D[t]]; U[t] = [-x for x in U[t]]
        t += 1
    return U, D, V, Vi

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def matvec(A, v):
    return [sum(a * b for a, b in zip(row, v)) for row in A]

U1, D1, V1, V1i = snf(d1)
assert matmul(matmul(U1, d1), V1) == D1
r1 = sum(1 for i in range(min(len(D1), len(D1[0]))) if D1[i][i])
assert matmul(V1, V1i) == [[int(i == j) for j in range(21)] for i in range(21)]
kdim = 21 - r1  # kernel = last kdim columns of V1
def kercoords(c):
    y = matvec(V1i, c)
    assert all(x == 0 for x in y[:r1]), "not a cycle"
    return y[r1:]
M = [kercoords(col) for col in d2cols]           # 14 vectors in Z^kdim
Mmat = [[M[j][i] for j in range(14)] for i in range(kdim)]
U2, D2, V2, _ = snf(Mmat)
assert matmul(matmul(U2, Mmat), V2) == D2
r2 = sum(1 for i in range(min(kdim, 14)) if D2[i][i])
diag = [D2[i][i] for i in range(r2)]
betti = kdim - r2
out("=== H_1(T;Z) via Smith normal form ===")
out(f"rank d1 = {r1}, dim ker d1 = {kdim}, rank d2 = {r2}, invariant factors of im d2 in ker d1 = {diag}")
out(f"H_1 = Z^{betti}" + ("" if all(x == 1 for x in diag) else f" + torsion {[x for x in diag if x != 1]}"))
assert betti == 2 and all(x == 1 for x in diag)

def h1(c):
    z = matvec(U2, kercoords(c))
    return (z[r2], z[r2 + 1])

# explicit basis cycles for (a,b): preimages of e1, e2
def det(u, v): return u[0] * v[1] - u[1] * v[0]

# ---------- lens-space computation ----------
def lens(mu1, mu2):
    """returns (p, q) with mu2 = p*lam1 + q*mu1, mu1.lam1 = 1, orientation flipped if det<0"""
    x1, y1 = mu1
    assert gcd(x1, y1) == 1, f"mu1 {mu1} not primitive"
    s = 1 if det(mu1, mu2) >= 0 else -1
    m1 = (x1, s * y1); m2 = (mu2[0], s * mu2[1])
    # lam1 with det(m1, lam1) = 1: extended gcd
    def egcd(a, b):
        if b == 0: return (a, 1, 0)
        g, x, y = egcd(b, a % b); return (g, y, x - (a // b) * y)
    g, u, v = egcd(m1[0], m1[1])  # u*x1 + v*y1 = g = ±1
    lam = (-v * g, u * g)         # det(m1, lam) = x1*u*g + y1*v*g = g^2 = 1
    assert det(m1, lam) == 1
    p = det(m1, m2)
    q = det(m2, lam)
    # verify mu2 = p*lam + q*mu1
    assert (p * lam[0] + q * m1[0], p * lam[1] + q * m1[1]) == m2
    if p == 0: return (0, None)
    return (p, q % p)

def lens_class(p, q):
    if p <= 1: return 0
    s = set()
    for qq in (q, (-q) % p):
        s.add(qq)
        s.add(pow(qq, -1, p))
    return min(s)

out()
out("=== Gates ===")
a, b = (1, 0), (0, 1)
g1 = lens(a, b)
out(f"G1 mu1=a, mu2=b        -> (p,q) = {g1}  expected p=1 : {'PASS' if g1[0] == 1 else 'FAIL'}")
g2 = lens(a, (2, 5))
out(f"G2 mu1=a, mu2=5b+2a    -> (p,q) = {g2}  expected (5,2) : {'PASS' if g2 == (5, 2) else 'FAIL'}")
assert g1[0] == 1 and g2 == (5, 2)

out()
out("L(7,q) homeomorphism classes (q ~ ±q^{±1} mod 7):")
cls = {}
for q in range(1, 7): cls.setdefault(lens_class(7, q), []).append(q)
out("  " + "; ".join(f"rep {k}: {v}" for k, v in sorted(cls.items())))

out()
out("=== Difference 7-cycles C_d ===")
C = {}
for d in (1, 2, 3):
    verts = [(k * d) % N for k in range(N)]
    c = path_vec(verts)
    C[d] = h1(c)
    out(f"C_{d} = {tuple(verts)}  ->  H_1 coords (x,y) = {C[d]}  primitive: {gcd(*C[d]) == 1}")
out("(orientation of C_d: traversed 0 -> d -> 2d -> ...; basis (a,b) from SNF, global sign of a.b unfixed)")
out()
dets = {}
for d, e in ((1, 2), (1, 3), (2, 3)):
    dets[(d, e)] = det(C[d], C[e])
    out(f"det(C_{d}, C_{e}) = {dets[(d, e)]}")
if not all(abs(v) == 7 for v in dets.values()):
    out("STOP: some |det| != 7")
    raise SystemExit(1)

out()
out("=== Lens spaces (mu1, mu2) -> L(p,q) ===")
out("pair         p  q   class-rep")
summary = []
for d, e in ((1, 2), (1, 3), (2, 3)):
    for m1, m2 in ((d, e), (e, d)):
        p, q = lens(C[m1], C[m2])
        rep = lens_class(p, q)
        out(f"(C_{m1}, C_{m2})   {p}  {q}   {rep}")
        if m1 == d: summary.append((d, e, p, q, rep))

out()
out("=== mod 2 ===")
m2c = {d: (C[d][0] % 2, C[d][1] % 2) for d in C}
for d in C: out(f"C_{d} mod 2 = {m2c[d]}")
distinct = len(set(m2c.values())) == 3 and (0, 0) not in m2c.values()
out(f"pairwise distinct & nonzero (= the three nonzero classes of H_1(T;F_2)): {distinct}")

out()
out("=== Falsification arm: C_2 -> A-face 3-cycle 0->1->3->0 ===")
c3 = path_vec([0, 1, 3])
h3 = h1(c3)
out(f"[0,1,3] coords = {h3}  (boundary of A-face 0: {c3 == tri_boundary((0, 1, 3))})")
for d in (1, 3):
    v = det(C[d], h3)
    out(f"det(C_{d}, [0,1,3]) = {v}   |det|==7? {abs(v) == 7}  -> arm {'FAIL as predicted' if abs(v) != 7 else 'UNEXPECTED ±7'}")

out()
out("=== Summary (unordered pair, mu1 = smaller d) ===")
for d, e, p, q, rep in summary:
    out(f"{{C_{d},C_{e}}}: p={p} q={q} class-rep={rep}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write(__doc__.strip() + "\n\n" + "\n".join(lines) + "\n")
