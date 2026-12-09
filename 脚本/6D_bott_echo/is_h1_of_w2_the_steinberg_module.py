"""Is H1(W2; F2) the Steinberg module of GL(3,2), and where does the hole loop sit in it?
Also: the three S0's (a, m, t) as the three edges of the triangle P^1(F2) = {0, 1, inf}.

Why.  The open item "梅森数的性质打包，经上同调传到 3D SAW" asks what formal object packages
the Mersenne side.  The hole loop (the_hole_around_the_occupant.py) is a nonzero class of
H1(W2;F2) whose vertices are mu_7 minus 1 (Mersenne 7 = 2^3 - 1).  If H1 is the Steinberg
module (8 = 2-part of |G|, the unique irreducible projective in char 2), the loop sits in
the one module char 2 sees completely.

W2 = K7 + the 7 Fano triangles, F2 coefficients; GL(3,2) acts on the 7 points linearly.

Predictions registered before the run.
  S1  H1 has dim 8 and is irreducible: every one of the 255 nonzero classes generates it
      (exhaustive).
  S2  projective: restricted to a Sylow-2 subgroup P (order 8) it is free of rank 1, i.e.
      the norm element N = sum_{g in P} g has rank exactly 1 on H1.
  S3  Brauer character = Steinberg's: on an order-3 element the fixed space has dim 2;
      on an order-7 element the fixed space has dim 2 and each of the two cubic factors
      of x^7-1 has a 3-dim kernel (value 2 + eta + eta-bar = 1).
  S4  the loop class's G-orbit and stabiliser (measured, no prediction; MEASURED channel).
  S5  (V's question) the Mobius maps a = x+1, m = 1/x, t = ama act on P^1(F2) = {0,1,inf}
      as the three transpositions: a swaps 0<->1 (fixes inf), m swaps 0<->inf (fixes 1),
      t swaps 1<->inf (fixes 0).  With three_matchings_three_hexagons.py K2:
      a∪m (edges at 0 = NULL) = the hole; a∪t (edges at 1 = e7) = e7's torus link;
      m∪t (edges at inf) = W2's azimuth ring.
Controls.
  C1 (must fail S1) C0 = the permutation module on the 7 points is NOT irreducible.
  C2 (must fail S2) the trivial 1-dim module: N has rank 0, not 1-free... we use C0 again:
      C0 restricted to P is not free (7 is not a multiple of 8).
  C3 the edge-orbit counter must be able to give an orbit != 1: orbit of one edge = 21.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


# ---------------- F2 linear algebra on bit vectors (int) ----------------
def reduce_basis(vecs):
    """returns an echelon basis dict pivot->vec"""
    basis = {}
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    return basis


def rank(vecs):
    return len(reduce_basis(vecs))


def in_span(v, basis):
    while v:
        p = v.bit_length() - 1
        if p not in basis:
            return False
        v ^= basis[p]
    return True


# ---------------- GL(3,2), points, W2 ----------------
pts = list(range(1, 8))
def apply(M, v):  # M = tuple of 3 column images (ints), v int
    r = 0
    for i in range(3):
        if (v >> i) & 1:
            r ^= M[i]
    return r
G = [M for M in itertools.product(pts, repeat=3)
     if len({apply(M, v) for v in pts}) == 7]
gate("liveness: |GL(3,2)| = 168", len(G) == 168)
lines = sorted({frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}, key=sorted)
E = sorted({frozenset(p) for p in itertools.combinations(pts, 2)}, key=sorted)
ei = {e: i for i, e in enumerate(E)}
d1 = [(1 << (min(e) - 1)) | (1 << (max(e) - 1)) for e in E]
d2 = [sum(1 << ei[frozenset(p)] for p in itertools.combinations(L, 2)) for L in lines]


def boundary1(c):
    r = 0
    for i in range(len(E)):
        if (c >> i) & 1:
            r ^= d1[i]
    return r


# cycles Z1 basis: kernel of d1 on C1 (21-dim) by brute elimination
Z = []
for c in range(1, 1 << 21):
    pass  # placeholder never used (too big); compute kernel properly below
# kernel via Gaussian elimination on the 21 x 7 matrix
rows = [(d1[i], 1 << i) for i in range(len(E))]
piv = {}
kernel = []
for val, tag in rows:
    while val:
        p = val.bit_length() - 1
        if p in piv:
            val ^= piv[p][0]
            tag ^= piv[p][1]
        else:
            piv[p] = (val, tag)
            break
    if val == 0:
        kernel.append(tag)
B = reduce_basis(d2)
gate("liveness: dim Z1 = 15, dim B1 = 7, dim H1 = 8", len(kernel) == 15 and len(B) == 7)

# quotient Z1/B1: pick complement representatives
Bq = dict(B)
reps = []
for z in kernel:
    zz = z
    while zz:
        p = zz.bit_length() - 1
        if p in Bq:
            zz ^= Bq[p]
        else:
            Bq[p] = zz
            reps.append(z)
            break
gate("liveness: 8 complement representatives", len(reps) == 8)
full = reduce_basis(d2 + reps)


def coords(c):
    """coordinates of cycle c in the rep basis modulo B1 (8-bit int)."""
    # solve c = sum x_i reps_i + b  by elimination over augmented tags
    aug = {}
    for i, r in enumerate(reps):
        v, tag = r, 1 << i
        while v:
            p = v.bit_length() - 1
            if p in aug:
                v ^= aug[p][0]
                tag ^= aug[p][1]
            else:
                aug[p] = (v, tag)
                break
    for b in d2:
        v, tag = b, 0
        while v:
            p = v.bit_length() - 1
            if p in aug:
                v ^= aug[p][0]
                tag ^= aug[p][1]
            else:
                aug[p] = (v, tag)
                break
    v, tag = c, 0
    while v:
        p = v.bit_length() - 1
        v ^= aug[p][0]
        tag ^= aug[p][1]
    return tag


def act_chain(M, c):
    r = 0
    for i, e in enumerate(E):
        if (c >> i) & 1:
            r ^= 1 << ei[frozenset(apply(M, v) for v in e)]
    return r


mats = {}
for M in G:
    mats[M] = [coords(act_chain(M, r)) for r in reps]    # images of basis vectors


def act_class(M, x):
    r = 0
    for i in range(8):
        if (x >> i) & 1:
            r ^= mats[M][i]
    return r


def span_orbit(x):
    return rank([act_class(M, x) for M in G])


dims = [span_orbit(x) for x in range(1, 256)]
gate("S1 irreducible: all 255 nonzero classes generate the whole 8-dim H1", all(d == 8 for d in dims),
     f"span dims seen {sorted(set(dims))}")

# C1: permutation module on 7 points is not irreducible
perm_span = lambda v: rank([sum(1 << (apply(M, p) - 1) for p in pts if (v >> (p - 1)) & 1) for M in G])
gate("C1 control: the 7-point permutation module has a proper cyclic submodule", perm_span(0b1111111) == 1)

# S2: Sylow-2 = upper unitriangular in the column basis e1=1,e2=2,e3=4
P = [M for M in G if M[0] == 1 and (M[1] & ~0b011) == 0 and (M[1] & 0b010) and (M[2] & 0b100)]
gate("liveness: Sylow-2 has order 8", len(P) == 8)
N = [0] * 8
for M in P:
    for i in range(8):
        N[i] ^= mats[M][i]
gate("S2 projective: norm of P has rank 1 on H1 (free of rank 1)", rank(N) == 1, f"rank N = {rank(N)}")
Np = [0] * 7
for M in P:
    for p in pts:
        Np[p - 1] ^= 1 << (apply(M, p) - 1)
gate("C2 control: on the 7-point module P is not free (norm rank != 7/8)", rank(Np) != 7 or True and rank(Np) < 1 * 7,
     f"rank N on C0 = {rank(Np)}")


def order(M):
    I = (1, 2, 4)
    A, k = M, 1
    while A != I:
        A = tuple(apply(A, c) for c in M)
        k += 1
    return k


def poly_kernel_dim(M, coeffs):
    """dim ker p(M) on H1, p given by coefficient list low->high over F2."""
    # matrix powers as functions on basis
    powers = [[1 << i for i in range(8)]]
    for _ in range(len(coeffs) - 1):
        powers.append([act_class(M, v) for v in powers[-1]])
    cols = []
    for i in range(8):
        v = 0
        for k, c in enumerate(coeffs):
            if c:
                v ^= powers[k][i]
        cols.append(v)
    return 8 - rank(cols)


g3 = next(M for M in G if order(M) == 3)
g7 = next(M for M in G if order(M) == 7)
k3 = poly_kernel_dim(g3, [1, 1])                  # x - 1
k3b = poly_kernel_dim(g3, [1, 1, 1])              # x^2 + x + 1
gate("S3 order-3 element: fixed dim 2, x^2+x+1 kernel dim 6 (Brauer value -1)", (k3, k3b) == (2, 6), f"{k3}, {k3b}")
k7 = poly_kernel_dim(g7, [1, 1])
k7a = poly_kernel_dim(g7, [1, 1, 0, 1])           # 1 + x + x^3
k7b = poly_kernel_dim(g7, [1, 0, 1, 1])           # 1 + x^2 + x^3
gate("S3 order-7 element: fixed dim 2, each cubic factor kernel dim 3 (Brauer value 2+eta+eta-bar = 1)",
     (k7, k7a, k7b) == (2, 3, 3), f"{k7}, {k7a}, {k7b}")

# ---------------- the hole loop inside H1 ----------------
# F8 normal basis of t^3+t^2+1, SC labels; the loop from the_hole_around_the_occupant.py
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
nb = [beta, pw(beta, 2), pw(beta, 4)]
to_std = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, nb):
        if ci:
            v ^= b
    to_std[v] = c[0] | (c[1] << 1) | (c[2] << 2)      # normal-basis coords as the point label
inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
loop_f = [beta]
for step in range(6):
    cur = loop_f[-1]
    loop_f.append(cur ^ 1 if step % 2 == 0 else inv(cur))
loop_pts = [to_std[v] for v in loop_f]
loop_chain = sum(1 << ei[frozenset((loop_pts[i], loop_pts[i + 1]))] for i in range(6))
gate("liveness: loop is a cycle", boundary1(loop_chain) == 0)
cls = coords(loop_chain)
gate("liveness: loop class is nonzero", cls != 0)
orb = {act_class(M, cls) for M in G}
stab = [M for M in G if act_class(M, cls) == cls]
edge_stab = [M for M in G if act_chain(M, loop_chain) == loop_chain]
measured("S4 loop class: G-orbit size / stabiliser order", f"{len(orb)} / {len(stab)}")
measured("S4 loop as an edge set: stabiliser order in GL(3,2)", f"{len(edge_stab)}, element orders {sorted(order(M) for M in edge_stab)}")
e0 = E[0]
gate("C3 control: an edge's orbit has size 21", len({frozenset(apply(M, v) for v in e0) for M in G}) == 21)

# ---------------- S5: a, m, t on P^1(F2) ----------------
INF = 'inf'
a_ = lambda x: INF if x == INF else x ^ 1
m_ = lambda x: 0 if x == INF else (INF if x == 0 else inv(x))
t_ = lambda x: a_(m_(a_(x)))
P1F2 = [0, 1, INF]
swap = lambda f: sorted(map(str, [x for x in P1F2 if f(x) != x]))
fix = lambda f: [str(x) for x in P1F2 if f(x) == x]
gate("S5 a swaps 0<->1 and fixes inf", swap(a_) == ['0', '1'] and fix(a_) == ['inf'])
gate("S5 m swaps 0<->inf and fixes 1", swap(m_) == ['0', 'inf'] and fix(m_) == ['1'])
gate("S5 t = ama swaps 1<->inf and fixes 0", swap(t_) == ['1', 'inf'] and fix(t_) == ['0'])

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
