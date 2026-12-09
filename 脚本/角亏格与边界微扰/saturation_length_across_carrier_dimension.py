# -*- coding: utf-8 -*-
"""
saturation_length_across_carrier_dimension.py

Question handed to this script: the word-length filtration F_L := span{words of length <= L}
(L = 0: identity) saturates on the 3D carrier at L*(A0) = 4 (six axis letters) and L*(A) = 5
(six axis letters + T0) -- where_does_the_word_length_filtration_saturate.py.  Two predictions
(L* = carrier dimension + 1, or L* = 4 always) cannot be separated on one carrier.  This script
builds 2D and 4D carriers by stated generalisation rules and reads dim F_L, L*, T_a^2 = 0 and the
total algebra dimension on each.  It does NOT judge which prediction holds.

THE 3D RULE (read from bcc_image_method_test.py, which bcc_diagonal_channel_composition.py loads
as `ref`; line numbers are of bcc_image_method_test.py):
  R1 (l.104-120) cell = unit cube [i,i+1]^3 with a body-centre vertex 'bc'.  Its 8 corners are
     split by parity of the coordinate sum into two sets of 4 (the two inscribed regular
     tetrahedra).  Each set plus bc = 5 vertices.
  R2 (l.114-118) faces = ALL 3-element subsets of each 5-vertex set: C(5,3) = 10 per set, 20
     per cell.  (Geometrically: the 4 tetrahedron triangles + the 6 cone triangles bc*edge;
     since the tetrahedron is a simplex every 3-subset is a genuine triangle.)
  R3 (l.123-142) faces of cell R are the reference faces TRANSLATED by R (translation-
     equivariant labelling; vertices carry absolute integer coordinates).
  R4 (l.145-152) adjacency: face a ~ face b iff they share exactly 2 vertices (an edge).
  R5 (l.209-218) generators = 20x20 blocks T_R[a,b] = adj(face a of cell 0, face b of cell R)
     for R in {0, +-e_x, +-e_y, +-e_z}.  T0 = R = 0 = intra-cell adjacency (zero diagonal:
     a face shares 3 vertices with itself).  T_{-R} = T_R^T.
  In 3D, cells at diagonal shifts (+-1,+-1,0), (+-1,+-1,+-1) give ZERO blocks (checked below),
  so "the 6 axis letters" and "all nonzero inter-cell blocks" coincide.

GENERALISATIONS BUILT (each reduces to R1-R5 exactly at d = 3; verified elementwise):
  cell in d dims: unit d-cube, bc vertex, 2^d corners split by coordinate-sum parity into two
  half-cubes H (2^(d-1) corners each).  Two choices remain open -- what a "face" is and what
  "adjacent" is -- and one more for the letters:
    comb3 : faces = all 3-subsets of {bc} u H         ; adjacency = share exactly 2 vertices
            (keeps R2 literally: "triangles, all 3-subsets"; drops geometry -- at d=4 the half-
             cube is the 16-cell and bc is the midpoint of its 4 antipodal pairs, so 3-subsets
             containing an antipodal pair are collinear; at d=2 every face is collinear)
    comb_d: faces = all d-subsets of {bc} u H (codim-1 simplices); adjacency = share d-1
            vertices (ridge) -- keeps "faces are codim-1, adjacency across a ridge"
    comb_d/edge: same faces, adjacency = share exactly 2 vertices (keeps R4 literally)
    geo3  : faces = 2-faces of the cone bc * boundary(conv H) ; adjacency = share 2 vertices
            (keeps geometry of R2: triangles that are genuine faces; H-edges = D_d nearest-
             neighbour bonds (|c-c'|^2 = 2), antipodal pairs excluded)
    geo_d : faces = (d-1)-faces of that cone ; adjacency = share d-1 (ridge)
    geo_d/edge : same faces, share exactly 2
  letters: "ax" = 2d axis shifts +-e_i (keeps R5 literally); "all" = every nonzero inter-cell
  block (at d=2 and d=4 some families have nonzero +-e_i+-e_j blocks; d=3 has none).
  A0 = moving letters only; A = moving letters + T0.

ARITHMETIC.  Ranks over GF(p), p in (1000003, 998244353), both required to agree.
  Engine W ("words", exact BFS of the original script): F_{L+1} = F_L + (new words of F_L) x letters,
    every candidate word reduced; used for d = 2, 3 and as a 4D cross-check.
  Engine R ("random", for large 4D algebras): at each level the complement of F_{L-1} in F_L is
    multiplied by random elements: sample = (random combination of the level-L complement) x
    (random combination of the letters); batches are drawn until a batch is rank-deficient.
    This spans F_{L+1} with high probability; a failure can only UNDER-count.
  Compression (both engines, large cases): X -> W^T X V with random n x K W,V, K = sum_i n_i + 2
    where n_i are the Wedderburn block sizes read numerically (float).  Ranks of compressed
    vectors are lower bounds; the map is injective on A iff the top dimension reached equals
    dim A = sum n_i^2.  That equality is a gate (G-inj) for every compressed job.
  Calibration gate (G0, must pass before anything else is reported): the generic builder at d=3
    reproduces ref.build_T_matrices elementwise for all 7 displacements, and both engines
    reproduce 1,7,37,67,73 / 1,8,51,152,194,200 with both primes.

Scope: carriers above only; d = 2, 3, 4.  Results -> saturation_length_across_carrier_dimension_results.txt
Resumable: job cache + mid-job state in %TEMP%/satlen_cache (run repeatedly until 'ALL JOBS DONE').
"""
import importlib.util
import io
import itertools
import json
import os
import pickle
import sys
import tempfile
import time
import zlib

import numpy as np
import flint

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰"
OUT_PATH = BASE_DIR + "/saturation_length_across_carrier_dimension_results.txt"
CACHE_DIR = os.path.join(tempfile.gettempdir(), "satlen_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE = os.path.join(CACHE_DIR, "jobs.json")
PRIMES = (1000003, 998244353)
T_START = time.time()
BUDGET = float(os.environ.get("SATLEN_BUDGET", "215"))


class Pause(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# carrier builder
# ---------------------------------------------------------------------------------------------
def halves(d):
    even, odd = [], []
    for c in itertools.product((0, 1), repeat=d):
        (even if sum(c) % 2 == 0 else odd).append(('c',) + c)
    return even, odd


def sqdist(u, v):
    return sum((a - b) ** 2 for a, b in zip(u[1:], v[1:]))


def proper_faces(half):
    """proper faces of conv(half) as vertex sets = cliques of the |c-c'|^2=2 graph other than
    the whole set.  Valid for d <= 4 (d=2 segment, d=3 tetrahedron, d=4 16-cell: all faces
    simplices whose vertex sets are exactly these cliques)."""
    out = []
    for k in range(1, len(half)):
        for S in itertools.combinations(half, k):
            if all(sqdist(a, b) == 2 for a, b in itertools.combinations(S, 2)):
                out.append(frozenset(S))
    return out


def faces_of_cell(d, rule, k):
    bc = ('bc',) + (0,) * d
    faces = []
    for half in halves(d):
        if rule == 'comb':
            for S in itertools.combinations([bc] + half, k):
                faces.append(frozenset(S))
        else:  # geo: k-vertex faces of the cone bc * boundary(conv half)
            pf = proper_faces(half)
            F = [f for f in pf if len(f) == k] + [f | {bc} for f in pf if len(f) == k - 1]
            if k == 1:
                F.append(frozenset([bc]))
            faces.extend(F)
    return faces


def tr(face, s):
    return frozenset((v[0],) + tuple(v[1 + i] + s[i] for i in range(len(s))) for v in face)


def build(d, rule, k, share):
    f0 = faces_of_cell(d, rule, k)
    n = len(f0)
    T = {}
    for s in itertools.product((-1, 0, 1), repeat=d):
        f1 = [tr(f, s) for f in f0]
        M = np.zeros((n, n), dtype=np.int64)
        for a in range(n):
            for b in range(n):
                if len(f0[a] & f1[b]) == share:
                    M[a, b] = 1
        T[s] = M
    return f0, T


def axis_order(d):
    out = []
    for i in range(d):
        for sg in (1, -1):
            s = [0] * d
            s[i] = sg
            out.append(tuple(s))
    return out


def letter_sets(d, T):
    z = (0,) * d
    ax = axis_order(d)
    diag = [s for s in itertools.product((-1, 0, 1), repeat=d)
            if sum(map(abs, s)) >= 2 and T[s].any()]
    sets = {'A0ax': ax, 'Aax': ax + [z]}
    if diag:
        sets['A0all'] = ax + diag
        sets['Aall'] = ax + diag + [z]
    return sets, diag


# ---------------------------------------------------------------------------------------------
# float Wedderburn structure (n_i, m_i) -- only used for compression size K and gate G-inj
# ---------------------------------------------------------------------------------------------
def _generic(Ts, rng, depth=3):
    n = Ts[0].shape[0]
    A = np.zeros((n, n))
    cur = [np.eye(n)]
    words = [np.eye(n)]
    for _ in range(depth):
        nxt = [W @ T for W in cur for T in Ts]
        if len(nxt) > 400:
            idx = rng.choice(len(nxt), 400, replace=False)
            nxt = [nxt[i] for i in idx]
        cur = nxt
        words += nxt
    for W in words:
        A += rng.standard_normal() * (W + W.T) / (1 + np.abs(W).max())
    return A


def structure(Ts, seed=0, tol=1e-7):
    rng = np.random.default_rng(seed)
    Ts = [T.astype(float) for T in Ts]
    a = _generic(Ts, rng)
    b = _generic(Ts, rng) + 0.37 * _generic(Ts, rng) @ _generic(Ts, rng)
    w, U = np.linalg.eigh(a)
    groups = []
    for i, x in enumerate(w):
        if groups and abs(x - w[groups[-1][-1]]) < tol * max(1, abs(x)):
            groups[-1].append(i)
        else:
            groups.append([i])
    bb = U.T @ b @ U
    G = len(groups)
    adj = np.zeros((G, G), bool)
    for k in range(G):
        for l in range(G):
            adj[k, l] = np.abs(bb[np.ix_(groups[k], groups[l])]).max() > 1e-6
    comp = [-1] * G
    c = 0
    for s in range(G):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = c
        while stack:
            u = stack.pop()
            for v in np.nonzero(adj[u] | adj[:, u])[0]:
                if comp[v] < 0:
                    comp[v] = c
                    stack.append(v)
        c += 1
    blocks = []
    for ci in range(c):
        gs = [k for k in range(G) if comp[k] == ci]
        blocks.append((len(gs), sorted(set(len(groups[k]) for k in gs))))
    return sum(nb * nb for nb, _ in blocks), sorted(blocks, reverse=True)


# ---------------------------------------------------------------------------------------------
# modular linear algebra (float64 BLAS, 15-bit limbs, Karatsuba; exact for p < 2^30, k < 2^20)
# ---------------------------------------------------------------------------------------------
def limbs(A):
    A = np.asarray(A, dtype=np.int64)
    A1 = (A >> 15).astype(np.float64)
    A0 = (A & 32767).astype(np.float64)
    return A1, A0, A1 + A0


def mm_l(Al, Bl, p):
    A1, A0, As = Al
    B1, B0, Bs = Bl
    P2 = A1 @ B1
    P0 = A0 @ B0
    Pm = As @ Bs
    Pm -= P2
    Pm -= P0
    P2 = P2.astype(np.int64) % p
    Pm = Pm.astype(np.int64) % p
    P0 = P0.astype(np.int64) % p
    return ((P2 << 30) % p + (Pm << 15) + P0) % p


def mm(A, B, p):
    return mm_l(limbs(A), limbs(B), p)


def mul01(G, T, p):
    """G residues (rows x n) @ T (n x n, small nonneg ints) exact: n*p*max(T) < 2^53."""
    return (np.asarray(G, dtype=np.float64) @ T.astype(np.float64)).astype(np.int64) % p


def flint_mat(A, p):
    r, c = A.shape
    return flint.nmod_mat(r, c, [int(x) for x in np.asarray(A).ravel()], p)


def indep_rows(M, p):
    """greedy (in row order) maximal independent subset of rows of small square-ish M."""
    R, rk = flint_mat(M.T, p).rref()
    ncol = M.shape[0]
    ent = R.entries()
    piv = []
    j0 = 0
    for i in range(rk):
        for j in range(j0, ncol):
            if int(ent[i * ncol + j]) != 0:
                piv.append(j)
                j0 = j + 1
                break
    return piv


def inv_mod(M, p):
    q = M.shape[0]
    Mi = flint_mat(M, p).inv()
    return np.array([int(x) for x in Mi.entries()], dtype=np.int64).reshape(q, q)


class Basis:
    """span in GF(p)^C kept as rows B with a dual D (C x dim), B D = I.  Append-only."""

    def __init__(self, C, cap, p, rng):
        self.C, self.cap, self.p, self.rng = C, cap, p, rng
        self.dim = 0
        self.B = [np.zeros((cap, C)) for _ in range(3)]
        self.DT = [np.zeros((cap, C)) for _ in range(3)]

    def _grow(self, need):
        if need <= self.cap:
            return
        newcap = max(need, int(self.cap * 1.25) + 16)
        for L in (self.B, self.DT):
            for i in range(3):
                X = np.zeros((newcap, self.C))
                X[:self.cap] = L[i]
                L[i] = X
        self.cap = newcap

    def Bl(self):
        return [x[:self.dim] for x in self.B]

    def Dl(self):
        return [x[:self.dim].T for x in self.DT]

    def add_batch(self, X):
        """X: r x C residues.  Returns indices of rows that were independent mod span (greedy)."""
        p = self.p
        X = np.asarray(X, dtype=np.int64) % p
        if self.dim:
            XD = mm_l(limbs(X), self.Dl(), p)
            X = (X - mm_l(limbs(XD), self.Bl(), p)) % p
        nz = np.nonzero(X.any(axis=1))[0]
        if nz.size == 0:
            return []
        Xn = X[nz]
        r = Xn.shape[0]
        Z = self.rng.integers(0, p, size=(self.C, r))
        sel = indep_rows(mm(Xn, Z, p), p)
        idx = [int(nz[i]) for i in sel]
        N = X[idx]
        q = len(idx)
        for _ in range(5):
            Zq = self.rng.integers(0, p, size=(self.C, q))
            try:
                Minv = inv_mod(mm(N, Zq, p), p)
                break
            except (ZeroDivisionError, ValueError):
                continue
        else:
            raise RuntimeError("could not invert N Z")
        if self.dim:
            BZ = mm_l(self.Bl(), limbs(Zq), p)
            Zq = (Zq - mm_l(self.Dl(), limbs(BZ), p)) % p
        Dn = mm(Zq, Minv, p)  # C x q
        self._grow(self.dim + q)
        nb, dn = limbs(N), limbs(Dn.T)
        for i in range(3):
            self.B[i][self.dim:self.dim + q] = nb[i]
            self.DT[i][self.dim:self.dim + q] = dn[i]
        self.dim += q
        return idx

    def to_state(self):
        def rec(L):
            return ((L[0][:self.dim].astype(np.int64) << 15) + L[1][:self.dim].astype(np.int64)).astype(np.int32)
        return {'C': self.C, 'dim': self.dim, 'B': rec(self.B), 'DT': rec(self.DT)}

    @classmethod
    def from_state(cls, st, cap, p, rng):
        self = cls(st['C'], max(cap, st['dim'] + 16), p, rng)
        self.dim = st['dim']
        for src, L in ((st['B'], self.B), (st['DT'], self.DT)):
            lb = limbs(src.astype(np.int64))
            for i in range(3):
                L[i][:self.dim] = lb[i]
        return self


# ---------------------------------------------------------------------------------------------
# filtration engines
# ---------------------------------------------------------------------------------------------
def filtration(Ts, p, mode, K, dim_hint, seed, state_path=None, RB=1024, maxL=40):
    """Ts: list of n x n 0/1 letters.  Frontier stored left-compressed (W^T X, K x n); rank
    coordinates W^T X V (K*K).  K == n means no compression (W = V = I)."""
    n = Ts[0].shape[0]
    m = len(Ts)
    if state_path and os.path.exists(state_path):
        with open(state_path, 'rb') as fh:
            st = pickle.load(fh)
        rng = np.random.default_rng()
        rng.bit_generator.state = st['rng']
        W, V = st['W'], st['V']
        bas = Basis.from_state(st['basis'], dim_hint + 64, p, rng)
        dims, L, frontier, acc, pos = st['dims'], st['L'], st['frontier'], st['acc'], st['pos']
    else:
        rng = np.random.default_rng(seed)
        if K >= n:
            K = n
            W = V = None
        else:
            W = rng.integers(0, p, size=(n, K))
            V = rng.integers(0, p, size=(n, K))
        C = K * K
        bas = Basis(C, min(C, dim_hint + 64), p, rng)
        I = np.eye(n, dtype=np.int64)
        left = I if W is None else W.T.copy() % p  # K x n
        bas.add_batch(compress(left[None], V, p))
        dims = [1]
        L = 1
        frontier = left.reshape(1, -1).astype(np.int32)
        acc, pos = [], 0
    Kc = n if W is None else W.shape[1]
    C = Kc * Kc
    while L <= maxL:
        f = frontier.shape[0]
        if f == 0:
            break
        Fl = limbs(frontier.astype(np.int64))
        total_cand = f * m
        while True:
            if time.time() - T_START > BUDGET and state_path:
                st = {'rng': rng.bit_generator.state, 'W': W, 'V': V, 'basis': bas.to_state(), 'dims': dims,
                      'L': L, 'frontier': frontier, 'acc': acc, 'pos': pos}
                with open(state_path + '.tmp', 'wb') as fh:
                    pickle.dump(st, fh, protocol=4)
                os.replace(state_path + '.tmp', state_path)
                raise Pause()
            got = sum(a.shape[0] for a in acc)
            if mode == 'W':
                if pos >= total_cand or bas.dim >= C:
                    break
                ids = list(range(pos, min(pos + RB, total_cand)))
                Y = np.empty((len(ids), Kc * n), dtype=np.int64)
                for t, c in enumerate(ids):
                    kk, a = divmod(c, m)
                    Y[t] = mul01(frontier[kk].reshape(Kc, n), Ts[a], p).ravel()
                pos += len(ids)
                r = len(ids)
            else:
                rmax = total_cand - got
                if rmax <= 0 or bas.dim >= C:
                    break
                r = int(min(RB, rmax, max(8, dim_hint - bas.dim + 8), C - bas.dim + 1))
                rho = rng.integers(0, p, size=(r, f))
                G = mm_l(limbs(rho), Fl, p).reshape(r * Kc, n)
                sig = rng.integers(0, p, size=(r, m))
                Y = np.zeros((r, Kc * n), dtype=np.int64)
                for a in range(m):
                    Y = (Y + sig[:, a:a + 1] * mul01(G, Ts[a], p).reshape(r, Kc * n)) % p
                del G
            idx = bas.add_batch(compress(Y.reshape(r, Kc, n), V, p))
            if idx:
                acc.append(Y[idx].astype(np.int32))
            if mode == 'R' and len(idx) < r:
                break
        new = sum(a.shape[0] for a in acc)
        dims.append(bas.dim)
        print(f"    level {L}: dim {bas.dim}  ({round(time.time() - T_START)}s)", flush=True)
        frontier = np.concatenate(acc, axis=0) if acc else np.zeros((0, Kc * n), dtype=np.int32)
        acc, pos = [], 0
        L += 1
        if new == 0:
            break
    if state_path and os.path.exists(state_path):
        os.remove(state_path)
    while len(dims) >= 2 and dims[-1] == dims[-2] and len(dims) >= 3 and dims[-2] == dims[-3]:
        dims.pop()
    return dims


def compress(Yl, V, p):
    """Yl: r x K x n left-compressed -> r x (K*K) (or r x n*n if V is None)."""
    r, K, n = Yl.shape
    if V is None:
        return Yl.reshape(r, K * n)
    return mm(Yl.reshape(r * K, n), V, p).reshape(r, K * V.shape[1])


def reference_span_filtration(Ts, p, maxL=20):
    """the original script's pure-python exact elimination (Span class), verbatim logic."""
    N = Ts[0].shape[0]
    rows = {}

    def add(v):
        v = [int(x) % p for x in v]
        for piv in sorted(rows):
            if v[piv]:
                c = v[piv]
                r = rows[piv]
                v = [(a - c * b) % p for a, b in zip(v, r)]
        nz = next((i for i, a in enumerate(v) if a), None)
        if nz is None:
            return False
        inv = pow(v[nz], p - 2, p)
        v = [(a * inv) % p for a in v]
        for piv in list(rows):
            r = rows[piv]
            if r[nz]:
                c = r[nz]
                rows[piv] = [(a - c * b) % p for a, b in zip(r, v)]
        rows[nz] = v
        return True

    M = [np.array([[int(x) % p for x in row] for row in T], dtype=object) for T in Ts]
    I = np.eye(N, dtype=object)
    frontier = [I]
    add(I.flatten())
    dims = [len(rows)]
    for L in range(1, maxL + 1):
        new = []
        for B in frontier:
            for Mk in M:
                Cm = (B.dot(Mk)) % p
                if add(Cm.flatten()):
                    new.append(Cm)
        dims.append(len(rows))
        frontier = new
        if not new:
            break
    return dims


def Lstar(dims):
    return next(L for L, x in enumerate(dims) if x == dims[-1])


# ---------------------------------------------------------------------------------------------
# job bookkeeping
# ---------------------------------------------------------------------------------------------
def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, encoding='utf-8') as fh:
            return json.load(fh)
    return {}


def save_cache(c):
    with open(CACHE + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(c, fh, indent=0)
    os.replace(CACHE + '.tmp', CACHE)


FAMILIES = [
    # name, d, rule, k, share
    ('3D (ref rule)', 3, 'comb', 3, 2),
    ('2D comb3', 2, 'comb', 3, 2),
    ('2D geo3', 2, 'geo', 3, 2),
    ('2D comb2/ridge', 2, 'comb', 2, 1),
    ('2D geo2/ridge', 2, 'geo', 2, 1),
    ('4D comb3', 4, 'comb', 3, 2),
    ('4D geo3', 4, 'geo', 3, 2),
    ('4D comb4/ridge', 4, 'comb', 4, 3),
    ('4D geo4/ridge', 4, 'geo', 4, 3),
    ('4D comb4/edge', 4, 'comb', 4, 2),
    ('4D geo4/edge', 4, 'geo', 4, 2),
]
# 4D letter sets with diagonal letters (m = 32/33) are run last
PRIORITY_LAST = {'A0all', 'Aall'}


def main():
    cache = load_cache()
    out = []

    def log(s=""):
        out.append(str(s))
        print(s, flush=True)

    log("=" * 96)
    log("saturation_length_across_carrier_dimension.py")
    log("=" * 96)

    # ---------------- G0 calibration ----------------
    _spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition",
                                                   BASE_DIR + "/bcc_diagonal_channel_composition.py")
    prevmod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(prevmod)
    Tref = prevmod.ref.build_T_matrices()
    G0 = []
    log("\n== G0 calibration (must pass) ==")
    # at d=3: comb_d == comb3 and ridge (share d-1) == edge (share 2), so only two distinct builds
    fc, T3 = build(3, 'comb', 3, 2)
    same_all = all(np.array_equal(T3[R], prevmod.to_exact_int(Tref[R]).astype(np.int64)) for R in prevmod.ref.DISPS)
    fg, Tg = build(3, 'geo', 3, 2)
    perm = [fg.index(x) for x in prevmod.ref.REF_FACES] if set(fg) == set(prevmod.ref.REF_FACES) else None
    geo_same = perm is not None and all(
        np.array_equal(Tg[R][np.ix_(perm, perm)], prevmod.to_exact_int(Tref[R]).astype(np.int64)) for R in prevmod.ref.DISPS)
    diag_zero = all(not T3[s].any() for s in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, s)) >= 2)
    log(f"  comb rule at d=3 == ref.build_T_matrices elementwise (same face order), 7 displacements : {same_all}")
    log(f"  geo rule at d=3: same 20-face set as ref.REF_FACES and identical blocks after relabelling : {geo_same}")
    log(f"  d=3 diagonal-shift blocks all zero (ax == all letters at d=3) : {diag_zero}")
    G0 += [same_all, geo_same, diag_zero]
    ax3 = [T3[s] for s in axis_order(3)]
    want = {'A0': [1, 7, 37, 67, 73], 'A': [1, 8, 51, 152, 194, 200]}
    for nm, Ts in (('A0', ax3), ('A', ax3 + [T3[(0, 0, 0)]])):
        for p in PRIMES:
            key = f"calib|{nm}|{p}"
            if key not in cache:
                ref_d = reference_span_filtration(Ts, p)
                w = filtration(Ts, p, 'W', 20, 400, seed=11)
                r = filtration(Ts, p, 'R', 20, 400, seed=12)
                rc = filtration(Ts, p, 'R', 22 if nm == 'A' else 15, 400, seed=13)  # compressed (K>=sum n_i)
                cache[key] = {'ref': ref_d, 'W': w, 'R': r, 'Rc': rc}
                save_cache(cache)
            c = cache[key]
            ok = all(c[e][:len(want[nm])] == want[nm] and c[e][-1] == want[nm][-1] for e in ('ref', 'W', 'R', 'Rc'))
            G0.append(ok)
            log(f"  3D {nm:2s} p={p:<9d} original-Span {c['ref']}  engineW {c['W']}  engineR {c['R']}  "
                f"engineR+compress {c['Rc']}  -> {'PASS' if ok else 'FAIL'}")
    if not all(G0):
        log("\n  G0 FAILED -- stopping, no generalisation reported.")
        with open(OUT_PATH, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(out) + "\n")
        return
    log("  G0 : PASS")

    # ---------------- jobs ----------------
    jobs = []
    fam_info = {}
    for fname, d, rule, k, share in FAMILIES:
        f0, T = build(d, rule, k, share)
        n = len(f0)
        sets, diag = letter_sets(d, T)
        moving = [s for s in itertools.product((-1, 0, 1), repeat=d) if any(s) and T[s].any()]
        sq = {s: (not (T[s] @ T[s]).any()) for s in moving}
        fam_info[fname] = (d, n, T, sets, diag, sq, moving)
        if n == 0:
            continue
        for sname, letters in sets.items():
            jobs.append((sname in PRIORITY_LAST and d == 4, fname, sname))
    jobs.sort(key=lambda j: j[0])

    paused = False
    REPORT_ONLY = os.environ.get("SATLEN_REPORT_ONLY") == "1"
    for _, fname, sname in jobs:
        d, n, T, sets, diag, sq, moving = fam_info[fname]
        Ts = [T[s] for s in sets[sname]]
        skey = f"struct|{fname}|{sname}"
        if skey not in cache:
            dA, bl = structure(Ts)
            cache[skey] = {'dimA': dA, 'blocks': bl}
            save_cache(cache)
        dA = cache[skey]['dimA']
        Ksum = sum(nb for nb, _ in cache[skey]['blocks']) + 2
        if REPORT_ONLY:
            continue
        modes = ['W', 'R'] if d <= 3 else ['R']
        if fname == '4D geo4/ridge' and sname == 'A0ax':
            modes = ['R', 'W']  # 4D cross-check of engine R against exact word BFS
        for mode in modes:
            for p in PRIMES:
                key = f"run|{fname}|{sname}|{mode}|{p}"
                if key in cache:
                    continue
                if time.time() - T_START > BUDGET:
                    paused = True
                    break
                sp = os.path.join(CACHE_DIR, "state_" + "".join(ch if ch.isalnum() else '_' for ch in key) + ".pkl")
                t0 = time.time()
                try:
                    dims = filtration(Ts, p, mode, Ksum, dA, seed=zlib.crc32(key.encode("utf-8")), state_path=sp)
                except Pause:
                    paused = True
                    print(f"  [paused inside {key}]", flush=True)
                    break
                cache[key] = {'dims': dims, 'K': min(Ksum, n), 'sec': round(time.time() - t0, 1)}
                save_cache(cache)
                print(f"  done {key}: {dims}  ({cache[key]['sec']}s)", flush=True)
            if paused:
                break
        if paused:
            break
    if paused:
        print("\nPAUSED (budget) -- rerun to continue", flush=True)
        sys.exit(3)

    # ---------------- report ----------------
    log("\n== per carrier ==")
    log("  T_a^2 = 0 column: over every moving letter with a nonzero block (axis and diagonal separately)")
    summary = []
    allagree = True
    inj_ok = True
    for fname, d, rule, k, share in FAMILIES:
        dd, n, T, sets, diag, sq, moving = fam_info[fname]
        axm = [s for s in moving if sum(map(abs, s)) == 1]
        dgm = [s for s in moving if sum(map(abs, s)) >= 2]
        log(f"\n  -- {fname}: rule={rule}, face size k={k}, adjacency=share {share}; faces/cell n={n}; "
            f"nonzero axis blocks {len(axm)}/{2 * d}, nonzero diagonal blocks {len(dgm)}; "
            f"T0 nnz {int(T[(0,) * d].sum())}")
        if n == 0:
            log("     EMPTY carrier (no faces) -- nothing to compute")
            summary.append((fname, '-', 'empty', '-', '-', '-'))
            continue
        log(f"     T_a^2=0 : axis {all(sq[s] for s in axm) if axm else 'n/a (all axis blocks zero)'} ; "
            f"diagonal {all(sq[s] for s in dgm) if dgm else 'n/a'}")
        for sname in sets:
            st = cache[f"struct|{fname}|{sname}"]
            modes = ['W', 'R'] if d <= 3 else (['R', 'W'] if (fname == '4D geo4/ridge' and sname == 'A0ax') else ['R'])
            seqs = {}
            missing = []
            for mode in modes:
                for p in PRIMES:
                    kk = f"run|{fname}|{sname}|{mode}|{p}"
                    if kk in cache:
                        seqs[(mode, p)] = cache[kk]
                    else:
                        missing.append(kk)
            if missing:
                part = None
                for kk in missing:
                    sp = os.path.join(CACHE_DIR, "state_" + "".join(ch if ch.isalnum() else '_' for ch in kk) + ".pkl")
                    if os.path.exists(sp):
                        with open(sp, 'rb') as fh:
                            part = (kk, pickle.load(fh)['dims'])
                done_s = {f'{m}/{p}': v['dims'] for (m, p), v in seqs.items()}
                log(f"     {sname:5s} letters={len(sets[sname])}  NOT FINISHED (stopped on coordinator time limit). "
                    f"finished runs: {done_s if done_s else 'none'} ; partial levels: "
                    f"{part if part else 'not started'} ; float-Wedderburn dimA = {st['dimA']} blocks = {st['blocks'][:6]}")
                summary.append((fname, sname, '?', f"({st['dimA']})", 'yes' if all(sq[s] for s in axm) else 'no',
                                part[1] if part else (list(done_s.values())[0] if done_s else 'not started')))
                continue
            vals = [tuple(v['dims']) for v in seqs.values()]
            agree = len(set(vals)) == 1
            allagree &= agree
            dims = list(vals[0])
            K = list(seqs.values())[0]['K']
            comp = K < n
            inj = dims[-1] == st['dimA']
            if comp:
                inj_ok &= inj
            log(f"     {sname:5s} letters={len(sets[sname])}  dim F_L = {dims}  L* = {Lstar(dims)}  "
                f"dim(algebra) = {dims[-1]}  float-Wedderburn dimA = {st['dimA']} blocks(n_i,[m_i]) = {st['blocks'][:6]}")
            log(f"            engines/primes agree: {agree} ({', '.join(f'{m}/{p}' for m, p in seqs)})"
                f"{'  compressed K=' + str(K) + ' G-inj ' + ('PASS' if inj else 'FAIL') if comp else '  uncompressed'}"
                f"  sec {[v['sec'] for v in seqs.values()]}")
            summary.append((fname, sname, Lstar(dims), dims[-1], 'yes' if all(sq[s] for s in axm) else 'no', dims))
    log("\n== summary table ==")
    log(f"  {'carrier':18s} {'letters':6s} {'L*':>3s} {'dimA':>6s} {'axisT^2=0':>9s}  dim F_L")
    for row in summary:
        log(f"  {row[0]:18s} {str(row[1]):6s} {str(row[2]):>3s} {str(row[3]):>6s} {row[4]:>9s}  {row[5]}")
    log(f"\n  gates: G0 PASS ; all engines x primes agree: {allagree} ; G-inj (compressed jobs): {inj_ok}")
    log("\nALL JOBS DONE" if not REPORT_ONLY else "\nPARTIAL REPORT (SATLEN_REPORT_ONLY=1): rows with L* '?' are unfinished; dimA in () is the float-Wedderburn value, not a filtration readout")
    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == '__main__':
    main()
