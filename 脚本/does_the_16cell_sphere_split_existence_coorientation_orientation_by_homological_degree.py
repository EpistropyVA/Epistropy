"""
Does the 16-cell sphere split existence / co-orientation / orientation by homological degree?

Object.  O_h (48 signed 3x3 permutation matrices) acting on R^4 by
    rho_eps(g) e_i = eps(g) e_{pi(i)},   where g t_i = eps(g) t_{pi(i)},
    t1=(1,1,1) t2=(1,-1,-1) t3=(-1,1,-1) t4=(-1,-1,1).
Space.  K = boundary of the cross-polytope beta^4 (vertices +-e_i), a simplicial S^3.
Cut.    H0 = 1^perp.  No vertex of K lies on H0; edge (+e_i,-e_j) crosses at (e_i-e_j)/2.
        K is sliced into a polyhedral complex; Sigma = K cap H0; K_+ / K_- = closed halves.
        All slice-level homology is computed on the barycentric subdivision sd (order complex
        of the cell poset), where the action has no orientation signs and Sigma, K_+-, and
        A = full subcomplex on non-Sigma cells (A ~ S^3 minus Sigma) are full subcomplexes.
Arithmetic.  Combinatorial only; exact.  Ranks: (i) F2 bitmask elimination,
        (ii) sparse Z elimination with unit-pivot check (torsion detector).
        Characters on homology: exact mod p = 2^31-1 (values are +-1, 0, 2; read as signed).
Out of scope.  Metric content (distances, volumes, "observer = normal" as a geometric
        statement) is not on this evidence face; only incidence + group action are.

PRE-REGISTERED (written before the first run)
P1  existence = H_0.  b_0(K)=1 and tr(g | H_0(K)) = 1 for all 48.
    FAIL cell: some g with tr != 1, or b_0(K) != 1.
P2  co-orientation = side.  g swaps K_+ <-> K_-  <=>  eps(g) = -1, 48/48.
    Also: tr(g | H~_0(A)) = eps(g) and tr(g | H_1(K,A)) = eps(g)   (H_1(K,A) ~ H~_0(A) by LES).
    Sigma = cuboctahedron: 12 vertices, 24 edges, 8 triangles + 6 squares; b(Sigma) = (1,0,1).
    FAIL cells: a g with swap != (eps=-1); H_1(K,A) char != eps; Sigma f-vector or Betti differ.
    Side prediction on the instruction's candidate group H_3(S^3, S^3 - Sigma):
    LES gives H_3(K) -> H_3(K,A) iso, so its character = sgn pi, NOT eps.
    FAIL cell: H_3(K,A) char == eps on all 48 (then the LES argument above is wrong).
P3  orientation = top.  deg(g | H_3(K)) = sgn pi (not det3) for all 48;
    L(g) (Hopf trace on simplicial chains of K) = 1 - sgn pi;
    chi(Fix g) from fixed chains in sd(K) = L(g) = chi(S^{d-1}), d = dim Fix(rho(g)) in R^4.
    FAIL cells: deg == det3 somewhere it differs from sgn pi; L != 1 - sgn pi; chi(Fix) != L.
Extra.  On Sigma (acted on through T): tr H_0(Sigma) = 1, tr H_2(Sigma) = det3.
    Thom reading: sgn pi = eps * det3  <->  H_3(K) ~ (normal orientation) (x) H_2(Sigma).
FALSIFICATION ARM.  Replace rho_eps by unsigned rho_pi(g) e_i = e_{pi(i)} and rerun P2.
    Expected: swap count 0/48; swap<->eps agreement 24/48 (exactly the eps=+1 elements);
    tr H_1(K,A) = +1 for all 48; tr H_3(K) = sgn pi; tr H_2(Sigma) = sgn pi.
    FAIL cell for the arm itself: swap<->eps still 48/48 under rho_pi (arm not testing).
CENTRE CHECK.  Centre of O_h = {I, -I}; rho_eps(-I) = -I_4, so on any degree-k tensor on R^4
    the centre acts by (-1)^k.  Prediction: centre value of {1, eps, det3, sgn pi} =
    (+,-,-,+): it is a function of tensor-degree parity and does NOT separate 1 from sgn pi.
"""
import itertools
from collections import defaultdict
import numpy as np

P = 2147483647
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- group
T4 = [np.array(t) for t in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]]
Tmat = np.array(T4).T  # 3x4, columns t_i


def det_int(M):
    return int(round(np.linalg.det(M)))


def perm_sign(p):
    s = 1
    p = list(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def cycle_type(p):
    seen, ct = set(), []
    for i in range(len(p)):
        if i in seen:
            continue
        L, j = 0, i
        while j not in seen:
            seen.add(j)
            j = p[j]
            L += 1
        ct.append(L)
    return tuple(sorted(ct, reverse=True))


G = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product([1, -1], repeat=3):
        g = np.zeros((3, 3), dtype=int)
        for c in range(3):
            g[perm[c], c] = signs[c]
        pi, epss = [], set()
        for i in range(4):
            v = g @ T4[i]
            hit = [(j, s) for j in range(4) for s in (1, -1) if np.array_equal(v, s * T4[j])]
            assert len(hit) == 1
            pi.append(hit[0][0])
            epss.add(hit[0][1])
        assert len(epss) == 1
        eps = epss.pop()
        rho_e = np.zeros((4, 4), dtype=int)
        rho_p = np.zeros((4, 4), dtype=int)
        for i in range(4):
            rho_e[pi[i], i] = eps
            rho_p[pi[i], i] = 1
        assert np.array_equal(Tmat @ rho_e, g @ Tmat)  # T equivariant
        d3 = det_int(g)
        sp = perm_sign(pi)
        assert d3 == eps * sp and det_int(rho_e) == sp
        G.append(dict(g=g, pi=tuple(pi), eps=eps, det3=d3, sgn=sp, rho_e=rho_e, rho_p=rho_p,
                      ct=cycle_type(pi)))
assert len(G) == 48


# ---------------------------------------------------------------- rank engines
def rank_f2(rows_as_sets, ncols):
    """rows: list of sets of column indices (entries mod 2)."""
    basis = {}  # leading bit -> int
    r = 0
    for s in rows_as_sets:
        v = 0
        for c in s:
            v ^= (1 << c)
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                r += 1
                break
    return r


def rank_Z(entries, nrows, ncols):
    """entries: dict (r,c)->int.  Sparse elimination, unit pivots only.
    Returns (rank, list_of_nonunit_invariants_or_None_if_clean)."""
    rows = defaultdict(dict)
    cols = defaultdict(set)
    for (r, c), v in entries.items():
        if v:
            rows[r][c] = v
            cols[c].add(r)
    rank = 0
    while True:
        piv = None
        for r, d in rows.items():
            for c, v in d.items():
                if abs(v) == 1:
                    piv = (r, c, v)
                    break
            if piv:
                break
        if piv is None:
            break
        r0, c0, v0 = piv
        prow = rows[r0]
        for r in list(cols[c0]):
            if r == r0:
                continue
            f = rows[r][c0] * v0  # v0 = +-1, so f*prow/v0 ... v0^-1 = v0
            for c, v in prow.items():
                nv = rows[r].get(c, 0) - f * v
                if nv:
                    rows[r][c] = nv
                    cols[c].add(r)
                else:
                    rows[r].pop(c, None)
                    cols[c].discard(r)
            if not rows[r]:
                del rows[r]
        for c in prow:
            cols[c].discard(r0)
        del rows[r0]
        rank += 1
    leftover = sum(len(d) for d in rows.values())
    return rank, (None if leftover == 0 else leftover)


# ---------------------------------------------------------------- mod-p linear algebra
def rref(M):
    M = M.copy() % P
    nr, nc = M.shape
    r = 0
    piv = []
    for c in range(nc):
        if r >= nr:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        i = r + nz[0]
        if i != r:
            M[[r, i]] = M[[i, r]]
        inv = pow(int(M[r, c]), P - 2, P)
        M[r] = (M[r] * inv) % P
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        if len(others):
            M[others] = (M[others] - (M[others, c][:, None] * M[r][None, :]) % P) % P
        piv.append(c)
        r += 1
    return M, piv


def nullspace(D, n):
    if D.shape[0] == 0:
        return np.eye(n, dtype=np.int64)
    R, piv = rref(D)
    free = [c for c in range(n) if c not in set(piv)]
    Z = np.zeros((n, len(free)), dtype=np.int64)
    for j, f in enumerate(free):
        Z[f, j] = 1
        for i, pc in enumerate(piv):
            Z[pc, j] = (-R[i, f]) % P
    return Z


def signed(x):
    x = int(x) % P
    return x - P if x > P // 2 else x


class ChainCx:
    """basis[k] = list of oriented simplices; D[k]: C_k -> C_{k-1} (dense mod p) and sparse."""

    def __init__(self, basis, faces_fn):
        self.basis = basis
        self.idx = {k: {s: i for i, s in enumerate(b)} for k, b in basis.items()}
        self.top = max(basis)
        self.sparse = {}
        for k in range(1, self.top + 1):
            ent = {}
            for j, s in enumerate(basis[k]):
                for (f, sg) in faces_fn(s):
                    if f in self.idx[k - 1]:
                        ent[(self.idx[k - 1][f], j)] = ent.get((self.idx[k - 1][f], j), 0) + sg
            self.sparse[k] = ent

    def n(self, k):
        return len(self.basis.get(k, []))

    def dense(self, k):
        if k < 1 or k > self.top:
            return np.zeros((self.n(k - 1) if k >= 1 else 0, self.n(k)), dtype=np.int64)
        M = np.zeros((self.n(k - 1), self.n(k)), dtype=np.int64)
        for (r, c), v in self.sparse[k].items():
            M[r, c] = v % P
        return M

    def ranks(self):
        rz, rf = {}, {}
        torsion_flag = {}
        for k in range(1, self.top + 1):
            rz[k], torsion_flag[k] = rank_Z(self.sparse[k], self.n(k - 1), self.n(k))
            cols = defaultdict(set)
            for (r, c), v in self.sparse[k].items():
                if v % 2:
                    cols[c].add(r)
            rf[k] = rank_f2([cols[c] for c in range(self.n(k))], self.n(k - 1))
        bz = [self.n(k) - rz.get(k, 0) - rz.get(k + 1, 0) for k in range(self.top + 1)]
        bf = [self.n(k) - rf.get(k, 0) - rf.get(k + 1, 0) for k in range(self.top + 1)]
        tors = {k: v for k, v in torsion_flag.items() if v}
        return bz, bf, tors

    def prepare(self, k):
        Dk = self.dense(k) if k >= 1 else np.zeros((0, self.n(0)), dtype=np.int64)
        Z = nullspace(Dk, self.n(k)) if self.n(k) else np.zeros((0, 0), dtype=np.int64)
        B = self.dense(k + 1) if k + 1 <= self.top else np.zeros((self.n(k), 0), dtype=np.int64)
        nb = B.shape[1]
        R, piv = rref(np.concatenate([B, Z], axis=1))
        Bc = [c for c in piv if c < nb]
        Hc = [c - nb for c in piv if c >= nb]
        W = np.concatenate([B[:, Bc], Z[:, Hc]], axis=1)
        return W, len(Bc), Z[:, Hc]

    def trace(self, k, prep, act):
        """act: function simplex -> (simplex, sign).  Returns tr(g | H_k) as signed int."""
        W, nb, H = prep
        h = H.shape[1]
        if h == 0:
            return 0
        n = self.n(k)
        GH = np.zeros_like(H)
        for i, s in enumerate(self.basis[k]):
            t, sg = act(s)
            GH[self.idx[k][t]] = (GH[self.idx[k][t]] + sg * H[i]) % P
        R, piv = rref(np.concatenate([W, GH], axis=1))
        w = W.shape[1]
        assert piv[:w] == list(range(w)) and (len(piv) == w), "g(H) not in span Z"
        X = R[:w, w:]
        return signed(sum(int(X[nb + j, j]) for j in range(h)))


# ---------------------------------------------------------------- K = boundary of beta^4 (simplicial)
VERTS = [(i, s) for i in range(4) for s in (1, -1)]
VI = {v: n for n, v in enumerate(VERTS)}
def vpt(v):
    p = [0, 0, 0, 0]
    p[v[0]] = 2 * v[1]
    return tuple(p)


KS = defaultdict(list)
for k in range(1, 5):
    for axes in itertools.combinations(range(4), k):
        for sg in itertools.product((1, -1), repeat=k):
            KS[k - 1].append(tuple(sorted(VI[(a, s)] for a, s in zip(axes, sg))))
KS = dict(KS)


def simp_faces(s):
    return [(s[:i] + s[i + 1:], (-1) ** i) for i in range(len(s))] if len(s) > 1 else []


def act_pt(M, p):
    return tuple(int(x) for x in M @ np.array(p))


PT2V = {vpt(v): VI[v] for v in VERTS}


def simp_act(M):
    def f(s):
        img = [PT2V[act_pt(M, vpt(VERTS[i]))] for i in s]
        order = sorted(range(len(img)), key=lambda j: img[j])
        return tuple(sorted(img)), perm_sign(order)
    return f


Kcx = ChainCx(KS, simp_faces)

# ---------------------------------------------------------------- slice K by H0 into a polyhedral complex
def affdim(pts):
    pts = [np.array(p) for p in pts]
    if len(pts) == 1:
        return 0
    return int(np.linalg.matrix_rank(np.array([p - pts[0] for p in pts[1:]])))


cells = set()
for k, ss in KS.items():
    for s in ss:
        pts = [vpt(VERTS[i]) for i in s]
        pos = [p for p in pts if sum(p) > 0]
        neg = [p for p in pts if sum(p) < 0]
        cross = [tuple((a + b) // 2 for a, b in zip(p, q)) for p in pos for q in neg]
        for part in (pos + cross, neg + cross, cross):
            if part:
                cells.add(frozenset(part))
cells = list(cells)
CD = {c: affdim(list(c)) for c in cells}


def side(c):
    s = {np.sign(sum(p)) for p in c}
    if s == {0}:
        return 0
    return 1 if 1 in s else -1  # closed half containing c (a cell never has both +,-)


for c in cells:
    s = {np.sign(sum(p)) for p in c}
    assert not (1 in s and -1 in s)

# order complex
below = {c: [d for d in cells if d < c] for c in cells}
chains = defaultdict(list)
chains_end_map = {}
for c in sorted(cells, key=lambda x: CD[x]):
    chains_end = [(c,)]
    for d in below[c]:
        for ch in chains_end_map[d]:
            chains_end.append(ch + (c,))
    chains_end_map[c] = chains_end
    for ch in chains_end:
        chains[len(ch) - 1].append(ch)
# the loop above uses chains_end_map[d] for d of lower dim, already filled since sorted by dim


def sd_faces(s):
    return simp_faces(s)


def sd_cx(pred_cell, rel_pred=None):
    """sd subcomplex on cells satisfying pred_cell; if rel_pred, quotient by chains all in rel_pred."""
    basis = {}
    for k, chs in chains.items():
        b = [ch for ch in chs if all(pred_cell(c) for c in ch)]
        if rel_pred is not None:
            b = [ch for ch in b if not all(rel_pred(c) for c in ch)]
        if b:
            basis[k] = b
    top = max(basis)
    for k in range(top + 1):
        basis.setdefault(k, [])
    return ChainCx(basis, sd_faces)


def sd_act(M):
    def f(ch):
        return tuple(frozenset(act_pt(M, p) for p in c) for c in ch), 1
    return f


ALL = lambda c: True
isSig = lambda c: side(c) == 0
notSig = lambda c: side(c) != 0
isPos = lambda c: side(c) >= 0
isNeg = lambda c: side(c) <= 0

sdK = sd_cx(ALL)
SIG = sd_cx(isSig)
KP = sd_cx(isPos)
KN = sd_cx(isNeg)
A = sd_cx(notSig)
KA = sd_cx(ALL, notSig)  # relative chains C(K)/C(A)

# ---------------------------------------------------------------- section 0: complexes
say("=" * 78)
say("§1  RESULT TABLE (by O_h conjugacy class = (cycle type of pi, eps))  -- see §2 for checks")
say("=" * 78)

sig_cells = [c for c in cells if side(c) == 0]
fv = defaultdict(int)
for c in sig_cells:
    fv[CD[c]] += 1
poly = defaultdict(int)
for c in sig_cells:
    if CD[c] == 2:
        poly[len(c)] += 1
sig_vertices = sorted(tuple(sorted(c))[0] for c in sig_cells if CD[c] == 0)
cellsK = defaultdict(int)
for c in cells:
    cellsK[(side(c), CD[c])] += 1

rk = {}
for name, cx in [("K=d beta4 (simplicial)", Kcx), ("sd(K sliced)", sdK), ("Sigma", SIG),
                 ("K_+", KP), ("K_-", KN), ("A ~ K - Sigma", A), ("(K, A)", KA)]:
    bz, bf, tors = cx.ranks()
    rk[name] = (bz, bf, tors)

# ---------------------------------------------------------------- per element
prepK = {k: Kcx.prepare(k) for k in (0, 3)}
prepKA = {k: KA.prepare(k) for k in range(4)}
prepS = {k: SIG.prepare(k) for k in (0, 2)}


def components(cx):
    """connected components of 0-skeleton of cx, as frozensets of sd-vertices (cells)."""
    par = {}
    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for (v,) in cx.basis[0]:
        par[v] = v
    for (a, b) in cx.basis[1]:
        ra, rb = fd(a), fd(b)
        if ra != rb:
            par[ra] = rb
    comp = defaultdict(set)
    for v in par:
        comp[fd(v)].add(v)
    return [frozenset(s) for s in comp.values()]


Acomps = components(A)
posHalf = frozenset(c for c in cells if side(c) == 1)
negHalf = frozenset(c for c in cells if side(c) == -1)


def fixed_chi_sdK(M):
    """chi of the subcomplex of sd(K_simplicial) spanned by g-invariant faces of K."""
    inv = []
    for k, ss in KS.items():
        for s in ss:
            img = tuple(sorted(PT2V[act_pt(M, vpt(VERTS[i]))] for i in s))
            if img == s:
                inv.append(s)
    invset = set(inv)
    # chains of invariant faces
    by = sorted(inv, key=len)
    cnt = defaultdict(int)
    endc = {}
    for s in by:
        e = [1]  # list of lengths of chains ending at s, stored as counts per length
        lens = defaultdict(int)
        lens[1] += 1
        for t in by:
            if len(t) < len(s) and set(t) < set(s):
                for L, n in endc[t].items():
                    lens[L + 1] += n
        endc[s] = lens
        for L, n in lens.items():
            cnt[L - 1] += n
    return sum((-1) ** k * n for k, n in cnt.items())


def fixed_chi_sdSigma(M):
    inv = [c for c in sig_cells if frozenset(act_pt(M, p) for p in c) == c]
    cnt = 0
    endc = {}
    for c in sorted(inv, key=lambda x: CD[x]):
        lens = defaultdict(int)
        lens[1] += 1
        for d in inv:
            if d < c:
                for L, n in endc[d].items():
                    lens[L + 1] += n
        endc[c] = lens
        cnt += sum((-1) ** (L - 1) * n for L, n in lens.items())
    return cnt


def hopf_L(cx, act, tops):
    L = 0
    for k in range(tops + 1):
        tr = 0
        for s in cx.basis[k]:
            t, sg = act(s)
            if t == s:
                tr += sg
        L += (-1) ** k * tr
    return L


rows = []
for e in G:
    rec = dict(e)
    for tag, M in (("e", e["rho_e"]), ("p", e["rho_p"])):
        a_s = simp_act(M)
        a_sd = sd_act(M)
        imgpos = frozenset(frozenset(act_pt(M, p) for p in c) for c in posHalf)
        rec[tag + "swap"] = (imgpos == negHalf)
        assert imgpos in (posHalf, negHalf)
        # H~_0(A): permutation character on components minus 1
        cimg = [frozenset(frozenset(act_pt(M, p) for p in c) for c in comp) for comp in Acomps]
        rec[tag + "H0A"] = sum(1 for i, ci in enumerate(cimg) if ci == Acomps[i]) - 1
        rec[tag + "H0K"] = Kcx.trace(0, prepK[0], a_s)
        rec[tag + "H3K"] = Kcx.trace(3, prepK[3], a_s)
        for k in range(4):
            rec[tag + "H%dKA" % k] = KA.trace(k, prepKA[k], a_sd) if prepKA[k][2].shape[1] else 0
        rec[tag + "H0S"] = SIG.trace(0, prepS[0], a_sd)
        rec[tag + "H2S"] = SIG.trace(2, prepS[2], a_sd)
        rec[tag + "Lhopf"] = hopf_L(Kcx, a_s, 3)
        rec[tag + "Lsd"] = hopf_L(sdK, a_sd, 3)
        rec[tag + "LS"] = hopf_L(SIG, a_sd, 2)
        rec[tag + "chiFix"] = fixed_chi_sdK(M)
        rec[tag + "chiFixS"] = fixed_chi_sdSigma(M)
        d = 4 - int(np.linalg.matrix_rank(M - np.eye(4, dtype=int)))
        rec[tag + "dfix"] = d
        rec[tag + "chiS"] = (1 + (-1) ** (d - 1)) if d > 0 else 0
    rows.append(rec)

# group by conjugacy class
cls = defaultdict(list)
for r in rows:
    cls[(r["ct"], r["eps"])].append(r)

hdr = ("class(ct,eps)", "|C|", "det3", "eps", "sgn", "H0K", "swap", "H~0A", "H1KA", "H3KA",
       "H3K", "Lhopf", "Lsd", "dFix", "chiFix", "chiS^{d-1}", "H0S", "H2S", "L_S", "chiFixS")
say(" | ".join(hdr))
order = sorted(cls, key=lambda k: (-k[1], k[0]))
for key in order:
    rs = cls[key]
    def u(f):
        vals = sorted({r[f] for r in rs}, key=str)
        return "/".join(str(int(v) if isinstance(v, (bool, np.bool_)) else v) for v in vals)
    say(" | ".join([str(key), str(len(rs)), u("det3"), u("eps"), u("sgn"), u("eH0K"), u("eswap"),
                    u("eH0A"), u("eH1KA"), u("eH3KA"), u("eH3K"), u("eLhopf"), u("eLsd"),
                    u("edfix"), u("echiFix"), u("echiS"), u("eH0S"), u("eH2S"), u("eLS"),
                    u("echiFixS")]))

say("")
say("Four sign-types (det3, eps, sgn pi), 12 elements each:")
say(" | ".join(["(det3,eps,sgn)", "n", "H0(K)", "swap K+<->K-", "H1(K,A)", "H3(K)", "L(g)",
                "chi(Fix) values", "dim Fix values", "H2(Sigma)"]))
types = defaultdict(list)
for r in rows:
    types[(r["det3"], r["eps"], r["sgn"])].append(r)
for key in sorted(types, reverse=True):
    rs = types[key]
    def u(f):
        return "/".join(str(int(v)) for v in sorted({int(r[f]) for r in rs}))
    say(" | ".join([str(key), str(len(rs)), u("eH0K"), u("eswap"), u("eH1KA"), u("eH3K"),
                    u("eLhopf"), u("echiFix"), u("edfix"), u("eH2S")]))

say("")
say("=" * 78)
say("§2  COMPLEXES, RANKS (Z unit-pivot elim | F2 bitmask), PRE-REGISTERED VERDICTS")
say("=" * 78)
for name, (bz, bf, tors) in rk.items():
    say(f"{name:26s} b_Z={bz}  b_F2={bf}  nonunit-leftover={tors or 'none'}")
say("f-vector of K simplicial:", [len(KS[k]) for k in range(4)])
say("sliced cells by (side, dim):", dict(sorted(cellsK.items())))
say("sd(K sliced) simplices per dim:", [sdK.n(k) for k in range(4)])
say("Sigma f-vector:", dict(fv), " 2-cells by #vertices:", dict(poly))
say("Sigma vertices (x2 scale) =", sig_vertices, " (= root system A3, e_i - e_j)")
sigT = sorted(tuple(int(x) for x in Tmat @ np.array(v)) for v in sig_vertices)
say("T(Sigma vertices) in R^3:", sigT)
say("A components:", len(Acomps))


def verdict(name, ok):
    say(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


E = lambda f, g: all(f(r) for r in rows)
verdict("P1  b0(K)=1 and tr H0(K)=1 for 48/48", rk["K=d beta4 (simplicial)"][0][0] == 1 and E(lambda r: r["eH0K"] == 1, 0))
n_sw = sum(1 for r in rows if r["eswap"] == (r["eps"] == -1))
verdict(f"P2a swap <=> eps=-1 : {n_sw}/48", n_sw == 48)
verdict("P2b tr H~0(A) = eps and tr H1(K,A) = eps, 48/48",
        E(lambda r: r["eH0A"] == r["eps"] and r["eH1KA"] == r["eps"], 0))
verdict("P2c Sigma = cuboctahedron (12,24,14; 8 tri + 6 sq), b(Sigma)=(1,0,1)",
        fv[0] == 12 and fv[1] == 24 and fv[2] == 14 and poly[3] == 8 and poly[4] == 6
        and rk["Sigma"][0] == [1, 0, 1])
verdict("P2d (K,A) relative Betti = (0,1,0,1)", rk["(K, A)"][0] == [0, 1, 0, 1])
verdict("P2e H3(K,A) char = sgn pi (not eps), 48/48", E(lambda r: r["eH3KA"] == r["sgn"], 0))
nd = sum(1 for r in rows if r["eH3KA"] == r["eps"])
say(f"      H3(K,A) == eps on {nd}/48  (the instruction's candidate reading)")
verdict("P2f halves K_+, K_- acyclic (b=(1,0,0,0))", rk["K_+"][0] == [1, 0, 0, 0] and rk["K_-"][0] == [1, 0, 0, 0])
verdict("P3a deg H3(K) = sgn pi, 48/48", E(lambda r: r["eH3K"] == r["sgn"], 0))
nd3 = sum(1 for r in rows if r["eH3K"] == r["det3"])
say(f"      deg H3(K) == det3 on {nd3}/48")
verdict("P3b L(g) Hopf (K and sd) = 1 - sgn pi, 48/48",
        E(lambda r: r["eLhopf"] == 1 - r["sgn"] and r["eLsd"] == 1 - r["sgn"], 0))
verdict("P3c chi(Fix) combinatorial = L(g) = chi(S^{d-1}), 48/48",
        E(lambda r: r["echiFix"] == r["eLhopf"] == r["echiS"], 0))
verdict("X1  tr H0(Sigma)=1, tr H2(Sigma)=det3, 48/48",
        E(lambda r: r["eH0S"] == 1 and r["eH2S"] == r["det3"], 0))
verdict("X2  L_Sigma = 1 + det3 = chi(Fix on Sigma), 48/48",
        E(lambda r: r["eLS"] == 1 + r["det3"] == r["echiFixS"], 0))
verdict("X3  Thom: tr H3(K) = tr H1(K,A) * tr H2(Sigma), 48/48",
        E(lambda r: r["eH3K"] == r["eH1KA"] * r["eH2S"], 0))

say("")
say("FALSIFICATION ARM (unsigned rho_pi):")
n_swp = sum(1 for r in rows if r["pswap"])
n_agree = sum(1 for r in rows if r["pswap"] == (r["eps"] == -1))
say(f"   swaps: {n_swp}/48 ; swap<->eps agreement {n_agree}/48 (expected 0, 24)")
say("   H1(K,A) chars:", sorted({r['pH1KA'] for r in rows}),
    " H3(K)=sgn:", all(r["pH3K"] == r["sgn"] for r in rows),
    " H2(Sigma)=sgn:", all(r["pH2S"] == r["sgn"] for r in rows))
verdict("ARM matches pre-registered expectation",
        n_swp == 0 and n_agree == 24 and all(r["pH1KA"] == 1 for r in rows)
        and all(r["pH3K"] == r["sgn"] and r["pH2S"] == r["sgn"] for r in rows))
verdict("ARM is live (swap<->eps NOT 48/48 under rho_pi)", n_agree != 48)

say("")
say("CENTRE CHECK: g = -I_3")
c = [r for r in rows if np.array_equal(r["g"], -np.eye(3, dtype=int))][0]
say(f"   rho_eps(-I) = -I_4: {np.array_equal(c['rho_e'], -np.eye(4, dtype=int))}")
say(f"   values at centre: trivial=+1, eps={c['eps']}, det3={c['det3']}, sgn pi={c['sgn']}")
say(f"   homological carrier (degree k): H0(K)->{c['eH0K']}, H1(K,A)->{c['eH1KA']}, "
    f"H2(Sigma)->{c['eH2S']}, H3(K)->{c['eH3K']}")
verdict("centre value = (+,-,-,+) on (1, eps, det3, sgn): does not separate 1 from sgn pi",
        (c["eps"], c["det3"], c["sgn"]) == (-1, -1, 1))
refl = [r for r in rows if r["eps"] == 1 and r["sgn"] == -1][0]
say(f"   second bit needed: a T_d reflection (eps=+1, pi transposition) has sgn={refl['sgn']}, "
    f"trivial=+1 -> (centre, T_d-reflection) = 2 bits = Hom(O_h, +-1) = (Z/2)^2")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
