"""S1 independent recomputation, C10-C12, C14, C15, N1 (face algebra). Written before opening the audited scripts.
Faces rebuilt from the definition (bc + two parity tetrahedra, all 3-subsets), not imported."""
import itertools
import numpy as np
import sympy as sp
from sympy import Rational as R, Matrix, eye, zeros, I, sqrt, symbols

OUT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

# ---------- faces ----------
BC = ('bc', 0, 0, 0)
def ref_faces():
    even, odd = [], []
    for d in itertools.product((0, 1), repeat=3):
        (even if sum(d) % 2 == 0 else odd).append(('c',) + d)
    faces = []
    for tet in (even, odd):
        for combo in itertools.combinations([BC] + tet, 3):
            faces.append(frozenset(combo))
    return faces
F0 = ref_faces()
def shift(face, sh):
    return frozenset((v[0], v[1] + sh[0], v[2] + sh[1], v[3] + sh[2]) for v in face)
def adj(fa, fb):
    return np.array([[1 if len(a & b) == 2 else 0 for b in fb] for a in fa], dtype=np.int64)
SH = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
Tn = [adj(F0, [shift(f, sh) for f in F0]) for sh in SH]
T0n = adj(F0, F0)
assert np.all(np.diag(T0n) == 0) and np.all(T0n == T0n.T)
bc_idx = [i for i, f in enumerate(F0) if BC in f]
co_idx = [i for i, f in enumerate(F0) if BC not in f]
log("faces:", len(F0), " bc-faces:", len(bc_idx), " pure-corner faces:", len(co_idx))
log("nnz(T_i):", [int(np.count_nonzero(t)) for t in Tn], " nnz(T0):", int(np.count_nonzero(T0n)), " row sums T0:", sorted(set(T0n.sum(1).tolist())))
# does T_i touch bc-faces at all?
log("T_i support rows/cols restricted to pure-corner faces only:",
    all(np.count_nonzero(t[bc_idx, :]) == 0 and np.count_nonzero(t[:, bc_idx]) == 0 for t in Tn))

T = [Matrix(t.tolist()) for t in Tn]
T0 = Matrix(T0n.tolist())

# ---------- C10 ----------
log("== C10 ==")
z = symbols("z")
for a in range(3):
    id1 = (T[a] * T[a]) == zeros(20, 20)
    id2 = (T[a] * T[a].T * T[a]) == 9 * T[a]
    Dz = (T[a] * z + T[a].T / z) / 3
    d3 = (Dz ** 3 - Dz).applyfunc(sp.expand)
    trD2 = sp.expand((Dz * Dz).trace())
    rk = (T[a] + T[a].T).rank()
    cp = sp.factor((T[a] + T[a].T).charpoly().as_expr())
    log(f"axis {'xyz'[a]}: T^2=0 {id1}; T T^T T = 9T {id2}; D(z)^3-D(z)==0 (Laurent in z=e^ik) {d3 == zeros(20,20)}; tr D^2 = {trD2}; rank(T+T^T)={rk}")
    log(f"   charpoly(3*D(k=0)) = {cp}")
from scipy.linalg import expm
rng = np.random.default_rng(7)
worst = 0
for _ in range(20):
    a = rng.integers(3); k = rng.uniform(-np.pi, np.pi); th = rng.uniform(-5, 5)
    Dn = (Tn[a] * np.exp(1j * k) + Tn[a].T * np.exp(-1j * k)) / 3
    lhs = expm(-1j * th * Dn)
    rhs = np.eye(20) + (np.cos(th) - 1) * Dn @ Dn - 1j * np.sin(th) * Dn
    worst = max(worst, np.abs(lhs - rhs).max())
    ev = np.linalg.eigvalsh(Dn)
    assert np.allclose(sorted(np.round(ev, 9)), [-1, -1] + [0] * 16 + [1, 1])
log("exp(-i th D) = I + (cos th -1)D^2 - i sin th D ; max dev over 20 random (a,k,th):", f"{worst:.2e}", "; spectrum {0x16,+1x2,-1x2} at all 20 random k: True")

# ---------- C11 / N2 ----------
log("== C11 / N2 ==")
Psum9 = sum((T[a].T * T[a] for a in range(3)), zeros(20, 20))
lam = symbols("lam")
log("charpoly(9*(P'x+P'y+P'z)) =", sp.factor(Psum9.charpoly(lam).as_expr()))
for a in range(3):
    Pa = T[a].T * T[a] / 9
    log(f"  P'_{'xyz'[a]}: idempotent {Pa*Pa == Pa}, rank {Pa.rank()}")
Pq = [T[a].T * T[a] / 9 for a in range(3)]
log("  pairwise products P'_a P'_b zero? ", [(Pq[a] * Pq[b]) == zeros(20, 20) for a, b in ((0, 1), (0, 2), (1, 2))],
    " commute? ", [(Pq[a] * Pq[b]) == (Pq[b] * Pq[a]) for a, b in ((0, 1), (0, 2), (1, 2))])
# model "three of four tetrahedral lines (x) R^2": unit vectors d_i with d_i.d_j=-1/3 ; sum of 3 rank-1 projectors has spectrum 4/3,4/3,1/3 -> x2
dd = [Matrix(v) / sqrt(3) for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1))]
Mtet = sum((d * d.T for d in dd), zeros(3, 3))
log("  reference model: three tetrahedral-line projectors, spectrum:", Mtet.eigenvals(), "(each x2 after (x)R^2)")
# Gram-type invariant: tr(P'_a P'_b)
log("  tr(P'_a P'_b), a!=b:", [(Pq[a] * Pq[b]).trace() for a, b in ((0, 1), (0, 2), (1, 2))], " (tetrahedral-lines(x)R^2 model would give 2*(1/9)=2/9)")
# also the other-side projectors T T^T/9
Qsum9 = sum((T[a] * T[a].T for a in range(3)), zeros(20, 20))
log("  charpoly(9*sum T_a T_a^T) =", sp.factor(Qsum9.charpoly(lam).as_expr()))

# ---------- C12 ----------
log("== C12 ==")
H0 = T0 + sum((T[a] + T[a].T for a in range(3)), zeros(20, 20))
log("charpoly(H(0)) =", sp.factor(H0.charpoly(lam).as_expr()))
# Z: commutant of the seven generators
gens = [Tn[a] for a in range(3)] + [Tn[a].T for a in range(3)] + [T0n]
rows = []
I20 = np.eye(20)
for G in gens:
    rows.append(np.kron(G, I20) - np.kron(I20, G.T))   # vec(GX - XG), row-major vec
Abig = np.vstack(rows)
sv = np.linalg.svd(Abig, compute_uv=False)
log("commutant: smallest singular values of the 2800x400 system:", np.round(sv[-4:], 8).tolist())
_, _, Vt = np.linalg.svd(Abig)
null = Vt[-2:]
# traceless part
Xs = [v.reshape(20, 20) for v in null]
trs = [np.trace(X) for X in Xs]
Zt = trs[1] * Xs[0] - trs[0] * Xs[1]
Zt = Zt / np.sqrt(np.trace(Zt @ Zt) / 20)
Zr = Matrix(20, 20, lambda i, j: sp.nsimplify(round(float(Zt[i, j]), 10), rational=True))
log("Z entries (distinct):", sorted(set(Zr)), " Z^2==I:", Zr * Zr == eye(20), " trace:", Zr.trace())
log("Z commutes with all 7 generators (exact):", all(Zr * Matrix(G.tolist()) == Matrix(G.tolist()) * Zr for G in gens))
# exact upper bound on commutant dimension via rank mod p
def rank_mod_p(A, p=1000003):
    A = (A % p).astype(np.int64).copy()
    r = 0
    nr, nc = A.shape
    for c in range(nc):
        piv = None
        for i in range(r, nr):
            if A[i, c] % p:
                piv = i; break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        nzr = np.nonzero(A[:, c])[0]
        for i in nzr:
            if i != r:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        r += 1
    return r
rk = rank_mod_p(Abig.astype(np.int64))
log("rank mod 1000003 of commutant system:", rk, "=> nullity over Q <=", 400 - rk, "(and >=2 since I, Z exhibited)")

# quintet
N = Matrix.hstack(*(H0 + eye(20)).nullspace())
log("dim ker(H0+1) =", N.shape[1])
G_ = (N.T * N).inv()
def red(Mfull):
    return (G_ * N.T * Mfull * N)
ux, uy, uz = symbols("ux uy uz", real=True)
Kfull = [I * (T[a] - T[a].T) for a in range(3)]
Kr = [red(Kfull[a]).applyfunc(sp.nsimplify) for a in range(3)]
Ku = ux * Kr[0] + uy * Kr[1] + uz * Kr[2]
cpK = sp.factor(sp.expand((Ku - lam * eye(5)).det()))
target = -lam * (lam ** 4 - R(2, 3) * (ux ** 2 + uy ** 2 + uz ** 2) * lam ** 2 + R(1, 3) * (ux ** 2 * uy ** 2 + uy ** 2 * uz ** 2 + uz ** 2 * ux ** 2))
log("charpoly K(u) on quintet =", cpK)
log("  == -lam*(lam^4 - tr(C)lam^2 + det(C)), C = compression of diag(u^2) to (111)-perp [tr=2/3 sum u^2, det=1/3 e2(u^2)]:", sp.expand(cpK - target) == 0)
# check the compression formula itself
E2 = Matrix([[1, -1, 0], [1, 1, -2]])
E2 = Matrix([E2.row(0) / sqrt(2), E2.row(1) / sqrt(6)])
Cc = (E2 * sp.diag(ux ** 2, uy ** 2, uz ** 2) * E2.T).applyfunc(sp.expand)
log("  compression C: trace", sp.factor(Cc.trace()), " det", sp.factor(sp.expand(Cc.det())))
# anticommutant
xs = sp.symbols("m0:25")
Mx = Matrix(5, 5, xs)
eqs = []
for a in range(3):
    Ar = (Kr[a] / I).applyfunc(sp.nsimplify)
    eqs += list((Mx * Ar + Ar * Mx))
Asys = Matrix([[sp.diff(e, x) for x in xs] for e in eqs])
ns = Asys.nullspace()
log("dim{M 5x5 : {M,K(e_i)}=0 for i=x,y,z} =", len(ns))
if ns:
    M1 = Matrix(5, 5, list(ns[0]))
    log("   charpoly of the anticommuting M:", sp.factor(M1.charpoly(lam).as_expr()), " rank", M1.rank())
ZN = Zr * N
log("Z on quintet: Z N == +N:", ZN == N, " Z N == -N:", ZN == -N, "(sign of Z as produced by SVD; fixed in C14 below)")
# k=(pi,pi,pi)
Hpi = T0 - sum((T[a] + T[a].T for a in range(3)), zeros(20, 20))
log("charpoly(H(pi,pi,pi)) =", sp.factor(Hpi.charpoly(lam).as_expr()))
for E in sorted(set(sp.roots(Hpi.charpoly(lam).as_expr(), lam).keys()), key=lambda e: sp.N(e)):
    mult = sp.roots(Hpi.charpoly(lam).as_expr(), lam)[E]
    if mult >= 5 and E.is_rational:
        Np = Matrix.hstack(*(Hpi - E * eye(20)).nullspace())
        log(f"   H(pi) level E={E} mult {mult}: Z = +1 on it: {Zr*Np == Np}; Z = -1 on it: {Zr*Np == -Np}")
# all 8 TRIM points: per Z-block spectra (numeric)
Zn = np.array(Zr.tolist(), dtype=float)
for kk in itertools.product((0, 1), repeat=3):
    Hk = T0n + sum(((-1) ** kk[a]) * (Tn[a] + Tn[a].T) for a in range(3))
    w, v = np.linalg.eigh(Hk.astype(float))
    zexp = np.round(np.einsum('ij,ij->j', v, Zn @ v), 6)
    # degenerate levels may mix Z; use block projection instead
    out = {}
    for sgn in (1, -1):
        Pz = (np.eye(20) + sgn * Zn) / 2
        ww = np.linalg.eigvalsh(Pz @ Hk @ Pz + 100 * (np.eye(20) - Pz))
        ww = np.round(ww[ww < 50], 5)
        vals, cnts = np.unique(ww, return_counts=True)
        out[sgn] = [(float(a), int(c)) for a, c in zip(vals, cnts)]
    log(f"   k=pi*{kk}: Z(svd-sign)=+1 block {out[1]} | -1 block {out[-1]}")

# ---------- C14 ----------
log("== C14 ==")
def label(f):
    cs = [v for v in f if v[0] == 'c']
    assert len(cs) == 2
    p = sum(cs[0][1:]) % 2
    assert p == sum(cs[1][1:]) % 2
    same = [a for a in range(3) if cs[0][1 + a] == cs[1][1 + a]]
    assert len(same) == 1
    a = same[0]
    return (p, a, cs[0][1 + a])
lab = {i: label(F0[i]) for i in bc_idx}
inv = {v: k for k, v in lab.items()}
assert len(inv) == 12
Sw = zeros(20, 20)
for i in bc_idx:
    p, a, s = lab[i]
    Sw[inv[(1 - p, a, s)], i] = 1
Zbb = Zr.extract(bc_idx, bc_idx); Swbb = Sw.extract(bc_idx, bc_idx)
Zbc = Zr.extract(bc_idx, co_idx); Zcc = Zr.extract(co_idx, co_idx)
log("Z[bc,corner] == 0:", Zbc == zeros(12, 8), "; Z[bc,bc] == +swap_p:", Zbb == Swbb, "; == -swap_p:", Zbb == -Swbb)
sgnZ = -1 if Zbb == Swbb else 1
Z = sgnZ * Zr      # C14 convention: Z = -(swap p) on bc-faces
log("Z (C14 sign) on pure-corner faces: entries", sorted(set(Z.extract(co_idx, co_idx))), "; is it a signed permutation:", all(sum(abs(e) for e in Z.extract(co_idx, co_idx).row(i)) == 1 for i in range(8)))
# describe Z on corner faces: face = tetra p minus one corner c -> label by omitted corner
def clabel(f):
    cs = sorted(v[1:] for v in f)
    p = sum(cs[0]) % 2
    omitted = [d for d in itertools.product((0, 1), repeat=3) if sum(d) % 2 == p and d not in cs][0]
    return p, omitted
desc = []
for j in co_idx:
    i = [i for i in co_idx if Z[i, j] != 0][0]
    desc.append((clabel(F0[j]), '->', int(Z[i, j]), clabel(F0[i])))
log("   Z on corner faces (p, omitted corner) -> sign (p', omitted'):")
for d in desc:
    log("     ", d)
log("quintet in Z(C14) = -1:", Z * N == -N, " ; = +1:", Z * N == N)
log("quintet supported on bc-faces only:", N.extract(co_idx, list(range(5))) == zeros(8, 5), "; p-symmetric (swap N == N):", (Sw * N).extract(bc_idx, list(range(5))) == N.extract(bc_idx, list(range(5))),
    "; orthogonal to constant:", (Matrix([1] * 20).T * N) == zeros(1, 5))
def vec(fn):
    v = zeros(20, 1)
    for i in bc_idx:
        v[i] = fn(*lab[i])
    return v
V3 = [vec(lambda p, a, s, a0=a0: (R(1, 2) if s == 1 else -R(1, 2)) if a == a0 else 0) for a0 in range(3)]
G3 = [vec(lambda p, a, s, a0=a0: R(1, 2) if a == a0 else 0) for a0 in range(3)]
E2r = [[1, -1, 0], [1, 1, -2]]
V2 = [sum((E2r[j][a] * G3[a] for a in range(3)), zeros(20, 1)) / sqrt(sum(e * e for e in E2r[j])) for j in range(2)]
log("'3' vectors are E=-1 eigenvectors:", all(H0 * v == -v for v in V3), "; '2' vectors:", all((H0 * v + v).applyfunc(sp.simplify) == zeros(20, 1) for v in V2),
    "; norms:", [sp.simplify((v.T * v)[0]) for v in V3 + V2])
Kfu = ux * Kfull[0] + uy * Kfull[1] + uz * Kfull[2]
blk23 = Matrix(2, 3, lambda j, a: sp.simplify((V2[j].T * Kfu * V3[a])[0]))
blk33 = Matrix(3, 3, lambda j, a: sp.simplify((V3[j].T * Kfu * V3[a])[0]))
blk22 = Matrix(2, 2, lambda j, a: sp.simplify((V2[j].T * Kfu * V2[a])[0]))
log("K(u) 2x3 block <2|K|3> =", blk23.tolist())
PEdiag = (E2 * sp.diag(ux, uy, uz))
ratio = None
for j in range(2):
    for a in range(3):
        if PEdiag[j, a] != 0:
            ratio = sp.simplify(blk23[j, a] / PEdiag[j, a]); break
    if ratio is not None:
        break
log("   = c * E2*diag(u) with c =", ratio, ":", (blk23 - ratio * PEdiag).applyfunc(sp.simplify) == zeros(2, 3), "; |c| =", sp.Abs(ratio))
log("   3-3 block zero:", blk33 == zeros(3, 3), "; 2-2 block zero:", blk22 == zeros(2, 2))
# anticommuting M in this basis: should be diag(+1,+1,-1,-1,-1) up to scale?
Bas = Matrix.hstack(*(V2 + V3))
M_full_guess = sum((v * v.T for v in V2), zeros(20, 20)) - sum((v * v.T for v in V3), zeros(20, 20))
ac = all(((M_full_guess * Kfull[a] + Kfull[a] * M_full_guess)).applyfunc(sp.simplify).extract(list(range(20)), list(range(20))) is not None for a in range(3))
PQ = sum((v * v.T for v in V2 + V3), zeros(20, 20))
acz = all((PQ * (M_full_guess * PQ * Kfull[a] * PQ + PQ * Kfull[a] * PQ * M_full_guess) * PQ).applyfunc(sp.simplify) == zeros(20, 20) for a in range(3))
log("   grading (+1 on '2', -1 on '3') anticommutes with all P K(e_i) P:", acz)

# ---------- C15 ----------
log("== C15 ==")
Znum = np.array(Z.tolist(), dtype=float)
H0n = np.array(H0.tolist(), dtype=float)
fidx = {f: i for i, f in enumerate(F0)}
group = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3), dtype=int)
        for r in range(3):
            M[r, perm[r]] = sg[r]
        group.append(M)
def act_vertex(M, v):
    if v[0] == 'bc':
        return v
    x = np.array(v[1:]) * 2 - 1          # 2(x-1/2)
    y = (M @ x + 1) // 2
    return ('c', int(y[0]), int(y[1]), int(y[2]))
def rep(M):
    Rg = np.zeros((20, 20))
    for f, i in fidx.items():
        g = frozenset(act_vertex(M, v) for v in f)
        Rg[fidx[g], i] = 1
    return Rg
reps = [rep(M) for M in group]
log("all 48 commute with H(0):", all(np.allclose(Rg @ H0n, H0n @ Rg) for Rg in reps), "; with Z:", all(np.allclose(Rg @ Znum, Znum @ Rg) for Rg in reps),
    "; with T0:", all(np.allclose(Rg @ T0n, T0n @ Rg) for Rg in reps))
def oclass(M):
    det = int(round(np.linalg.det(M)))
    Rm = M * det
    tr = int(np.trace(Rm))
    if tr == 3: c = 'E'
    elif tr == 0: c = 'C3'
    elif tr == 1: c = 'C4'
    else:
        c = 'C2' if np.count_nonzero(Rm - np.diag(np.diag(Rm))) == 0 else "C2'"
    return c, det
Ochar = {'A1': {'E': 1, 'C3': 1, 'C2': 1, 'C4': 1, "C2'": 1},
         'A2': {'E': 1, 'C3': 1, 'C2': 1, 'C4': -1, "C2'": -1},
         'E':  {'E': 2, 'C3': -1, 'C2': 2, 'C4': 0, "C2'": 0},
         'T1': {'E': 3, 'C3': 0, 'C2': -1, 'C4': 1, "C2'": -1},
         'T2': {'E': 3, 'C3': 0, 'C2': -1, 'C4': -1, "C2'": 1}}
from collections import Counter
log("class sizes:", dict(Counter(oclass(M) for M in group)))
# sanity: vector rep must come out T1u
def decompose(chi):
    res = {}
    for nm, tab in Ochar.items():
        for par, pn in ((1, 'g'), (-1, 'u')):
            m = sum(chi[i] * tab[oclass(M)[0]] * (1 if oclass(M)[1] == 1 else par) for i, M in enumerate(group)) / 48
            if abs(m) > 1e-9:
                res[nm + pn] = round(float(m), 9)
    return res
log("sanity: vector rep decomposes as", decompose([np.trace(M) for M in group]), "; pseudoscalar det as", decompose([round(np.linalg.det(M)) for M in group]))
w, v = np.linalg.eigh(H0n)
levels = {}
for val, col in zip(w, v.T):
    levels.setdefault(round(val, 6), []).append(col)
for sgn in (-1, 1):
    Pz = (np.eye(20) + sgn * Znum) / 2
    for E, cols in sorted(levels.items()):
        Vv = np.array(cols).T
        PE = Vv @ Vv.T
        Pj = PE @ Pz
        dim = np.trace(Pj)
        if dim < 0.5:
            continue
        chi = [np.trace(Rg @ Pj) for Rg in reps]
        dec = decompose(chi)
        # support
        wt_corner = np.trace(Pj[np.ix_(co_idx, co_idx)]); wt_bc = np.trace(Pj[np.ix_(bc_idx, bc_idx)])
        log(f"  Z={sgn:+d}  E={E:+.6f}  dim={dim:.6f}  -> {dec}   weight on corner faces {wt_corner:.6f} / bc faces {wt_bc:.6f}")
# also whole-space decompositions
log("  20-dim total:", decompose([np.trace(Rg) for Rg in reps]))
log("  bc-face 12-dim:", decompose([np.trace(Rg[np.ix_(bc_idx, bc_idx)]) for Rg in reps]), " corner-face 8-dim:", decompose([np.trace(Rg[np.ix_(co_idx, co_idx)]) for Rg in reps]))

# ---------- N1 ----------
log("== N1 ==")
def Dk(a, k):
    return (Tn[a] * np.exp(1j * k) + Tn[a].T * np.exp(-1j * k)) / 3
def Wst(a, k, th):
    D = Dk(a, k)
    return np.eye(20) + (np.cos(th) - 1) * D @ D - 1j * np.sin(th) * D
def Ustep(k, th=np.pi / 2):
    return Wst(0, k[0], th) @ Wst(1, k[1], th) @ Wst(2, k[2], th)
def phases(U):
    return np.sort(np.angle(np.linalg.eigvals(U)))
def slopes_at_zero(th):
    U0 = Ustep((0, 0, 0), th)
    assert np.allclose(U0 @ U0.conj().T, np.eye(20))
    ev, vec_ = np.linalg.eig(U0)
    ph = np.angle(ev)
    groups = []
    for i, p in enumerate(ph):
        for g in groups:
            if abs(np.exp(1j * p) - np.exp(1j * ph[g[0]])) < 1e-7:
                g.append(i); break
        else:
            groups.append([i])
    res = []
    h = 1e-6
    for g in groups:
        Q, _ = np.linalg.qr(vec_[:, g])
        worst = 0
        Gs = []
        for a in range(3):
            e = np.zeros(3); e[a] = h
            dU = (Ustep(e, th) - Ustep(-e, th)) / (2 * h)
            G = Q.conj().T @ (-1j * U0.conj().T @ dU) @ Q
            Gs.append(G)
            worst = max(worst, np.abs(G).max())
        res.append((round(float(ph[g[0]]), 6), len(g), worst))
    return sorted(res)
res = slopes_at_zero(np.pi / 2)
log("theta=pi/2, k=0: (phase, degeneracy, max|P(-iU^dag dU/dk_a)P|):")
for r in res:
    log("    ", (r[0], r[1], f"{r[2]:.2e}"))
p0 = phases(Ustep((0, 0, 0)))
for kk in ((0.3, 0, 0), (0.3, 0.3, 0), (0.3, 0.3, 0.3), (1.0, 0.7, 0.2), (np.pi, np.pi, np.pi)):
    pk = phases(Ustep(kk))
    log(f"   k={tuple(round(float(x),3) for x in kk)}: max|phase(k)-phase(0)| (sorted) = {np.abs(pk-p0).max():.6f}")
for eps in (1e-2, 1e-3):
    pk = phases(Ustep((eps, 0.7 * eps, -0.4 * eps)))
    log(f"   finite-difference: |k|~{eps:g}: max phase shift = {np.abs(pk-p0).max():.3e}  (ratio to eps: {np.abs(pk-p0).max()/eps:.3e})")
for th in (0.3, 1.0, 2.0):
    r2 = slopes_at_zero(th)
    log(f"   [extra] theta={th}: levels (phase,deg,max slope-matrix entry):", [(a, b, f"{c:.2e}") for a, b, c in r2])

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
