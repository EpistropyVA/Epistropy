"""S1 independent recomputation: C13 (Clifford on R^8), C2 redo (proper ideal reduction), and extras
(Z on corner faces, triple invariant for N2, inversion-parity reading of N1). Written before opening audited scripts."""
import itertools
import numpy as np
import sympy as sp
from sympy import Rational as R, Matrix, eye, zeros, symbols, sqrt, I

OUT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

# ---------------- C13 ----------------
log("== C13 ==")
idx = list(itertools.product((0, 1), repeat=3))
pos = {b: i for i, b in enumerate(idx)}
def Lmat(i):
    M = zeros(8, 8)
    for b in idx:
        sgn = (-1) ** sum(b[:i])
        nb = list(b)
        if b[i] == 0:
            nb[i] = 1
        else:
            nb[i] = 0; sgn = -sgn
        M[pos[tuple(nb)], pos[b]] = sgn
    return M
L = [Lmat(i) for i in range(3)]
log("L_i^2 = -I:", all(L[i] * L[i] == -eye(8) for i in range(3)), "; anticommute:", all(L[i] * L[j] == -L[j] * L[i] for i in range(3) for j in range(i)))
# cross-check construction against an independent Clifford product on monomials
def mono_mul(a, b):
    # (g^a)(g^b), returns sign, index
    sgn = 1
    a = list(a)
    for j in range(3):
        if b[j]:
            # move g_j left past generators with index > j present in a
            sgn *= (-1) ** sum(a[j + 1:])
            if a[j]:
                sgn *= -1; a[j] = 0
            else:
                a[j] = 1
    return sgn, tuple(a)
okc = True
for i in range(3):
    gi = tuple(1 if j == i else 0 for j in range(3))
    for b in idx:
        s, nb = mono_mul(gi, b)
        if L[i][pos[nb], pos[b]] != s:
            okc = False
log("L_i agrees with independent monomial product g_i * e_b:", okc)
om = L[0] * L[1] * L[2]
log("omega^2 = +I:", om * om == eye(8), "; omega commutes with L_i:", [om * L[i] == L[i] * om for i in range(3)])
mp = {}
for b in idx:
    col = om[:, pos[b]]
    nz = [(idx[r], col[r]) for r in range(8) if col[r] != 0]
    mp[b] = nz
log("omega e_b = sign * e_{b+111}:", all(len(v) == 1 and v[0][0] == tuple(1 - x for x in b) for b, v in mp.items()), {"".join(map(str, b)): int(v[0][1]) for b, v in mp.items()})
Pp = (eye(8) + om) / 2; Pm = (eye(8) - om) / 2
log("rank P(omega=+1), P(omega=-1):", Pp.rank(), Pm.rank())
log("L3 = -L1L2 on omega=+1:", L[2] * Pp == -L[0] * L[1] * Pp, "; L3 = +L1L2 on omega=-1:", L[2] * Pm == L[0] * L[1] * Pm)
Gam = sp.diag(*[(-1) ** sum(b) for b in idx])
log("Gamma anticommutes with L_i:", [Gam * L[i] == -L[i] * Gam for i in range(3)], "; with omega:", Gam * om == -om * Gam)
cx, cy, cz, sx, sy, sz = symbols("cx cy cz sx sy sz", real=True)
C = [cx, cy, cz]; S = [sx, sy, sz]
# exp(L th) = cos + L sin because L^2=-1
from scipy.linalg import expm
Ln = [np.array(l.tolist(), dtype=float) for l in L]
log("exp(L_i th)=cos+L_i sin (numeric, th=0.37):", all(np.allclose(expm(Ln[i] * 0.37), np.cos(0.37) * np.eye(8) + np.sin(0.37) * Ln[i]) for i in range(3)))
for perm in itertools.permutations(range(3)):
    U = eye(8)
    for a in perm:
        U = U * (C[a] * eye(8) + S[a] * L[a])
    U = U.applyfunc(sp.expand)
    comm = (U * om - om * U).applyfunc(sp.expand) == zeros(8, 8)
    sym = ((U + U.T) / 2).applyfunc(sp.expand)
    res = {}
    for nm, P_, sg in (("+", Pp, 1), ("-", Pm, -1)):
        for e in (1, -1):
            if (sym * P_ - (cx * cy * cz + e * sx * sy * sz) * P_).applyfunc(sp.expand) == zeros(8, 8):
                res[nm] = e
    par = sp.combinatorics.Permutation(list(perm)).signature()
    log(f"  order {''.join('xyz'[a] for a in perm)} (parity {par:+d}): commutes with omega {comm}; (U+U^T)/2 = (cxcycz + e*sxsysz) on block: omega=+1 -> e={res.get('+')}, omega=-1 -> e={res.get('-')}")
# is (U+U^T)/2 = cos(phi) legitimately the eigenphase? U restricted is orthogonal with U+U^T scalar => eigenvalues e^{+-i phi}, each x2
U = eye(8)
for a in range(3):
    U = U * (C[a] * eye(8) + S[a] * L[a])
UUt = (U * U.T).applyfunc(sp.expand)
for c_, s_ in zip(C, S):
    UUt = UUt.applyfunc(lambda e: sp.expand(e.subs(c_ ** 2, 1 - s_ ** 2)))
log("  U U^T = I (orthogonal):", UUt == eye(8))

# ---------------- C2 redo ----------------
log("== C2 (redo with proper reduction) ==")
n1, n2, n3, n4 = symbols("n1:5", real=True)
n = Matrix([n1, n2, n3, n4])
P = eye(4) - n * n.T
Ssum = zeros(4, 4)
for i in range(4):
    for sg in (1, -1):
        v = zeros(4, 1); v[i] = sg
        pv = P * v
        Ssum += pv * pv.T
con = n1 ** 2 + n2 ** 2 + n3 ** 2 + n4 ** 2 - 1
ok = True
for e in (Ssum - 2 * P):
    q, r = sp.div(sp.expand(e), con, n4)
    if sp.expand(r) != 0:
        ok = False
log("every entry of sum vv^T - 2(I-nn^T) is divisible by (|n|^2-1):", ok, "; explicit: residual =", sp.factor((Ssum - 2 * P)[0, 1]))
# 3D frame version for a random rational unit n
nn = Matrix([R(2, 7), R(3, 7), R(6, 7), 0])
Q = Matrix.hstack(*(nn.T.nullspace()))
Q = sp.GramSchmidt([Q[:, i] for i in range(3)], True)
Bq = Matrix.hstack(*Q).T
S3 = zeros(3, 3)
for i in range(4):
    for sg in (1, -1):
        v = zeros(4, 1); v[i] = sg
        S3 += (Bq * v) * (Bq * v).T
log("in an orthonormal 3-frame of n-perp for n=(2,3,6,0)/7: sum = ", S3.applyfunc(sp.simplify).tolist())

# ---------------- extras on the face algebra ----------------
log("== extras ==")
BC = ('bc', 0, 0, 0)
even, odd = [], []
for d in itertools.product((0, 1), repeat=3):
    (even if sum(d) % 2 == 0 else odd).append(('c',) + d)
F0 = []
for tet in (even, odd):
    for combo in itertools.combinations([BC] + tet, 3):
        F0.append(frozenset(combo))
def shift(face, sh):
    return frozenset((v[0], v[1] + sh[0], v[2] + sh[1], v[3] + sh[2]) for v in face)
def adj(fa, fb):
    return np.array([[1 if len(a & b) == 2 else 0 for b in fb] for a in fa], dtype=np.int64)
SH = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
Tn = [adj(F0, [shift(f, sh) for f in F0]) for sh in SH]
T0n = adj(F0, F0)
T = [Matrix(t.tolist()) for t in Tn]
Pq = [T[a].T * T[a] / 9 for a in range(3)]
log("N2 triple invariant tr(P'x P'y P'z) =", (Pq[0] * Pq[1] * Pq[2]).trace(), " ; three-tetrahedral-lines(x)R^2 model: 2*(-1/3)^3 =", 2 * R(-1, 27),
    " ; three lines with mutual cos +1/3 (x)R^2: ", 2 * R(1, 27))
# principal angles between the 2-planes im P'_x, im P'_y
for a, b in ((0, 1), (0, 2), (1, 2)):
    M = Pq[a] * Pq[b] * Pq[a]
    ev = {k: v for k, v in M.eigenvals().items() if k != 0}
    log(f"   nonzero spectrum of P'_{'xyz'[a]} P'_{'xyz'[b]} P'_{'xyz'[a]} (cos^2 of principal angles):", ev)
# inversion J (through the body centre): corner x -> 1-x
fidx = {f: i for i, f in enumerate(F0)}
J = np.zeros((20, 20), dtype=int)
for f, i in fidx.items():
    g = frozenset(v if v[0] == 'bc' else ('c', 1 - v[1], 1 - v[2], 1 - v[3]) for v in f)
    J[fidx[g], i] = 1
log("J T_a J = T_a^T:", all(np.array_equal(J @ Tn[a] @ J, Tn[a].T) for a in range(3)), " => U(-k) = J U(k) J for any word in exp(-i th D_a): spectrum even in k")
def Dk(a, k):
    return (Tn[a] * np.exp(1j * k) + Tn[a].T * np.exp(-1j * k)) / 3
def Wst(a, k, th):
    D = Dk(a, k)
    return np.eye(20) + (np.cos(th) - 1) * D @ D - 1j * np.sin(th) * D
def Ustep(k, th=np.pi / 2):
    return Wst(0, k[0], th) @ Wst(1, k[1], th) @ Wst(2, k[2], th)
U0 = Ustep((0, 0, 0))
ev, vec_ = np.linalg.eig(U0)
ph = np.round(np.angle(ev), 6)
for p in sorted(set(ph)):
    cols = vec_[:, ph == p]
    Qm, _ = np.linalg.qr(cols)
    Jr = Qm.conj().T @ J @ Qm
    log(f"   level phase {p:+.6f} (deg {cols.shape[1]}): J restricted eigenvalues {np.round(np.linalg.eigvalsh((Jr+Jr.conj().T)/2), 6).tolist()}")
# common kernel: vectors killed by all T_a and T_a^T are k-independent fixed vectors of U
Kst = np.vstack([Tn[a] for a in range(3)] + [Tn[a].T for a in range(3)])
log("   dim of common kernel of the six letters (flat band of U for all k):", 20 - np.linalg.matrix_rank(Kst))
# Z on corner faces, explicit
gens = [Tn[a] for a in range(3)] + [Tn[a].T for a in range(3)] + [T0n]
I20 = np.eye(20)
Abig = np.vstack([np.kron(G, I20) - np.kron(I20, G.T) for G in gens])
_, _, Vt = np.linalg.svd(Abig)
Xs = [v.reshape(20, 20) for v in Vt[-2:]]
Zt = np.trace(Xs[1]) * Xs[0] - np.trace(Xs[0]) * Xs[1]
Zt = Zt / np.sqrt(np.trace(Zt @ Zt) / 20)
bc_idx = [i for i, f in enumerate(F0) if BC in f]; co_idx = [i for i, f in enumerate(F0) if BC not in f]
if Zt[np.ix_(bc_idx, bc_idx)].max() > 0.5:
    Zt = -Zt
Zcc = np.round(2 * Zt[np.ix_(co_idx, co_idx)]).astype(int)
log("   2*Z on the 8 pure-corner faces (C14 sign; rows/cols = tet0 faces x4, tet1 faces x4):")
for row in Zcc:
    log("      ", row.tolist())
log("   trace of Z on corner faces:", int(np.trace(Zcc)) / 2, "; on bc faces:", round(float(np.trace(Zt[np.ix_(bc_idx, bc_idx)])), 6))

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
