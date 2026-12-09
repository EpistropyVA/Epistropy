# verify2 / U8 U9 U10 : 20-face transfer algebra, exact rational / integer (own implementation;
# only the face/adjacency DEFINITION is taken from rebuild_four_numbers...py lines 35-84)
import itertools
import numpy as np
import sympy as sp

OUT = __file__.replace('.py', '_results.txt')
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

# ---------- faces (definition per source lines 35-84; centre coords doubled to stay integer) ----------
# vertices in doubled coordinates: corner (2i+2dx, ...), body centre (2i+1, ...)
def cell_faces(i, j, k):
    bc = (2*i+1, 2*j+1, 2*k+1)
    ev, od = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = (2*(i+dx), 2*(j+dy), 2*(k+dz))
        (ev if (dx+dy+dz) % 2 == 0 else od).append(v)
    faces = []
    for tet in (ev, od):
        for combo in itertools.combinations([bc] + tet, 3):
            faces.append(frozenset(combo))
    return faces
F0 = cell_faces(0, 0, 0)
N = len(F0)
tet = [0]*10 + [1]*10
def adj(Fa, Fb):
    M = np.zeros((len(Fa), len(Fb)), dtype=np.int64)
    for a in range(len(Fa)):
        for b in range(len(Fb)):
            if len(Fa[a] & Fb[b]) == 2: M[a, b] = 1
    return M
T = {ax: adj(F0, cell_faces(*R)) for ax, R in {'x': (1,0,0), 'y': (0,1,0), 'z': (0,0,1)}.items()}
Tm = {ax: adj(F0, cell_faces(*R)) for ax, R in {'x': (-1,0,0), 'y': (0,-1,0), 'z': (0,0,-1)}.items()}
T0 = adj(F0, F0)
log('nnz T_a:', [int(np.count_nonzero(T[a])) for a in 'xyz'], ' T_{-a}==T_a^T:', all((Tm[a] == T[a].T).all() for a in 'xyz'), ' nnz T0:', int(np.count_nonzero(T0)), ' T0 symmetric:', (T0 == T0.T).all())
H0 = T0 + sum(T[a] + T[a].T for a in 'xyz')
Gam = np.diag([1 if t_ == 0 else -1 for t_ in tet])

# ---------- U10 : Gamma H(k) Gamma = H(k + pi(1,1,1)) as integer identities ----------
log('== U10 ==')
c1 = all((Gam @ T[a] @ Gam == -T[a]).all() for a in 'xyz')
c2 = (Gam @ T0 @ Gam == T0).all()
log('Gamma T_a Gamma == -T_a (a=x,y,z, integer exact):', c1, '| Gamma T0 Gamma == T0:', c2)
log('  => H(z) := T0 + sum(T_a z_a + T_a^T / z_a): Gamma H(z) Gamma = H(-z) identically, i.e. Gamma H(k) Gamma = H(k+(pi,pi,pi)) for all k')
zs = sp.symbols('z1 z2 z3')
Hz = sp.Matrix(T0) + sum((sp.Matrix(T[a]) * zs[i] + sp.Matrix(T[a].T) / zs[i] for i, a in enumerate('xyz')), sp.zeros(N))
G_ = sp.Matrix(Gam)
log('  symbolic Laurent check Gamma H(z) Gamma - H(-z) == 0:', sp.simplify(G_ * Hz * G_ - Hz.subs({zs[0]: -zs[0], zs[1]: -zs[1], zs[2]: -zs[2]}, simultaneous=True)) == sp.zeros(N))

# ---------- commutant & Z ----------
log('== Z ==')
gens = [T[a] for a in 'xyz'] + [T[a].T for a in 'xyz'] + [T0]
# X A - A X = 0 linear in vec(X) (row-major): (A^T kron I) ... build integer system
rows = []
for A in gens:
    # (X A)_{ij} = sum_k X_ik A_kj ; (A X)_{ij} = sum_k A_ik X_kj
    Msys = np.kron(np.eye(N, dtype=np.int64), A.T) - np.kron(A, np.eye(N, dtype=np.int64))
    rows.append(Msys)
S = np.vstack(rows)
def rank_mod_p(Mat, p=1000003):
    A = (Mat % p).astype(np.int64).copy(); r = 0; nrow, ncol = A.shape
    for col in range(ncol):
        piv = None
        for i in range(r, nrow):
            if A[i, col] != 0: piv = i; break
        if piv is None: continue
        A[[r, piv]] = A[[piv, r]]
        inv = pow(int(A[r, col]), p-2, p)
        A[r] = (A[r] * inv) % p
        nz = np.nonzero(A[:, col])[0]
        for i in nz:
            if i != r: A[i] = (A[i] - A[i, col] * A[r]) % p
        r += 1
        if r == nrow: break
    return r
rk = rank_mod_p(S)
log(f'commutant system {S.shape}: rank mod p = {rk} => dim commutant over Q <= {N*N - rk}')
_, sv, Vt = np.linalg.svd(S.astype(float))
nullv = Vt[-2:]
# find involution in span: X = alpha I + beta Y ; take the null vector orthogonal to identity
Ivec = np.eye(N).reshape(-1)
cand = [v - (v @ Ivec) / (Ivec @ Ivec) * Ivec for v in nullv]
Y = max(cand, key=lambda v: np.linalg.norm(v)).reshape(N, N)
Y = Y / np.sqrt(np.trace(Y @ Y) / N)
Z2 = np.rint(2 * Y).astype(np.int64)
Zs = sp.Matrix(Z2) / 2
ok = (Zs * Zs == sp.eye(N)) and all(Zs * sp.Matrix(A) == sp.Matrix(A) * Zs for A in gens)
log('Z (rationalised, exact) is involution commuting with all 7 generators:', ok, '; trace Z =', Zs.trace())
bc_idx = [i for i, f in enumerate(F0) if any(v[0] % 2 == 1 for v in f)]
co_idx = [i for i in range(N) if i not in bc_idx]
# label bc faces (p, a, s)
def label(i):
    f = F0[i]; cs = [v for v in f if v[0] % 2 == 0]
    a = [ax for ax in range(3) if cs[0][ax] == cs[1][ax]][0]
    return (tet[i], a, cs[0][a] // 2)
lab = {i: label(i) for i in bc_idx}
inv_lab = {v: k for k, v in lab.items()}
swap = sp.zeros(N)
for i in bc_idx:
    p, a, s = lab[i]; swap[inv_lab[(1-p, a, s)], i] = 1
Zbc = Zs.extract(bc_idx, bc_idx); swbc = swap.extract(bc_idx, bc_idx)
sgn = 1 if Zbc == swbc else (-1 if Zbc == -swbc else 0)
log('Z restricted to bc faces = (sign) * swap_p, sign =', sgn, '; Z mixes bc and corner faces:', any(Zs[i, j] != 0 for i in bc_idx for j in co_idx))
if sgn == 1: Zs = -Zs   # fix convention Z|bc = -swap (the sign under which the doc table puts the quintet at Z=-1)
log('convention fixed: Z|bc = -swap_p')
log('Gamma Z Gamma == -Z:', G_ * Zs * G_ == -Zs)

# ---------- O_h action ----------
H0s = sp.Matrix(H0)
signed_perms = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        Rm = np.zeros((3, 3), dtype=np.int64)
        for r in range(3): Rm[r, perm[r]] = sg[r]
        signed_perms.append(Rm)
def act_vertex(Rm, v):
    c = np.array(v) - 1    # doubled coords, centre of cell 0 is (1,1,1)
    return tuple(int(x) for x in (Rm @ c + 1))
face_index = {f: i for i, f in enumerate(F0)}
Pg = []
for Rm in signed_perms:
    P = sp.zeros(N)
    for i, f in enumerate(F0):
        g = frozenset(act_vertex(Rm, v) for v in f); P[face_index[g], i] = 1
    Pg.append((Rm, P))
log('48 face permutations commute with H(0):', all(P * H0s == H0s * P for _, P in Pg), '| with Z:', all(P * Zs == Zs * P for _, P in Pg), '| with T0:', all(P * sp.Matrix(T0) == sp.Matrix(T0) * P for _, P in Pg))
def cls(Rm):
    det = int(round(np.linalg.det(Rm))); r = Rm * det; tr = int(np.trace(r))
    if tr == 3: c = 'E'
    elif tr == 0: c = 'C3'
    elif tr == 1: c = 'C4'
    else: c = 'C2' if (np.count_nonzero(r - np.diag(np.diag(r))) == 0) else "C2'"
    return c, det
chartab = {'A1': {'E':1,'C3':1,'C2':1,'C4':1,"C2'":1}, 'A2': {'E':1,'C3':1,'C2':1,'C4':-1,"C2'":-1},
           'E': {'E':2,'C3':-1,'C2':2,'C4':0,"C2'":0}, 'T1': {'E':3,'C3':0,'C2':-1,'C4':1,"C2'":-1},
           'T2': {'E':3,'C3':0,'C2':-1,'C4':-1,"C2'":1}}
irr = {}
for nm, ch in chartab.items():
    irr[nm+'g'] = lambda Rm, ch=ch: ch[cls(Rm)[0]]
    irr[nm+'u'] = lambda Rm, ch=ch: ch[cls(Rm)[0]] * cls(Rm)[1]
def decompose(Bv):
    Bv = sp.Matrix(Bv)
    G = (Bv.T * Bv).inv() * Bv.T
    chi = [(Rm, (G * P * Bv).trace()) for Rm, P in Pg]
    out = {}
    for nm, f in irr.items():
        mlt = sp.nsimplify(sum(sp.nsimplify(x) * f(Rm) for Rm, x in chi) / 48)
        if mlt != 0: out[nm] = mlt
    return out
# sanity: vector rep
vec = sp.Matrix.hstack(*[sp.Matrix([1 if r == c else 0 for r in range(3)]) for c in range(3)])
chi_vec = {nm: sp.nsimplify(sum(int(np.trace(Rm)) * f(Rm) for Rm, _ in Pg) / 48) for nm, f in irr.items()}
log('sanity: vector rep ->', {k: v for k, v in chi_vec.items() if v}, '; xyz function ->', {nm: sp.nsimplify(sum((int(np.prod([Rm[r].sum() for r in range(3)])) ) * f(Rm) for Rm, _ in Pg) / 48) for nm, f in irr.items() if sp.nsimplify(sum((int(np.prod([Rm[r].sum() for r in range(3)]))) * f(Rm) for Rm, _ in Pg) / 48) != 0})
log('Gamma transforms as: P_g Gamma P_g^T = chi Gamma with chi ->', {nm: sp.nsimplify(sum(( 1 if P * G_ * P.T == G_ else -1) * f(Rm) for Rm, P in Pg) / 48) for nm, f in irr.items() if sp.nsimplify(sum((1 if P * G_ * P.T == G_ else -1) * f(Rm) for Rm, P in Pg) / 48) != 0})

# ---------- U8 : levels x Z blocks ----------
log('== U8 ==')
lam = sp.symbols('lambda')
cp = sp.factor(H0s.charpoly(lam).as_expr())
log('charpoly H(0) =', cp)
factors = [lam - 3, lam + 1, lam + 3, lam**2 - 14*lam + 21, lam**2 - 2*lam - 7]
Pbc = sp.diag(*[1 if i in bc_idx else 0 for i in range(N)])
tot = {'+1': {}, '-1': {}}
for fac in factors:
    pH = sp.Poly(fac, lam)
    pm = sp.zeros(N)
    for (deg,), coef in pH.terms(): pm += coef * H0s**deg
    for zsign in (1, -1):
        Ksys = sp.Matrix.vstack(pm, Zs - zsign * sp.eye(N))
        ns = Ksys.nullspace()
        if not ns: continue
        Bv = sp.Matrix.hstack(*ns)
        dec = decompose(Bv)
        # location weights: for the 1-dim conjugate eigenspaces compute separately
        roots = sp.solve(fac, lam)
        Bp = (Bv.T * Bv).inv() * Bv.T          # B^+ (rational)
        A = Bp * H0s * Bv                      # H0 restricted to ker p(H0) ∩ Z-block (rational)
        PiQ = Bv * Bp                          # orthogonal projector onto that rational subspace
        for rt in roots:
            if len(roots) == 1:
                Pi = PiQ
            else:
                other = [r_ for r_ in roots if r_ != rt][0]
                Pi = Bv * ((A - other * sp.eye(A.shape[0])) / (rt - other)) * Bp   # spectral projector of rt
            dimv = sp.nsimplify(sp.simplify(Pi.trace()))
            wbc = sp.nsimplify(sp.radsimp(sp.expand((Pi * Pbc).trace())))
            log(f'  E={rt}  Z={zsign:+d}  dim={dimv}  weight bc={wbc} ({float(wbc):.4f}) corner={sp.radsimp(dimv-wbc)}  | irreps of ker {fac} in this Z block: {dec}')
        for k_, v_ in dec.items(): tot['%+d' % zsign][k_] = tot['%+d' % zsign].get(k_, 0) + v_
log('Z=-1 block total:', tot['-1'])
log('Z=+1 block total:', tot['+1'])
tens = {'A1g':'A2u','A2u':'A1g','A1u':'A2g','A2g':'A1u','Eg':'Eu','Eu':'Eg','T1u':'T2g','T2g':'T1u','T1g':'T2u','T2u':'T1g'}
log('(Z=-1 block) (x) A2u == (Z=+1 block):', {tens[k]: v for k, v in tot['-1'].items()} == tot['+1'])
common = set(tot['-1']) & set(tot['+1'])
log('irreps common to both blocks (additive reading):', common, '; additive difference Z(+1)-Z(-1):', {k: tot['+1'].get(k,0) - tot['-1'].get(k,0) for k in set(tot['-1']) | set(tot['+1']) if tot['+1'].get(k,0) != tot['-1'].get(k,0)})

# bc-face 12: four cells
def cellvec(sumdiff, parity):
    cols = []
    for a in range(3):
        v = sp.zeros(N, 1)
        for p in (0, 1):
            for s in (0, 1):
                v[inv_lab[(p, a, s)]] = (1 if (p == 0 or sumdiff == '和') else -1) * (1 if (s == 0 or parity == '偶') else -1)
        cols.append(v)
    return sp.Matrix.hstack(*cols)
for sd in ('和', '差'):
    for par in ('偶', '奇'):
        Bv = cellvec(sd, par)
        inv_ok = all(sp.Matrix.hstack(Bv, P * Bv).rank() == 3 for _, P in Pg)
        log(f'  bc 12: 对角线{sd}·前后{par}: invariant {inv_ok}  -> {decompose(Bv)}')
Bco = sp.Matrix.hstack(*[sp.Matrix([1 if r == i else 0 for r in range(N)]) for i in co_idx])
log('  corner faces 8 ->', decompose(Bco))
Bbc = sp.Matrix.hstack(*[sp.Matrix([1 if r == i else 0 for r in range(N)]) for i in bc_idx])
log('  bc faces 12 ->', decompose(Bbc))

# ---------- U9 : P'_i, triple trace ----------
log('== U9 ==')
Pp = {a: sp.Matrix(T[a].T @ T[a]) / 9 for a in 'xyz'}
log('P\'_a idempotent:', [Pp[a]**2 == Pp[a] for a in 'xyz'], ' ranks', [Pp[a].rank() for a in 'xyz'])
log('P\'x P\'y P\'x == (1/9) P\'x ?', Pp['x']*Pp['y']*Pp['x'] == Pp['x']/9, ' P\'x P\'z P\'x == (1/9)P\'x ?', Pp['x']*Pp['z']*Pp['x'] == Pp['x']/9, ' P\'y P\'z P\'y == P\'y/9 ?', Pp['y']*Pp['z']*Pp['y'] == Pp['y']/9)
tr3 = (Pp['x'] * Pp['y'] * Pp['z']).trace()
log('Tr(P\'x P\'y P\'z) =', tr3, '; Tr(P\'x P\'z P\'y) =', (Pp['x'] * Pp['z'] * Pp['y']).trace())
loop = Pp['x'] * Pp['y'] * Pp['z'] * Pp['x']
log('P\'x P\'y P\'z P\'x == (1/27) P\'x  (loop map = scalar*identity on range => holonomy trivial):', loop == Pp['x'] / 27, ' ; == -(1/27)P\'x:', loop == -Pp['x']/27)
# body-diagonal model: three of four unit body diagonals, (x) R^2
dg = [sp.Matrix(v) / sp.sqrt(3) for v in ((1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1))]
vals = set()
for trip in itertools.combinations(range(4), 3):
    for signs in itertools.product((1, -1), repeat=3):
        P_ = [ (signs[i]*dg[trip[i]]) * (signs[i]*dg[trip[i]]).T for i in range(3)]
        vals.add(sp.nsimplify(2 * (P_[0] * P_[1] * P_[2]).trace()))
log('three-of-four body diagonals, any choice/orientation, Tr(P1P2P3 (x) I2) values:', vals)
Psum = sum((dg[i]*dg[i].T for i in range(3)), sp.zeros(3))
log('  body-diag model sum spectrum (each x2 after (x)R^2):', Psum.eigenvals(), ' | sum P\'_a nonzero spectrum:', {k: v for k, v in (Pp['x']+Pp['y']+Pp['z']).eigenvals().items() if k != 0})
with open(OUT, 'w', encoding='utf-8') as f: f.write('\n'.join(LOG) + '\n')
