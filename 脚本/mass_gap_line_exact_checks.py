"""
mass_gap_line_exact_checks.py  (v594)

What: exact checks (integers / rationals / F_p) of the geometry-and-arithmetic blocks of the
v594 mass-gap line. Every gate is pre-registered below (expected value fixed before the run);
every gate carries a falsifier arm that MUST come out FAIL. A gate whose falsifier passes is
reported as BROKEN, not as PASS.

Not checked here (not geometry/arithmetic, said so instead of faked):
  two-ledger / tail-ledger readings  -> arm s1-s5, .agent/data/scratch/v594/massgap/
  L* = 2m/sigma                      -> energy balance, true by definition
  reflection positivity of the framework cascade -> its transfer operator is not defined yet
  old claim Delta/Lambda = 2pi       -> needs lattice data, not arithmetic

PRE-REGISTRATION
G1  colour neutrality = eps d1 = 0 over Z_N  (carrier: cubic torus graph L=2, 8 vertices, 24 edges;
    L=3 sampled)
    G1a rank(d1 mod N) = V-1 = 7 for N=2,3
    G1b EXHAUST rho in Z_N^8: realisable (rho in im d1 mod N)  <=>  sum(rho) = 0 mod N; mismatches 0;
        realisable count = N^7 (128, 2187) -- two paths: enumeration vs rank count
    G1c discriminating cells (mod-N model vs integer model):
        N=3 baryon (1,1,1) realisable: YES mod 3, NO over Q
        N=2 diquark (1,1): YES ; N=3 (1,1): NO ; N=3 meson (1,-1): YES
    G1-falsifier: open carrier (relative to an outside vertex) -> every rho realisable -> the
        equivalence FAILS (mismatches > 0)
G2  sum-zero projection (A_n^*) and the lattices it stores
    G2a shells of A_3^* (Z^4 projected along (1,1,1,1)) == shells of BCC (Z^3 u Z^3+1/2), first 5,
        exact rationals, no rescaling: (3/4,8) (1,6) (2,12) (11/4,24) (3,8)
    G2b shells of A_3 (sum-zero sublattice of Z^4) == shells of FCC (sum-even Z^3), first 5:
        (2,12) (4,6) (6,24) (8,12) (10,24)
    G2c A_2^* shells == (1/3) * A_2 shells, first 4 (hexagonal, weight lattice of SU(3))
    G2d cos(P e_i, P e_j) = -1/n exactly: n=2 -> -1/2 (120 deg), n=3 -> -1/3 (109.47 deg)
    G2e sum_i P e_i = 0 (construction check, low bit)
    G2-falsifier: Z^4 projected along (1,1,0,0) -> shells != BCC (must FAIL)
    G2 observation (definition-level, not a test): (1,..,1)-component of each e_i = 1/(n+1)
G3  refinement Z^3 < (1/2 Z)^3, quotient F_2^3
    G3a EXHAUST all 16 subgroups of F_2^3 under all 48 signed permutations acting on {0,1/2}^3 mod 1:
        O_h-invariant ones = exactly {0}, <111>, even-weight, all  -> strict intermediates = 2
        (BCC index 2, FCC index 4), and 111 not in even-weight (BCC not inside FCC)
    G3b nearest-neighbour counts from the coset construction: BCC 8, FCC 12, SC(1/2) 6;
        must agree with G2 shell 1 counts (two paths)
    G3c cubical T^3, F_2 Betti at L=2 and L=4: (1,3,3,1) both -- two arms (bitmask rank, galois)
    G3d f-vector ratio L=4 / L=2 = 8 = |F_2^3| in every dimension (3 bits per cell per doubling)
    G3-falsifier: L=4 with one 3-cube removed -> Betti (1,3,3,0) != (1,3,3,1) (must FAIL)
G4  closure = quotient by S^0 (octahedron = (S^0)^{*3}, antipodal action)
    G4a quotient f-vector (3,6,4), chi = 1
    G4b Betti over F_2 = (1,1,1), over F_3 = (1,0,0)   (Z/2 torsion signature)
    G4c segment +e3 -> +e1 -> -e3: in S^2 d(c) != 0 ; in the quotient d(c) = 0 over Z
    G4d over F_2 the closed segment is not a boundary ; over Z, 2c is a boundary (exhaust x in [-2,2]^4)
    G4-falsifier: quotient by the reflection z -> -z instead: image of c = zero chain (closure without
        content) -- the antipodal reading must differ from it
G5  arithmetic (consistency with arm s5, not a universe test)
    G5a one-loop Delta beta per halving = 11 N^2 ln2 / (12 pi^2): SU(2) 0.2575, SU(3) 0.5794 (arm s5)
    G5b n* Planck -> 1 fm = log2(1e-15 / 1.616255e-35) ~ 65.7
    (no falsifier: G5 is arithmetic consistency with arm s5, not a test of the universe)
G6  phonons: stored structure (stable) with gapless excitations (carrier: SC and BCC, central springs)
    G6a D(0) = 0 exactly (translation invariance; construction check)
    G6b NN+NNN springs: D(k) > 0 for every k != 0 on the L=12 grid (stable), both SC and BCC
    G6c omega_min(16)/omega_min(32) in [1.95, 2.05] (Goldstone: gapless, omega_min ~ 1/L)
    G6-falsifier: on-site pinning K0 = 0.1 -> ratio in [0.95, 1.05] (gap opens), must FAIL G6c
    G6 observation (no prediction registered): k != 0 zero modes with NN springs only
G7  W^2 :39 (n points, k edges): EXHAUST all simple graphs, n <= 6
    k < n-1 => H~0 != 0 ; k > n-1 => H1 != 0 ; (H~0 = 0 and H1 = 0) => k = n-1 ; violations 0
    two paths: union-find + Euler vs F_2 rank of d1
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np

OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


VERDICTS = []  # (gate, kind, ok)  kind in {"gate","falsifier","construction","observation"}


def verdict(gate, kind, ok, detail=""):
    VERDICTS.append((gate, kind, ok))
    if kind == "falsifier":
        tag = "FALSIFIER-FAILED(as registered)" if not ok else "FALSIFIER-PASSED(BROKEN)"
    elif kind == "observation":
        tag = "OBS"
    else:
        tag = "PASS" if ok else "FAIL"
    say(f"  [{tag}] {gate}: {detail}")


# ---------- linear algebra helpers ----------

def rank_f2(rows):
    """rows: list of int bitmasks"""
    basis = []
    for r in rows:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r)
    return len(basis)


def rank_gfp(mat, p):
    m = [[x % p for x in row] for row in mat]
    if not m:
        return 0
    rows, cols = len(m), len(m[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i][c]:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        inv = pow(m[r][c], p - 2, p)
        m[r] = [(x * inv) % p for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c]:
                f = m[i][c]
                m[i] = [(a - f * b) % p for a, b in zip(m[i], m[r])]
        r += 1
        if r == rows:
            break
    return r


def rank_q(mat):
    m = [[Fr(x) for x in row] for row in mat]
    if not m:
        return 0
    rows, cols = len(m), len(m[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
        if r == rows:
            break
    return r


# ---------- G1 ----------

def torus_graph(L):
    verts = list(itertools.product(range(L), repeat=3))
    idx = {v: i for i, v in enumerate(verts)}
    edges = []
    for v in verts:
        for a in range(3):
            w = list(v)
            w[a] = (w[a] + 1) % L
            edges.append((idx[v], idx[tuple(w)]))
    return len(verts), edges


def d1_matrix(V, edges):
    M = [[0] * len(edges) for _ in range(V)]
    for j, (t, h) in enumerate(edges):
        M[h][j] += 1
        M[t][j] -= 1
    return M


def realisable(M, rho, N, r0):
    aug = [row + [rho[i]] for i, row in enumerate(M)]
    return rank_gfp(aug, N) == r0


def G1():
    say("\n== G1 colour neutrality = eps d1 = 0 over Z_N ==")
    V, E = torus_graph(2)
    M = d1_matrix(V, E)
    verdict("G1 liveness", "construction", V == 8 and len(E) == 24 and any(any(r) for r in M),
            f"V={V} E={len(E)}")
    verdict("G1 eps d1 = 0 (column sums)", "construction",
            all(sum(M[i][j] for i in range(V)) == 0 for j in range(len(E))), "over Z")
    for N in (2, 3):
        r0 = rank_gfp(M, N)
        verdict(f"G1a rank(d1 mod {N}) = V-1", "gate", r0 == V - 1, f"rank={r0}")
        mism, real = 0, 0
        for rho in itertools.product(range(N), repeat=V):
            a = realisable(M, list(rho), N, r0)
            b = sum(rho) % N == 0
            real += a
            mism += (a != b)
        verdict(f"G1b exhaust Z_{N}^8", "gate", mism == 0 and real == N ** (V - 1) == N ** r0,
                f"mismatches={mism} realisable={real} (rank path predicts N^rank={N ** r0})")
    r3 = rank_gfp(M, 3)
    r2 = rank_gfp(M, 2)
    def cell(N, charges):
        rho = [0] * V
        for i, q in enumerate(charges):
            rho[i] = q % N
        return realisable(M, rho, N, r3 if N == 3 else r2)
    baryon3 = cell(3, [1, 1, 1])
    rho_q = [1, 1, 1] + [0] * (V - 3)
    over_q = rank_q([row + [rho_q[i]] for i, row in enumerate(M)]) == rank_q(M)
    verdict("G1c baryon (1,1,1): mod 3 YES, over Q NO", "gate", baryon3 and not over_q,
            f"mod3={baryon3} overQ={over_q}")
    verdict("G1c diquark N=2 (1,1) YES", "gate", cell(2, [1, 1]), "")
    verdict("G1c N=3 (1,1) NO", "gate", not cell(3, [1, 1]), "")
    verdict("G1c meson N=3 (1,-1) YES", "gate", cell(3, [1, -1]), "")
    # falsifier: open carrier, relative to an outside vertex o attached to vertex 0
    E2 = E + [(V, 0)]
    M2 = d1_matrix(V + 1, E2)[:V]  # drop o's row = relative chain complex C(X, {o})
    r2o = rank_gfp(M2, 3)
    mism = sum(realisable(M2, list(rho), 3, r2o) != (sum(rho) % 3 == 0)
               for rho in itertools.product(range(3), repeat=V))
    verdict("G1-falsifier open carrier: equivalence must break", "falsifier", mism == 0,
            f"mismatches={mism} rank={r2o}")
    # L=3 sampled
    V3, E3 = torus_graph(3)
    M3 = d1_matrix(V3, E3)
    r = rank_gfp(M3, 3)
    rng = np.random.default_rng(0)
    mism = 0
    for _ in range(1500):
        rho = [int(x) for x in rng.integers(0, 3, V3)]
        if rng.random() < 0.5:  # bias half the samples to neutral
            rho[-1] = (-sum(rho[:-1])) % 3
        mism += realisable(M3, rho, 3, r) != (sum(rho) % 3 == 0)
    verdict("G1b' L=3 (27 vertices) SAMPLED 1500, Z_3", "gate", r == V3 - 1 and mism == 0,
            f"rank={r} mismatches={mism} [sampled, not exhaustive]")


# ---------- G2 ----------

def shells_from_points(points, K):
    cnt = {}
    for y in points:
        n2 = sum(c * c for c in y)
        if n2 == 0:
            continue
        cnt[n2] = cnt.get(n2, 0) + 1
    return sorted(cnt.items())[:K]


def proj_points(d, u, R):
    uu = sum(c * c for c in u)
    pts = set()
    for x in itertools.product(range(-R, R + 1), repeat=d):
        s = Fr(sum(a * b for a, b in zip(x, u)), uu)
        pts.add(tuple(Fr(a) - s * b for a, b in zip(x, u)))
    return pts


def G2():
    say("\n== G2 sum-zero projection A_n^* ==")
    K = 5
    a3s_R4 = shells_from_points(proj_points(4, (1, 1, 1, 1), 4), K)
    a3s_R5 = shells_from_points(proj_points(4, (1, 1, 1, 1), 5), K)
    verdict("G2 enumeration stable (R=4 vs R=5)", "construction", a3s_R4 == a3s_R5, str(a3s_R4))
    half = Fr(1, 2)
    bcc = set()
    for x in itertools.product(range(-4, 5), repeat=3):
        bcc.add(tuple(Fr(c) for c in x))
        bcc.add(tuple(Fr(c) + half for c in x))
    bcc_s = shells_from_points(bcc, K)
    verdict("G2a A_3^* shells == BCC shells", "gate", a3s_R5 == bcc_s, f"A3*={a3s_R5} BCC={bcc_s}")
    a3 = [x for x in itertools.product(range(-4, 5), repeat=4) if sum(x) == 0]
    a3_s = shells_from_points(a3, K)
    fcc = [x for x in itertools.product(range(-4, 5), repeat=3) if sum(x) % 2 == 0]
    fcc_s = shells_from_points(fcc, K)
    verdict("G2b A_3 shells == FCC shells", "gate", a3_s == fcc_s, f"A3={a3_s} FCC={fcc_s}")
    a2s = shells_from_points(proj_points(3, (1, 1, 1), 6), 4)
    a2 = shells_from_points([x for x in itertools.product(range(-6, 7), repeat=3) if sum(x) == 0], 4)
    verdict("G2c A_2^* == A_2 / 3", "gate", a2s == [(Fr(n, 3), c) for n, c in a2],
            f"A2*={a2s} A2={a2}")
    for n in (2, 3):
        d = n + 1
        P = []
        for i in range(d):
            e = [Fr(0)] * d
            e[i] = Fr(1)
            s = Fr(1, d)
            P.append([c - s for c in e])
        dot = lambda a, b: sum(x * y for x, y in zip(a, b))
        cos = dot(P[0], P[1]) / dot(P[0], P[0])
        verdict(f"G2d cos(Pe_i,Pe_j) n={n}", "gate", cos == Fr(-1, n),
                f"cos={cos} angle={math.degrees(math.acos(float(cos))):.4f}")
        verdict(f"G2e sum Pe_i = 0 n={n}", "construction",
                all(sum(P[i][k] for i in range(d)) == 0 for k in range(d)), "")
        verdict(f"G2 obs (1..1)-component of e_i n={n}", "observation", True,
                f"= {Fr(1, d)} (definition-level: U(n+1) trace part; for n=2 equals quark baryon number)")
    fal = shells_from_points(proj_points(4, (1, 1, 0, 0), 4), K)
    verdict("G2-falsifier (1,1,0,0) shells == BCC", "falsifier", fal == bcc_s, f"{fal}")


# ---------- G3 ----------

def signed_perms():
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            yield perm, sg


def act_bits(g, b):
    perm, sg = g
    v = [Fr(sg[i]) * Fr((b >> perm[i]) & 1, 2) for i in range(3)]
    v = [x % 1 for x in v]
    return sum((1 << i) for i in range(3) if v[i] == Fr(1, 2))


def cubical_torus(L, remove_top=None):
    verts = list(itertools.product(range(L), repeat=3))
    cells = {k: [] for k in range(4)}
    for v in verts:
        for S in itertools.chain.from_iterable(itertools.combinations(range(3), k) for k in range(4)):
            cells[len(S)].append((v, S))
    if remove_top is not None:
        cells[3] = [c for c in cells[3] if c != remove_top]
    index = {k: {c: i for i, c in enumerate(cells[k])} for k in range(4)}
    rows = {}
    for k in range(1, 4):
        rk = []
        for (v, S) in cells[k]:
            m = 0
            for i in S:
                T = tuple(x for x in S if x != i)
                w = list(v)
                w[i] = (w[i] + 1) % L
                for base in (v, tuple(w)):
                    m ^= 1 << index[k - 1][(base, T)]
            rk.append(m)
        rows[k] = rk
    return cells, rows


def betti_f2(cells, rows, use_galois=False):
    if use_galois:
        import galois
        GF = galois.GF(2)
        rk = {}
        for k in range(1, 4):
            n_lo = len(cells[k - 1])
            A = np.zeros((len(rows[k]), n_lo), dtype=int)
            for i, m in enumerate(rows[k]):
                for j in range(n_lo):
                    if (m >> j) & 1:
                        A[i, j] = 1
            rk[k] = int(np.linalg.matrix_rank(GF(A)))
    else:
        rk = {k: rank_f2(rows[k]) for k in range(1, 4)}
    rk[0] = 0
    rk[4] = 0
    return tuple(len(cells[k]) - rk[k] - rk[k + 1] for k in range(4))


def G3():
    say("\n== G3 refinement Z^3 < (1/2 Z)^3 ==")
    subgroups = []
    for mask in range(1 << 8):
        S = {b for b in range(8) if (mask >> b) & 1}
        if 0 in S and all((a ^ b) in S for a in S for b in S):
            subgroups.append(frozenset(S))
    G = list(signed_perms())
    inv = [S for S in subgroups if all({act_bits(g, b) for b in S} == S for g in G)]
    expect = {frozenset({0}), frozenset({0, 7}), frozenset({0, 3, 5, 6}), frozenset(range(8))}
    verdict("G3a subgroups total 16, O_h-invariant = {0},<111>,even,all", "gate",
            len(subgroups) == 16 and len(G) == 48 and set(inv) == expect,
            f"subgroups={len(subgroups)} |O_h|={len(G)} invariant={[sorted(s) for s in inv]}")
    verdict("G3a 111 not in even-weight (BCC not inside FCC)", "gate", 7 not in {0, 3, 5, 6}, "")

    def nn(coset_bits):
        pts = []
        for x in itertools.product(range(-2, 3), repeat=3):
            for b in coset_bits:
                pts.append(tuple(Fr(x[i]) + Fr((b >> i) & 1, 2) for i in range(3)))
        return shells_from_points(pts, 1)[0]
    nb, nf, ns = nn({0, 7}), nn({0, 3, 5, 6}), nn(set(range(8)))
    verdict("G3b NN counts BCC 8 / FCC 12 / SC(1/2) 6", "gate",
            nb[1] == 8 and nf[1] == 12 and ns[1] == 6, f"BCC={nb} FCC={nf} SC½={ns}")
    for L in (2, 4):
        cells, rows = cubical_torus(L)
        b1 = betti_f2(cells, rows)
        b2 = betti_f2(cells, rows, use_galois=True)
        verdict(f"G3c T^3 L={L} Betti F_2 (two arms)", "gate", b1 == b2 == (1, 3, 3, 1),
                f"bitmask={b1} galois={b2}")
    c2, _ = cubical_torus(2)
    c4, _ = cubical_torus(4)
    ratios = [Fr(len(c4[k]), len(c2[k])) for k in range(4)]
    verdict("G3d f-vector ratio L=4/L=2 = 8 each dim", "gate", all(r == 8 for r in ratios),
            f"f(L=2)={[len(c2[k]) for k in range(4)]} f(L=4)={[len(c4[k]) for k in range(4)]}")
    cells, rows = cubical_torus(4, remove_top=((0, 0, 0), (0, 1, 2)))
    bf = betti_f2(cells, rows)
    verdict("G3-falsifier one 3-cube removed still (1,3,3,1)", "falsifier", bf == (1, 3, 3, 1),
            f"Betti={bf} (registered (1,3,3,0))")


# ---------- G4 ----------

ANTI = lambda v: v ^ 1
AXIS = lambda v: v // 2


def octahedron():
    V = list(range(6))
    E = [(a, b) for a, b in itertools.combinations(V, 2) if AXIS(a) != AXIS(b)]
    F = [t for t in itertools.combinations(V, 3) if len({AXIS(x) for x in t}) == 3]
    return {0: [(v,) for v in V], 1: E, 2: F}


def perm_parity(seq):
    seq = list(seq)
    par = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                par ^= 1
    return par


def tau(s):
    img = tuple(ANTI(v) for v in s)
    return tuple(sorted(img)), (-1) ** perm_parity(img)


def quotient_complex():
    S = octahedron()
    reps = {}
    rep_of = {}
    for k in range(3):
        reps[k] = []
        for s in S[k]:
            t, sg = tau(s)
            r = min(s, t)
            if s == r:
                reps[k].append(s)
                rep_of[s] = (s, 1)
            else:
                # s = sg * tau_*(t) as oriented chains  =>  s == sg * rep in coinvariants
                rep_of[s] = (r, sg)
    D = {}
    for k in (1, 2):
        idx = {r: i for i, r in enumerate(reps[k - 1])}
        M = [[0] * len(reps[k]) for _ in reps[k - 1]]
        for j, r in enumerate(reps[k]):
            for i in range(len(r)):
                f = r[:i] + r[i + 1:]
                g, sg = rep_of[f]
                M[idx[g]][j] += (-1) ** i * sg
        D[k] = M
    return S, reps, rep_of, D


def G4():
    say("\n== G4 closure = quotient by S^0 (antipodal) ==")
    S, reps, rep_of, D = quotient_complex()
    f = tuple(len(reps[k]) for k in range(3))
    verdict("G4a quotient f-vector (3,6,4), chi=1", "gate", f == (3, 6, 4) and f[0] - f[1] + f[2] == 1,
            f"S^2 f=({len(S[0])},{len(S[1])},{len(S[2])}) quotient f={f}")
    for p, expect in ((2, (1, 1, 1)), (3, (1, 0, 0))):
        r1, r2 = rank_gfp(D[1], p), rank_gfp(D[2], p)
        b = (f[0] - r1, f[1] - r1 - r2, f[2] - r2)
        verdict(f"G4b Betti over F_{p}", "gate", b == expect, f"{b}")
    # segment +e3 -> +e1 -> -e3 : vertices +e1=0, +e3=4, -e3=5 ; c = -[0,4] + [0,5]
    c_s2 = {(0, 4): -1, (0, 5): 1}
    bd = {}
    for e, co in c_s2.items():
        bd[e[1]] = bd.get(e[1], 0) + co
        bd[e[0]] = bd.get(e[0], 0) - co
    bd = {k: v for k, v in bd.items() if v}
    verdict("G4c in S^2 the segment is not closed", "gate", bd != {}, f"d(c)={bd}")
    idx1 = {r: i for i, r in enumerate(reps[1])}
    cq = [0] * len(reps[1])
    for e, co in c_s2.items():
        g, sg = rep_of[e]
        cq[idx1[g]] += co * sg
    dcq = [sum(D[1][i][j] * cq[j] for j in range(len(cq))) for i in range(len(reps[0]))]
    verdict("G4c in the quotient d(c)=0 over Z, c != 0", "gate", all(x == 0 for x in dcq) and any(cq),
            f"c={cq} d(c)={dcq}")
    r2 = rank_gfp(D[1 + 1], 2)
    aug = [row + [cq[i]] for i, row in enumerate(D[2])]
    verdict("G4d over F_2 closed segment is not a boundary", "gate", rank_gfp(aug, 2) > r2, "")
    twice = [2 * x for x in cq]
    sols = [x for x in itertools.product(range(-2, 3), repeat=len(reps[2]))
            if all(sum(D[2][i][j] * x[j] for j in range(len(x))) == twice[i] for i in range(len(cq)))]
    verdict("G4d over Z, 2c is a boundary", "gate", len(sols) > 0, f"solutions in [-2,2]^4: {len(sols)}")
    # falsifier: reflection z -> -z  (vertex 5 -> 4), push c forward
    m = {5: 4}
    push = {}
    for (a, b), co in c_s2.items():
        a2, b2 = m.get(a, a), m.get(b, b)
        if a2 == b2:
            continue
        key, sg = (tuple(sorted((a2, b2))), 1 if a2 < b2 else -1)
        push[key] = push.get(key, 0) + co * sg
    push = {k: v for k, v in push.items() if v}
    verdict("G4-falsifier reflection gives a nonzero closed chain", "falsifier", push != {},
            f"image={push} (registered: zero chain)")


# ---------- G5 ----------

def G5():
    say("\n== G5 arithmetic (consistency with arm s5) ==")
    for N, arm in ((2, 0.2575), (3, 0.5794)):
        db = 11 * N * N * math.log(2) / (12 * math.pi ** 2)
        verdict(f"G5a SU({N}) Delta beta per halving", "gate", abs(db - arm) < 5e-5,
                f"{db:.6f} vs arm {arm}")
    ns = math.log2(1e-15 / 1.616255e-35)
    verdict("G5b n* Planck -> 1 fm", "observation", True, f"{ns:.3f} doublings (arithmetic only)")


# ---------- G6 ----------

def bonds(lattice, K1, K2):
    out = []
    if lattice == "SC":
        nn = [v for v in itertools.product((-1, 0, 1), repeat=3) if sum(abs(c) for c in v) == 1]
        nnn = [v for v in itertools.product((-1, 0, 1), repeat=3) if sum(abs(c) for c in v) == 2]
    else:
        nn = list(itertools.product((-0.5, 0.5), repeat=3))
        nnn = [v for v in itertools.product((-1, 0, 1), repeat=3) if sum(abs(c) for c in v) == 1]
    out += [(np.array(v, float), K1) for v in nn]
    if K2:
        out += [(np.array(v, float), K2) for v in nnn]
    return out


def min_eigs(lattice, K1, K2, L, K0=0.0):
    m = np.array(list(itertools.product(range(L), repeat=3)), float)
    k = 2 * np.pi * m / L
    D = np.zeros((len(k), 3, 3))
    for d, K in bonds(lattice, K1, K2):
        dh = d / np.linalg.norm(d)
        w = K * (1 - np.cos(k @ d))
        D += w[:, None, None] * np.outer(dh, dh)[None]
    D += K0 * np.eye(3)[None]
    ev = np.linalg.eigvalsh(D)
    return ev[1:, 0], ev[0]  # drop k=0 row


def G6():
    say("\n== G6 phonons: stable store, gapless excitations ==")
    for lat in ("SC", "BCC"):
        _, e0 = min_eigs(lat, 1.0, 0.5, 4)
        verdict(f"G6a {lat} D(0)=0", "construction", np.allclose(e0, 0), f"{e0}")
        mins, _ = min_eigs(lat, 1.0, 0.5, 12)
        verdict(f"G6b {lat} NN+NNN stable on L=12 grid", "gate", mins.min() > 1e-9,
                f"min eig over k!=0 = {mins.min():.3e} [float sieve]")
        mins_nn, _ = min_eigs(lat, 1.0, 0.0, 12)
        verdict(f"G6 obs {lat} NN-only zero modes at k!=0", "observation", True,
                f"{int((mins_nn < 1e-9).sum())} of {len(mins_nn)} grid points")
        w = {L: math.sqrt(min_eigs(lat, 1.0, 0.5, L)[0].min()) for L in (8, 16, 32)}
        ratio = w[16] / w[32]
        verdict(f"G6c {lat} omega_min(16)/omega_min(32)", "gate", 1.95 <= ratio <= 2.05,
                f"omega_min={ {L: round(v, 5) for L, v in w.items()} } ratio={ratio:.4f}")
        wp = {L: math.sqrt(min_eigs(lat, 1.0, 0.5, L, K0=0.1)[0].min()) for L in (16, 32)}
        rp = wp[16] / wp[32]
        verdict(f"G6-falsifier {lat} pinned: ratio still in [1.95,2.05]", "falsifier",
                1.95 <= rp <= 2.05, f"ratio={rp:.4f} (registered ~1)")


# ---------- G7 ----------

def G7():
    say("\n== G7 W^2 :39 exhaust simple graphs n<=6 ==")
    total, viol, path_mism = 0, 0, 0
    for n in range(2, 7):
        pairs = list(itertools.combinations(range(n), 2))
        for mask in range(1 << len(pairs)):
            E = [pairs[i] for i in range(len(pairs)) if (mask >> i) & 1]
            k = len(E)
            parent = list(range(n))
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for a, b in E:
                parent[find(a)] = find(b)
            b0 = len({find(x) for x in range(n)})
            b1 = k - n + b0
            r = rank_f2([(1 << a) | (1 << b) for a, b in E])
            path_mism += (b0 != n - r) or (b1 != k - r)
            h0r = b0 - 1
            bad = (k < n - 1 and h0r == 0) or (k > n - 1 and b1 == 0) or (h0r == 0 and b1 == 0 and k != n - 1)
            viol += bad
            total += 1
    verdict("G7 exhaust", "gate", viol == 0 and path_mism == 0,
            f"graphs={total} violations={viol} union-find vs F_2-rank mismatches={path_mism}")


if __name__ == "__main__":
    G1(); G2(); G3(); G4(); G5(); G6(); G7()
    g = [v for v in VERDICTS if v[1] == "gate"]
    c = [v for v in VERDICTS if v[1] == "construction"]
    f = [v for v in VERDICTS if v[1] == "falsifier"]
    o = [v for v in VERDICTS if v[1] == "observation"]
    say("\n== SUMMARY (every verdict class counted) ==")
    say(f"gates PASS {sum(v[2] for v in g)} / FAIL {sum(not v[2] for v in g)} | "
        f"construction PASS {sum(v[2] for v in c)} / FAIL {sum(not v[2] for v in c)} | "
        f"falsifiers failed-as-registered {sum(not v[2] for v in f)} / passed(BROKEN) {sum(v[2] for v in f)} | "
        f"observations {len(o)} | total {len(VERDICTS)}")
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "mass_gap_line_exact_checks_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")
