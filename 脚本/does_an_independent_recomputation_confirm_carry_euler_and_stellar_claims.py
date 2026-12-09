"""Scope: measurement script, third person. Independent recomputation of three claims (A: Frobenius tower/carry cocycle,
B: connecting map pi_2(S^2)->pi_1(SO(2)) is x2, C: stellar subdivision = bipyramid).
Written from scratch; no other script consulted.
Run: python <this file> > <this file>_results.txt
"""
import itertools, math, sys
import numpy as np
import galois

OUT = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

# ------------------------------------------------------------------ A
P("=== A: tower F2 < F4 < F16 < F256 < F65536 ===")
GF = galois.GF(2**16)          # ambient; default irreducible poly
P("ambient GF(2^16) irreducible poly:", GF.irreducible_poly)
N = 2**16
ALL = GF(np.arange(N))
def q(n): return 2**(2**n)
def subfield_mask(n):
    """F_{q_n} := {x in ambient : x^(q_n) = x} (fixed set of Frobenius^(2^n))."""
    return np.array(ALL ** q(n) == ALL)
MASK = {n: subfield_mask(n) for n in range(0, 5)}
P("subfield sizes (|{x^q=x}|):", {n: int(MASK[n].sum()) for n in MASK}, " expected q_n =", {n: q(n) for n in MASK})
assert all(int(MASK[n].sum()) == q(n) for n in MASK)

def powmap(e):
    """x -> x^e on all ambient elements, as int array."""
    return np.array(ALL ** e, dtype=np.int64)
def compose(f, g):   # f o g
    return f[g]
IDM = np.arange(N, dtype=np.int64)

resA = {}
for n in (1, 2, 3):
    idxBig = np.nonzero(MASK[n+1])[0]     # F_{q_{n+1}}
    idxMid = np.nonzero(MASK[n])[0]       # F_{q_n}
    phi = powmap(q(n-1))                  # phi_n = x^(q_{n-1})
    # order on F_{q_{n+1}}
    cur = IDM.copy(); order = None
    for k in range(1, 9):
        cur = compose(phi, cur)
        if np.array_equal(cur[idxBig], idxBig):
            order = k; break
    # closure: phi maps F_{q_{n+1}} into itself
    closed = bool(MASK[n+1][phi[idxBig]].all())
    phi2 = compose(phi, phi)
    # restriction to F_{q_n}: nontrivial involution
    res_nontriv = not np.array_equal(phi[idxMid], idxMid)
    res_invol = np.array_equal(phi2[idxMid], idxMid)
    # phi^2 == Frobenius of F_{q_{n+1}}/F_{q_n} = x^(q_n) on F_{q_{n+1}}
    frob_up = powmap(q(n))
    phi2_is_frob = np.array_equal(phi2[idxBig], frob_up[idxBig])
    # Artin-Schreier
    Tr = GF.Zeros(N)
    cx = ALL.copy()
    tr_all = GF.Zeros(N)
    t = ALL.copy()
    for i in range(2**n):
        tr_all = tr_all + t
        t = t ** 2
    tr_all = np.array(tr_all, dtype=np.int64)
    # trace of elements of F_{q_n} must lie in F_2
    assert set(np.unique(tr_all[idxMid]).tolist()) <= {0, 1}
    C1 = [int(c) for c in idxMid if tr_all[c] == 1]
    xsq = np.array(ALL**2 + ALL, dtype=np.int64)   # x^2+x
    AS_ok = True; nroot_total = 0; c_without_root = 0
    for c in C1:
        roots = [int(x) for x in idxBig if xsq[x] == c]
        rootsMid = [x for x in roots if MASK[n][x]]
        if len(roots) != 2 or rootsMid: AS_ok = False
        nroot_total += len(roots)
        if not roots: c_without_root += 1
        for x in roots:
            if phi2[x] != (x ^ 1): AS_ok = False   # x+1 = xor 1 in char 2 integer repr
    # cocycle
    s = {0: IDM, 1: phi}
    def quot(sig):   # image in Gal(F_{q_n}/F_{q_{n-1}}) = {0,1}
        return 0 if np.array_equal(sig[idxMid], idxMid) else 1
    def sig_in_H(sig):  # H = {id, phi^2} on F_{q_{n+1}}
        if np.array_equal(sig[idxBig], idxBig): return 0
        if np.array_equal(sig[idxBig], phi2[idxBig]): return 1
        return None
    inv = lambda sg: np.argsort(sg)   # inverse permutation (ambient bijection)
    f = [[None, None], [None, None]]
    for a in (0, 1):
        for b in (0, 1):
            ab = a ^ b
            # f(a,b) = s(a) s(b) s(a+b)^{-1}; check it lies in H and read it
            # (inverse only valid on F_{q_{n+1}}: use the subfield permutation)
            sab = s[ab]
            # compute s(a)s(b) and compare with h o s(a+b), h in {id, phi^2}
            lhs = compose(s[a], s[b])
            found = None
            for h, hm in ((0, IDM), (1, phi2)):
                if np.array_equal(lhs[idxBig], compose(hm, sab)[idxBig]): found = h
            f[a][b] = found
    flat = [f[0][0], f[0][1], f[1][0], f[1][1]]
    carry = [x & y for x in (0, 1) for y in (0, 1)]
    # counter-arm: enumerate all automorphisms of F_{q_{n+1}} fixing F_{q_{n-1}} pointwise
    idxLow = np.nonzero(MASK[n-1])[0]
    gal = []
    for j in range(2**(n+1)):
        sg = powmap(2**j)
        if np.array_equal(sg[idxLow], idxLow): gal.append(j)
    invols_nontriv = []; invols_restr_only = []
    for j in gal:
        sg = powmap(2**j)
        r_nontriv = not np.array_equal(sg[idxMid], idxMid)
        r_invol = np.array_equal(compose(sg, sg)[idxMid], idxMid)
        g_invol = np.array_equal(compose(sg, sg)[idxBig], idxBig)
        if r_nontriv and g_invol: invols_nontriv.append(j)
        if r_nontriv and r_invol: invols_restr_only.append(j)
    P(f"-- n={n}: F_{q(n+1)}/F_{q(n)}/F_{q(n-1)}")
    P(f"   phi_n closed on F_q(n+1): {closed}; order on F_q(n+1) = {order} (expect 4)")
    P(f"   restriction to F_q(n): nontrivial={res_nontriv}, involution={res_invol}")
    P(f"   phi_n^2 == Frobenius x^q_n of F_q(n+1)/F_q(n): {phi2_is_frob}")
    P(f"   #c in F_q(n) with Tr=1: {len(C1)} (expect q_n/2={q(n)//2}); each has 2 roots in F_q(n+1), none in F_q(n), phi^2(x)=x+1 for all: {AS_ok}")
    P(f"   |Gal(F_q(n+1)/F_q(n-1))| by enumeration: {len(gal)}  exponents j (sigma=x^(2^j)): {gal}")
    P(f"   cocycle f(0,0),f(0,1),f(1,0),f(1,1) = {flat} ; carry x&y = {carry}; equal: {flat == carry}")
    P(f"   [COUNTER-ARM] sigma with nontrivial restriction & sigma^2=id (split sections): {len(invols_nontriv)} (expect 0) -> {'PASS-as-designed(0 found, arm FAILs to split)' if len(invols_nontriv)==0 else 'FOUND>=1 (reported as is)'}")
    P(f"   [note] weaker count, restriction-level involutions only (nontrivial, sigma^2=id on F_q(n) only): {len(invols_restr_only)} (these are phi, phi^3, both of order 4 on top)")
    resA[n] = dict(order=order, res=(res_nontriv and res_invol), frob=phi2_is_frob, AS=AS_ok,
                   cocycle=(flat == carry), split=len(invols_nontriv))
# hand example n=1
w = [int(x) for x in np.nonzero(MASK[1])[0] if x > 1]
P("hand ex. n=1: F4 = {0,1,%d,%d}; Tr(w)=w+w^2 = %d (expect 1); x->x^2 order on F16 = %d (expect 4)"
  % (w[0], w[1], int(GF(w[0]) + GF(w[0])**2), resA[1]['order']))
A_main = all(v['order']==4 and v['res'] and v['frob'] and v['AS'] and v['cocycle'] for v in resA.values())
A_arm = all(v['split']==0 for v in resA.values())

# ------------------------------------------------------------------ B
P("\n=== B: connecting map via TS^2 clutching ===")
def unwrap_winding(angles):
    d = np.diff(np.append(angles, angles[0]))
    d = (d + np.pi) % (2*np.pi) - np.pi
    return d.sum() / (2*np.pi)

def frame_from_inv(inv, u, v, h=1e-6):
    p0 = inv(u, v)
    e1 = (inv(u+h, v) - inv(u-h, v)) / (2*h)
    e2 = (inv(u, v+h) - inv(u, v-h)) / (2*h)
    return p0, e1/np.linalg.norm(e1), e2/np.linalg.norm(e2)

# chart Z ("z"): projection from north pole, inverse
def invZ(a, b):
    r2 = a*a + b*b
    return np.array([2*a, 2*b, r2-1]) / (r2+1)
# chart W: projection from south pole with conjugation (orientation-preserving), inverse
def invW(a, b):
    r2 = a*a + b*b
    return np.array([2*a, -2*b, 1-r2]) / (r2+1)
th = np.linspace(0, 2*np.pi, 4001)[:-1]
angs = []; dets = []; ori = []
for t in th:
    z = np.exp(1j*t)       # equator point in Z chart
    w = 1/z                # its coordinate in W chart (checked below)
    p1, a1, a2 = frame_from_inv(invZ, z.real, z.imag)
    p2, b1, b2 = frame_from_inv(invW, w.real, w.imag)
    assert np.allclose(p1, p2, atol=1e-6)      # same point on S^2
    g = np.array([[a1@b1, a1@b2], [a2@b1, a2@b2]])   # transition matrix between frames
    dets.append(np.linalg.det(g))
    ori.append((np.cross(a1, a2) @ p1, np.cross(b1, b2) @ p2))
    angs.append(np.arctan2(g[1, 0], g[0, 0]))
angs = np.array(angs)
windS2 = unwrap_winding(angs)
P("S^2 equator transition: det range [%.6f, %.6f] (expect 1: in SO(2)); orientation sign of frames (Z,W) = (%+.0f,%+.0f)"
  % (min(dets), max(dets), np.sign(ori[0][0]), np.sign(ori[0][1])))
P("S^2 winding number of transition S^1->SO(2): %.6f  (expect |.|=2 = chi(S^2))" % windS2)
# hand example: dw/dz = -1/z^2
hand = np.angle(-1/np.exp(1j*th)**2)
P("hand ex.: winding of arg(dw/dz)=arg(-1/z^2) on |z|=1: %.6f (expect -2)" % unwrap_winding(hand))
# arm 1: torus, frames from two different charts; embedding R=2,r=1
def torus(t1, t2):
    R, r = 2.0, 1.0
    return np.array([(R+r*np.cos(t2))*np.cos(t1), (R+r*np.cos(t2))*np.sin(t1), r*np.sin(t2)])
def torusA(a, b): return torus(a, b)                 # chart A: (theta1,theta2)
def torusB(a, b): return torus(a + b + 0.7, b + 1.3) # chart B: sheared, shifted (overlapping on the loop)
angsT = []
for t in th:
    # loop: theta2 = t at theta1 = 0.4 in chart A coordinates; chart B coords (a,b) with a+b+0.7=0.4, b+1.3=t
    b_ = t - 1.3; a_ = 0.4 - 0.7 - b_
    p1, a1, a2 = frame_from_inv(torusA, 0.4, t)
    p2, b1, b2 = frame_from_inv(torusB, a_, b_)
    assert np.allclose(p1, p2, atol=1e-6)
    # Gram-Schmidt both frames, so they are orthonormal
    def gs(x, y):
        y = y - (x@y)*x; return x, y/np.linalg.norm(y)
    a1, a2 = gs(a1, a2); b1, b2 = gs(b1, b2)
    g = np.array([[a1@b1, a1@b2], [a2@b1, a2@b2]])
    angsT.append(np.arctan2(g[1, 0], g[0, 0]))
windT2 = unwrap_winding(np.array(angsT))
P("[ARM1] T^2 (trivial tangent bundle, two overlapping charts, loop theta2): winding = %.6f (expect 0)" % windT2)
P("   note: T^2 has no 2-cap cover; this is the same clutching computation with the trivial bundle; 0 is expected for frames both defined globally along the loop. Whether a 'sum over loops' invariant is meant needs framework def. -> flagged, not judged.")
# arm 2
try:
    assert abs(round(windS2)) == 1, "winding == 1"
    arm2 = "assertion HELD (unexpected)"
except AssertionError as e:
    arm2 = "assertion FAILED as designed (winding=%.4f != 1)" % windS2
P("[ARM2] assert |winding|==1 ->", arm2)
# corollary: coker(x2)
snf = [[2]]
P("corollary: coker(Z --x2--> Z) order = |2| = %d -> Z/2 ; exact seq pi_2(SO3)=0 ->pi_2(S2)=Z --d--> pi_1(SO2)=Z -> pi_1(SO3) -> pi_1(S2)=0, so pi_1(SO3)=coker(d)=Z/%d (pi_2(SO3)=0, pi_1(S2)=0 taken as known inputs, not computed)"
  % (2, 2))
B_main = abs(abs(round(windS2)) - 2) == 0 and abs(windS2 - round(windS2)) < 1e-6
B_arm1 = abs(windT2) < 1e-6
B_arm2_fail = arm2.startswith("assertion FAILED")

# ------------------------------------------------------------------ C
P("\n=== C: stellar subdivision vs bipyramid ===")
def all_faces(vs, proper=False):
    vs = tuple(vs); out = set()
    for r in range(1, len(vs)+1 - (1 if proper else 0)):
        for c in itertools.combinations(vs, r): out.add(frozenset(c))
    return out
def join(K, L):
    Kx = set(K) | {frozenset()}; Lx = set(L) | {frozenset()}
    return {a | b for a in Kx for b in Lx if a | b}
def betti_f2(K):
    K = set(K); dim = max(len(s) for s in K) - 1
    by = {d: sorted([tuple(sorted(s)) for s in K if len(s) == d+1]) for d in range(dim+1)}
    def rank2(M):
        M = M.copy() % 2; r = 0; rows, cols = M.shape
        for c in range(cols):
            piv = None
            for i in range(r, rows):
                if M[i, c]: piv = i; break
            if piv is None: continue
            M[[r, piv]] = M[[piv, r]]
            for i in range(rows):
                if i != r and M[i, c]: M[i] ^= M[r]
            r += 1
            if r == rows: break
        return r
    ranks = {0: 0}
    for d in range(1, dim+1):
        idx = {s: i for i, s in enumerate(by[d-1])}
        M = np.zeros((len(by[d-1]), len(by[d])), dtype=np.uint8)
        for j, s in enumerate(by[d]):
            for i in range(len(s)):
                M[idx[s[:i]+s[i+1:]], j] = 1
        ranks[d] = rank2(M)
    ranks[dim+1] = 0
    return [len(by[d]) - ranks[d] - ranks[d+1] for d in range(dim+1)]
def fvec(K):
    m = max(len(s) for s in K); return [sum(1 for s in K if len(s) == r) for r in range(1, m+1)]

C_main = True; C_arm = True; C_beta_ok = True
for k in (1, 2, 3, 4):
    v = k+1; b = k+2
    bd = all_faces(range(k+2), proper=True)         # boundary of Delta^{k+1}
    sigma = frozenset(range(k+1))                   # old face Delta^k
    assert sigma in bd
    link = {r for r in (bd | {frozenset()}) if r and not (r & sigma) and (r | sigma) in bd} | {frozenset()}
    keep = {s for s in bd if not sigma <= s}
    new = set()
    for m in range(0, len(sigma)):                  # proper subsets alpha of sigma (incl. empty)
        for al in itertools.combinations(sorted(sigma), m):
            for rho in link:
                new.add(frozenset(al) | rho | {b})
    X = keep | new
    Sbd = all_faces(range(k+1), proper=True)        # boundary of Delta^k (vertices 0..k)
    S0 = {frozenset({v}), frozenset({b})}
    Y = join(Sbd, S0)
    same = (X == Y)                                  # identity on labels, v->v, b->b
    onlyX = len(X - Y); onlyY = len(Y - X)
    bx = betti_f2(X); by_ = betti_f2(Y)
    sph = [1] + [0]*(k-1) + [1]
    # counter-arm: no subdivision
    nvert_bd = len({x for s in bd for x in s})
    nvert_susp = len({x for s in join(Sbd, {frozenset({0}), frozenset({1})} if False else S0) for x in s})
    iso_no_sub = (fvec(bd) == fvec(Y))
    P(f"-- k={k}: |X| simplices={len(X)}, f(X)={fvec(X)}, f(Sigma bd D^k)={fvec(Y)}")
    P(f"   simplex-by-simplex X == bd(D^k)*{{v,b}} (identity on labels): {same} (only-in-X {onlyX}, only-in-Y {onlyY})")
    P(f"   F2 Betti X={bx}, Y={by_}, S^{k}={sph}: match={bx == sph and by_ == sph}")
    P(f"   [COUNTER-ARM] no subdivision: vertices bd(D^(k+1))={nvert_bd}, bd(D^k)*S0={nvert_susp}, difference={nvert_susp - nvert_bd} (expect 1 = b); f-vectors equal? {iso_no_sub}; isomorphic? {'no' if nvert_bd != nvert_susp else 'undecided'} (vertex counts differ)")
    # cross-polytope
    cross_k = None
    Bk = {frozenset({0}), frozenset({1})}                # bd beta^1 = S0 on vertices (0,1)
    Bs = [Bk]
    for j in range(2, k+2):
        Bs.append(join(Bs[-1], {frozenset({2*j-2}), frozenset({2*j-1})}))
    Bp = Bs[-1]                                          # bd beta^{k+1}
    Bprev = Bs[-2] if len(Bs) > 1 else None
    nv = [len({x for s in B_ for x in s}) for B_ in Bs]
    f1 = fvec(Bp)[1]
    P(f"   cross-polytope bd beta^(k+1): new vertices per level = {[nv[i+1]-nv[i] for i in range(len(nv)-1)] or 'n/a (k=0)'}; vertices={nv[-1]}; f1={f1}; 4*C(k+1,2)={4*math.comb(k+1,2)}; F2 Betti={betti_f2(Bp)}")
    C_main &= same
    C_beta_ok &= (bx == sph and by_ == sph and betti_f2(Bp) == sph and f1 == 4*math.comb(k+1, 2))
    C_arm &= (nvert_susp - nvert_bd == 1 and nvert_bd != nvert_susp)
    if k == 1:
        P("   hand ex. k=1: X edges =", sorted(tuple(sorted(map(str, s))) for s in X if len(s) == 2), "-> 4-cycle 0-b-1-2-0")

P("\n=== SUMMARY ===")
P(f"A claim: {'PASS' if A_main else 'FAIL'} | A counter-arm (0 split sections; designed to FAIL to split): {'FAIL-as-designed' if A_arm else 'UNEXPECTED >=1 found'}")
P(f"B claim: {'PASS' if B_main else 'FAIL'} (winding {windS2:.6f}) | arm1 T^2=0: {'PASS' if B_arm1 else 'FAIL'} | arm2 assert==1: {'FAIL-as-designed' if B_arm2_fail else 'UNEXPECTED hold'}")
P(f"C claim: {'PASS' if C_main and C_beta_ok else 'FAIL'} | C counter-arm (vertex diff 1, no iso): {'FAIL-as-designed' if C_arm else 'UNEXPECTED'}")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
