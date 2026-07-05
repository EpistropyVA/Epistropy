"""
bcc_curvature_exact_v2.py — exact band curvatures + Dirac second-order masses.

Replaces two stalled attempts. Root cause of stalls: 20x20 symbolic linear
algebra over Q(sqrt r). Fix: rational-pair embedding — every X = X1 + sqrt(r)*X2
is a pair of rational matrices; solving (A1+sqrt(r)A2)x=b becomes a 40x40
RATIONAL LUsolve. No radical entries ever enter a big matrix operation.

[Pre-registered targets — candidates from the numeric sieve of
 bcc_massive_band_curvature.py AFTER correcting its factor-2 error
 (its numeric a = 2 * true a, since (E(k)+E(-k)-2E0)/k^2 = 2a):]
  T1  E=3        : a = -1 (dirs (100),(111))       [matches v411 exact a=-1]
  T2  E=7+2rt7   : a = (-17-7*sqrt7)/54  at (100)
  T3  E=7-2rt7   : a = (-17+7*sqrt7)/54  at (100)
  T4  E=1+2rt2 (3-fold): H_eff spectrum {0,0,a(dir)},
        a(100)=1/2+sqrt2/4, a(110)=3/4+7*sqrt2/16, a(111)=5/6+sqrt2/2
  T5  E=1-2rt2 (3-fold): Galois conjugates (sqrt2 -> -sqrt2) of T4
  D   E=-1 Dirac 5-fold, SECOND order: masses = eigenvalues of the
      compression of M2 onto each eigenspace of M1, where
      lambda(t) = t*nu(t), nu in spec(M1 + t*M2).  Gates:
      G1 flat branch acquires nonzero mass (pred YES)
      G2 masses in denominator {3,7,21} family (weak prior)
      G3 (111) two-fold cone merger: split or persist at 2nd order (no pred)
NEGATIVE results reported as-is.
"""
import importlib.util, os, time
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_curvature_exact_v2_results.txt")

def log(msg=""):
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n"); f.flush()

open(OUT, "w").close()

spec = importlib.util.spec_from_file_location(
    "mbc", os.path.join(HERE, "bcc_massive_band_curvature.py"))
mbc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mbc)

t00 = time.time()
H, Vx, Vy, Vz, Wx, Wy, Wz = mbc.build_matrices()
n = H.shape[0]; I = sp.eye(n)
log("[setup] %.1fs" % (time.time() - t00))

lam = sp.symbols("lam")

# ----- rational-pair algebra: X ~ X[0] + sqrt(r)*X[1], all rational ---------
def pmul(X, Y, r):
    return (X[0]*Y[0] + r*(X[1]*Y[1]), X[0]*Y[1] + X[1]*Y[0])
def padd(X, Y): return (X[0]+Y[0], X[1]+Y[1])
def psub(X, Y): return (X[0]-Y[0], X[1]-Y[1])
def pT(X): return (X[0].T, X[1].T)
def prat(M): return (M, sp.zeros(*M.shape))       # rational matrix -> pair
def psolve(A, B, r):
    m = A[0].shape[0]
    M = sp.Matrix.vstack(sp.Matrix.hstack(A[0], r*A[1]),
                         sp.Matrix.hstack(A[1], A[0]))
    R = sp.Matrix.vstack(B[0], B[1])
    X = M.LUsolve(R)
    return (X[:m, :], X[m:, :])
def pinv(A, r):
    m = A[0].shape[0]
    return psolve(A, (sp.eye(m), sp.zeros(m, m)), r)
def pexpr(X, r):
    return X[0] + sp.sqrt(r)*X[1]

def split_field(M, r):
    """small matrix with a+b*sqrt(r) entries -> pair of rational matrices"""
    s = sp.sqrt(r)
    M1 = sp.zeros(*M.shape); M2 = sp.zeros(*M.shape)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            e = sp.expand(sp.radsimp(M[i, j]))
            b = e.coeff(s); a = sp.simplify(e - b*s)
            M1[i, j], M2[i, j] = sp.nsimplify(a), sp.nsimplify(b)
    return (M1, M2)

DIRS = {(1,0,0): "(100)", (1,1,0): "(110)", (1,1,1): "(111)"}
def VuWu(d):
    Vu = d[0]*Vx + d[1]*Vy + d[2]*Vz
    Wu = d[0]**2*Wx + d[1]**2*Wy + d[2]**2*Wz
    return Vu, Wu, sum(x*x for x in d)

# ----- rational band (E0 in Q, any multiplicity) -----------------------------
def A_eff_rational(E0, d):
    NS = (H - E0*I).nullspace()
    V = sp.Matrix.hstack(*NS)
    G = V.T*V; Gi = G.inv(); P = V*Gi*V.T
    Vu, Wu, nd = VuWu(d)
    X = (E0*I - H + P).LUsolve((I - P)*(Vu*V))
    X = X - P*X
    B = V.T*Vu*X; W3 = V.T*Wu*V
    return (Gi*(-B - W3/2))/nd, V, G

# ----- quadratic-field band: E0 = c1 + c2*sqrt(r), minpoly x^2-tr*x+nm ------
def A_eff_pair(c1, c2, r, tr, nm, d, mult):
    q = H*H - tr*H + nm*I
    NS = q.nullspace()
    U = sp.Matrix.hstack(*NS)                     # rational, 20 x 2mult
    Hr = (U.T*U).inv()*(U.T*H*U)                  # small rational
    E0 = c1 + c2*sp.sqrt(r)
    Wns = (Hr - E0*sp.eye(Hr.shape[0])).nullspace()
    Wm = sp.Matrix.hstack(*Wns)                   # small, over Q(sqrt r)
    assert Wm.shape[1] == mult, "eigenspace dim %d != %d" % (Wm.shape[1], mult)
    Wp = split_field(Wm, r)
    V = (U*Wp[0], U*Wp[1])                        # 20 x mult pair
    # check H V = E0 V   (pair-wise)
    assert sp.simplify(H*V[0] - (c1*V[0] + r*c2*V[1])) == sp.zeros(n, mult)
    assert sp.simplify(H*V[1] - (c2*V[0] + c1*V[1])) == sp.zeros(n, mult)
    G = pmul(pT(V), V, r); Gi = pinv(G, r)
    P = pmul(pmul(V, Gi, r), pT(V), r)
    Vu, Wu, nd = VuWu(d)
    Apair = (c1*I - H + P[0], c2*I + P[1])
    VuV = (Vu*V[0], Vu*V[1])
    RHS = psub(VuV, pmul(P, VuV, r))
    X = psolve(Apair, RHS, r)
    X = psub(X, pmul(P, X, r))
    B = pmul(pT(V), (Vu*X[0], Vu*X[1]), r)
    W3 = pmul(pT(V), (Wu*V[0], Wu*V[1]), r)
    S = pmul(Gi, (-B[0] - W3[0]/2, -B[1] - W3[1]/2), r)
    return sp.expand(pexpr(S, r)/nd)

def verdict(tag, dirname, A, pred_evals):
    cp = sp.expand(A.charpoly(lam).as_expr())
    target = sp.expand(sp.prod([(lam - p) for p in pred_evals]))
    ok = sp.simplify(cp - target) == 0
    log("  %-14s %s  PRED %s -> %s" % (tag, dirname, pred_evals,
        "EXACT-CONFIRMED" if ok else "REFUTED"))
    if not ok:
        log("    found charpoly: %s" % sp.factor(cp))
    return ok

results = []
log("[T1] E=3 (nondegenerate, rational)")
for d in [(1,0,0), (1,1,1)]:
    t = time.time()
    A, _, _ = A_eff_rational(sp.Integer(3), d)
    results.append(verdict("E=3", DIRS[d], A, [sp.Integer(-1)]))
    log("    (%.1fs)" % (time.time()-t))

log("[T2/T3] E=7±2sqrt7 (nondegenerate, r=7, minpoly x^2-14x+21)")
for c2, pred in [(2, sp.Rational(-17,54) - sp.Rational(7,54)*sp.sqrt(7)),
                 (-2, sp.Rational(-17,54) + sp.Rational(7,54)*sp.sqrt(7))]:
    t = time.time()
    A = A_eff_pair(sp.Integer(7), sp.Integer(c2), 7, 14, 21, (1,0,0), 1)
    results.append(verdict("E=7%+d*sqrt7" % c2, "(100)", A, [pred]))
    log("    (%.1fs)" % (time.time()-t))

log("[T4/T5] E=1±2sqrt2 (3-fold, r=2, minpoly x^2-2x-7): spectrum {0,0,a(dir)}")
s2 = sp.sqrt(2)
preds = {(1,0,0): sp.Rational(1,2) + s2/4,
         (1,1,0): sp.Rational(3,4) + sp.Rational(7,16)*s2,
         (1,1,1): sp.Rational(5,6) + s2/2}
for c2 in [2, -2]:
    for d, ap in preds.items():
        t = time.time()
        A = A_eff_pair(sp.Integer(1), sp.Integer(c2), 2, 2, -7, d, 3)
        p = ap if c2 == 2 else ap.subs(s2, -s2)
        results.append(verdict("E=1%+d*sqrt2" % c2, DIRS[d], A, [0, 0, p]))
        log("    (%.1fs)" % (time.time()-t))

# ----- D: Dirac point E=-1, second order -------------------------------------
log("[D] E=-1 Dirac point, second-order masses (lambda = t*nu, nu in spec(M1+t*M2))")
E0 = sp.Integer(-1)
NS = (H - E0*I).nullspace()
V5 = sp.Matrix.hstack(*NS); G5 = V5.T*V5; G5i = G5.inv()
P5 = V5*G5i*V5.T
for d in DIRS:
    t = time.time()
    Vu, Wu, nd = VuWu(d)
    X = (E0*I - H + P5).LUsolve((I - P5)*(Vu*V5)); X = X - P5*X
    M1 = sp.I * (G5i*(V5.T*Vu*V5))          # first-order (G-self-adjoint)
    M2 = G5i*(-(V5.T*Vu*X) - (V5.T*Wu*V5)/2)
    log("  dir %s  (matrices built %.1fs)" % (DIRS[d], time.time()-t))
    t = time.time()
    evs = M1.eigenvects()
    for v, mult, vecs in sorted(evs, key=lambda e: sp.default_sort_key(e[0])):
        S = sp.Matrix.hstack(*vecs)
        Sh = S.conjugate().T
        comp = (Sh*G5*S).inv()*(Sh*G5*M2*S)
        mvals = list(comp.eigenvals().items())
        v_norm = sp.simplify(v/sp.sqrt(nd))          # slope, |u|=1
        m_norm = [(sp.simplify(sp.expand(m/nd)), k) for m, k in mvals]
        log("    nu0 (slope) = %s  (mult %d):  masses %s" %
            (v_norm, mult, m_norm))
    log("    (eigen+compress %.1fs)" % (time.time()-t))

log("")
log("[MASSIVE-BAND VERDICT] %s" % ("ALL %d EXACT-CONFIRMED" % len(results)
    if all(results) else "SOME REFUTED - see above"))
log("[gates] D-gates G1/G2/G3: read masses table above; verdicts in summary below.")
log("total %.1fs" % (time.time() - t00))
