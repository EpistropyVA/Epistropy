"""
bcc_flat_mass_formula_test.py — test candidate m_flat = -(u_x u_y u_z)^2.

Three-point support so far (bcc_curvature_exact_v2): (100)->0, (110)->0,
(111)->-1/27. All are symmetry axes. This script tests two GENERIC directions
that break all point symmetry.

[Pre-registered predictions]  m_flat(d) = -(d_x d_y d_z)^2 / |d|^6
  d=(1,2,3): -36/2744 = -9/686
  d=(2,1,1): -4/216   = -1/54
NEGATIVE results reported as-is.

Method identical to v2 Dirac block: E0=-1 five-fold, M1 = i*G^{-1}(V^T Vu V),
M2 = G^{-1}(-V^T Vu X - V^T Wu V/2), masses = eigenvalues of M2 compressed
onto each M1 eigenspace; flat branch := slope-0 branch.
"""
import importlib.util, os, time
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_flat_mass_formula_test_results.txt")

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

E0 = sp.Integer(-1)
NS = (H - E0*I).nullspace()
V5 = sp.Matrix.hstack(*NS); G5 = V5.T*V5; G5i = G5.inv()
P5 = V5*G5i*V5.T

def flat_mass(d):
    nd = sp.Integer(sum(x*x for x in d))
    Vu = d[0]*Vx + d[1]*Vy + d[2]*Vz
    Wu = d[0]**2*Wx + d[1]**2*Wy + d[2]**2*Wz
    X = (E0*I - H + P5).LUsolve((I - P5)*(Vu*V5)); X = X - P5*X
    M1 = sp.I * (G5i*(V5.T*Vu*V5))
    M2 = G5i*(-(V5.T*Vu*X) - (V5.T*Wu*V5)/2)
    out = []
    for v, mult, vecs in M1.eigenvects():
        S = sp.Matrix.hstack(*vecs)
        Sh = S.conjugate().T
        comp = (Sh*G5*S).inv()*(Sh*G5*M2*S)
        mvals = [(sp.simplify(sp.expand(m/nd)), k)
                 for m, k in comp.eigenvals().items()]
        out.append((sp.simplify(v/sp.sqrt(nd)), mult, mvals))
    return sorted(out, key=lambda e: sp.default_sort_key(e[0]))

ok_all = True
# Round 2: candidate m_flat = e3*(12*e2-7)/3 in p,q,r = u_i^2 (p+q+r=1),
# fitted on {(111): -1/27, (123): -6/343, (211): -2/81} (2 indep constraints,
# 2 params — zero residual freedom). Fresh e2 values below are the real test.
#   d=(1,1,3): e2=19/121, e3=9/1331  -> PRED -1857/161051
#   d=(1,2,2): e2=8/27,   e3=16/729  -> PRED -496/19683
# Round 3: rational candidate m_flat = -e3/(3*e2). Matches ALL five nonzero
# points above ((111),(123),(211),(113),(122)); denominator 3*e2 is the same
# invariant as in the Fresnel cone speeds v±^2 = [1±sqrt(1-3*e2)]/3.
# Pre-registered fresh gates:
#   d=(1,3,5): e2=37/175,  e3=9/1715   -> PRED -15/1813
#   d=(2,3,4): e2=244/841, e3=576/24389 -> PRED -48/1769
for d, pred in [((1,2,3), sp.Rational(-9, 686)),
                ((2,1,1), sp.Rational(-1, 54)),
                ((1,1,3), sp.Rational(-1857, 161051)),
                ((1,2,2), sp.Rational(-496, 19683)),
                ((1,3,5), sp.Rational(-15, 1813)),
                ((2,3,4), sp.Rational(-48, 1769))]:
    t = time.time()
    log("dir %s   PRED flat mass = %s" % (str(d), pred))
    branches = flat_mass(d)
    flat = None
    for v, mult, mvals in branches:
        log("  slope %s (mult %d): masses %s" % (v, mult, mvals))
        if v == 0:
            flat = mvals
    if flat is None:
        log("  -> NO zero-slope branch found: candidate NOT TESTABLE here")
        ok_all = False
    else:
        got = [m for m, k in flat for _ in range(k)]
        hit = any(sp.simplify(m - pred) == 0 for m in got)
        log("  -> flat-branch masses %s vs PRED %s : %s" %
            (got, pred, "EXACT-CONFIRMED" if hit else "REFUTED"))
        ok_all = ok_all and hit
    log("  (%.1fs)" % (time.time() - t))

log("")
log("[VERDICT] m_flat = -(u_x u_y u_z)^2 : %s" %
    ("SUPPORTED at both generic directions" if ok_all else "REFUTED/INCOMPLETE"))
log("total %.1fs" % (time.time() - t00))
