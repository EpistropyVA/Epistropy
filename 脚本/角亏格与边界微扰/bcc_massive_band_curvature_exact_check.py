"""
bcc_massive_band_curvature_exact_check.py

EXACT upgrade of the numeric curvatures found by bcc_massive_band_curvature.py
(whose Stage B did not run). Verifies PRE-STATED closed-form candidates only
(A.5 discipline: candidates came from digit-matching; this script either
promotes them to exact theorems or refutes them).

Candidates (from the numeric table, |u|=1 convention, E(u)=E0+a|u|^2+O(u^4)):
  E=3        : a = -2                 (all three directions; isotropy numeric)
  E=7+2*sqrt7: a = (-17-7*sqrt7)/27   (checked at (100); isotropy numeric)
  E=7-2*sqrt7: a = (-17+7*sqrt7)/27   (checked at (100); isotropy numeric)
  E=1+2*sqrt2 (3-fold): H_eff eigenvalues {0,0,a} with
      (100): a = 1+sqrt2/2   (110): a = 3/2+7*sqrt2/8   (111): a = 5/3+sqrt2
  E=1-2*sqrt2 (3-fold): Galois conjugates (sqrt2 -> -sqrt2) of the above.

Method: reduced resolvent via LUsolve on (E0*I - H0 + P) (invertible: shifts
the target eigenspace only), no spectral decomposition of the complement.
Integer direction d, then a = A_d/|d|^2 (quadratic scaling; keeps the field).
"""
import importlib.util, os, sys, time
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_massive_band_curvature_exact_check_results.txt")

def log(msg=""):
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n"); f.flush()

open(OUT, "w").close()

spec = importlib.util.spec_from_file_location(
    "mbc", os.path.join(HERE, "bcc_massive_band_curvature.py"))
mbc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mbc)

t0 = time.time()
H0, Vx, Vy, Vz, Wx, Wy, Wz = mbc.build_matrices()
n = H0.shape[0]; I = sp.eye(n)
log("[setup] matrices loaded, %.1fs" % (time.time() - t0))

s2, s7 = sp.sqrt(2), sp.sqrt(7)
lam = sp.symbols("lam")

def exact_a_matrix(E0, d):
    """3x3 (or mxm) exact effective curvature matrix at band E0, integer dir d."""
    NS = (H0 - E0 * I).nullspace()
    V = sp.Matrix.hstack(*NS)
    Gm = sp.simplify(V.T * V)
    Gi = Gm.inv()
    P = V * Gi * V.T
    Vu = d[0]*Vx + d[1]*Vy + d[2]*Vz
    Wu = d[0]**2*Wx + d[1]**2*Wy + d[2]**2*Wz
    M = (E0 * I - H0) + P
    RHS = (I - P) * (Vu * V)
    X = M.LUsolve(RHS)
    X = (I - P) * X                      # stay in the complement
    B = V.T * Vu * X                     # = V^T Vu (E0-H0)^{-1}_perp Vu V
    W3 = V.T * Wu * V
    A = Gi * (-B - W3 / 2)
    return sp.simplify(A / sum(x*x for x in d))

def check(tag, E0, d, pred_evals):
    t = time.time()
    A = exact_a_matrix(E0, d)
    m = A.shape[0]
    cp = A.charpoly(lam).as_expr()
    target = sp.expand(sp.prod([(lam - p) for p in pred_evals]))
    ok = sp.simplify(sp.expand(cp) - target) == 0
    log("  %-34s dir=%s mult=%d  PRED %s  ->  %s  (%.1fs)" % (
        tag, d, m, pred_evals, "EXACT-CONFIRMED" if ok else "REFUTED", time.time()-t))
    if not ok:
        log("    charpoly found: %s" % sp.simplify(cp))
    return ok

log("[nondegenerate bands]")
r1 = check("E=3", sp.Integer(3), (1,0,0), [sp.Integer(-2)])
r1b = check("E=3", sp.Integer(3), (1,1,1), [sp.Integer(-2)])
r2 = check("E=7+2sqrt7", 7+2*s7, (1,0,0), [sp.Rational(-17,27) - sp.Rational(7,27)*s7])
r3 = check("E=7-2sqrt7", 7-2*s7, (1,0,0), [sp.Rational(-17,27) + sp.Rational(7,27)*s7])

log("[degenerate 3-fold bands: predicted H_eff spectrum {0,0,a(dir)}]")
preds_p = {(1,0,0): 1 + s2/2, (1,1,0): sp.Rational(3,2) + sp.Rational(7,8)*s2,
           (1,1,1): sp.Rational(5,3) + s2}
res = []
for d, ap in preds_p.items():
    res.append(check("E=1+2sqrt2", 1+2*s2, d, [0, 0, ap]))
    am = ap.subs(s2, -s2)
    res.append(check("E=1-2sqrt2", 1-2*s2, d, [0, 0, am]))

allok = all([r1, r1b, r2, r3] + res)
log("")
log("[VERDICT] %s  (total %.1fs)" % ("ALL CANDIDATES EXACT-CONFIRMED" if allok
    else "AT LEAST ONE REFUTED -- see above", time.time() - t0))
