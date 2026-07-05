"""
bcc_flat_mass_symbolic_proof.py — symbolic (all-direction) proof of

    m_flat(u) = - u_x^2 u_y^2 u_z^2 / ( 3 (u_x^2 u_y^2 + u_y^2 u_z^2 + u_z^2 u_x^2) )

for the zero-slope branch of the E=-1 five-fold Dirac point (second order).

Key enabler: the reduced-resolvent inverse R = (E0*I - H + P5)^{-1} is a
CONSTANT rational matrix (direction-independent), so the whole chain stays
polynomial in symbolic u=(x,y,z):
  Vu = x*Vx+y*Vy+z*Vz (linear), Wu = x^2*Wx+... (quadratic)
  X  = R*(I-P5)*(Vu*V5), X -= P5*X                     (linear entries)
  N1 = V5^T*Vu*V5  (5x5 real, linear)  — flat vector w spans ker(N1)
  M2raw = -(V5^T*Vu*X) - (V5^T*Wu*V5)/2                (quadratic entries)
  m_flat = (w^T G5 M2c w)/(w^T G5 w),  M2c = G5^{-1} M2raw  =>  use
  m_flat = (w^T M2raw w)/(w^T G5 w)    [since G5*G5^{-1}=I]
Claim reduces to the polynomial identity
  3*(x^2*y^2+y^2*z^2+z^2*x^2) * (w^T M2raw w) + x^2*y^2*z^2 * (w^T G5 w) = 0.
Verified by sympy expand — an actual proof over all directions, not sampling.
"""
import importlib.util, os, time
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_flat_mass_symbolic_proof_results.txt")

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
x, y, z = sp.symbols("x y z", real=True)

E0 = sp.Integer(-1)
NS = (H - E0*I).nullspace()
V5 = sp.Matrix.hstack(*NS); G5 = V5.T*V5
P5 = V5*G5.inv()*V5.T
R = (E0*I - H + P5).inv()          # constant rational 20x20
log("[stage 0] projector + rational resolvent inverse  %.1fs" % (time.time()-t00))

t = time.time()
Vu = x*Vx + y*Vy + z*Vz
Wu = x**2*Wx + y**2*Wy + z**2*Wz
X = R*((I - P5)*(Vu*V5)); X = sp.expand(X - P5*X)
N1 = sp.expand(V5.T*Vu*V5)                       # 5x5, linear entries
M2raw = sp.expand(-(V5.T*(Vu*X)) - (V5.T*(Wu*V5))/2)   # 5x5, quadratic
log("[stage 1] symbolic N1, M2raw built  %.1fs" % (time.time()-t))

t = time.time()
ker = N1.nullspace()
log("[stage 2] ker(N1): dim %d over Q(x,y,z)  %.1fs" % (len(ker), time.time()-t))
assert len(ker) == 1, "generic flat branch not 1-dim?"
w = ker[0]
den = sp.lcm([sp.denom(sp.together(e)) for e in w])
w = sp.expand(sp.simplify(w*den))                # polynomial vector
log("  flat vector (cleared denominators): %s" % str(w.T))

t = time.time()
num = sp.expand((w.T*M2raw*w)[0, 0])
gram = sp.expand((w.T*G5*w)[0, 0])
e2h = x**2*y**2 + y**2*z**2 + z**2*x**2
claim = sp.expand(3*e2h*num + x**2*y**2*z**2*gram)
ok = (claim == 0)
log("[stage 3] identity 3*e2*(w'M2 w) + (xyz)^2*(w'G w) == 0 : %s  (%.1fs)"
    % ("PROVED" if ok else "FAILED", time.time()-t))
if not ok:
    log("  residual: %s" % sp.factor(claim))
    log("  ratio -num/gram (should be (xyz)^2/(3 e2)): %s"
        % sp.factor(sp.cancel(-num/gram)))

log("")
log("[VERDICT] m_flat = -(xyz)^2 / (3(x^2y^2+y^2z^2+z^2x^2)) : %s"
    % ("THEOREM (symbolic, all directions)" if ok else "NOT PROVED — see residual"))
log("total %.1fs" % (time.time() - t00))
