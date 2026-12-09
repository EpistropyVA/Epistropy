"""Where the two fibres of the Klein quartic start: the place 2 and the place infinity
of Q(zeta_7), and how Gal = (Z/7)^x = Z/6 splits between them.

Question (V).  The Klein surface (complex fibre) and the curve over F8 (fibre at a
prime above 2) end at one object.  Do their starting points sit in different
dimensions, and can that be read off the fibres' dimensions?

Reading tested.  For an abelian extension, a place v has (g_v places above it) x
(local degree f_v) = [Q(zeta_7):Q] = 6, and a decomposition group D_v of order f_v.
  place 2   : g = 2, f = ord_7(2) = 3, D_2   = <2>  = {1,2,4}  (Frobenius x -> x^2)
  place inf : g = 3, f = 2,            D_inf = <-1> = {1,6}    (complex conjugation)
  => D_2 x D_inf = Z/6, D_2 ∩ D_inf = 1.  Fixed fields: Q(sqrt -7) (degree 2) and the
     real cubic Q(cos 2pi/7) (degree 3).  The two fibres start in degree 2 and degree 3
     and meet in degree 6.
Predictions registered before the run.
  T1  Phi_7 mod 2 = two irreducible cubics (g=2, f=3).
  T2  Phi_7 over R = three real quadratics, i.e. 6 non-real roots (g=3, f=2).
  T3  the Gauss sum zeta+zeta^2+zeta^4 is fixed by zeta->zeta^2 and moved by
      zeta->zeta^-1; it satisfies t^2+t+2 (discriminant -7).
      2cos(2pi/7) is fixed by zeta->zeta^-1, moved by zeta->zeta^2; min poly degree 3.
  T4  inside Aut(Klein) (order 168, reduced at 2 as in klein_quartic_reduced_at_two.py):
      the Singer generator D is conjugate to D^k exactly for k in {1,2,4} = D_2.
      The D_inf half (k = 6) is NOT inner: 7A != 7B.  So Aut absorbs D_2 as inner
      symmetry (the face rotation) and cannot absorb D_inf.
  T5  complex conjugation maps the curve to itself (integer coefficients) and sends D
      to D^-1: D_inf is realised on the surface as the orientation-reversing mirror.
Control.  T4 must be able to return a different set: the same test on the 3-cycle P
  (order 3) must give k in {1,2} (all of (Z/3)^x, since order-3 elements are real).
"""
import sys
import io
import itertools
from collections import deque

import numpy as np
import sympy as sp

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


t = sp.symbols('t')
phi7 = sp.cyclotomic_poly(7, t)
f2 = sp.Poly(phi7, t, modulus=2).factor_list()[1]
gate("T1 Phi_7 mod 2 = two irreducible cubics", sorted(f.degree() for f, _ in f2) == [3, 3],
     str([f.as_expr() for f, _ in f2]))
roots = np.roots([1] * 7)
gate("T2 Phi_7 has 0 real roots, 6 non-real (3 complex places)",
     sum(abs(r.imag) < 1e-12 for r in roots) == 0 and len(roots) == 6)
f7 = sp.Poly(phi7, t, modulus=7).factor_list()[1]
print(f"  (for the record) Phi_7 mod 7 = {[(f.as_expr(), m) for f, m in f7]}")

z = sp.exp(2 * sp.pi * sp.I / 7)
eta = z + z ** 2 + z ** 4
zn = np.exp(2j * np.pi / 7)
eta_n = zn + zn ** 2 + zn ** 4
eta_s2 = zn ** 2 + zn ** 4 + zn ** 8
eta_conj = np.conj(eta_n)
gate("T3 Gauss sum fixed by zeta->zeta^2", abs(eta_n - eta_s2) < 1e-12)
gate("T3 Gauss sum moved by zeta->zeta^-1", abs(eta_n - eta_conj) > 1e-6)
gate("T3 Gauss sum satisfies t^2+t+2 (disc -7)", abs(eta_n ** 2 + eta_n + 2) < 1e-12, f"eta = {eta_n:.6f}")
c = 2 * np.cos(2 * np.pi / 7)
c_s2 = 2 * np.cos(4 * np.pi / 7)
gate("T3 2cos(2pi/7) moved by zeta->zeta^2 and a root of t^3+t^2-2t-1",
     abs(c - c_s2) > 1e-6 and abs(c ** 3 + c ** 2 - 2 * c - 1) < 1e-12)

# ---- T4: conjugacy of D^k inside the 168 group, over F8 (same generators as the reduction script)
def fmul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1011 << (d - 3)
    return r


def fpow(a, n):
    r = 1
    for _ in range(n):
        r = fmul(r, a)
    return r


def mm(A, B):
    return tuple(fmul(A[3 * i], B[j]) ^ fmul(A[3 * i + 1], B[3 + j]) ^ fmul(A[3 * i + 2], B[6 + j])
                 for i in range(3) for j in range(3))


def det(A):
    a, b, c_, d, e, f, g, h, i = A
    return fmul(a, fmul(e, i) ^ fmul(f, h)) ^ fmul(b, fmul(d, i) ^ fmul(f, g)) ^ fmul(c_, fmul(d, h) ^ fmul(e, g))


I3 = (1, 0, 0, 0, 1, 0, 0, 0, 1)
zz = lambda k: fpow(2, k % 7)
D = (zz(4), 0, 0, 0, zz(2), 0, 0, 0, zz(1))
Pm = (0, 1, 0, 0, 0, 1, 1, 0, 0)
a = {k: zz(k) ^ zz(-k) for k in (1, 2, 4)}
A0 = tuple(a[(1, 2, 4)[(i + j) % 3]] for i in range(3) for j in range(3))
cc = mm(A0, A0)[0]
s = next(s for s in range(1, 8) if fmul(fmul(s, s), cc) == 1)
Ai = tuple(fmul(s, x) for x in A0)
if det(Ai) != 1:
    u = next(u for u in range(1, 8) if fmul(fpow(u, 3), det(Ai)) == 1)
    Ai = tuple(fmul(u, x) for x in Ai)
G = {I3}
q = deque([I3])
while q:
    X = q.popleft()
    for g in (D, Pm, Ai):
        Y = mm(X, g)
        if Y not in G:
            G.add(Y)
            q.append(Y)
gate("T4 liveness: group of order 168", len(G) == 168)


def power(M, k):
    R = I3
    for _ in range(k):
        R = mm(R, M)
    return R


def inv(M):
    return next(g for g in G if mm(g, M) == I3)


conjD = sorted(k for k in range(1, 7) if any(mm(mm(g, D), inv(g)) == power(D, k) for g in G))
gate("T4 D ~ D^k exactly for k in {1,2,4} (D_2 is inner; D_inf is not)", conjD == [1, 2, 4], f"k = {conjD}")
conjP = sorted(k for k in range(1, 3) if any(mm(mm(g, Pm), inv(g)) == power(Pm, k) for g in G))
gate("T4 control: the 3-cycle P ~ P^k for k in {1,2} (must differ from the D pattern)", conjP == [1, 2], f"k = {conjP}")

# ---- T5: complex conjugation on the surface
zc = np.exp(2j * np.pi / 7)
Dc = np.diag([zc ** 4, zc ** 2, zc])
gate("T5 conj(D) = D^-1 (complex conjugation realises the non-inner half)",
     np.allclose(np.conj(Dc), np.linalg.inv(Dc)))
rng = np.random.default_rng(1)
Fc = lambda v: v[0] ** 3 * v[1] + v[1] ** 3 * v[2] + v[2] ** 3 * v[0]
ok = True
for _ in range(20):
    x, y = rng.normal(size=2) + 1j * rng.normal(size=2)
    # solve for w on the curve: w^3 x + x^3 y + y^3 w = 0 is cubic in w
    ws = np.roots([x, 0, y ** 3, x ** 3 * y])
    for w in ws:
        p = np.array([x, y, w])
        ok &= abs(Fc(p)) < 1e-8 and abs(Fc(np.conj(p))) < 1e-8
gate("T5 complex conjugation maps curve points to curve points (60 points)", ok)

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
