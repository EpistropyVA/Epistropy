# Discrete horizon = boundary of the union of lattice cells whose centre lies in a ball of radius R.
# Readable objects on it are integer-addressable: sites and edges (S0); square interiors (0.x,0.x) need 1/2 (next period).
# P: SC surface squares / 4piR^2 -> 3/2 (staircase mean |nx|+|ny|+|nz|); SC surface edges / 4piR^2 -> 3 (E = 2F);
#    BCC (truncated octahedra) geometric area ratio markedly closer to 1. FAIL: SC square ratio not -> 1.5.
import numpy as np, math

def sc(R):
    L = int(R) + 3
    g = np.arange(-L, L + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    inside = X**2 + Y**2 + Z**2 <= R * R
    F = 0
    for ax in range(3):
        for s in (1, -1):
            F += np.count_nonzero(inside & ~np.roll(inside, -s, axis=ax))
    return F, 2 * F

def bcc(R):
    # doubled coordinates: sites have all-even or all-odd coordinates; cubic lattice constant 1
    L = 2 * int(R) + 6
    g = np.arange(-L, L + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    site = ((X % 2 == 0) & (Y % 2 == 0) & (Z % 2 == 0)) | ((X % 2 == 1) & (Y % 2 == 1) & (Z % 2 == 1))
    inside = site & (X**2 + Y**2 + Z**2 <= 4 * R * R)
    outside_site = site & ~inside
    def shifted(a, d):
        b = a
        for ax, k in enumerate(d):
            if k: b = np.roll(b, -k, axis=ax)
        return b
    Fsq = sum(np.count_nonzero(inside & shifted(outside_site, d))
              for d in [(2,0,0),(-2,0,0),(0,2,0),(0,-2,0),(0,0,2),(0,0,-2)])
    Fhex = sum(np.count_nonzero(inside & shifted(outside_site, d))
               for d in [(a,b,c) for a in (1,-1) for b in (1,-1) for c in (1,-1)])
    s = math.sqrt(2) / 4                      # truncated-octahedron edge for cell volume 1/2
    area = Fsq * s * s + Fhex * (3 * math.sqrt(3) / 2) * s * s
    E = (4 * Fsq + 6 * Fhex) / 2
    return area, Fsq, Fhex, E

print(" R  | SC squares/4piR^2  SC edges/4piR^2 | BCC area/4piR^2  BCC faces/4piR^2  BCC edges/4piR^2")
for R in (5, 10, 20, 40):
    S = 4 * math.pi * R * R
    F, E = sc(R)
    a, fs, fh, e = bcc(R)
    print(f"{R:3d} | {F / S:17.5f} {E / S:16.5f} | {a / S:15.5f} {(fs + fh) / S:16.5f} {e / S:16.5f}")
print("analytic SC limit: mean over sphere of |nx|+|ny|+|nz| = 3/2")
# general dimension: orientation-averaged ratio f_d = d*E|n_1| = 2*kappa(d-1)/kappa(d), kappa(n) = unit n-ball volume
import sympy as sp
kappa = lambda n: sp.pi ** sp.Rational(n, 2) / sp.gamma(sp.Rational(n, 2) + 1)
print(" d | f_d = 2*kappa(d-1)/kappa(d) | float | rational with power-of-2 denominator?")
for n in range(1, 10):
    f = sp.nsimplify(sp.simplify(2 * kappa(n - 1) / kappa(n)))
    dyadic = bool(f.is_rational) and set(sp.factorint(sp.Rational(f).q)) <= {2}
    print(f"{n:2d} | {str(f):24s} | {float(f):.6f} | {dyadic}")
