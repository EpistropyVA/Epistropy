"""How many isomorphism types among the 64 twist classes H^2((Z/2)^3; F_2)?  (Fano机制 §4b ⟦锚:六十四个线积扭曲⟧)

Object: real twisted group algebras A_s = R^s[(Z/2)^3], e_x e_y = (-1)^{s(x,y)} e_{x+y}, s a normalized 2-cocycle.
Two readings of "isomorphism type":
  (a) graded: classes up to GL(3,2) relabelling of the index group  -> orbits of GL(3,2) on H^2
  (b) ungraded real algebra: Wedderburn type  (+) M_k(D), D in {R, C, H}
Arms
  arm 1 (brute force, bitmask): enumerate all normalized 2-cochains s: V x V -> F2 with s(0,*)=s(*,0)=0 (49 free bits),
         keep cocycles, quotient by coboundaries of normalized 1-cochains; class key = canonical min over coset.
  arm 2 (theory): class <-> quadratic map q(x) = s(x,x) (function V -> F2); representatives = 64 upper-triangular
         bilinear forms. Check: arm-1 classes and arm-2 keys are in bijection, and GL(3,2) orbit tables agree.
Calibration (can FAIL): Cl(3,0), Cl(2,1), Cl(1,2), Cl(0,3) (p generators square +1) must read
  M2(C), M2(R)+M2(R), M2(C), H+H.
Pre-registered expectation for (a): 5 orbits (rank-0: zero / nonzero linear; rank-2: hyperbolic / elliptic / parabolic).
"""
import itertools
from collections import Counter

import numpy as np

V = list(range(8))
def dot(a, b):
    return bin(a & b).count("1") & 1

# ---------------- arm 1: brute-force H^2 via cocycles modulo coboundaries ----------------
pairs = [(x, y) for x in range(1, 8) for y in range(1, 8)]          # 49 normalized entries
pidx = {p: i for i, p in enumerate(pairs)}
def s_of(bits, x, y):
    if x == 0 or y == 0:
        return 0
    return (bits >> pidx[(x, y)]) & 1

# cocycle condition: s(y,z) + s(x+y,z) + s(x,y+z) + s(x,y) = 0 ; build as linear system over F2 (rows = bitmasks)
rows = []
for x, y, z in itertools.product(V, repeat=3):
    m = 0
    for (a, b) in ((y, z), (x ^ y, z), (x, y ^ z), (x, y)):
        if a and b:
            m ^= 1 << pidx[(a, b)]
    if m:
        rows.append(m)

def nullspace_f2(rows, n):
    # returns basis of {v : popcount(r & v) even for all r}
    piv = {}
    for r in rows:
        for c in sorted(piv, reverse=True):
            if (r >> c) & 1:
                r ^= piv[c]
        if r:
            c = r.bit_length() - 1
            for k in list(piv):
                if (piv[k] >> c) & 1:
                    piv[k] ^= r
            piv[c] = r
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = 1 << f
        for c, r in piv.items():
            if (r >> f) & 1:
                v |= 1 << c
        basis.append(v)
    return basis

Zb = nullspace_f2(rows, 49)
# coboundaries of normalized 1-cochains g (g(0)=0): (dg)(x,y) = g(x)+g(y)+g(x+y)
Bb = []
for i in range(1, 8):
    m = 0
    for (x, y) in pairs:
        if ((x == i) + (y == i) + ((x ^ y) == i)) & 1:
            m |= 1 << pidx[(x, y)]
    Bb.append(m)
def span(basis):
    out = {0}
    for b in basis:
        out |= {v ^ b for v in out}
    return out
Zs, Bs = span(Zb), span(Bb)
print(f"arm1: dim Z2 = {len(Zb)} (|Z|={len(Zs)}), |B2| = {len(Bs)}, |H2| = {len(Zs)//len(Bs)}")
assert all(b in Zs for b in Bs)
key1 = {z: min(z ^ b for b in Bs) for z in Zs}
classes1 = sorted(set(key1.values()))
assert len(classes1) == 64

# ---------------- arm 2: quadratic-map invariant ----------------
def qmap(bits):
    return tuple(s_of(bits, x, x) for x in V)
q_of_class = {c: qmap(c) for c in classes1}
assert len(set(q_of_class.values())) == 64, "q(x)=s(x,x) does not separate classes"
# upper-triangular bilinear representatives
def bilinear_bits(a):  # a: dict (i,j) i<=j -> 0/1 on basis bits
    m = 0
    for (x, y) in pairs:
        v = 0
        for (i, j), aij in a.items():
            if aij and (x >> i) & 1 and (y >> j) & 1:
                v ^= 1
        if v:
            m |= 1 << pidx[(x, y)]
    return m
tri = [(i, j) for i in range(3) for j in range(i, 3)]
reps2 = [bilinear_bits(dict(zip(tri, bs))) for bs in itertools.product((0, 1), repeat=6)]
assert all(r in Zs for r in reps2)
assert len({key1[r] for r in reps2}) == 64, "bilinear reps not a transversal"
print("arm2: 64 upper-triangular bilinear forms are cocycles and hit 64 distinct arm-1 classes")

# ---------------- (a) GL(3,2) orbits ----------------
GL = []
for cols in itertools.product(range(1, 8), repeat=3):
    a, b, c = cols
    if len({a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c} - {0}) == 7:
        GL.append(cols)
assert len(GL) == 168
def apply(g, x):
    a, b, c = g
    return (a if x & 1 else 0) ^ (b if x & 2 else 0) ^ (c if x & 4 else 0)
def act_bits(g, bits):
    m = 0
    for (x, y) in pairs:
        if s_of(bits, apply(g, x), apply(g, y)):
            m |= 1 << pidx[(x, y)]
    return m
orb1 = {}
for c in classes1:
    o = frozenset(key1[act_bits(g, c)] for g in GL)
    orb1[o] = o
orbits1 = list(orb1)
def act_q(g, q):
    return tuple(q[apply(g, x)] for x in V)
qs = set(q_of_class.values())
orbits2 = {frozenset(act_q(g, q) for g in GL) for q in qs}
sizes1 = sorted(len(o) for o in orbits1); sizes2 = sorted(len(o) for o in orbits2)
print(f"(a) GL(3,2) orbits on H2: arm1 {len(orbits1)} sizes {sizes1} | arm2 {len(orbits2)} sizes {sizes2}")
assert sizes1 == sizes2 and sum(sizes1) == 64

# ---------------- (b) real algebra type ----------------
def structure(bits):
    L = np.zeros((8, 8, 8))  # L[x] = left mult by e_x
    for x in V:
        for y in V:
            L[x][x ^ y, y] = (-1) ** s_of(bits, x, y)
    # structure constants check: associativity
    for x in V:
        for y in V:
            assert np.allclose(L[x] @ L[y], (-1) ** s_of(bits, x, y) * L[x ^ y])
    comm = [[(s_of(bits, x, y) + s_of(bits, y, x)) & 1 for y in V] for x in V]
    rad = [x for x in V if all(comm[x][y] == 0 for y in V)]
    # center = span e_r, r in rad; decompose via regular rep of a generic central element
    rng = np.random.default_rng(0)
    zc = sum(rng.normal() * L[r] for r in rad)
    ev = np.linalg.eigvals(zc)
    # central idempotent blocks <-> eigenvalue clusters of zc; complex pairs mean C-type centre component
    vals = []
    for e in ev:
        if not any(abs(e - v) < 1e-6 for v in vals):
            vals.append(e)
    real_blocks = [v for v in vals if abs(v.imag) < 1e-9]
    cplx_blocks = [v for v in vals if v.imag > 1e-9]
    # trace-form signature of each real block: build projector via polynomial in zc
    blocks = []
    Tr = np.array([[np.trace(L[x] @ L[y]) for y in V] for x in V])
    # block dims from multiplicities
    for v in real_blocks + cplx_blocks:
        mult = sum(1 for e in ev if abs(e - v) < 1e-6)
        blocks.append((v, mult))
    sig_total = int(round(sum(np.sign(np.linalg.eigvalsh(Tr)))))
    return len(rad), sorted(len(real_blocks) * [0]) and None, real_blocks, cplx_blocks, blocks, sig_total

def wedderburn(bits):
    nrad, _, rb, cb, blocks, sig = structure(bits)
    # each block: real eigenvalue v with multiplicity m -> component of real dim m, centre R
    #             complex pair -> component of real dim 2m, centre C -> M_k(C), 2k^2 = 2m
    comps = []
    L = np.zeros((8, 8, 8))
    for x in V:
        for y in V:
            L[x][x ^ y, y] = (-1) ** s_of(bits, x, y)
    rng = np.random.default_rng(0)
    comm_rad = [x for x in V if all(((s_of(bits, x, y) + s_of(bits, y, x)) & 1) == 0 for y in V)]
    zc = sum(rng.normal() * L[r] for r in comm_rad)
    for v, m in blocks:
        if abs(v.imag) < 1e-9:
            # projector onto this central idempotent block: Lagrange polynomial in zc over distinct eigenvalues
            others = [u for u, _ in blocks if abs(u - v) > 1e-6]
            P = np.eye(8, dtype=complex)
            for u in others:
                P = P @ (zc - u * np.eye(8)) / (v - u)
                if abs(u.imag) > 1e-9:
                    P = P @ (zc - np.conj(u) * np.eye(8)) / (v - np.conj(u))
            P = P.real
            e = P[:, 0]  # idempotent element coordinates (P applied to e_0 = unit)
            # restricted trace form on block f*A: basis f*e_x
            Fx = [sum(e[z] * L[z] for z in V) @ L[x] for x in V]
            B = np.array([[np.trace(Fx[i] @ Fx[j]) for j in V] for i in V])
            w = np.linalg.eigvalsh((B + B.T) / 2)
            pos, neg = int((w > 1e-6).sum()), int((w < -1e-6).sum())
            k = int(round(np.sqrt(m)))
            if k * k == m and pos - neg > 0:
                comps.append(f"M{k}(R)")
            else:
                mh = int(round(np.sqrt(m / 4)))
                comps.append(f"M{mh}(H)" if mh > 1 else "H")
        else:
            k = int(round(np.sqrt(m)))  # complex block: real dim 2m, M_k(C) with 2k^2 = 2m
            comps.append(f"M{k}(C)" if k > 1 else "C")
    comps = [c.replace("M1(R)", "R") for c in comps]
    return "+".join(sorted(comps))

def clifford_bits(p, q):
    sq = [0] * p + [1] * q  # e_i^2 = +1 for i<p, -1 otherwise
    def sgn(x, y):
        # product of basis blades e_x e_y with anticommuting generators: count swaps + squares
        s = 0
        for i in range(3):
            if (y >> i) & 1:
                s += bin(x >> (i + 1)).count("1")  # generators in x with index > i to pass
        s += sum(sq[i] for i in range(3) if (x >> i) & 1 and (y >> i) & 1)
        return s & 1
    m = 0
    for (x, y) in pairs:
        if sgn(x, y):
            m |= 1 << pidx[(x, y)]
    return m

expect = {(3, 0): "M2(C)", (2, 1): "M2(R)+M2(R)", (1, 2): "M2(C)", (0, 3): "H+H"}
print("calibration (Clifford, p gens square +1):")
cal_ok = True
for (p, q), exp in expect.items():
    b = clifford_bits(p, q)
    assert b in Zs
    got = wedderburn(b)
    ok = got == exp
    cal_ok &= ok
    print(f"  Cl({p},{q}): {got:14s} expected {exp:14s} {'PASS' if ok else 'FAIL'}")

types_by_class = {c: wedderburn(c) for c in classes1}
print(f"(b) ungraded real types over 64 classes: {len(set(types_by_class.values()))}")
for t, n in sorted(Counter(types_by_class.values()).items(), key=lambda kv: -kv[1]):
    print(f"   {t:16s} x{n}")
print("orbit -> type:")
for o in sorted(orbits1, key=len):
    ts = Counter(types_by_class[c] for c in o)
    print(f"   orbit size {len(o):2d}: {dict(ts)}")
print("CALIBRATION", "PASS" if cal_ok else "FAIL")
