"""Is the trace axis (boundary-tomography anchor 迹轴4D核观察轴) the same G-module as the
kernel line Z·1 of Z^4 -> Z^3, e_i -> t_i (W³ four axes)?

Scope: O_h (48 signed 3x3 permutation matrices) acting on
  V3 = Z^3, V4 = Z^4 (two candidate actions), End(V4) (conjugation).
Coefficients: Z, Q, F_2.

Pre-registered (written before running):
  expected PASS: P1 T equivariant under signed action rho_eps (48/48)
                 P2 character of 1 under rho_eps == eps (48/48)
                 P3 identity matrix I4 in End(V4) fixed by conjugation (48/48) -> trivial char
                 P4 eps restricted to ker eps (=T_d) trivial; ker eps == T_d as class list
                 P5 mod 2 every character (eps, det, sgn pi) trivial
  expected FAIL (these are the readings, not errors):
                 F1 T equivariant under UNSIGNED rho_pi            -> FAIL on 24/48 (eps=-1)
                 F2 1 fixed by rotation group O (abstractly S4)     -> FAIL on 12/24 (6C4+6C2')
                 F3 ker(T mod 2) == F2·1                            -> FAIL (dim 3)
                 F4 Q·(1,1,1) in V3 is an O_h-invariant line        -> FAIL (stabiliser 12, orbit 4 lines)
"""
import itertools
import numpy as np

t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])  # rows t_i
T = t.T  # 3x4, columns t_i
ONE = np.ones(4, dtype=int)

def oh():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            g = np.zeros((3, 3), dtype=int)
            for i in range(3):
                g[i, p[i]] = s[i]
            out.append(g)
    return out

def perm_sign(pi):
    s, seen = 1, set()
    for i in range(len(pi)):
        if i in seen:
            continue
        j, L = i, 0
        while j not in seen:
            seen.add(j); j = pi[j]; L += 1
        if L % 2 == 0:
            s = -s
    return s

def signed_perm(g):
    pi, eps_list = [], []
    for i in range(4):
        v = g @ t[i]
        for j in range(4):
            if (v == t[j]).all():
                pi.append(j); eps_list.append(1); break
            if (v == -t[j]).all():
                pi.append(j); eps_list.append(-1); break
    assert len(set(eps_list)) == 1, "eps not uniform"
    return pi, eps_list[0]

def P(pi):
    M = np.zeros((4, 4), dtype=int)
    for i, j in enumerate(pi):
        M[j, i] = 1
    return M

G = oh()
rows = []
for g in G:
    pi, eps = signed_perm(g)
    det3 = int(round(np.linalg.det(g)))
    rows.append(dict(g=g, pi=pi, eps=eps, sgn=perm_sign(pi), det=det3,
                     rho_eps=eps * P(pi), rho_pi=P(pi)))

res = []
def rep(name, ok, detail):
    res.append((name, ok, detail))

# sanity: det3 = eps*sgn
assert all(r['det'] == r['eps'] * r['sgn'] for r in rows)

# P1 / F1 equivariance
n1 = sum((T @ r['rho_eps'] == r['g'] @ T).all() for r in rows)
rep('P1 T∘rho_eps == g∘T', n1 == 48, f'{n1}/48')
bad = [r for r in rows if not (T @ r['rho_pi'] == r['g'] @ T).all()]
rep('F1 T∘rho_pi == g∘T (unsigned)', len(bad) == 0,
    f'{48-len(bad)}/48 hold; failures all eps=-1: {all(r["eps"]==-1 for r in bad)}; #eps=-1: {sum(r["eps"]==-1 for r in rows)}')

# kernel over Q
rk = np.linalg.matrix_rank(T)
rep('ker_Q T == Q·1 (rank T = 3 and T·1 = 0)', rk == 3 and not (T @ ONE).any(), f'rank={rk}')

# P2 character of 1 under rho_eps
n2 = sum((r['rho_eps'] @ ONE == r['eps'] * ONE).all() for r in rows)
rep('P2 rho_eps(g)·1 == eps(g)·1', n2 == 48, f'{n2}/48; eps nontrivial on {sum(r["eps"]==-1 for r in rows)}')
n2b = sum((r['rho_pi'] @ ONE == ONE).all() for r in rows)
rep('   rho_pi(g)·1 == 1 (unsigned: trivial)', n2b == 48, f'{n2b}/48')

# P3 trace cap: identity in End(V4) under conjugation; diag vector in Sym^2
I4 = np.eye(4, dtype=int)
n3 = sum((r['rho_eps'] @ I4 @ r['rho_eps'].T == I4).all() for r in rows)
rep('P3 rho_eps I4 rho_eps^-1 == I4 (trace axis trivial)', n3 == 48, f'{n3}/48')
# trace functional invariance on random integer matrix
rng = np.random.default_rng(0)
M = rng.integers(-5, 6, (4, 4))
n3b = sum(np.trace(r['rho_eps'] @ M @ r['rho_eps'].T) == np.trace(M) for r in rows)
rep('   tr invariant under conjugation', n3b == 48, f'{n3b}/48')
# 1⊗1 in V4⊗V4 (outer product) transforms by eps^2 = 1
O11 = np.outer(ONE, ONE)
n3c = sum((r['rho_eps'] @ O11 @ r['rho_eps'].T == O11).all() for r in rows)
rep('   1⊗1 in V4⊗V4 fixed (eps^2=1)', n3c == 48, f'{n3c}/48')

# subgroups
kerE = [r for r in rows if r['eps'] == 1]
kerD = [r for r in rows if r['det'] == 1]
kerS = [r for r in rows if r['sgn'] == 1]
def inT_d(r):  # T_d = symmetries preserving the tetrahedron {t1..t4} as a set (no sign)
    return r['eps'] == 1
rep('P4 |ker eps| = 24 and eps|ker eps trivial on 1', len(kerE) == 24 and
    all((r['rho_eps'] @ ONE == ONE).all() for r in kerE), f'|ker eps|={len(kerE)}')
# ker eps preserves vertex set {t_i} (T_d), ker det = rotations O
pres = sum(all(any((r['g'] @ t[i] == t[j]).all() for j in range(4)) for i in range(4)) for r in rows)
rep('   #elements mapping {t_i} to itself == 24 == |ker eps|', pres == 24 and
    all(all(any((r['g'] @ t[i] == t[j]).all() for j in range(4)) for i in range(4)) for r in kerE), f'{pres}')
# pi restricted to ker eps and to ker det: both bijective onto S4
rep('   pi: ker eps -> S4 bijective', len({tuple(r['pi']) for r in kerE}) == 24, '')
rep('   pi: O=ker det -> S4 bijective', len({tuple(r['pi']) for r in kerD}) == 24, '')
# F2 rotation group fixes 1?
fixO = sum((r['rho_eps'] @ ONE == ONE).all() for r in kerD)
rep('F2 O (rotations ≅ S4) fixes 1 under rho_eps', fixO == 24,
    f'{fixO}/24; on O char of 1 == sgn pi: {all(r["eps"]==r["sgn"] for r in kerD)}')
# G = ker sgn pi (=T_h, preserves T face set per main thread)
rep('   on G=ker sgn pi: char of 1 == det3 (= eps), nontrivial',
    all(r['eps'] == r['det'] for r in kerS) and any(r['eps'] == -1 for r in kerS),
    f'|G|={len(kerS)}, eps=-1 on {sum(r["eps"]==-1 for r in kerS)}')

# module comparison over Z, Q, F2 (rank-1 modules given by characters chi_triv, chi_eps)
# Q: <chi_triv, chi_eps> = (1/|G|) sum eps
ip = sum(r['eps'] for r in rows) / 48
rep('Q: <triv, eps> (0 => non-isomorphic)', True, f'{ip}')
# Z: Hom_G(Z_triv, Z_eps) = {a : a = eps(g) a for all g} = 0
homZ = [a for a in range(-3, 4) if all(a == r['eps'] * a for r in rows)]
rep('Z: Hom_G(Z_triv, Z_eps) == {0}', homZ == [0], f'{homZ}')
# F2: eps mod 2
rep('P5 F2: eps, det, sgn all ≡ 1 mod 2', all(r['eps'] % 2 == 1 and r['det'] % 2 == 1 and r['sgn'] % 2 == 1 for r in rows), '')
# rho_eps ≡ rho_pi mod 2 entrywise
rep('   F2: rho_eps ≡ rho_pi (mod 2) as matrices', all(((r['rho_eps'] - r['rho_pi']) % 2 == 0).all() for r in rows), '')

# F3 kernel mod 2
T2 = T % 2
kerF2 = [v for v in itertools.product([0, 1], repeat=4) if not ((T2 @ np.array(v)) % 2).any()]
dimk = int(np.log2(len(kerF2)))
imF2 = {tuple((T2 @ np.array(v)) % 2) for v in itertools.product([0, 1], repeat=4)}
rep('F3 ker(T mod 2) == F2·1', dimk == 1,
    f'dim ker = {dimk} (= even-weight vectors: {all(sum(v)%2==0 for v in kerF2)}); image = {sorted(imF2)}')
# Z-cokernel of T: index of image lattice in Z^3
idx = abs(round(np.linalg.det(T[:, :3])))
# image spanned by all four; compute via Smith-ish: lattice {a≡b≡c mod 2}
L = {tuple((T @ np.array(c))) for c in itertools.product(range(-2, 3), repeat=4)}
par = all(v[0] % 2 == v[1] % 2 == v[2] % 2 for v in L)
rep('   coker_Z T ≅ (Z/2)^2 (image = {a≡b≡c mod 2}, index 4) -> Tor term explains dim 3', par,
    f'image vectors all same parity: {par}; e.g. t1+t2={tuple(t[0]+t[1])}')

# F4 (1,1,1) in V3
d = np.array([1, 1, 1])
stab = sum(((r['g'] @ d == d).all() or (r['g'] @ d == -d).all()) for r in rows)
rep('F4 Q·(1,1,1) O_h-invariant line in V3', stab == 48, f'line stabiliser {stab}/48')
stab2 = sum((((r['g'] @ d) - d) % 2 == 0).all() for r in rows)
rep('   F2·(111) in F2^3 fixed by O_h mod 2', stab2 == 48, f'{stab2}/48')

with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
    f.write('# is_the_trace_axis_the_same_g_module_as_the_four_axis_kernel_line — results\n')
    f.write('# group: O_h (48), V4 actions rho_eps = eps·P_pi (W³ four axes) / rho_pi = P_pi (unsigned)\n\n')
    for name, ok, det in res:
        line = f"{'PASS' if ok else 'FAIL'} | {name} | {det}"
        print(line); f.write(line + '\n')
