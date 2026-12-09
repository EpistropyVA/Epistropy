"""Are the eight octonion basis elements and the eight Cl(0,8) generators one set?

Construction: for a in the octonion basis {e0=1, e1..e7}, gamma_a(x, y) = (a*y, -conj(a)*x) on O+O = R^16.
Octonions: Cayley-Dickson over quaternions, same convention as s0_merge_glue_and_grading.py (C5).
Claims:
  C1 gamma_a gamma_b + gamma_b gamma_a = -2 delta_ab I for all 64 ordered pairs (Clifford Cl(0,8))
     -> the unit e0 is a generator like the other seven; index set of generators = octonion basis
  C2 gamma_i gamma_0 = diag(-L_i, conj-side) restricted to first half is -L_{e_i} (left multiplication)
     -> e0 is the 'e8' of Cl(0,7) ~ Cl^0(0,8), e_i -> e_i e_8: the even-subalgebra map singles out the unit
  C3 the seven L_{e_i} on O satisfy Cl(0,7): L_i^2 = -I, L_i L_j = -L_j L_i
  C4 the unit is fixed by every algebra automorphism: no automorphism of O moves e0 (checked on the
     1344-type sign-permutation candidates: all signed permutations of the 8 basis elements that preserve
     the product table fix e0), while a signed permutation swapping gamma_0 and gamma_1 preserves C1
     -> Cl(0,8) sees eight equal generators; the octonion product does not
Falsification arm F: drop the conjugate (gamma_a = (a*y, -a*x)) -> imaginary a gives gamma^2 = +I, C1 FAILs.
"""
import itertools
import numpy as np


def qmul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0)


def qconj(a):
    return (a[0], -a[1], -a[2], -a[3])


def omul(x, y):
    a, b = x[:4], x[4:]
    c, d = y[:4], y[4:]
    left = tuple(p - q for p, q in zip(qmul(a, c), qmul(qconj(d), b)))
    right = tuple(p + q for p, q in zip(qmul(d, a), qmul(b, qconj(c))))
    return left + right


def oconj(x):
    return (x[0],) + tuple(-v for v in x[1:])


E = [tuple(int(i == k) for i in range(8)) for k in range(8)]


def L(a):
    return np.array([omul(a, e) for e in E], dtype=int).T


def gamma(a, conj=True):
    La = L(a)
    Lc = L(oconj(a)) if conj else La
    Z = np.zeros((8, 8), dtype=int)
    return np.block([[Z, La], [-Lc, Z]])


I16, I8 = np.eye(16, dtype=int), np.eye(8, dtype=int)
res = []

G = [gamma(e) for e in E]
ok1 = all(np.array_equal(G[a] @ G[b] + G[b] @ G[a], -2 * (a == b) * I16) for a in range(8) for b in range(8))
res.append(("C1 {gamma_a} over the octonion basis (unit included) satisfy Cl(0,8), 64/64 pairs", ok1))

ok2 = all(np.array_equal((G[i] @ G[0])[:8, :8], -L(E[i])) and not (G[i] @ G[0])[:8, 8:].any()
          for i in range(1, 8))
res.append(("C2 gamma_i gamma_0 acts on the first half as -L_{e_i} (block diagonal)", ok2))

Ls = [L(E[i]) for i in range(1, 8)]
ok3 = all(np.array_equal(Ls[i] @ Ls[j] + Ls[j] @ Ls[i], -2 * (i == j) * I8) for i in range(7) for j in range(7))
res.append(("C3 L_{e_1..e_7} satisfy Cl(0,7)", ok3))

table = {(i, j): omul(E[i], E[j]) for i in range(8) for j in range(8)}


def apply_signed(perm, signs, x):
    out = [0] * 8
    for k in range(8):
        out[perm[k]] += signs[k] * x[k]
    return tuple(out)


auto_count, moves_unit = 0, 0
for perm in itertools.permutations(range(8)):
    for signs in itertools.product((1, -1), repeat=8):
        if signs[0] == -1 and perm[0] == 0:
            continue
        f = lambda x: apply_signed(perm, signs, x)
        if all(f(table[i, j]) == omul(f(E[i]), f(E[j])) for i in range(8) for j in range(8)):
            auto_count += 1
            moves_unit += perm[0] != 0
swap = [1, 0, 2, 3, 4, 5, 6, 7]
H = [G[swap[a]] for a in range(8)]
ok_swap = all(np.array_equal(H[a] @ H[b] + H[b] @ H[a], -2 * (a == b) * I16) for a in range(8) for b in range(8))
print(f"signed-permutation automorphisms of O: {auto_count} · moving e0: {moves_unit}")
res.append(("C4 signed-perm automorphisms of O never move e0, while swapping gamma_0, gamma_1 keeps Cl(0,8)",
            auto_count > 0 and moves_unit == 0 and ok_swap))

Gn = [gamma(e, conj=False) for e in E]
okF = all(np.array_equal(Gn[a] @ Gn[b] + Gn[b] @ Gn[a], -2 * (a == b) * I16) for a in range(8) for b in range(8))
res.append(("F  without the conjugate the Clifford relations fail (falsification arm)", not okF))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}")
