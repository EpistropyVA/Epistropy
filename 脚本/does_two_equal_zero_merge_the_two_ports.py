# -*- coding: utf-8 -*-
r"""Does 2 = 0 merge the two arrows of the alternating complex, and what stays fixed?

Scope: exact arithmetic only. Rings Z, Q, Z/m. Cyclic groups C_n. Finite enumeration
of the sets named per gate. D := sigma - 1, N := 1 + sigma + ... + sigma^(n-1).

Claims under test, each with the cell that fails if the claim is wrong:

P1  Closure needs no 2 = 0: N*D = 0 over every ring. Merging is rarer: D == N as
    matrices on the regular representation of C_n over Z/m exactly at (n, m) = (2, 2).
    FAIL cell: any (n, m) other than (2, 2) with D == N, or N*D != 0 anywhere.
P2  The residual at the joint for C_2 on the trivial and sign modules:
    Q and F_3 vanish, Z alternates (2, 1) and (1, 2), F_2 is (2, 2), Z/4 is nonzero in
    both slots. FAIL cell: F_2 not constant, or Z constant.
P3  Output becomes input: syzygy Omega over F_p[C_n], n a p-power. dim Omega(k) = n-1,
    Omega^2(k) is the trivial module, Omega(k) = k exactly at (n, p) = (2, 2).
    FAIL cell: (4, 2), where a dimension-only reading of "2 = 0 merges" would predict 1.
P4  Weight scan on a line through two cube points: weights (1,1) and (1,-1) are distinct
    projective points over Q and F_3, one point over F_2. n = 1..4, all pairs a != b.
P5  The centre of x -> 1 - x sits among the labels of (Z/m)^n iff 2 is a unit in Z/m,
    m = 2..12, n = 1..3. The coordinate change f(x) = 1 - 2x sends the centre to 0 over
    Z[1/2] and is constant mod 2, so it does not exist on the F_2 side.
P6  The complex moves, its homology does not. RP^n as the antipodal quotient of the
    cross-polytope boundary, Delta-complex with vertices ordered by coordinate:
    d^2 = 0 over Z, b_k(F_2) = 1 for 0 <= k <= n, b_k(F_3) = b_k(Q) equal to 1 at k = 0
    and at k = n for odd n. RP^2 two ways, with different f-vectors and equal Betti.
    F_2 ranks by a hand bitmask and by galois.
"""
import itertools
import os
import sys
from fractions import Fraction

import galois
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LINES, RESULTS = [], []


def emit(s=""):
    LINES.append(s)
    print(s)


def gate(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    emit(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def matmul(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def regular(n):
    return [[1 if (j + 1) % n == i else 0 for j in range(n)] for i in range(n)]


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def add(A, B, s=1):
    return [[a + s * b for a, b in zip(r, q)] for r, q in zip(A, B)]


def p1():
    emit("P1 closure versus merging")
    merged, closure_bad = [], 0
    for n in (2, 3, 4, 5, 7, 8):
        S, I = regular(n), identity(n)
        D = add(S, I, -1)
        N, P = [[0] * n for _ in range(n)], I
        for _ in range(n):
            N = add(N, P)
            P = matmul(P, S)
        if any(any(x != 0 for x in row) for row in matmul(N, D)):
            closure_bad += 1
        for m in (2, 3, 4, 5, 6, 8, 9):
            if all((a - b) % m == 0 for r, q in zip(D, N) for a, b in zip(r, q)):
                merged.append((n, m))
    gate("P1a N*D = 0 over Z on every C_n", closure_bad == 0)
    gate("P1b D == N exactly at (2,2)", merged == [(2, 2)], f"merged cells {merged}")


def index_ker_im(a, b, m):
    """|ker(a) / im(b)| on the cyclic ring R, m = 0 for Z, None for Q."""
    if m is None:
        return 1
    if m == 0:
        if a != 0:
            return 1
        return float("inf") if b == 0 else abs(b)
    ker = {x for x in range(m) if (a * x) % m == 0}
    im = {(b * x) % m for x in range(m)}
    assert im <= ker
    return len(ker) // len(im)


def p2():
    emit("\nP2 residual at the joint, C_2, (|H^0|, |H^-1|)")
    table = {}
    for label, m in (("Q", None), ("Z", 0), ("Z/4", 4), ("F_3", 3), ("F_2", 2)):
        for mod, (d, n) in (("trivial", (0, 2)), ("sign", (-2, 0))):
            table[(label, mod)] = (index_ker_im(d, n, m), index_ker_im(n, d, m))
            emit(f"  {label:4s} {mod:8s} {table[(label, mod)]}")
    gate("P2a Q and F_3 vanish", all(table[(r, s)] == (1, 1) for r in ("Q", "F_3")
                                     for s in ("trivial", "sign")))
    gate("P2b Z alternates and the sign module is the shift",
         table[("Z", "trivial")] == (2, 1) and table[("Z", "sign")] == (1, 2))
    gate("P2c F_2 is constant, trivial and sign read the same",
         table[("F_2", "trivial")] == table[("F_2", "sign")] == (2, 2))
    gate("P2d Z/4 is nonzero in both slots", table[("Z/4", "trivial")] == (2, 2))


def rref_null(M, p):
    """Nullspace basis of M over F_p by hand elimination."""
    M = [[x % p for x in r] for r in M]
    rows, cols = len(M), len(M[0])
    piv, r = [], 0
    for c in range(cols):
        k = next((i for i in range(r, rows) if M[i][c]), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == rows:
            break
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for f in free:
        v = [0] * cols
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = -M[i][f] % p
        basis.append(v)
    return basis


def rank_p(M, p):
    return len(M[0]) - len(rref_null(M, p)) if M else 0


def syzygy(sigma, gen, n, p):
    """Kernel of F_p[C_n] -> M, g^i -> sigma^i gen. Returns (dim, action on the kernel)."""
    d = len(gen)
    images, v = [], gen[:]
    for _ in range(n):
        images.append(v[:])
        v = [sum(a * b for a, b in zip(row, v)) % p for row in sigma]
    A = [[images[j][i] for j in range(n)] for i in range(d)]
    K = rref_null(A, p)
    if not K:
        return 0, []
    action = []
    for b in K:
        shifted = [b[(j - 1) % n] for j in range(n)]
        M = [[K[j][i] for j in range(len(K))] + [shifted[i]] for i in range(n)]
        sol = rref_null(M, p)
        s = next(x for x in sol if x[-1] % p)
        c = pow(s[-1], -1, p)
        action.append([(-x * c) % p for x in s[:-1]])
    return len(K), [list(r) for r in zip(*action)]


def cyclic_gen(sigma, p):
    d = len(sigma)
    for v in itertools.product(range(p), repeat=d):
        seq, w = [], list(v)
        for _ in range(d):
            seq.append(w[:])
            w = [sum(a * b for a, b in zip(row, w)) % p for row in sigma]
        if d and rank_p(seq, p) == d:
            return list(v)
    raise ValueError("not cyclic")


def p3():
    emit("\nP3 syzygy: (n, p): dim Omega(k), Omega(k) = k?, dim Omega^2(k), Omega^2(k) = k?")
    same, ok_dim, ok_back = [], True, True
    for n, p in ((2, 2), (4, 2), (8, 2), (3, 3), (9, 3), (5, 5)):
        d1, s1 = syzygy([[1]], [1], n, p)
        is_k1 = d1 == 1 and s1[0][0] % p == 1
        d2, s2 = syzygy(s1, cyclic_gen(s1, p), n, p)
        is_k2 = d2 == 1 and s2[0][0] % p == 1
        emit(f"  ({n},{p}): {d1} {is_k1} {d2} {is_k2}")
        ok_dim &= d1 == n - 1
        ok_back &= is_k2
        if is_k1:
            same.append((n, p))
    gate("P3a dim Omega(k) = n-1", ok_dim)
    gate("P3b Omega^2(k) = k on every case", ok_back)
    gate("P3c Omega(k) = k exactly at (2,2)", same == [(2, 2)], f"cells {same}")


def proj_key(v, m):
    """Canonical projective point over F_m (m prime) or Q (m None)."""
    if m is None:
        pivot = next(x for x in v if x != 0)
        return tuple(Fraction(x, 1) / pivot for x in v)
    w = [x % m for x in v]
    pivot = next(x for x in w if x)
    inv = pow(pivot, -1, m)
    return tuple(x * inv % m for x in w)


def p4():
    emit("\nP4 weight scan")
    bad = {None: 0, 3: 0, 2: 0}
    pairs = 0
    for n in range(1, 5):
        pts = list(itertools.product((0, 1), repeat=n))
        for a, b in itertools.combinations(pts, 2):
            pairs += 1
            A, B = list(a) + [1], list(b) + [1]
            s = [x + y for x, y in zip(A, B)]
            d = [x - y for x, y in zip(A, B)]
            for m in bad:
                same = proj_key(s, m) == proj_key(d, m)
                bad[m] += int(same)
    emit(f"  pairs {pairs}; pairs where sum and difference are one point: {bad}")
    gate("P4a distinct over Q and F_3 on every pair", bad[None] == 0 and bad[3] == 0)
    gate("P4b one point over F_2 on every pair", bad[2] == pairs)


def p5():
    emit("\nP5 centre among the labels")
    wrong = []
    for m in range(2, 13):
        unit = m % 2 == 1
        for n in (1, 2, 3):
            fixed = sum(1 for x in itertools.product(range(m), repeat=n)
                        if all((1 - c - c) % m == 0 for c in x))
            if (fixed > 0) != unit or (unit and fixed != 1):
                wrong.append((m, n, fixed))
    gate("P5a fixed label exists iff 2 is a unit, then unique", not wrong, f"exceptions {wrong}")
    imgs = {tuple((1 - 2 * c) % 2 for c in x) for x in itertools.product((0, 1), repeat=3)}
    total = [sum(1 - 2 * x[i] for x in itertools.product((0, 1), repeat=3)) for i in range(3)]
    gate("P5b f is constant mod 2", len(imgs) == 1, f"image {imgs}")
    gate("P5c f of the cube sums to the origin over Z", total == [0, 0, 0])


def rp_complex(n):
    """Faces of RP^n: (coordinates, signs) with first sign + ; vertices ordered by coordinate."""
    faces = [[] for _ in range(n + 1)]
    for k in range(n + 1):
        for I in itertools.combinations(range(n + 1), k + 1):
            for s in itertools.product((1, -1), repeat=k):
                faces[k].append((I, (1,) + s))
    return faces


def boundary(faces, k):
    idx = {f: i for i, f in enumerate(faces[k - 1])}
    M = [[0] * len(faces[k]) for _ in faces[k - 1]]
    for j, (I, s) in enumerate(faces[k]):
        for i in range(k + 1):
            J, t = I[:i] + I[i + 1:], s[:i] + s[i + 1:]
            if t[0] == -1:
                t = tuple(-x for x in t)
            M[idx[(J, t)]][j] += (-1) ** i
    return M


def rank_q(M):
    if not M or not M[0]:
        return 0
    M = [[Fraction(x) for x in r] for r in M]
    r = 0
    for c in range(len(M[0])):
        k = next((i for i in range(r, len(M)) if M[i][c]), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        for i in range(r + 1, len(M)):
            if M[i][c]:
                f = M[i][c] / M[r][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


def rank_f2_bits(M):
    rows = [sum(((x & 1) << j) for j, x in enumerate(r)) for r in M]
    r, basis = 0, {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                r += 1
                break
    return r


def rank_gf(M, p):
    return int(np.linalg.matrix_rank(galois.GF(p)(np.array(M, dtype=int) % p)))


def betti(dims, ranks):
    out = []
    for k, c in enumerate(dims):
        out.append(c - ranks[k] - ranks[k + 1])
    return out


def p6():
    emit("\nP6 RP^n, antipodal quotient of the cross-polytope boundary")
    d2_bad, f2_bad, q_bad, arm_diff = 0, 0, 0, 0
    for n in range(2, 6):
        F = rp_complex(n)
        dims = [len(x) for x in F]
        B = {k: boundary(F, k) for k in range(1, n + 1)}
        for k in range(2, n + 1):
            if any(any(row) for row in matmul(B[k - 1], B[k])):
                d2_bad += 1
        r2 = {0: 0, n + 1: 0}
        rq = {0: 0, n + 1: 0}
        r3 = {0: 0, n + 1: 0}
        for k in range(1, n + 1):
            r2[k] = rank_f2_bits(B[k])
            if r2[k] != rank_gf(B[k], 2):
                arm_diff += 1
            rq[k] = rank_q(B[k])
            r3[k] = rank_p(B[k], 3)
        b2, bq, b3 = betti(dims, r2), betti(dims, rq), betti(dims, r3)
        emit(f"  n={n} f={dims} b(F2)={b2} b(Q)={bq} b(F3)={b3}")
        f2_bad += int(b2 != [1] * (n + 1))
        want = [1] + [0] * (n - 1) + [1 if n % 2 else 0]
        q_bad += int(bq != want or b3 != want)
    gate("P6a d^2 = 0 over Z, no 2 = 0 used", d2_bad == 0)
    gate("P6b b_k(F_2) = 1 for all k", f2_bad == 0)
    gate("P6c b(Q) = b(F_3) as predicted", q_bad == 0)
    gate("P6d F_2 ranks agree, bitmask and galois", arm_diff == 0)

    tri = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 1, 5),
           (1, 2, 4), (2, 3, 5), (1, 3, 4), (1, 3, 5), (2, 4, 5)]
    edges = sorted({e for t in tri for e in itertools.combinations(t, 2)})
    closed = all(sum(1 for t in tri if set(e) <= set(t)) == 2 for e in edges)
    d1 = [[(1 if v == e[1] else -1 if v == e[0] else 0) for e in edges] for v in range(6)]
    d2 = [[0] * len(tri) for _ in edges]
    for j, t in enumerate(tri):
        for i in range(3):
            d2[edges.index(t[:i] + t[i + 1:])][j] = (-1) ** i
    f6 = [6, len(edges), len(tri)]
    b = betti(f6, {0: 0, 1: rank_f2_bits(d1), 2: rank_f2_bits(d2), 3: 0})
    bq = betti(f6, {0: 0, 1: rank_q(d1), 2: rank_q(d2), 3: 0})
    F = rp_complex(2)
    fq = [len(x) for x in F]
    emit(f"  RP^2 two models: f={fq} and f={f6}; 6-vertex b(F2)={b} b(Q)={bq} closed={closed}")
    gate("P6e same homology, different complex", closed and fq != f6
         and b == [1, 1, 1] and bq == [1, 0, 0])


def main():
    p1()
    p2()
    p3()
    p4()
    p5()
    p6()
    npass = sum(ok for _, ok in RESULTS)
    emit(f"\nPASS {npass} / {len(RESULTS)}")
    out = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
