# -*- coding: utf-8 -*-
"""C2 independent: nilpotency index t of augmentation ideal I of F_p[G], G = (+) Z/p^{m_i}.
Tier A (direct, group basis): elements of F_p[G] = arrays of shape (p^m1,...,p^mr) mod p.
  I^1 := span{ g - e : g in G }  (definition of augmentation ideal, as vectors).
  I^k := span{ (g - e) * v : g in S, v in basis(I^{k-1}) }   S = canonical generators
     (valid since I^{k-1} is an ideal and every a in I is sum c_h h (s-e)).
  For |G| <= 81 additionally uses S = ALL of G (no generator argument at all).
  t = first k with dim I^k = 0. Ranks by own mod-p Gaussian elimination.
Tier B (|G| too large for tier A): t computed as max degree of nonzero monomial + 1, where the nilpotency
  of (x_j - 1) in each cyclic factor is MEASURED by repeated multiplication in F_p[Z/p^m]
  and the tensor-product structure F_p[A x B] = F_p[A] (x) F_p[B] is used. (Flagged: not fully direct.)
No closed form is used to produce t; the closed form is only compared afterwards."""
import itertools, sys, time
import numpy as np

def rref_mod_p(M, p):
    """Return row-reduced basis (rows) of row space of M mod p."""
    M = M.copy() % p
    rows, cols = M.shape
    r = 0
    inv = [0] + [pow(a, p - 2, p) for a in range(1, p)]
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        k = r + nz[0]
        if k != r:
            M[[r, k]] = M[[k, r]]
        M[r] = (M[r] * inv[M[r, c]]) % p
        col = M[:, c].copy(); col[r] = 0
        nzr = np.nonzero(col)[0]
        if nzr.size:
            M[nzr] = (M[nzr] - np.outer(col[nzr], M[r])) % p
        r += 1
    return M[:r]

def tierA(ms, p, use_all_group):
    shape = tuple(p ** m for m in ms)
    N = int(np.prod(shape))
    def shift(vecs, g):  # multiply by group element g (tuple of exponents)
        A = vecs.reshape((-1,) + shape)
        for ax, s in enumerate(g):
            if s:
                A = np.roll(A, s, axis=ax + 1)
        return A.reshape(len(vecs), N)
    elems = list(itertools.product(*[range(n) for n in shape]))
    e = np.zeros(N, dtype=np.int64); e[0] = 1
    # I^1 = span{g - e}
    rows = []
    for g in elems:
        v = np.zeros(N, dtype=np.int64)
        v[np.ravel_multi_index(g, shape)] += 1
        v[0] -= 1
        rows.append(v)
    B = rref_mod_p(np.array(rows), p)
    assert len(B) == N - 1
    if use_all_group:
        S = [g for g in elems if any(g)]
    else:
        S = [tuple(1 if i == j else 0 for i in range(len(ms))) for j in range(len(ms))]
    k = 1
    dims = [N, len(B)]
    while len(B):
        stacked = np.vstack([(shift(B, g) - B) % p for g in S])
        B = rref_mod_p(stacked, p)
        k += 1
        dims.append(len(B))
    return k, dims

def cyclic_nilp(n, p):
    """nilpotency index of (x-1) in F_p[Z/n], measured by repeated cyclic multiplication"""
    u = np.zeros(n, dtype=np.int64); u[1 % n] += 1; u[0] -= 1; u %= p
    cur = np.zeros(n, dtype=np.int64); cur[0] = 1
    k = 0
    while cur.any():
        cur = (np.roll(cur, 1) - cur) % p
        k += 1
    return k

def tierB(ms, p):
    ns = [cyclic_nilp(p ** m, p) for m in ms]
    # monomial prod (x_j-1)^{a_j} nonzero iff a_j < n_j for all j (tensor product of nonzero vectors)
    # I^k spanned by G-translates of monomials of degree k => t = sum(n_j - 1) + 1
    return sum(n - 1 for n in ns) + 1, ns

def main():
    out = []
    LIMIT_A = 729
    cnt = 0; agree = 0; tierA_cnt = 0; bad = []
    for p in (2, 3, 5):
        for r in (1, 2, 3):
            for ms in itertools.product((1, 2, 3), repeat=r):
                if list(ms) != sorted(ms, reverse=True):
                    continue
                cnt += 1
                N = p ** sum(ms)
                cf = 1 + sum(p ** m - 1 for m in ms)
                tB, ns = tierB(ms, p)
                line = f"p={p} ms={ms} |G|={N} closed={cf} tierB={tB}"
                ok = (tB == cf)
                if N <= LIMIT_A:
                    t0 = time.time()
                    tA, dims = tierA(ms, p, use_all_group=False)
                    line += f" tierA(gens)={tA}"
                    ok = ok and tA == cf and tA == tB
                    if N <= 81:
                        tA2, dims2 = tierA(ms, p, use_all_group=True)
                        line += f" tierA(allG)={tA2}"
                        ok = ok and tA2 == tA and dims2 == dims
                    line += f" ({time.time()-t0:.1f}s)"
                    tierA_cnt += 1
                agree += ok
                if not ok:
                    bad.append(ms)
                line += "  OK" if ok else "  MISMATCH"
                out.append(line); print(line, flush=True)
    out.append(f"total vectors={cnt}; agree={agree}; tierA-covered={tierA_cnt}; mismatches={bad}")
    txt = "\n".join(out)
    print(out[-1])
    open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8').write(txt + "\n")

if __name__ == "__main__":
    main()
