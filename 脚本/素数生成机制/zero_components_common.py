"""Shared: exact G(-3;z1,z2,z3) as integer Laurent polynomial via mod-p DFT on mu_29^3 + CRT.
G = coeff y^6 of charpoly(B), B = H(z)+3I, H = sum_R T(R) z^R (T from which_side_lights_frobenius_split_vs_inversion.T).
Laurent exponents per coordinate a priori in [-14,14] -> 29 exponents -> DFT of order 29 is exact.
Cache: zero_components_G_coeffs.json  {"i,j,k": coeff} with exponents shifted by +14.
CAUTION (rebuilding H without importing W): each cell's 20 triangle labels must be the translate of cell 0's
labels, not assigned by absolute parity. Absolute-parity labelling breaks flatness (y^4 coefficient != 0).
Construction lives in prime_generation_L_scan.build_transfer_blocks_L3, not in any docstring."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import flint
import which_side_lights_frobenius_split_vs_inversion as W

N = 29; OFF = 14
CACHE = os.path.join(HERE, 'zero_components_G_coeffs.json')
T = {R: np.array(B, dtype=np.int64) for R, B in W.T.items()}


def primes_1mod(n, count, start=2**60):
    out = []; k = (start - 1) // n
    while len(out) < count:
        p = k * n + 1
        if flint.fmpz(p).is_prime():
            out.append(p)
        k += 1
    return out


def prim_root_of_order(p, n):
    for g in range(2, 1000):
        h = pow(g, (p - 1) // n, p)
        if h != 1:
            return h


def G_grid_mod_p(p):
    """values G at (h^a,h^b,h^c), a,b,c in 0..28, mod p."""
    h = prim_root_of_order(p, N)
    hp = [pow(h, a, p) for a in range(N)]
    hm = [pow(h, (N - a) % N, p) for a in range(N)]
    Tm = {R: B % p for R, B in T.items()}
    vals = np.zeros((N, N, N), dtype=object)
    base = (Tm[(0, 0, 0)] + 3 * np.eye(20, dtype=np.int64)) % p
    for a in range(N):
        for b in range(N):
            for c in range(N):
                zs = (a, b, c)
                M = [[int(x) for x in row] for row in base]
                for R, B in Tm.items():
                    if R == (0, 0, 0):
                        continue
                    ax = [i for i in range(3) if R[i] != 0][0]
                    coef = hp[zs[ax]] if R[ax] == 1 else hm[zs[ax]]
                    nz = np.argwhere(B)
                    for i, j in nz:
                        M[i][j] = (M[i][j] + coef * int(B[i, j])) % p
                cp = flint.nmod_mat(M, p).charpoly().coeffs()
                assert all(int(x) == 0 for x in cp[:6]), 'flatness'
                vals[a, b, c] = int(cp[6])
    return vals, h


def inv_dft(vals, h, p):
    """coeff[e1,e2,e3] (e in -14..14 stored at e+14) from vals[a,b,c]=sum coeff h^(a e1 + b e2 + c e3)."""
    ninv = pow(N, -1, p)
    exps = list(range(-OFF, OFF + 1))
    # F[e, a] = h^{-a e} / N
    F = np.array([[pow(h, (-a * e) % N, p) * ninv % p for a in range(N)] for e in exps], dtype=object)
    X = vals
    for ax in range(3):
        X = np.tensordot(F, X, axes=([1], [ax]))  # new axis 0 = e_ax; remaining order shifts
        X = np.vectorize(lambda v: v % p, otypes=[object])(X)
        X = np.moveaxis(X, 0, ax)
    return X


def compute(nprimes_max=12):
    if os.path.exists(CACHE):
        d = json.load(open(CACHE, encoding='utf-8'))
        return {tuple(int(x) for x in k.split(',')): int(v) for k, v in d.items()}
    ps = primes_1mod(N, nprimes_max)
    residues = []; mod = 1; prev = None
    for p in ps:
        t = time.time()
        v, h = G_grid_mod_p(p)
        C = inv_dft(v, h, p)
        residues.append((p, C));
        # CRT combine
        if prev is None:
            cur = C.copy(); mod = p
        else:
            cur = np.empty_like(prev)
            m2 = pow(mod, -1, p)
            for idx in np.ndindex(C.shape):
                a = prev[idx]; b = C[idx]
                cur[idx] = (a + mod * ((b - a) * m2 % p)) % (mod * p)
            mod *= p
        sym = np.vectorize(lambda x: x - mod if x > mod // 2 else x, otypes=[object])(cur)
        print('prime', p, 'done %.1fs' % (time.time() - t), 'max|coef| bits', max(abs(int(x)) for x in sym.flat).bit_length(), flush=True)
        if prev is not None and np.all(sym == prevsym):
            break
        prev = cur; prevsym = sym
    out = {}
    for idx in np.ndindex(sym.shape):
        if sym[idx] != 0:
            out[idx] = int(sym[idx])
    json.dump({'%d,%d,%d' % k: str(v) for k, v in out.items()}, open(CACHE, 'w', encoding='utf-8'))
    return out


def as_mpoly(coeffs):
    """fmpz_mpoly in z1,z2,z3 of z^14 * G (exponent shift) ; returns (poly, ctx)."""
    ctx = flint.fmpz_mpoly_ctx.get(('z1', 'z2', 'z3'), 'lex')
    return ctx.from_dict({k: v for k, v in coeffs.items()}), ctx


if __name__ == '__main__':
    c = compute()
    print(len(c), 'nonzero terms')
