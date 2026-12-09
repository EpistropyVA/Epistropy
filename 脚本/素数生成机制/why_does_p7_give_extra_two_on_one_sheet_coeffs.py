"""Exact charpoly coefficients G_k(z) := coeff of y^k in det(yI - B(z)), B = H(z)+3I, k = 6,7,8, as integer Laurent polys.
G_6 = G(-3;z) (same object as zero_components_common; checked equal to its cache).
Why: algebraic multiplicity of eigenvalue 0 of B = 6 + ord_y; stable dim ker B^j = alg. mult. => extra >= 2 <=> G_6 = G_7 = 0,
extra >= 3 <=> G_6 = G_7 = G_8 = 0.  Exponents of G_k per coordinate lie in [-(20-k), 20-k] subset [-14,14] -> mu_29^3 DFT exact.
Method: zero_components_common grid (mod p ~ 2^60, p = 1 mod 29), inverse DFT, CRT until two consecutive lifts agree.
Cache: why_does_p7_give_extra_two_on_one_sheet_coeffs.json  {"k": {"i,j,l": coeff}} (exponent + 14).
Called by: why_does_p7_give_extra_two_on_one_sheet.py (load())."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import flint
import zero_components_common as Z

KS = (6, 7, 8)
CACHE = os.path.join(HERE, 'why_does_p7_give_extra_two_on_one_sheet_coeffs.json')
N = Z.N


def grid(p):
    h = Z.prim_root_of_order(p, N)
    hp = [pow(h, a, p) for a in range(N)]
    hm = [pow(h, (N - a) % N, p) for a in range(N)]
    Tm = {R: B % p for R, B in Z.T.items()}
    base = (Tm[(0, 0, 0)] + 3 * np.eye(20, dtype=np.int64)) % p
    nzs = {R: [(int(i), int(j), int(B[i, j])) for i, j in np.argwhere(B)] for R, B in Tm.items() if R != (0, 0, 0)}
    axes = {R: [i for i in range(3) if R[i] != 0][0] for R in nzs}
    vals = {k: np.zeros((N, N, N), dtype=object) for k in KS}
    for a in range(N):
        for b in range(N):
            for c in range(N):
                zs = (a, b, c)
                M = [[int(x) for x in row] for row in base]
                for R, lst in nzs.items():
                    ax = axes[R]
                    coef = hp[zs[ax]] if R[ax] == 1 else hm[zs[ax]]
                    for i, j, v in lst:
                        M[i][j] = (M[i][j] + coef * v) % p
                cp = flint.nmod_mat(M, p).charpoly().coeffs()
                assert all(int(x) == 0 for x in cp[:6])
                for k in KS:
                    vals[k][a, b, c] = int(cp[k])
    return vals, h


def compute():
    if os.path.exists(CACHE):
        d = json.load(open(CACHE, encoding='utf-8'))
        return {int(k): {tuple(int(x) for x in kk.split(',')): int(v) for kk, v in dd.items()} for k, dd in d.items()}
    ps = Z.primes_1mod(N, 12)
    cur = {k: None for k in KS}; prevsym = {k: None for k in KS}; done = {k: False for k in KS}; mod = 1
    sym = {}
    for p in ps:
        t = time.time()
        vals, h = grid(p)
        for k in KS:
            if done[k]:
                continue
            C = Z.inv_dft(vals[k], h, p)
            if cur[k] is None:
                new = C.copy()
            else:
                m2 = pow(mod, -1, p)
                new = np.empty_like(C)
                for idx in np.ndindex(C.shape):
                    a0 = cur[k][idx]; b0 = C[idx]
                    new[idx] = (a0 + mod * ((b0 - a0) * m2 % p)) % (mod * p)
            cur[k] = new
            M2 = mod * p
            s = np.vectorize(lambda x: x - M2 if x > M2 // 2 else x, otypes=[object])(new)
            if prevsym[k] is not None and np.all(s == prevsym[k]):
                done[k] = True
            prevsym[k] = s; sym[k] = s
        mod *= p
        print('prime', p, '%.1fs' % (time.time() - t), 'done', done, flush=True)
        if all(done.values()):
            break
    assert all(done.values())
    out = {k: {idx: int(sym[k][idx]) for idx in np.ndindex(sym[k].shape) if sym[k][idx] != 0} for k in KS}
    json.dump({str(k): {'%d,%d,%d' % kk: str(v) for kk, v in dd.items()} for k, dd in out.items()},
              open(CACHE, 'w', encoding='utf-8'))
    return out


def load():
    return compute()


if __name__ == '__main__':
    c = compute()
    for k in KS:
        print(k, len(c[k]), 'terms')
