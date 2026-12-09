"""Which side lights: Frobenius-split (L | p-1, f=1, side '-') vs inversion (L | p+1, L not | p-1, f=2, side '+').
Exact mod p, no floats.

Object: same H(z) (20x20 Bloch matrix, T blocks from prime_generation_L_scan.build_transfer_blocks_L3) as
where_does_p23_first_appear_exact_mod_p.py.  det(xI-H) = (x+3)^6 G(x,z).  "p lights at L" <=> G(-3,.) mod p has a zero
on mu_L^3 (mu_L in F_pbar; f = ord_L(p) in {1,2} => mu_L in F_{p^2}).
Method: F_{p^2} = F_p[t]/(t^2 - r), r = least non-residue; numpy-batched.  For each point: det(xI-H) at 21 nodes of
F_{p^2} (batched Gaussian elimination), interpolate (Vandermonde inverse over F_{p^2}), shift to the (x+3)-basis,
coefficients 0..5 must vanish (flatness), coefficient 6 = G(-3).  Count = zeros of G(-3) on mu_L^3 (L^3 points).
f=1 cells: also recomputed with the scalar F_p code copied from the original script (same points, pointwise comparison).
Usage: python this.py --time | python this.py [--budget SECONDS]   (resumable; cache = ..._cache.json)
"""
import itertools, json, os, sys, time
from math import comb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prime_generation_L_scan import build_transfer_blocks_L3  # noqa: E402

T = {R: np.rint(B).astype(np.int64) for R, B in build_transfer_blocks_L3().items() if np.any(B != 0)}
M = 6
PS = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61]
LS = list(range(3, 13))


# ---------- scalar F_p (copied from the original script) ----------
def charpoly_mod(A, p):
    A = A.copy() % p
    n = A.shape[0]
    for j in range(n - 2):
        piv = next((i for i in range(j + 1, n) if A[i, j]), None)
        if piv is None:
            continue
        if piv != j + 1:
            A[[j + 1, piv]] = A[[piv, j + 1]]
            A[:, [j + 1, piv]] = A[:, [piv, j + 1]]
        inv = pow(int(A[j + 1, j]), p - 2, p)
        for i in range(j + 2, n):
            if A[i, j]:
                f = int(A[i, j]) * inv % p
                A[i] = (A[i] - f * A[j + 1]) % p
                A[:, j + 1] = (A[:, j + 1] + f * A[:, i]) % p
    P = [np.array([1], dtype=np.int64)]
    for k in range(1, n + 1):
        h = A[k - 1, k - 1]
        pk = np.zeros(k + 1, dtype=np.int64)
        pk[1:] = P[k - 1]
        pk[:k] = (pk[:k] - h * P[k - 1]) % p
        prod = 1
        for i in range(k - 1, 0, -1):
            prod = prod * int(A[i, i - 1]) % p
            t = int(A[i - 1, k - 1]) * prod % p
            if t:
                pk[: i] = (pk[: i] - t * P[i - 1]) % p
        P.append(pk % p)
    return P[n]


def taylor_shift(c, a, p):
    c = [int(v) % p for v in c]
    n = len(c)
    out = c[:]
    for i in range(n):
        for j in range(n - 2, i - 1, -1):
            out[j] = (out[j] - a * out[j + 1]) % p
    return out


def G_at(zs, p):
    H = np.zeros((20, 20), dtype=np.int64)
    for R, B in T.items():
        ph = 1
        for zi, ri in zip(zs, R):
            ph = ph * pow(zi, ri % (p - 1), p) % p
        H = (H + ph * B) % p
    coef = taylor_shift(charpoly_mod(H, p), 3, p)
    return int(coef[M]), all(coef[j] == 0 for j in range(M))


def factors(n):
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


def mu_p(d, p):
    g = next(g for g in range(2, p) if all(pow(g, (p - 1) // q, p) != 1 for q in factors(p - 1)))
    h = pow(g, (p - 1) // d, p)
    return [pow(h, i, p) for i in range(d)]


def ordmod(p, L):
    k, x = 1, p % L
    while x != 1:
        x = x * p % L
        k += 1
    return k


# ---------- F_{p^2} scalar ----------
def nonres(p):
    return next(a for a in range(2, p) if pow(a, (p - 1) // 2, p) == p - 1)


def f2mul(x, y, p, r):
    return ((x[0] * y[0] + r * x[1] * y[1]) % p, (x[0] * y[1] + x[1] * y[0]) % p)


def f2pow(x, e, p, r):
    res = (1, 0)
    while e:
        if e & 1:
            res = f2mul(res, x, p, r)
        x = f2mul(x, x, p, r)
        e >>= 1
    return res


def f2inv(x, p, r):
    n = (x[0] * x[0] - r * x[1] * x[1]) % p
    ni = pow(n, p - 2, p)
    return (x[0] * ni % p, (-x[1]) * ni % p)


def gen_f2(p, r):
    for a in range(p):
        for b in range(1, p):
            g = (a, b)
            if all(f2pow(g, (p * p - 1) // q, p, r) != (1, 0) for q in factors(p * p - 1)):
                return g


def nodes_and_W(p, r):
    n = 21
    nodes = [(a, b) for b in range(p) for a in range(p)][:n]
    V = [[f2pow(x, i, p, r) for i in range(n)] for x in nodes]
    Aug = [V[j][:] + [(1 if j == i else 0, 0) for i in range(n)] for j in range(n)]
    for c in range(n):
        pv = next(i for i in range(c, n) if Aug[i][c] != (0, 0))
        Aug[c], Aug[pv] = Aug[pv], Aug[c]
        iv = f2inv(Aug[c][c], p, r)
        Aug[c] = [f2mul(iv, e, p, r) for e in Aug[c]]
        for i in range(n):
            if i != c and Aug[i][c] != (0, 0):
                f = Aug[i][c]
                sub = [f2mul(f, h, p, r) for h in Aug[c]]
                Aug[i] = [((e[0] - g[0]) % p, (e[1] - g[1]) % p) for e, g in zip(Aug[i], sub)]
    Vinv = [[Aug[i][n + j] for j in range(n)] for i in range(n)]   # coeffs = Vinv @ values
    S = np.zeros((M + 1, n), dtype=np.int64)
    for k in range(M + 1):
        for j in range(k, n):
            S[k, j] = comb(j, k) * pow(-3, j - k, p) % p
    Va = np.array([[e[0] for e in row] for row in Vinv], dtype=np.int64)
    Vb = np.array([[e[1] for e in row] for row in Vinv], dtype=np.int64)
    Wa, Wb = (S @ Va) % p, (S @ Vb) % p
    xa = np.array([x[0] for x in nodes], dtype=np.int64)
    xb = np.array([x[1] for x in nodes], dtype=np.int64)
    return xa, xb, Wa, Wb


# ---------- batched det over F_{p^2} ----------
def det_batch(Aa, Ab, p, r, invp):
    N, n, _ = Aa.shape
    da = np.ones(N, dtype=np.int64)
    db = np.zeros(N, dtype=np.int64)
    sing = np.zeros(N, dtype=bool)
    idx = np.arange(N)
    for c in range(n):
        nz = (Aa[:, c:, c] != 0) | (Ab[:, c:, c] != 0)
        has = nz.any(1)
        piv = np.where(has, nz.argmax(1) + c, c)
        sing |= ~has
        for X in (Aa, Ab):
            rc = X[idx, c].copy()
            rp = X[idx, piv].copy()
            X[idx, c] = rp
            X[idx, piv] = rc
        flip = piv != c
        da = np.where(flip, (-da) % p, da)
        db = np.where(flip, (-db) % p, db)
        pa = np.where(has, Aa[:, c, c], 1)
        pb = np.where(has, Ab[:, c, c], 0)
        da, db = (da * pa + r * db * pb) % p, (da * pb + db * pa) % p
        if c == n - 1:
            break
        ni = invp[(pa * pa - r * pb * pb) % p]
        ia = pa * ni % p
        ib = (-pb * ni) % p
        ca = Aa[:, c + 1:, c]
        cb = Ab[:, c + 1:, c]
        fa = (ca * ia[:, None] + r * cb * ib[:, None]) % p
        fb = (ca * ib[:, None] + cb * ia[:, None]) % p
        ra = Aa[:, c, c:][:, None, :]
        rb = Ab[:, c, c:][:, None, :]
        na = (Aa[:, c + 1:, c:] - fa[:, :, None] * ra - r * fb[:, :, None] * rb) % p
        nb = (Ab[:, c + 1:, c:] - fa[:, :, None] * rb - fb[:, :, None] * ra) % p
        Aa[:, c + 1:, c:] = na
        Ab[:, c + 1:, c:] = nb
    da[sing] = 0
    db[sing] = 0
    return da, db


Tlist = list(T.items())
Rarr = np.array([R for R, _ in Tlist], dtype=np.int64)
Barr = np.array([B for _, B in Tlist], dtype=np.int64)


class Ctx:
    def __init__(self, p):
        self.p = p
        self.r = nonres(p)
        self.invp = np.zeros(p, dtype=np.int64)
        for a in range(1, p):
            self.invp[a] = pow(a, p - 2, p)
        self.g = gen_f2(p, self.r)
        self.xa, self.xb, self.Wa, self.Wb = nodes_and_W(p, self.r)


def zeros_cell(ctx, L, h, chunk=200, limit=None):
    """h: primitive L-th root (a,b) in F_{p^2}. Returns bool zero-array over n in product(range(L),3), #flatness violations."""
    p, r = ctx.p, ctx.r
    hp = [(1, 0)]
    for i in range(1, L):
        hp.append(f2mul(hp[-1], h, p, r))
    ha = np.array([x[0] for x in hp], dtype=np.int64)
    hb = np.array([x[1] for x in hp], dtype=np.int64)
    ns = np.array(list(itertools.product(range(L), repeat=3)), dtype=np.int64)
    if limit:
        ns = ns[:limit]
    zero = np.zeros(len(ns), dtype=bool)
    bad = 0
    eye = np.eye(20, dtype=np.int64)
    for s in range(0, len(ns), chunk):
        nn = ns[s:s + chunk]
        N = len(nn)
        ex = (nn @ Rarr.T) % L
        Ha = np.einsum('nk,kij->nij', ha[ex], Barr) % p
        Hb = np.einsum('nk,kij->nij', hb[ex], Barr) % p
        Aa = np.repeat((-Ha)[:, None], 21, axis=1)
        Ab = np.repeat((-Hb)[:, None], 21, axis=1)
        Aa = (Aa + ctx.xa[None, :, None, None] * eye) % p
        Ab = (Ab + ctx.xb[None, :, None, None] * eye) % p
        da, db = det_batch(Aa.reshape(N * 21, 20, 20), Ab.reshape(N * 21, 20, 20), p, r, ctx.invp)
        da = da.reshape(N, 21)
        db = db.reshape(N, 21)
        ca = (da @ ctx.Wa.T + r * (db @ ctx.Wb.T)) % p
        cb = (da @ ctx.Wb.T + db @ ctx.Wa.T) % p
        flat = ~((ca[:, :M] != 0) | (cb[:, :M] != 0)).any(1)
        bad += int((~flat).sum())
        zero[s:s + N] = (ca[:, M] == 0) & (cb[:, M] == 0)
    return zero, bad


def scalar_cell(p, L, limit=None):
    h = mu_p(L, p)[1]
    ns = list(itertools.product(range(L), repeat=3))
    if limit:
        ns = ns[:limit]
    zero = np.zeros(len(ns), dtype=bool)
    bad = 0
    for i, n in enumerate(ns):
        g, ok = G_at(tuple(pow(h, x, p) for x in n), p)
        zero[i] = (g == 0)
        bad += (not ok)
    return zero, bad


def hroot(ctx, p, L, f):
    if f == 1:
        return (mu_p(L, p)[1], 0)
    return f2pow(ctx.g, (p * p - 1) // L, p, ctx.r)


def cells():
    return [(p, L, ordmod(p, L)) for p in PS for L in LS if L % p != 0]


CACHE = os.path.join(HERE, "which_side_lights_frobenius_split_vs_inversion_cache.json")


def load():
    return json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}


def save(c):
    json.dump(c, open(CACHE, 'w', encoding='utf-8'))


def timing():
    tot = sum(L ** 3 for p, L, f in cells() if f <= 2)
    tot1 = sum(L ** 3 for p, L, f in cells() if f == 1)
    for p, L, f in [(61, 12, 1), (59, 12, 2), (5, 12, 2), (23, 11, 1), (13, 4, 1)]:
        ctx = Ctx(p)
        t = time.time()
        zeros_cell(ctx, L, hroot(ctx, p, L, f), limit=5)
        tv = (time.time() - t) / 5
        print(f"batched p={p} L={L} f={f}: 5 pts, {tv*1e3:.0f} ms/pt (includes chunk of 5; batching amortises further)")
    ctx = Ctx(61)
    t = time.time()
    zeros_cell(ctx, 12, hroot(ctx, 61, 12, 1), limit=200)
    tv = (time.time() - t) / 200
    print(f"batched 200-pt chunk p=61 L=12: {tv*1e3:.1f} ms/pt")
    t = time.time()
    scalar_cell(61, 12, limit=5)
    ts = (time.time() - t) / 5
    print(f"scalar F_p p=61 L=12: {ts*1e3:.1f} ms/pt")
    print(f"total pts f<=2: {tot}, f=1: {tot1}")
    print(f"ESTIMATE batched total {tot*tv/60:.1f} min ; scalar F_p recheck {tot1*ts/60:.1f} min")


def run(budget):
    t0 = time.time()
    cache = load()
    ctxs = {}
    for p, L, f in cells():
        if f > 2:
            continue
        key = f"{p},{L}"
        if key in cache and (f == 2 or "scalar" in cache[key]):
            continue
        if time.time() - t0 > budget:
            print("budget reached; rerun to continue")
            return False
        ctx = ctxs.setdefault(p, Ctx(p))
        ent = cache.get(key)
        if ent is None:
            z, bad = zeros_cell(ctx, L, hroot(ctx, p, L, f))
            ent = {"f": f, "zeros": int(z.sum()), "tot": L ** 3, "bad": bad, "zvec": z.astype(int).tolist() if f == 1 else None}
        if f == 1 and "scalar" not in ent:
            zs, bs = scalar_cell(p, L)
            ent["scalar"] = {"zeros": int(zs.sum()), "bad": bs, "same_pointwise": bool((zs == np.array(ent["zvec"], dtype=bool)).all())}
        cache[key] = ent
        save(cache)
        print(f"p={p} L={L} f={f}: {ent['zeros']}/{ent['tot']} bad={ent['bad']} "
              f"{'scalar=' + str(ent['scalar']) if f == 1 else ''}  [{time.time()-t0:.0f}s]", flush=True)
    return True


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
        sys.exit()
    b = 250
    if "--budget" in sys.argv:
        b = float(sys.argv[sys.argv.index("--budget") + 1])
    done = run(b)
    print("DONE" if done else "PARTIAL")
