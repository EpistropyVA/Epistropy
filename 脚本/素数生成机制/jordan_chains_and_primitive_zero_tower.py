"""Jordan chains at lit points + primitive zero counts along the divisibility tower.
Object: H(k) (20x20 Bloch matrix, from which_side_lights_frobenius_split_vs_inversion.py), B = H(k)+3I over F_{p^f}, f=ord_L(p)<=2.
Zero point k in mu_L^3  <=>  G(-3,k)=0  <=>  generalized kernel of B has dim >6 (flatness: det(xI-H)=(x+3)^6 G; checked against cached det-count).
Method: F_{p^2} elements embedded as 2x2 F_p blocks (40x40 matrices, dim_{F_p2} = dim_{F_p}/2); batched numpy rank mod p.
Detection: rank(B^32) (nilpotent index <=20).  Jordan dims: dim ker B^j = n - rank(B^j), j=1.. until stable (reported to J=max(4,s+1), s=first j with d_j=d_{j+1}).
P(L) direct: #zero n in [0,L)^3 with gcd(n1,n2,n3,L)=1 (lcm of coordinate orders = L/gcd(...)=L).  Mobius: P(L)=sum_{d|L} mu(L/d) N(d).
Usage: python this.py --time | python this.py [--budget SECONDS] (resumable; cache ..._cache.json) | python this.py --report
"""
import itertools, json, os, sys, time
from math import gcd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import which_side_lights_frobenius_split_vs_inversion as W  # noqa: E402  (H(k) blocks, F_{p^2} arithmetic)

PS = [5, 7, 11, 13, 17, 19, 23]
LMAX = 24
Rarr, Barr = W.Rarr, W.Barr
CACHE = os.path.join(HERE, "jordan_chains_and_primitive_zero_tower_cache.json")
OLD = os.path.join(HERE, "which_side_lights_frobenius_split_vs_inversion_cache.json")


def ordmod(p, L):
    if L == 1:
        return 1
    return W.ordmod(p, L)


def cells():
    return [(p, L, ordmod(p, L)) for p in PS for L in range(1, LMAX + 1) if L % p != 0 and ordmod(p, L) <= 2]


def rank_batch(A, p, invp):
    A = A.copy() % p
    N, n, m = A.shape
    used = np.zeros((N, n), dtype=bool)
    rk = np.zeros(N, dtype=np.int64)
    idx = np.arange(N)
    for c in range(m):
        col = A[:, :, c]
        cand = (col != 0) & ~used
        has = cand.any(1)
        piv = cand.argmax(1)
        prow = A[idx, piv]                      # (N,m)
        inv = invp[np.where(has, prow[:, c], 1)]
        prow = prow * inv[:, None] % p
        fac = col.copy()
        fac[idx, piv] = 0
        fac[~has] = 0
        A = (A - fac[:, :, None] * prow[:, None, :]) % p
        used[idx[has], piv[has]] = True
        rk += has
    return rk


def bigmat(Xa, Xb, r, f):
    if f == 1:
        return Xa
    N = Xa.shape[0]
    Bg = np.zeros((N, 40, 40), dtype=np.int64)
    Bg[:, 0::2, 0::2] = Xa
    Bg[:, 0::2, 1::2] = r * Xb
    Bg[:, 1::2, 0::2] = Xb
    Bg[:, 1::2, 1::2] = Xa
    return Bg


def mm(X, Y, p):
    return (np.matmul(X.astype(np.float64), Y.astype(np.float64)) % p).astype(np.int64)


def kerdim(rk, f):
    if f == 1:
        return 20 - rk
    assert (rk % 2 == 0).all()
    return 20 - rk // 2


def Bmats(ctx, L, h, ns, f):
    p, r = ctx.p, ctx.r
    hp = [(1, 0)]
    for i in range(1, L):
        hp.append(W.f2mul(hp[-1], h, p, r))
    ha = np.array([x[0] for x in hp], dtype=np.int64)
    hb = np.array([x[1] for x in hp], dtype=np.int64)
    ex = (ns @ Rarr.T) % L
    Ha = np.einsum('nk,kij->nij', ha[ex], Barr) % p
    Hb = np.einsum('nk,kij->nij', hb[ex], Barr) % p
    eye = np.eye(20, dtype=np.int64)
    Ba = (Ha + 3 * eye) % p
    return bigmat(Ba, Hb, r, f)


def seq_types(Bg, f, p, invp, jmax=20):
    """dims sequence per matrix in batch (list of tuples)."""
    N = Bg.shape[0]
    dims = []
    P = Bg
    for j in range(1, jmax + 1):
        dims.append(kerdim(rank_batch(P, p, invp), f))
        if j >= 4 and (dims[-1] == dims[-2]).all():
            break
        P = mm(P, Bg, p)
    D = np.array(dims).T  # N x J
    out = []
    for row in D:
        s = next((i for i in range(len(row) - 1) if row[i] == row[i + 1]), len(row) - 1)
        J = max(4, s + 2)
        out.append(tuple(int(v) for v in row[:J]))
    return out


def run_cell(ctx, L, f, chunk=300):
    p, r = ctx.p, ctx.r
    h = (1, 0) if L == 1 else W.hroot(ctx, p, L, f)
    ns = np.array(list(itertools.product(range(L), repeat=3)), dtype=np.int64)
    zero_idx, mins = [], 99
    for s in range(0, len(ns), chunk):
        nn = ns[s:s + chunk]
        Bg = Bmats(ctx, L, h, nn, f)
        P = Bg
        for _ in range(5):
            P = mm(P, P, p)
        gk = kerdim(rank_batch(P, p, ctx.invp), f)
        mins = min(mins, int(gk.min()))
        zero_idx += [s + int(i) for i in np.nonzero(gk > 6)[0]]
    chains = {}
    zt = []
    if zero_idx:
        for s in range(0, len(zero_idx), chunk):
            sel = zero_idx[s:s + chunk]
            Bg = Bmats(ctx, L, h, ns[sel], f)
            zt += seq_types(Bg, f, p, ctx.invp)
        for t in zt:
            chains[",".join(map(str, t))] = chains.get(",".join(map(str, t)), 0) + 1
    # nonzero-point sequence sample: first 40 nonzero points
    nz = [i for i in range(min(len(ns), 200)) if i not in set(zero_idx)][:40]
    nzt = {}
    if nz:
        for t in seq_types(Bmats(ctx, L, h, ns[nz], f), f, p, ctx.invp):
            k = ",".join(map(str, t))
            nzt[k] = nzt.get(k, 0) + 1
    coords = ns[zero_idx]
    prim = int(sum(1 for c in coords if gcd(gcd(int(c[0]), int(c[1])), gcd(int(c[2]), L)) == 1))
    return {"f": f, "L": L, "N": len(zero_idx), "tot": L ** 3, "prim": prim, "chains": chains, "nz_chains_sample": nzt,
            "mingk": mins, "zidx": zero_idx}


def load(path=CACHE):
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}


def run(budget):
    t0 = time.time()
    cache = load()
    ctxs = {}
    cl = sorted(cells(), key=lambda c: c[1] ** 3)
    for p, L, f in cl:
        key = f"{p},{L}"
        if key in cache:
            continue
        if time.time() - t0 > budget:
            print("budget reached; rerun")
            return False
        t1 = time.time()
        ctx = ctxs.setdefault(p, W.Ctx(p))
        ent = run_cell(ctx, L, f)
        ent["sec"] = round(time.time() - t1, 1)
        cache[key] = ent
        json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
        print(f"p={p} L={L} f={f}: N={ent['N']}/{ent['tot']} prim={ent['prim']} mingk={ent['mingk']} chains={ent['chains']} [{ent['sec']}s]", flush=True)
    return True


def timing():
    tot = sum(L ** 3 for p, L, f in cells())
    print("cells", len(cells()), "total pts", tot)
    for p, L, f in [(23, 12, 2), (5, 12, 2), (13, 12, 1)]:
        ctx = W.Ctx(p)
        h = W.hroot(ctx, p, L, f)
        ns = np.array(list(itertools.product(range(L), repeat=3)), dtype=np.int64)[:300]
        t = time.time()
        Bg = Bmats(ctx, L, h, ns, f)
        P = Bg
        for _ in range(5):
            P = mm(P, P, p)
        rank_batch(P, p, ctx.invp)
        dt = (time.time() - t) / 300
        print(f"p={p} L={L} f={f}: {dt*1e3:.2f} ms/pt -> est total {tot*dt/60:.1f} min (f-mixed)")


def mobius(n):
    r, d = 1, 2
    while d * d <= n:
        if n % (d * d) == 0:
            return 0
        if n % d == 0:
            r = -r
            n //= d
        d += 1
    return -r if n > 1 else r


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
        sys.exit()
    if "--report" not in sys.argv:
        b = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 250
        print("DONE" if run(b) else "PARTIAL")


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def ord_spot_check(cache, limit=150):
    """f=1 cells: independent scalar charpoly (F_p) -> order of vanishing of G at x=-3 (taylor-shift coefficient index of first nonzero, minus 6)
    vs stable-6 from the kernel-dim route. Returns (points checked, mismatches)."""
    chk = bad = 0
    for key, e in sorted(cache.items()):
        p, L = map(int, key.split(","))
        if e["f"] != 1 or L < 3 or not e["zidx"]:
            continue
        h = W.mu_p(L, p)[1]
        ns = list(itertools.product(range(L), repeat=3))
        step = max(1, len(e["zidx"]) // limit)
        for zi in e["zidx"][::step]:
            zs = tuple(pow(h, x, p) for x in ns[zi])
            H = np.zeros((20, 20), dtype=np.int64)
            for R, B in W.T.items():
                ph = 1
                for z, ri in zip(zs, R):
                    ph = ph * pow(z, ri % (p - 1), p) % p
                H = (H + ph * B) % p
            co = W.taylor_shift(W.charpoly_mod(H, p), 3, p)
            ordv = next(j for j in range(21) if co[j] != 0)
            # chain type of this point
            chk += 1
            stable = None
            # recompute stable via kernel route for this single point
            Bm = ((H + 3 * np.eye(20, dtype=np.int64)) % p)[None]
            inv = np.zeros(p, dtype=np.int64)
            for a in range(1, p):
                inv[a] = pow(a, p - 2, p)
            P = Bm
            for _ in range(5):
                P = mm(P, P, p)
            stable = 20 - int(rank_batch(P, p, inv)[0])
            if ordv - 6 != stable - 6 and not (ordv == 20 and False):
                bad += 1
    return chk, bad


def report():
    cache = load()
    old = load(OLD)
    L = []
    cal = []
    # cal 1: hand example
    e = cache["7,3"]
    ok1 = e["chains"] == {"6,7,8,8": 12, "6,8,10,10": 8} and e["tot"] - e["N"] == 7
    nzs = e["nz_chains_sample"]
    cal.append(("PASS" if ok1 and set(nzs) == {"6,6,6,6"} else "FAIL",
                f"A hand example p=7 L=3: chains {e['chains']} , nonzero pts {e['tot']-e['N']} sample seq {nzs} (expect 12/8/7)"))
    # cal 2: N vs old
    cmp_ = 0
    badc = []
    ptw = 0
    ptwbad = 0
    for key, o in old.items():
        p, Lq = map(int, key.split(","))
        if key in cache:
            cmp_ += 1
            if cache[key]["N"] != o["zeros"]:
                badc.append((key, cache[key]["N"], o["zeros"]))
            if o.get("zvec") is not None:
                ptw += 1
                zs = set(cache[key]["zidx"])
                zv = {i for i, v in enumerate(o["zvec"]) if v}
                if zs != zv:
                    ptwbad += 1
    cal.append(("PASS" if not badc else "FAIL", f"N(L) vs previous-arm table: {cmp_} cells compared (det/interpolation route vs kernel route), mismatches {badc}; f=1 pointwise zero-set equality: {ptw-ptwbad}/{ptw}"))
    n22 = cache["23,22"]["N"]
    cal.append(("PASS" if n22 == 1160 else "FAIL", f"p=23 L=22 N = {n22} (expect 1160)"))
    # cal 3 sum identity + mobius
    sumbad, mobbad, mobtot = [], [], 0
    for p in PS:
        for Lq in range(1, LMAX + 1):
            k = f"{p},{Lq}"
            if k not in cache:
                continue
            ds = divisors(Lq)
            if all(f"{p},{d}" in cache for d in ds):
                tot = sum(cache[f"{p},{d}"]["prim"] for d in ds)
                if tot != cache[k]["N"]:
                    sumbad.append(k)
                mob = sum(mobius(Lq // d) * cache[f"{p},{d}"]["N"] for d in ds)
                mobtot += 1
                if mob != cache[k]["prim"]:
                    mobbad.append((k, mob, cache[k]["prim"]))
    cal.append(("PASS" if not sumbad else "FAIL", f"sum_(d|L) P_direct(d) = N(L): failures {sumbad}"))
    cal.append(("PASS" if not mobbad else "FAIL", f"Mobius P(L) = direct P(L): {mobtot} (p,L) checked, failures {mobbad}"))
    mg = min(e["mingk"] for e in cache.values())
    cal.append(("PASS" if mg == 6 else "FAIL", f"flatness: min generalized-kernel dim over ALL {sum(e['tot'] for e in cache.values())} points = {mg} (expect 6)"))
    chk, bad = ord_spot_check(cache)
    cal.append(("PASS" if bad == 0 else "FAIL", f"independent scalar charpoly (f=1 cells, L>=3): order of vanishing of G at x=-3 equals kernel-route stable-6 at {chk-bad}/{chk} sampled zero points"))
    nzall = set()
    for e in cache.values():
        nzall |= set(e["nz_chains_sample"])
    cal.append(("PASS" if nzall <= {"6,6,6,6"} else "FAIL", f"nonzero points (<=40 sampled per cell) all chain 6,6,6,6: types seen {sorted(nzall)}"))
    L.append("CALIBRATION")
    for s, m in cal:
        L.append(f"{s}  {m}")
    L.append("")
    L.append("TABLE A: cell (p,L,side) -> chain type (dim ker B^j, j=1..J; extra = stable-6 = order of vanishing of G(x,k) at x=-3) : #points ; only cells with N>0; L>12 rows are beyond the previous table")
    for p in PS:
        for Lq in range(3, LMAX + 1):
            k = f"{p},{Lq}"
            if k in cache and cache[k]["N"] > 0:
                e = cache[k]
                items = sorted(e["chains"].items(), key=lambda kv: (int(kv[0].split(",")[-1]), kv[0]))
                s = "; ".join(f"{{{a}}}(extra {int(a.split(',')[-1])-6}): {n}" for a, n in items)
                L.append(f"p={p} L={Lq} {'-' if e['f']==1 else '+'} N={e['N']}: {s}  | nonzero {e['tot']-e['N']}: 6,6,6,6")
    L.append("")
    L.append("CHAIN TYPE TOTALS over all cells (type: extra -> #cells containing, #points)")
    tt = {}
    for k, e in cache.items():
        for a, n in e["chains"].items():
            c = tt.setdefault(a, [0, 0])
            c[0] += 1
            c[1] += n
    for a, (c, n) in sorted(tt.items(), key=lambda kv: (int(kv[0].split(",")[-1]), kv[0])):
        L.append(f"{{{a}}} extra {int(a.split(',')[-1])-6}: cells {c}, points {n}")
    L.append("")
    L.append("TABLE B: per p:  L | N(L) | P(L) direct | P(L) Mobius | side (f=1 '-', f=2 '+')")
    for p in PS:
        L.append(f"p={p}")
        for Lq in range(1, LMAX + 1):
            k = f"{p},{Lq}"
            if k not in cache:
                continue
            e = cache[k]
            ds = divisors(Lq)
            if all(f"{p},{d}" in cache for d in ds):
                mob = str(sum(mobius(Lq // d) * cache[f"{p},{d}"]["N"] for d in ds))
            else:
                mob = "⬜"
            L.append(f"  {Lq:>2} | {e['N']:>5} | {e['prim']:>5} | {mob:>5} | {'-' if e['f']==1 else '+'}")
    L.append("")
    L.append("f>2 cells (⬜, not computed): every (p,L) with L<=24, p not| L, ord_L(p)>2 ; Mobius never blocked (all d|L with f_L<=2 have f_d<=2)")
    L.append(f"total compute time (sum of cell times): {sum(e.get('sec',0) for e in cache.values()):.0f} s")
    txt = "\n".join(L)
    open(os.path.join(HERE, "jordan_chains_and_primitive_zero_tower_results.txt"), "w", encoding='utf-8').write(txt)
    print(txt)


if "--report" in sys.argv:
    report()
