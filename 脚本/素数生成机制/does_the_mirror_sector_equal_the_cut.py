# -*- coding: utf-8 -*-
"""does_the_mirror_sector_equal_the_cut.py
Reflection R_x on periodic BCC face graph (N=2M) vs open-boundary cut. Reuses build_A/faces_of_cell/rank_mod/genkerdim
from does_the_open_boundary_read_L_plus_one.py. Resumable cache.
Usage: python script.py 1d | mat M.. | ker M | report ; env TLIM (seconds per call)
"""
import sys, os, json, time, itertools
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import does_the_open_boundary_read_L_plus_one as B
CACHE = os.path.join(HERE, "does_the_mirror_sector_equal_the_cut_cache.json")
RES = os.path.join(HERE, "does_the_mirror_sector_equal_the_cut_results.txt")
def cl():
    return json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}
def cs(c): json.dump(c, open(CACHE, 'w', encoding='utf-8'))

def oned(L):
    N = 2*(L+1)
    Ad = np.zeros((N, N))
    for j in range(N): Ad[j, (j+1) % N] = Ad[(j+1) % N, j] = 1
    Rm = np.zeros((N, N))
    for j in range(N): Rm[(-j) % N, j] = 1
    assert (Ad@Rm == Rm@Ad).all()
    fixed = [j for j in range(N) if (-j) % N == j]
    Bm = []
    for j in range(1, L+1):
        v = np.zeros(N); v[j] = 1; v[(-j) % N] = -1; Bm.append(v/np.sqrt(2))
    Bm = np.array(Bm).T
    Sm = Bm.T@Ad@Bm
    chain = np.zeros((L, L))
    for j in range(L-1): chain[j, j+1] = chain[j+1, j] = 1
    cols = [np.eye(N)[:, h] for h in fixed]
    for j in range(1, L+1):
        v = np.zeros(N); v[j] = 1; v[(-j) % N] = 1; cols.append(v/np.sqrt(2))
    Bp = np.array(cols).T
    Sp = Bp.T@Ad@Bp
    ref = np.zeros_like(Sp)
    for j in range(L-1): ref[2+j, 2+j+1] = ref[2+j+1, 2+j] = 1
    d = Sp-ref
    extra = [(a, b, round(float(d[a, b]), 4)) for a in range(len(d)) for b in range(a, len(d)) if abs(d[a, b]) > 1e-12]
    return dict(N=N, fixed=fixed, eq=bool(np.allclose(Sm, chain)), dimm=Sm.shape[0], dimp=Sp.shape[0], extra=extra)

def geom(M):
    N = 2*M
    idx = {}; faces = []; bx = []
    for i, j, k in itertools.product(range(N), repeat=3):
        ev, od = [], []
        for dx, dy, dz in itertools.product((0, 1), repeat=3):
            ox, oy, oz = i+dx, j+dy, k+dz
            v = ('c', ox % N, oy % N, oz % N)
            (ev if (ox+oy+oz) % 2 == 0 else od).append((v, ox))
        for tet in (ev, od):
            sv = [(('bc', i, j, k), i+0.5)] + tet
            for combo in itertools.combinations(sv, 3):
                f = frozenset(c[0] for c in combo)
                if f not in idx:
                    idx[f] = len(faces); faces.append(f)
                    bx.append((sum(c[1] for c in combo)/3.0) % N)
    return N, faces, idx, np.array(bx)

def Rvert(v, N):
    if v[0] == 'c': return ('c', (-v[1]) % N, v[2], v[3])
    return ('bc', (-v[1]-1) % N, v[2], v[3])

def mats(M):
    N, faces, idx, bx = geom(M)
    A, n = B.build_A(N, True)
    assert n == 20*N**3 == len(faces)
    # build_A face order: same iteration order & same dedup => same indexing as geom (checked by A symmetric sizes only); verify via idx
    Rp = np.array([idx[frozenset(Rvert(v, N) for v in f)] for f in faces])
    assert (Rp[Rp] == np.arange(n)).all()
    Ai = A.astype(np.int64)
    comm = bool((Ai[np.ix_(Rp, Rp)] == Ai).all())
    fixed = np.flatnonzero(Rp == np.arange(n))
    tol = 1e-9
    rep = np.array([f for f in range(n) if tol < bx[f] < M-tol])
    onm = [f for f in range(n) if Rp[f] != f and (abs(bx[f]) < tol or abs(bx[f]-M) < tol or abs(bx[f]-N) < tol)]
    return N, n, A, Rp, comm, fixed, rep, onm, bx

def do_mat(M, out):
    t0 = time.time()
    N, n, A, Rp, comm, fixed, rep, onm, bx = mats(M)
    Ai = A.astype(np.int64)
    out.append(f"## M={M} N={N} faces={n} AR=RA:{comm} fixed={len(fixed)} strict-rep(0<x<M)={len(rep)} nonfixed_bary_on_mirror={len(onm)}")
    out.append(f"  fixed bary-x: {dict(Counter(round(float(bx[f]), 3) for f in fixed))}")
    npair = (n-len(fixed))//2
    out.append(f"  dim S_-={npair} dim S_+={npair+len(fixed)} sum={2*npair+len(fixed)} vs 20N^3={20*N**3} -> {'PASS' if 2*npair+len(fixed)==20*N**3 else 'FAIL'}; pairs not represented in strict rep = {npair-len(rep)}")
    C = Ai[np.ix_(rep, rep)]
    D = -Ai[np.ix_(rep, Rp[rep])]
    nzr, nzc = np.nonzero(D)
    out.append(f"  S_- vs C (strict-rep basis): same={not D.any()}; #nonzero D (ordered)={len(nzr)}; values={dict(Counter(D[nzr, nzc].tolist()))}")
    if len(nzr):
        involved = sorted(set(rep[nzr].tolist()) | set(rep[nzc].tolist()))
        xs = Counter(round(float(bx[f]), 3) for f in involved)
        out.append(f"  faces involved={len(involved)}; bary-x layers: {dict(sorted(xs.items()))}")
        out.append(f"  D diagonal nonzeros={int(np.count_nonzero(np.diag(D)))}, off-diagonal ordered={len(nzr)-int(np.count_nonzero(np.diag(D)))}")
        out.append(f"  involved faces with A[f,Rf]=1 (share edge with own image)={sum(1 for f in involved if Ai[f, Rp[f]] == 1)} of {len(involved)}")
        out.append(f"  all strict-rep faces with A[f,Rf]=1 by bary-x: {dict(sorted(Counter(round(float(bx[f]), 3) for f in rep if Ai[f, Rp[f]] == 1).items()))}")
        # which mirror: for each nonzero D entry, x of the two faces relative to mirrors
        near0 = sum(1 for f in involved if bx[f] < M/2); nearM = len(involved)-near0
        out.append(f"  involved faces nearer x=0 mirror: {near0}; nearer x=M mirror: {nearM}")
        # mixed pairs: D[f,g]!=0 -> g adjacent to Rf. does f touch mirror? report nnz by (x_f,x_g)
        pc = Counter((round(float(bx[rep[a]]), 3), round(float(bx[rep[b]]), 3)) for a, b in zip(nzr, nzc))
        out.append(f"  D entries by (x_row,x_col): {dict(sorted(pc.items()))}")
    Dpp = Ai[np.ix_(rep, Rp[rep])]
    Apf = Ai[np.ix_(rep, fixed)]
    Aff = Ai[np.ix_(fixed, fixed)]
    out.append(f"  S_+ (strict-rep pairs + fixed faces) vs C(+)A_fixed: pair-pair diff=+A[rep,Rrep] nnz={int(np.count_nonzero(Dpp))} vals={dict(Counter(Dpp[Dpp != 0].tolist()))}; pair-fixed entries sqrt2*A[rep,fixed] nnz(per triangle)={int(np.count_nonzero(Apf))} (C(+)A_fixed has 0 there); fixed-fixed block A_ff nnz={int(np.count_nonzero(Aff))} (identical to induced)")
    out.append(f"  total S_+ difference entries ordered = {int(np.count_nonzero(Dpp))+2*int(np.count_nonzero(Apf))}")
    if len(onm):
        out.append(f"  mirror-bary nonfixed faces={len(onm)}; bary-x {dict(Counter(round(float(bx[f]), 3) for f in onm))}")
    out.append(f"  time {time.time()-t0:.1f}s")

def do_ker(M, TLIM):
    t00 = time.time(); c = cl()
    N, n, A, Rp, comm, fixed, rep, onm, bx = mats(M)
    Ai = A.astype(np.int64)
    C = Ai[np.ix_(rep, rep)]; Sm = C - Ai[np.ix_(rep, Rp[rep])]
    objs = {"Aper": (Ai, n), "Sminus": (Sm, len(rep)), "C": (C, len(rep))}
    for name, (X, m) in objs.items():
        for p in [1000003, 5, 7, 11, 13]:
            key = f"ker_{M}_{name}_{p}"
            if key not in c:
                if time.time()-t00 > TLIM: print("TIME"); return
                t0 = time.time(); c[key] = B.kerdim(X, m, p); cs(c); print(key, c[key], round(time.time()-t0, 1), flush=True)
            if p != 1000003:
                key = f"gen_{M}_{name}_{p}"
                if key not in c:
                    if time.time()-t00 > TLIM: print("TIME"); return
                    t0 = time.time(); c[key] = B.genkerdim(X, m, p)[0]; cs(c); print(key, c[key], round(time.time()-t0, 1), flush=True)

if __name__ == "__main__":
    st = sys.argv[1]; TLIM = float(os.environ.get("TLIM", "250"))
    if st == "1d":
        for L in (3, 4, 5, 6): print(L, oned(L))
    elif st == "mat":
        out = []
        for M in [int(x) for x in sys.argv[2:]]: do_mat(M, out)
        print("\n".join(out))
    elif st == "ker":
        do_ker(int(sys.argv[2]), TLIM)
