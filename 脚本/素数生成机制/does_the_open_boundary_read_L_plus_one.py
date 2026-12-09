# -*- coding: utf-8 -*-
"""
does_the_open_boundary_read_L_plus_one.py
Computes dim ker_{GF(p)}(H+3I) - dim ker_Q for the open-boundary BCC lattice (L^3 cells, 20 faces per cell),
and periodic-wrap calibration. Resumable: cache in does_the_open_boundary_read_L_plus_one_cache.json.
Usage: python script.py [stage]   stage in {cal, open, per, report}; env LMAX, TLIM (seconds budget per call)
"""
import sys, os, json, time, itertools
from math import gcd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "does_the_open_boundary_read_L_plus_one_cache.json")
RES = os.path.join(HERE, "does_the_open_boundary_read_L_plus_one_results.txt")
PRIMES = [5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61]

def cache_load():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding='utf-8'))
    return {}
def cache_save(c):
    json.dump(c, open(CACHE, 'w', encoding='utf-8'))

# ---------- construction ----------
def faces_of_cell(i, j, k, wrap, L):
    """20 faces of the cell (i,j,k). Vertices: ('bc',i,j,k), ('c',x,y,z). parity from UNwrapped coords."""
    bc = ('bc', i, j, k)
    ev, od = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        ox, oy, oz = i+dx, j+dy, k+dz
        if wrap:
            v = ('c', ox % L, oy % L, oz % L)
        else:
            v = ('c', ox, oy, oz)
        (ev if (ox+oy+oz) % 2 == 0 else od).append(v)
    out = []
    for tet in (ev, od):
        sv = [bc] + tet
        for combo in itertools.combinations(sv, 3):
            out.append(frozenset(combo))
    return out

def build_A(L, wrap):
    """integer adjacency (faces adjacent iff share exactly 2 vertices). rows = distinct faces."""
    idx = {}
    faces = []
    for i, j, k in itertools.product(range(L), repeat=3):
        for f in faces_of_cell(i, j, k, wrap, L):
            if f not in idx:
                idx[f] = len(faces); faces.append(f)
    n = len(faces)
    # adjacency via edges: two faces sharing exactly 2 vertices <=> share an edge (pair) and are distinct
    edge2f = {}
    for a, f in enumerate(faces):
        vs = sorted(f)
        for e in itertools.combinations(vs, 2):
            edge2f.setdefault(e, []).append(a)
    A = np.zeros((n, n), dtype=np.int8)
    for e, fl in edge2f.items():
        for x in range(len(fl)):
            for y in range(x+1, len(fl)):
                a, b = fl[x], fl[y]
                A[a, b] = 1; A[b, a] = 1
    return A, n

# ---------- rank mod p ----------
def rank_mod(M, p):
    A = (M.astype(np.int64) % p)
    dt = np.int32 if p < 40000 else np.int64
    A = A.astype(dt)
    n, m = A.shape
    r = 0
    for c in range(m):
        if r >= n: break
        col = A[r:, c]
        nz = np.flatnonzero(col)
        if nz.size == 0: continue
        pr = r + nz[0]
        if pr != r:
            A[[r, pr]] = A[[pr, r]]
        inv = pow(int(A[r, c]), -1, p)
        A[r, c:] = (A[r, c:].astype(np.int64) * inv % p).astype(dt)
        rows = r + 1 + np.flatnonzero(A[r+1:, c])
        if rows.size:
            f = A[rows, c].astype(np.int64)[:, None]
            sub = A[rows, c:].astype(np.int64) - f * A[r, c:].astype(np.int64)
            A[rows, c:] = (sub % p).astype(dt)
        r += 1
    return r

def kerdim(A, n, p):
    B = A.astype(np.int64) + 3*np.eye(n, dtype=np.int64)
    return n - rank_mod(B, p)

def kerQ(A, n):
    # rank over Q >= rank mod any large prime; max over two large primes (equal barring bad primes)
    r = max(n - kerdim(A, n, q) for q in ())if False else None
    B = A.astype(np.int64) + 3*np.eye(n, dtype=np.int64)
    ks = [n - rank_mod(B, q) for q in (1000003, 2147483629)]
    return min(ks), ks

def mord(p, m):
    if gcd(p, m) != 1: return None
    x, k = p % m, 1
    while x != 1:
        x = x*p % m; k += 1
    return k
def side(p, L):
    m = L+1
    if p % m == 0 or gcd(p, m) != 1: return '.'
    if (p-1) % m == 0: return '-'
    if (p+1) % m == 0: return '+'
    return 'x'
def perside(p, L):
    if L % p == 0: return '.'
    if (p-1) % L == 0: return '-'
    if (p+1) % L == 0: return '+'
    return 'x'

if __name__ == "__main__":
    stage = sys.argv[1]
    LMAX = int(os.environ.get("LMAX", "5"))
    TLIM = float(os.environ.get("TLIM", "250"))
    t00 = time.time()
    c = cache_load()
    mats = {}
    def get(L, wrap):
        key = (L, wrap)
        if key not in mats:
            mats[key] = build_A(L, wrap)
        return mats[key]
    def out_of_time(): return time.time() - t00 > TLIM
    if stage == "kq":
        for L in range(3, LMAX+1):
            for wrap in (False, True):
                key = f"kq_{L}_{int(wrap)}"
                if key in c: continue
                A, n = get(L, wrap)
                t0 = time.time(); k, ks = kerQ(A, n)
                c[key] = {"n": n, "kq": k, "ks": ks, "t": time.time()-t0}; cache_save(c)
                print(key, c[key], flush=True)
                if out_of_time(): break
    elif stage == "open":
        for L in range(3, LMAX+1):
            for p in PRIMES:
                key = f"open_{L}_{p}"
                if key in c: continue
                if out_of_time(): print("TIME"); sys.exit(0)
                A, n = get(L, False)
                t0 = time.time(); k = kerdim(A, n, p)
                c[key] = {"n": n, "k": k, "t": time.time()-t0}; cache_save(c)
                print(key, c[key], flush=True)
    elif stage == "per":
        for L in range(3, LMAX+1):
            for p in PRIMES:
                if perside(p, L) not in '+-': continue
                key = f"per_{L}_{p}"
                if key in c: continue
                if out_of_time(): print("TIME"); sys.exit(0)
                A, n = get(L, True)
                t0 = time.time(); k = kerdim(A, n, p)
                c[key] = {"n": n, "k": k, "t": time.time()-t0}; cache_save(c)
                print(key, c[key], flush=True)

def genkerdim(A, n, p, e=3):
    """dim ker (A+3I)^(2^e) and ^(2^(e+1)) mod p (generalized kernel, stable if equal). float64 BLAS matmul exact since n*p^2 < 2^53."""
    B = ((A.astype(np.int64) + 3*np.eye(n, dtype=np.int64)) % p).astype(np.float64)
    M = B
    res = []
    for s in range(e+1):
        M = np.mod(M @ M, p)
        if s >= e-1:
            res.append(n - rank_mod(M.astype(np.int64), p))
    return res

def run_gen(LMAX, TLIM, wrap):
    t00 = time.time(); c = cache_load(); mats = {}
    for L in range(3, LMAX+1):
        for p in PRIMES:
            if wrap and perside(p, L) not in '+-': continue
            key = f"gen{'P' if wrap else 'O'}_{L}_{p}"
            if key in c: continue
            if time.time()-t00 > TLIM: print("TIME"); return
            if L not in mats: mats[L] = build_A(L, wrap)
            A, n = mats[L]
            t0 = time.time(); r = genkerdim(A, n, p)
            c[key] = {"g": r, "t": time.time()-t0}; cache_save(c); print(key, c[key], flush=True)
