"""词算子迹的 {2,3}-光滑性对一切词长（边界层析 §2.2.8）与 §2.4.3 压缩谱的 S／S′ 记号（源自 2026-11-21 /end 单臂复算，独立实现）。只 import 晶格 T 矩阵构造 build_T_matrices()（及 REF_FACES 用于反演置换）；计算本臂自写。
C3: 脚本 bcc_fiber_chirality_probe 的 Sprime = Bx+By+Bz (B_i = T_i T_{-i}) 是 §2.1 的 S 还是 S'；
    T0 正交压缩到 im S 与 im S' 的谱。
C4: 六轴字母词 tr Q_w 的 {2,3}-光滑性：正规形式 Q_w = 3^b * Ehat^{l mod 2}_{first,last}，72 格实现、迹、
    转移一致性（归纳步）、l<=8 穷举、l=9,10 随机抽样。
"""
import importlib.util
import itertools
import random
import sys

import numpy as np
import sympy as sp

SRC = ("d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_image_method_test.py")
spec = importlib.util.spec_from_file_location("bimt", SRC)
bimt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bimt)

Td = bimt.build_T_matrices()
def I(M):
    A = np.rint(M).astype(np.int64)
    assert np.array_equal(A, M)
    return A

T = {'x': I(Td[(1, 0, 0)]), 'X': I(Td[(-1, 0, 0)]),
     'y': I(Td[(0, 1, 0)]), 'Y': I(Td[(0, -1, 0)]),
     'z': I(Td[(0, 0, 1)]), 'Z': I(Td[(0, 0, -1)])}
T0 = I(Td[(0, 0, 0)])
NEG = dict(zip('xXyYzZ', 'XxYyZz'))
L6 = 'xXyYzZ'

out = []
def log(s=""):
    print(s, flush=True)
    out.append(str(s))

# ---------------- sentinels ----------------
log("== sentinels ==")
sent = []
for a in 'xyz':
    sent.append(("T_{-a} == T_a^T", a, np.array_equal(T[NEG[a]], T[a].T)))
for a in L6:
    sent.append(("T_a^2 == 0", a, not (T[a] @ T[a]).any()))
    sent.append(("T_a T_a^T T_a == 9 T_a", a, np.array_equal(T[a] @ T[a].T @ T[a], 9 * T[a])))
    sent.append(("||T_a||^2 == 18", a, int((T[a] * T[a]).sum()) == 18))
    sent.append(("<T0,T_a> == 0", a, int((T0 * T[a]).sum()) == 0))
sent.append(("||T0||^2 == 120", '0', int((T0 * T0).sum()) == 120))
sent.append(("T0 symmetric", '0', np.array_equal(T0, T0.T)))
allok = all(s[2] for s in sent)
log(f"  {len(sent)} sentinel checks, all pass: {allok}")
for s in sent:
    if not s[2]:
        log(f"  FAIL {s}")

# ---------------- C3 ----------------
log("\n== C3 ==")
B = {i: T[i] @ T[NEG[i]] for i in 'xyz'}          # script's B_i = T_i T_{-i}
Sprime_script = B['x'] + B['y'] + B['z']
S = sum(T[i] @ T[i].T for i in 'xyz')               # §2.1 S  = sum T_i T_i^T
Sp = sum(T[i].T @ T[i] for i in 'xyz')              # §2.1 S' = sum T_i^T T_i = sum T_{-i} T_i
log(f"  script Sprime == §2.1 S  : {np.array_equal(Sprime_script, S)}")
log(f"  script Sprime == §2.1 S' : {np.array_equal(Sprime_script, Sp)}")
log(f"  S == S' ? {np.array_equal(S, Sp)} ; max|S-S'| = {np.abs(S - Sp).max()}")
for name, X in (("S", S), ("S'", Sp)):
    Xs = sp.Matrix(X.tolist())
    log(f"  charpoly {name}: {sp.factor(Xs.charpoly().as_expr())}")
# image-of-letters check (§2.4.2: positive letters land in im S)
def in_image(Y, X):
    Xs = sp.Matrix(X.tolist()); r = Xs.rank()
    return sp.Matrix.hstack(Xs, sp.Matrix(Y.tolist())).rank() == r
log(f"  im T_x ⊆ im S: {in_image(T['x'], S)} ; im T_x ⊆ im S': {in_image(T['x'], Sp)} ; im T_X ⊆ im S': {in_image(T['X'], Sp)}")


def orth_compression(X, A):
    """Matrix of P A P restricted to im X in an exact basis of im X (P orthogonal projector onto im X)."""
    Xs = sp.Matrix(X.tolist())
    V = sp.Matrix.hstack(*Xs.columnspace())
    G = V.T * V
    C = G.inv() * V.T * sp.Matrix(A.tolist()) * V
    return V, C

res = {}
for name, X in (("im S", S), ("im S'", Sp)):
    V, C = orth_compression(X, T0)
    cp = sp.factor(C.charpoly().as_expr())
    ev = C.eigenvals()
    res[name] = ev
    log(f"  T0 orth-compressed to {name}: dim={V.shape[1]} trace={sp.nsimplify(C.trace())} charpoly={cp} spectrum={ev}")
eq_spec = res["im S"] == res["im S'"]
log(f"  spectra equal: {eq_spec}")
# independent cross-check via full 20x20 projector P T0 P
for name, X in (("im S", S), ("im S'", Sp)):
    V, _ = orth_compression(X, T0)
    P = V * (V.T * V).inv() * V.T
    M = P * sp.Matrix(T0.tolist()) * P
    log(f"  [cross] P T0 P on 20D for {name}: eigen = {M.eigenvals()}  Tr = {M.trace()}")

# inversion permutation R_iota about BC centre: corner (x,y,z)->(1-x,1-y,1-z), bc (i,j,k)->(-i,-j,-k)
def inv_vertex(v):
    if v[0] == 'bc':
        return ('bc', -v[1], -v[2], -v[3])
    return ('c', 1 - v[1], 1 - v[2], 1 - v[3])
REF = bimt.REF_FACES
perm = [REF.index(frozenset(inv_vertex(v) for v in f)) for f in REF]
R = np.zeros((20, 20), dtype=np.int64)
for a, b in enumerate(perm):
    R[b, a] = 1
log(f"  R_iota: involution {np.array_equal(R @ R, np.eye(20, dtype=np.int64))}, fixed points {sum(1 for a,b in enumerate(perm) if a==b)}")
log(f"  R T_a R = T_(-a) all six: {all(np.array_equal(R @ T[a] @ R, T[NEG[a]]) for a in L6)}")
log(f"  R T0 R = T0: {np.array_equal(R @ T0 @ R, T0)} ;  R S R = S': {np.array_equal(R @ S @ R, Sp)}")

# oblique block spectrum (doc §2.4.3 first line) as sentinel that 'S' here = doc's S
D1 = sum(T[s[0]] @ T[s[1]] @ T[s[2]] for s in itertools.permutations('xyz'))
M_ = D1.T @ D1
VS = sp.Matrix.hstack(*sp.Matrix(S.tolist()).columnspace())
VM = sp.Matrix.hstack(*sp.Matrix(M_.tolist()).columnspace())
Ssym = sp.Matrix(S.tolist()); Msym = sp.Matrix(M_.tolist())
VD = sp.Matrix.hstack(*(sp.Matrix.vstack(Ssym, Msym)).nullspace())
Bas = sp.Matrix.hstack(VS, VM, VD)
log(f"  direct-sum basis dims: {VS.shape[1]},{VM.shape[1]},{VD.shape[1]}  rank={Bas.rank()}")
Tob = Bas.inv() * sp.Matrix(T0.tolist()) * Bas
blkS = Tob[0:6, 0:6]; blkM = Tob[6:12, 6:12]; blkD = Tob[12:20, 12:20]
log(f"  oblique block spectra: imS {blkS.eigenvals()}  imM {blkM.eigenvals()}  D {blkD.eigenvals()}")

# ---------------- C4 ----------------
log("\n== C4 ==")
def bounces(w):
    return sum(1 for i in range(len(w) - 1) if w[i + 1] == NEG[w[i]])

def Q(w):
    M = T[w[0]]
    for c in w[1:]:
        M = M @ T[c]
    return M

# representatives with b=0: odd cells via l=3, even cells via l=4
Ehat = {}
for c in L6:
    for d in L6:
        rep3 = next(w for w in itertools.product(L6, repeat=3)
                    if w[0] == c and w[-1] == d and all(w[i+1] != w[i] for i in range(2)) and bounces(w) == 0)
        rep4 = next(w for w in itertools.product(L6, repeat=4)
                    if w[0] == c and w[-1] == d and all(w[i+1] != w[i] for i in range(3)) and bounces(w) == 0)
        Ehat[(1, c, d)] = Q(rep3)
        Ehat[(0, c, d)] = Q(rep4)
log(f"  Ehat table built: {len(Ehat)} cells (36 first/last x 2 parities), from b=0 reps")

# transition consistency: Ehat^pi_{cd} T_a = 3^[a=-d] Ehat^{1-pi}_{ca}  (a != d);  Ehat_{cd} T_d = 0
tc_ok = 0; tc_bad = []
for (pi, c, d), E in Ehat.items():
    for a in L6:
        lhs = E @ T[a]
        if a == d:
            ok = not lhs.any()
        else:
            rhs = (3 if a == NEG[d] else 1) * Ehat[(1 - pi, c, a)]
            ok = np.array_equal(lhs, rhs)
        if ok:
            tc_ok += 1
        else:
            tc_bad.append((pi, c, d, a))
log(f"  transition consistency: {tc_ok}/{72*6} ok ; failures {tc_bad[:10]}")
base_ok = all(np.array_equal(T[c], Ehat[(1, c, c)]) for c in L6)
log(f"  base l=1: T_c == Ehat^1_cc for all 6: {base_ok}   (=> normal form for every l>=1 by induction if TC all ok)")

# distinct cells? (72 pairwise distinct / nonzero)
keys = list(Ehat)
nz = sum(1 for k in keys if Ehat[k].any())
dist = len({Ehat[k].tobytes() for k in keys})
log(f"  nonzero cells {nz}/72 ; pairwise-distinct matrices {dist}/72")

def factor_primes(n):
    n = abs(int(n))
    return set(sp.factorint(n).keys()) if n > 1 else set()

trE = {k: int(np.trace(Ehat[k])) for k in keys}
odd_tr = sorted({trE[k] for k in keys if k[0] == 1})
even_tr = sorted({trE[k] for k in keys if k[0] == 0})
log(f"  tr Ehat odd cells (set): {odd_tr}")
log(f"  tr Ehat even cells (set): {even_tr}   factorizations: {[ (v, sp.factorint(v)) for v in even_tr if v]}")
even_table = {(c, d): trE[(0, c, d)] for c in L6 for d in L6}
log("  even-cell trace table rows=first, cols=last  (" + " ".join(L6) + "):")
for c in L6:
    log("    " + c + " : " + " ".join(f"{even_table[(c,d)]:>3}" for d in L6))
bad_cells = [k for k in keys if not factor_primes(trE[k]) <= {2, 3}]
log(f"  cells with tr not {{2,3}}-smooth: {bad_cells}")

# realization per length l<=7, plus exhaustive normal-form & trace check l<=8
log("  exhaustive DFS l=1..8 (nonzero words = no adjacent repeat):")
cell_seen = {l: set() for l in range(1, 9)}
stats = {l: dict(n=0, nf_bad=0, tr_primes=set(), tr_max=0, tr_vals=set()) for l in range(1, 9)}
def dfs(w, M, b):
    l = len(w)
    st = stats[l]
    st['n'] += 1
    cell = (l % 2, w[0], w[-1])
    cell_seen[l].add(cell)
    if not np.array_equal(M, (3 ** b) * Ehat[cell]):
        st['nf_bad'] += 1
    t = int(np.trace(M))
    st['tr_vals'].add(t)
    if t:
        st['tr_primes'] |= factor_primes(t)
    st['tr_max'] = max(st['tr_max'], t)
    if l == 8:
        return
    for a in L6:
        if a == w[-1]:
            continue
        dfs(w + a, M @ T[a], b + (1 if a == NEG[w[-1]] else 0))
for a in L6:
    dfs(a, T[a], 0)
cum = set()
for l in range(1, 9):
    st = stats[l]
    cum |= cell_seen[l]
    log(f"    l={l}: words={st['n']:>6} cells hit={len(cell_seen[l]):>2} (cumulative {len(cum)}/72)  normal-form violations={st['nf_bad']}"
        f"  tr primes={sorted(st['tr_primes'])}  max tr={st['tr_max']}  #distinct tr={len(st['tr_vals'])}")
log(f"  all 72 cells realized by l<=7: {len(set().union(*[cell_seen[l] for l in range(1,8)])) == 72}")
log(f"  first l at which all 72 realized (cumulative): {next(l for l in range(1,9) if len(set().union(*[cell_seen[j] for j in range(1,l+1)]))==72)}")

# random l=9,10
rng = random.Random(640)
def rand_word(l, pb):
    w = [rng.choice(L6)]
    for _ in range(l - 1):
        if rng.random() < pb:
            w.append(NEG[w[-1]])
        else:
            w.append(rng.choice([a for a in L6 if a != w[-1]]))
    return ''.join(w)
for l in (9, 10):
    for pb, n in ((None, 3000), (0.6, 1000)):
        primes = set(); nfbad = 0; bs = []; trs = set(); words = set()
        for _ in range(n):
            if pb is None:
                w = [rng.choice(L6)]
                for _ in range(l - 1):
                    w.append(rng.choice([a for a in L6 if a != w[-1]]))
                w = ''.join(w)
            else:
                w = rand_word(l, pb)
            words.add(w)
            M = Q(w); b = bounces(w); bs.append(b)
            if not np.array_equal(M, (3 ** b) * Ehat[(l % 2, w[0], w[-1])]):
                nfbad += 1
            t = int(np.trace(M)); trs.add(t)
            if t:
                primes |= factor_primes(t)
        log(f"  random l={l} {'uniform' if pb is None else f'bounce-biased p={pb}'}: n={n} distinct={len(words)} b-range=[{min(bs)},{max(bs)}]"
            f"  normal-form violations={nfbad}  tr prime factors={sorted(primes)}  #distinct tr={len(trs)} max tr={max(trs)}")

with open(__import__("pathlib").Path(__file__).with_name(__import__("pathlib").Path(__file__).stem + "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
