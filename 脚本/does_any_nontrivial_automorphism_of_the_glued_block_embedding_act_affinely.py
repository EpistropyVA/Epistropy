"""does_any_nontrivial_automorphism_of_the_glued_block_embedding_act_affinely

算什么（当年一次运行的说明；geom.py 首行注释逐字，其余两行为复原者据代码的概括，非原句）：
  Independent geometry kernel for v563 recompute (no import from .agent/scripts)
  c5.py：N=2,3 的奇偶提升 {v in 0..N, v%2==bit} 上，对 7 顶点 14 三角形复形做回溯搜索，找出嵌入（nondeg3 + improper3）；
  c5_check.py：N=3 的嵌入集 L 上 (i) 精确 BFS 复核 (ii) 随机 20000 全提升对照搜索集 (iii) 循环移位／任意仿射映射是否实现 phi
  (iv) 42 个组合自同构 k->ak+b 中非平凡者是否被仿射实现 (v) 156 集在 L -> P L o phi^-1 下封闭。

辖域：K = {0:(1,1,1),1:(1,0,0),2:(0,1,0),4:(0,0,1),3:(1,0,1),5:(0,1,1),6:(1,1,0)} 的奇偶位，坐标取 0..3（N=3）的整数提升；
  TRIS = 14 个三角形；phi(k)=2k mod 7。结论只在此坐标盒 {0..3}^3 内成立，不外推到 N>3。

  复原自原始运行记录（geom.py -> c5.py -> c5_check.py）。
  对照：重放输出与原输出逐行一致（diff 空）。
  合成偏差：三份文件内联为一个；c5.py 模块级代码包进 run_c5(N)，json 缓存改内存；c5_check.py 模块级代码包进 c5_check(emb)；
  其余函数体与代码行逐字。

预注册（＝当年输出值，逐条；末尾 assert 段逐条断言）：
  N 2 total lifts 512 chunks done 4 / 4 embeddings so far 0 nodes 184
  N 3 total lifts 2097152 chunks done 64 / 64 embeddings so far 156 nodes 276672
  found 156 distinct 156
  exact-BFS confirms embed: 156 / 156
  random 20000 full lifts vs search set mismatches: 0
  invariant under (x,y,z)->(z,x,y) [realises phi on K] + translation: 0
  invariant under (x,y,z)->(y,z,x) + translation: 0
  invariant under ANY affine map realising phi: 0
  combinatorial automorphisms k->ak+b: 42
  nontrivial automorphisms realised affinely (aut: #lifts): {}
  156 set closed under L -> P L o phi^-1 : 156 / 156
"""
import io, sys, time, itertools, random, contextlib
from fractions import Fraction as Fr
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.optimize import linprog

# ---- geom.py（经删除 affinely_independent_exact..improper_exact 之间的部分）
TRIS = [(0,1,3),(0,1,5),(0,2,3),(0,2,6),(0,4,5),(0,4,6),(1,2,4),(1,2,6),(1,3,4),(1,5,6),(2,3,5),(2,4,5),(3,4,6),(3,5,6)]
K = {0:(1,1,1),1:(1,0,0),2:(0,1,0),4:(0,0,1),3:(1,0,1),5:(0,1,1),6:(1,1,0)}

def phi(k): return (2*k) % 7

def tri_pairs(tris):
    return list(combinations(range(len(tris)), 2))

# ---------- exact, dimension-generic: basic-feasible-solution enumeration ----------
def _rank_rows(A):
    """row-reduce over Fractions, return independent rows (as list) via RREF of augmented."""
    M = [row[:] for row in A]
    m, n = len(M), len(M[0])
    r = 0
    piv = []
    for c in range(n - 1):  # last col is rhs
        p = None
        for i in range(r, m):
            if M[i][c] != 0: p = i; break
        if p is None: continue
        M[r], M[p] = M[p], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c); r += 1
        if r == m: break
    # inconsistency?
    for i in range(r, m):
        if M[i][-1] != 0: return None, None
    return M[:r], piv

def _solve_square(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = None
        for i in range(c, n):
            if M[i][c] != 0: p = i; break
        if p is None: return None
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] for i in range(n)]

def improper_exact(V, s, t):
    """V: dict vertex->coords (Fractions ok). s,t: vertex tuples. True if conv(s) and conv(t) meet outside conv(s∩t)."""
    sv, tv = list(s), list(t)
    shared = set(s) & set(t)
    d = len(V[sv[0]])
    nv = len(sv) + len(tv)
    # equations: sum lam_i V_i - sum mu_j V_j = 0 (d rows); sum lam = 1; sum mu = 1
    A = []
    for k in range(d):
        A.append([Fr(V[i][k]) for i in sv] + [-Fr(V[j][k]) for j in tv] + [Fr(0)])
    A.append([Fr(1)] * len(sv) + [Fr(0)] * len(tv) + [Fr(1)])
    A.append([Fr(0)] * len(sv) + [Fr(1)] * len(tv) + [Fr(1)])
    R, piv = _rank_rows(A)
    if R is None: return False
    r = len(R)
    c = [Fr(1) if i not in shared else Fr(0) for i in sv] + [Fr(0)] * len(tv)
    best = None
    for S in combinations(range(nv), r):
        As = [[R[i][j] for j in S] for i in range(r)]
        bs = [R[i][-1] for i in range(r)]
        z = _solve_square(As, bs)
        if z is None: continue
        if any(x < 0 for x in z): continue
        val = sum(c[j] * z[k] for k, j in enumerate(S))
        if best is None or val > best: best = val
    return best is not None and best > 0

def embeds_exact(V, tris=TRIS):
    import sympy
    for tri in tris:
        rows = [[Fr(V[tri[i]][k]) - Fr(V[tri[0]][k]) for k in range(len(V[tri[0]]))] for i in (1, 2)]
        if sympy.Matrix(rows).rank() < 2: return False
    for a, b in combinations(tris, 2):
        if improper_exact(V, a, b): return False
    return True

def bad_pairs_exact(V, tris=TRIS):
    return [(a, b) for a, b in combinations(tris, 2) if improper_exact(V, a, b)]

# ---------- float LP, dimension-generic ----------
def improper_lp(V, s, t, eps=1e-9):
    sv, tv = list(s), list(t)
    shared = set(s) & set(t)
    d = len(V[sv[0]])
    Aeq = []
    for k in range(d):
        Aeq.append([V[i][k] for i in sv] + [-V[j][k] for j in tv])
    Aeq.append([1] * len(sv) + [0] * len(tv))
    Aeq.append([0] * len(sv) + [1] * len(tv))
    beq = [0] * d + [1, 1]
    c = [-(1.0 if i not in shared else 0.0) for i in sv] + [0.0] * len(tv)
    res = linprog(c, A_eq=np.array(Aeq, float), b_eq=np.array(beq, float), bounds=[(0, None)] * (len(sv) + len(tv)), method='highs')
    if res.status == 2: return False  # infeasible
    if res.status != 0: raise RuntimeError(res.message)
    return -res.fun > eps

def nondeg_float(V, tri, eps=1e-12):
    a, b, c = (np.array(V[x], float) for x in tri)
    M = np.array([b - a, c - a])
    return np.linalg.matrix_rank(M, tol=eps) == 2

def embeds_lp(V, tris=TRIS, eps=1e-9):
    for tri in tris:
        if not nondeg_float(V, tri): return False
    for a, b in combinations(tris, 2):
        if improper_lp(V, a, b, eps): return False
    return True

def bad_pairs_lp(V, tris=TRIS, eps=1e-9):
    return [(a, b) for a, b in combinations(tris, 2) if improper_lp(V, a, b, eps)]

# ---------- exact integer predicates in R^3 ----------
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def orient(a, b, c, d): return dot(cross(sub(b, a), sub(c, a)), sub(d, a))

def _proj(n):
    ax = max(range(3), key=lambda i: abs(n[i]))
    keep = [i for i in range(3) if i != ax]
    return lambda p: (p[keep[0]], p[keep[1]])

def _o2(a, b, c): return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def _onseg2(a, b, p):
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])

def _seg_seg2(p, q, a, b):
    d1, d2, d3, d4 = _o2(a, b, p), _o2(a, b, q), _o2(p, q, a), _o2(p, q, b)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)): return True
    if d1 == 0 and _onseg2(a, b, p): return True
    if d2 == 0 and _onseg2(a, b, q): return True
    if d3 == 0 and _onseg2(p, q, a): return True
    if d4 == 0 and _onseg2(p, q, b): return True
    return False

def _pt_in_tri2(p, a, b, c):
    s1, s2, s3 = _o2(a, b, p), _o2(b, c, p), _o2(c, a, p)
    return (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0)

def seg_tri(p, q, a, b, c):
    dp, dq = orient(a, b, c, p), orient(a, b, c, q)
    if (dp > 0 and dq > 0) or (dp < 0 and dq < 0): return False
    if dp == 0 and dq == 0:
        pr = _proj(cross(sub(b, a), sub(c, a)))
        P, Q, A, B, C = pr(p), pr(q), pr(a), pr(b), pr(c)
        if _pt_in_tri2(P, A, B, C) or _pt_in_tri2(Q, A, B, C): return True
        return _seg_seg2(P, Q, A, B) or _seg_seg2(P, Q, B, C) or _seg_seg2(P, Q, C, A)
    s1, s2, s3 = orient(p, q, a, b), orient(p, q, b, c), orient(p, q, c, a)
    return (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0)

def nondeg3(a, b, c):
    return cross(sub(b, a), sub(c, a)) != (0, 0, 0)

def _in_cone(u1, u2, w):
    n = cross(u1, u2)
    return dot(cross(u1, w), n) >= 0 and dot(cross(w, u2), n) >= 0

def _det3(a, b, c): return dot(a, cross(b, c))

def improper3(V, s, t):
    sh = set(s) & set(t)
    if len(sh) == 0:
        A = [V[i] for i in s]; B = [V[j] for j in t]
        for (x, y) in ((0, 1), (1, 2), (2, 0)):
            if seg_tri(A[x], A[y], *B): return True
            if seg_tri(B[x], B[y], *A): return True
        return False
    if len(sh) == 1:
        v = next(iter(sh))
        a, b = [V[i] for i in s if i != v]
        c, d = [V[j] for j in t if j != v]
        P = V[v]
        u1, u2, w1, w2 = sub(a, P), sub(b, P), sub(c, P), sub(d, P)
        cols = [u1, u2, (-w1[0], -w1[1], -w1[2]), (-w2[0], -w2[1], -w2[2])]
        k = []
        for i in range(4):
            rest = [cols[j] for j in range(4) if j != i]
            k.append((-1) ** i * _det3(*rest))
        if any(x != 0 for x in k):
            return all(x >= 0 for x in k) or all(x <= 0 for x in k)
        # coplanar
        return _in_cone(u1, u2, w1) or _in_cone(u1, u2, w2) or _in_cone(w1, w2, u1) or _in_cone(w1, w2, u2)
    if len(sh) == 2:
        v1, v2 = sorted(sh)
        a = V[[i for i in s if i not in sh][0]]; b = V[[j for j in t if j not in sh][0]]
        if orient(V[v1], V[v2], a, b) != 0: return False
        e = sub(V[v2], V[v1])
        return dot(cross(e, sub(a, V[v1])), cross(e, sub(b, V[v1]))) > 0
    raise ValueError

# ---- c5.py
def run_c5(N):

    def choices(bit):
        vals = [v for v in range(N + 1) if v % 2 == bit]
        return vals
    CH = {k: list(itertools.product(*[choices(b) for b in K[k]])) for k in range(7)}
    total = 1
    for k in range(7): total *= len(CH[k])
    order = [0, 1, 3, 2, 5, 6, 4]
    pos = {v: i for i, v in enumerate(order)}
    # triangles completed at each step; pairs to check at each step
    done_at = {}
    for t in TRIS: done_at.setdefault(max(pos[x] for x in t), []).append(t)
    checks = {}
    for i in range(7):
        complete = [t for t in TRIS if max(pos[x] for x in t) <= i]
        new = done_at.get(i, [])
        checks[i] = [(a, b) for a, b in combinations(complete, 2) if a in new or b in new]

    res = {'done': [], 'emb': [], 'nodes': 0}  # in-memory (original: json cache c5_N{N}.json)
    def rec(i, V, found, stats):
        if i == 7:
            found.append([list(V[k]) for k in range(7)]); return
        v = order[i]
        for c in CH[v]:
            V[v] = c; stats[0] += 1
            ok = all(nondeg3(*[V[x] for x in t]) for t in done_at.get(i, []))
            if ok:
                for a, b in checks[i]:
                    if improper3(V, a, b): ok = False; break
            if ok: rec(i + 1, V, found, stats)
        del V[v]

    t0 = time.time()
    chunks = [(a, b) for a in range(len(CH[order[0]])) for b in range(len(CH[order[1]]))]
    for ch in chunks:
        key = f'{ch[0]}_{ch[1]}'
        if key in res['done']: continue
        if time.time() - t0 > 240: break
        V = {order[0]: CH[order[0]][ch[0]], order[1]: CH[order[1]][ch[1]]}
        found = []; stats = [0]
        rec(2, V, found, stats)
        res['emb'] += found; res['nodes'] += stats[0]; res['done'].append(key)
    print('N', N, 'total lifts', total, 'chunks done', len(res['done']), '/', len(chunks), 'embeddings so far', len(res['emb']), 'nodes', res['nodes'])
    return res['emb']


# ---- c5_check.py
def c5_check(emb):

    L = [{k: tuple(e[k]) for k in range(7)} for e in emb]
    print('found', len(L), 'distinct', len(set(tuple(map(tuple, e)) for e in emb)))
    # exact BFS confirmation
    print('exact-BFS confirms embed:', sum(embeds_exact(x) for x in L), '/', len(L))
    # random full-lift cross-check of pruning
    def ch(b): return [v for v in range(4) if v % 2 == b]
    CH = {k: list(itertools.product(*[ch(b) for b in K[k]])) for k in range(7)}
    S = set(tuple(tuple(x[k]) for k in range(7)) for x in L)
    random.seed(5); mism = 0
    def emb3(V):
        if not all(nondeg3(*[V[x] for x in t]) for t in TRIS): return False
        return not any(improper3(V, a, b) for a, b in combinations(TRIS, 2))
    for _ in range(20000):
        V = {k: random.choice(CH[k]) for k in range(7)}
        if emb3(V) != (tuple(V[k] for k in range(7)) in S): mism += 1
    for x in L[:]:
        pass
    print('random 20000 full lifts vs search set mismatches:', mism)

    # symmetry: L[2k] = P L[k] + t, P = cyclic shift (both directions)
    Pf = lambda v: (v[2], v[0], v[1]); Pb = lambda v: (v[1], v[2], v[0])
    for name, P in (('(x,y,z)->(z,x,y) [realises phi on K]', Pf), ('(x,y,z)->(y,z,x)', Pb)):
        cnt = 0
        for x in L:
            ts = set(tuple(np.subtract(x[phi(k)], P(x[k]))) for k in range(7))
            cnt += len(ts) == 1
        print('invariant under', name, '+ translation:', cnt)
    # any coordinate permutation (with any signs) + translation realising phi, and general affine
    cnt_aff = 0
    for x in L:
        X = np.array([list(x[k]) + [1] for k in range(7)], float)
        Y = np.array([x[phi(k)] for k in range(7)], float)
        A, *_ = np.linalg.lstsq(X, Y, rcond=None)
        cnt_aff += np.allclose(X @ A, Y, atol=1e-9)
    print('invariant under ANY affine map realising phi:', cnt_aff)
    # general affine realising any of the 42 combinatorial automorphisms k->a k+b
    tri_set = set(tuple(sorted(t)) for t in TRIS)
    auts = [(a, b) for a in range(1, 7) for b in range(7) if all(tuple(sorted((a*v+b) % 7 for v in t)) in tri_set for t in TRIS)]
    print('combinatorial automorphisms k->ak+b:', len(auts))
    cnt = Counter()
    for x in L:
        X = np.array([list(x[k]) + [1] for k in range(7)], float)
        for a, b in auts:
            if (a, b) == (1, 0): continue
            Y = np.array([x[(a*k+b) % 7] for k in range(7)], float)
            A, *_ = np.linalg.lstsq(X, Y, rcond=None)
            if np.allclose(X @ A, Y, atol=1e-9): cnt[(a, b)] += 1
    print('nontrivial automorphisms realised affinely (aut: #lifts):', dict(cnt))
    # orbit structure of the 156 under (coordinate cyclic shift o relabel phi) -- maps lift to lift?
    def act(x):
        return {phi(k): Pf(x[k]) for k in range(7)}
    closed = sum(tuple(act(x)[k] for k in range(7)) in S for x in L)
    print('156 set closed under L -> P L o phi^-1 :', closed, '/', len(L))


if __name__ == "__main__":
    PRE_N = ['N 2 total lifts 512 chunks done 4 / 4 embeddings so far 0 nodes 184', 'N 3 total lifts 2097152 chunks done 64 / 64 embeddings so far 156 nodes 276672']
    PRE_CHECK = ['found 156 distinct 156', 'exact-BFS confirms embed: 156 / 156', 'random 20000 full lifts vs search set mismatches: 0', 'invariant under (x,y,z)->(z,x,y) [realises phi on K] + translation: 0', 'invariant under (x,y,z)->(y,z,x) + translation: 0', 'invariant under ANY affine map realising phi: 0', 'combinatorial automorphisms k->ak+b: 42', 'nontrivial automorphisms realised affinely (aut: #lifts): {}', '156 set closed under L -> P L o phi^-1 : 156 / 156']
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_c5(2)
        emb3 = run_c5(3)
        c5_check(emb3)
    out = buf.getvalue()
    sys.stdout.write(out)
    got = [x.rstrip() for x in out.split("\n") if x.strip()]
    want = PRE_N + PRE_CHECK
    fails = [(i, w, got[i] if i < len(got) else None) for i, w in enumerate(want) if i >= len(got) or got[i] != w]
    if len(got) != len(want): fails.append(("len", len(want), len(got)))
    if "found 156 distinct 156" not in got: fails.append("156")
    if "combinatorial automorphisms k->ak+b: 42" not in got: fails.append("42")
    if "nontrivial automorphisms realised affinely (aut: #lifts): {}" not in got: fails.append("{}")
    if fails:
        print("ASSERT FAIL", fails); raise SystemExit("FAIL: pre-registered values not reproduced")
    print("ASSERT PASS: all %d pre-registered lines reproduced" % len(want))
