"""Tate cohomology of cyclic groups in GL(3,2) (two implementations) + integer direction-pair angle enumeration."""
import itertools, time, sys
from fractions import Fraction
import numpy as np
import galois

T0 = time.time()
OUT = []
def P(s=""):
    OUT.append(s); print(s)

# ---------------- Part 1 (a): bitmask ----------------
def mm(A, B):  # rows as 3-bit ints; (AB)[i] = xor of B[j] for bits j of A[i]
    r = []
    for a in A:
        x = 0
        for j in range(3):
            if (a >> j) & 1:
                x ^= B[j]
        r.append(x)
    return tuple(r)
def madd(A, B): return tuple(a ^ b for a, b in zip(A, B))
I3 = (1, 2, 4)
Z3 = (0, 0, 0)
def rank_bits(M):
    rows = list(M); rk = 0
    for bit in range(3):
        piv = None
        for i in range(rk, len(rows)):
            if (rows[i] >> bit) & 1: piv = i; break
        if piv is None: continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        for i in range(len(rows)):
            if i != rk and (rows[i] >> bit) & 1: rows[i] ^= rows[rk]
        rk += 1
    return rk
allm = [M for M in itertools.product(range(8), repeat=3) if rank_bits(M) == 3]
assert len(allm) == 168
def inv(A):
    for B in allm:
        if mm(A, B) == I3: return B
def order(A):
    n, X = 1, A
    while X != I3: X = mm(X, A); n += 1
    return n
# conjugacy classes (true partition)
seen = set(); classes = []
for A in allm:
    if A in seen: continue
    cl = {mm(mm(g, A), inv(g)) for g in allm}
    seen |= cl; classes.append(sorted(cl))
assert len(classes) == 6 and sum(len(c) for c in classes) == 168
def label(cl):
    n = order(cl[0])
    return n
# distinguish 7A/7B: class of g vs class of g^-1
cls_of = {A: i for i, c in enumerate(classes) for A in c}
info = []
for i, c in enumerate(classes):
    g = c[0]; n = order(g)
    lab = str(n)
    if n == 7:
        lab = "7A" if not any(True for _ in []) else lab
    info.append([i, n, lab, g, len(c)])
sevens = [x for x in info if x[1] == 7]
assert len(sevens) == 2 and cls_of[inv(sevens[0][3])] == sevens[1][0] and sevens[0][0] != sevens[1][0]
sevens[0][2] = "7A"; sevens[1][2] = "7B"
info.sort(key=lambda x: (x[1], x[2]))

def tate_bits(g):
    n = order(g)
    N = Z3; X = I3
    for _ in range(n):
        N = madd(N, X); X = mm(X, g)
    gm1 = madd(g, I3)
    assert mm(N, gm1) == Z3 and mm(gm1, N) == Z3
    rg, rN = rank_bits(gm1), rank_bits(N)
    kg, kN = 3 - rg, 3 - rN
    return dict(n=n, rg=rg, rN=rN, kg=kg, kN=kN, H0=kg - rN, Hm1=kN - rg, naive=kg - rg)

# ---------------- Part 1 (b): galois ----------------
GF = galois.GF(2)
def tomat(M):  # rows bitmask -> numpy GF matrix
    return GF([[(r >> j) & 1 for j in range(3)] for r in M])
def tate_gal(g):
    G = tomat(g); Id = GF.Identity(3)
    n = 1; X = G
    while not np.array_equal(X, Id): X = X @ G; n += 1
    N = GF.Zeros((3, 3)); X = Id
    for _ in range(n):
        N = N + X; X = X @ G
    gm1 = G + Id
    assert not (N @ gm1).any() and not (gm1 @ N).any()
    rg, rN = int(np.linalg.matrix_rank(gm1)), int(np.linalg.matrix_rank(N))
    kg, kN = 3 - rg, 3 - rN
    return dict(n=n, rg=rg, rN=rN, kg=kg, kN=kN, H0=kg - rN, Hm1=kN - rg, naive=kg - rg)

P("## 一 · Tate 上同调 GL(3,2) 循环群")
P("class | size | n | rk(g-1) | rk N | ker(g-1) | ker N | H^0 | H^-1 | naive | bits==galois")
allsame = True; rows1 = {}
for i, n, lab, g, sz in info:
    a = tate_bits(g); b = tate_gal(g); same = a == b; allsame &= same
    rows1[lab] = a
    P(f"{lab} | {sz} | {a['n']} | {a['rg']} | {a['rN']} | {a['kg']} | {a['kN']} | {a['H0']} | {a['Hm1']} | {a['naive']} | {'YES' if same else 'NO'}")
hand = (rows1['2']['rg'] == 1 and rows1['2']['rN'] == 1 and rows1['2']['H0'] == 1 and rows1['2']['Hm1'] == 1 and
        all(rows1[k]['rg'] == 3 and rows1[k]['rN'] == 0 and rows1[k]['H0'] == 0 and rows1[k]['Hm1'] == 0 for k in ('7A', '7B')))
P(f"(class reps g: " + "; ".join(f"{lab}={g}" for _, _, lab, g, _ in info) + ")")
P(f"hand examples: {'PASS' if hand else 'FAIL'}")

invs = [A for A in allm if order(A) == 2]
P(f"\ninvolutions: count={len(invs)}")
tri = set(); trig = set()
for A in invs:
    gm1 = madd(A, I3); rg = rank_bits(gm1); t = (3 - rg, rg, 3 - 2 * rg); tri.add(t)
    G = tomat(A) + GF.Identity(3); rg2 = int(np.linalg.matrix_rank(G)); trig.add((3 - rg2, rg2, 3 - 2 * rg2))
P(f"triples over 21 involutions (bits): {sorted(tri)}; (galois): {sorted(trig)}")
all211 = tri == {(2, 1, 1)} and len(invs) == 21
P(f"all (2,1,1): {'YES' if all211 else 'NO'}")

# ---------------- Part 2 ----------------
P("\n## 二 · 方向对夹角枚举")
targets = [Fraction(1, 2), Fraction(1, 3), Fraction(8, 9), Fraction(3, 4), Fraction(9, 13), Fraction(6, 13)]
OH = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
def act(g, v): p, s = g; return tuple(s[i] * v[p[i]] for i in range(3))
def canon(u, v):
    best = None
    for g in OH:
        a, b = act(g, u), act(g, v)
        for su in (1, -1):
            for sv in (1, -1):
                x = tuple(su * c for c in a); y = tuple(sv * c for c in b)
                for t in ((x, y), (y, x)):
                    if best is None or t < best: best = t
    return best
def cross0(u, v):
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]) == (0, 0, 0)
def cls(v):
    k = sum(1 for c in v if c); return {1: "axis", 2: "face", 3: "body"}[k]
def enum(B, tgt):
    vecs = [v for v in itertools.product(range(-B, B + 1), repeat=3) if any(v)]
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    found = set()
    n2 = {v: dot(v, v) for v in vecs}
    for u in vecs:
        for v in vecs:
            d = dot(u, v)
            if Fraction(d*d, n2[u]*n2[v]) == tgt:
                found.add(canon(u, v))
    res = sorted(found, key=lambda t: (dot(t[0], t[0]) + dot(t[1], t[1]), t))
    return res, len(found)
mins = {}
for tgt in targets:
    used = 3; res, tot = enum(3, tgt)
    if not res:
        used = 5; res, tot = enum(5, tgt)
    P(f"\ntarget cos^2={tgt}  bound |.|<={used}  canonical classes total={tot}  (shown <=8)")
    P("u | v | |u|^2+|v|^2 | class(u) | class(v) | uxv=0")
    for u, v in res[:8]:
        P(f"{u} | {v} | {sum(c*c for c in u)+sum(c*c for c in v)} | {cls(u)} | {cls(v)} | {'yes' if cross0(u,v) else 'no'}")
    mins[str(tgt)] = (used, res[0] if res else None)
P(f"\ntime: {time.time()-T0:.1f}s")
head = (f"HEADLINE: part1 bits==galois all classes {'YES' if allsame else 'NO'}; hand examples {'PASS' if hand else 'FAIL'}; 21 involutions all (2,1,1): {'YES' if all211 else 'NO'}\n"
        "part2 minima: " + "; ".join(f"{k}: {v[1]} (B<={v[0]})" for k, v in mins.items()) + "\n")
with open(__file__.replace("tate_gl32_and_angle_enumeration.py", "tate_gl32_and_angle_enumeration_results.txt"), "w", encoding="utf-8") as f:
    f.write(head + "\n" + "\n".join(OUT) + "\n")
print(head)
