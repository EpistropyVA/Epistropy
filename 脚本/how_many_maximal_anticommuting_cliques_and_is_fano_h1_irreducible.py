"""十六元数左乘的最大反交换团有几个；Fano 复形的 H₁(𝔽₂) 作 GL(3,2)-模是否不可约（互洽（全）§44 · §48）。
辖域：只测一种 CD 约定（下式）；团为全量枚举（networkx find_cliques），H₁ 在 𝔽₂ 上精确消元，GL(3,2) 全 168 元。
团：十六元数（CD 约定 (a,b)(c,d)=(ac-d̄b, da+bc̄)）左乘 L_{e_i}（i=1..15）的反交换图，最大团个数与成员。
      预期：8 维最大团 7 唯一；16 维反交换对 63/105，最大 8-团恰两个 {1..8}、{8..15}。
H₁：Fano 复形（K7 ＋ 7 条线三角形）H₁(𝔽₂)=8；GL(3,2) 作用下每个非零类生成全模 ⟹ 不可约。
      预期：rank∂₁=6 · rank∂₂=7 · dim H₁=8 · 255/255 生成全模。
"""
import itertools
import numpy as np
import networkx as nx


def conj(x):
    y = -x.copy()
    y[0] = x[0]
    return y


def mul(x, y):
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return np.concatenate([mul(a, c) - mul(conj(d), b), mul(d, a) + mul(b, conj(c))])


def clique_report(dim):
    E = np.eye(dim)
    L = [np.array([mul(E[i], E[j]) for j in range(dim)]).T for i in range(dim)]
    sq = sum(np.allclose(L[i] @ L[i], -np.eye(dim)) for i in range(1, dim))
    G = nx.Graph()
    G.add_nodes_from(range(1, dim))
    pairs = 0
    for i, j in itertools.combinations(range(1, dim), 2):
        if np.allclose(L[i] @ L[j] + L[j] @ L[i], 0):
            G.add_edge(i, j)
            pairs += 1
    cl = list(nx.find_cliques(G))
    m = max(len(c) for c in cl)
    mx = sorted(sorted(c) for c in cl if len(c) == m)
    tot = (dim - 1) * (dim - 2) // 2
    print(f"dim {dim}: L²=-I {sq}/{dim-1} · 反交换对 {pairs}/{tot} · 最大团 {m} · 个数 {len(mx)} · {mx}")


clique_report(8)
clique_report(16)

# A-55
pts = [v for v in itertools.product([0, 1], repeat=3) if any(v)]
idx = {p: i for i, p in enumerate(pts)}
edges = list(itertools.combinations(range(7), 2))
eidx = {e: i for i, e in enumerate(edges)}
lines = set()
for a, b in edges:
    c = tuple((x + y) % 2 for x, y in zip(pts[a], pts[b]))
    lines.add(tuple(sorted((a, b, idx[c]))))
lines = sorted(lines)
assert len(lines) == 7
d1 = np.zeros((7, 21), dtype=np.uint8)
for (a, b), k in eidx.items():
    d1[a, k] = d1[b, k] = 1
d2 = np.zeros((21, 7), dtype=np.uint8)
for t, (a, b, c) in enumerate(lines):
    for e in [(a, b), (a, c), (b, c)]:
        d2[eidx[e], t] = 1


def rref(M):
    M = M.copy() % 2
    r = 0
    piv = []
    for c in range(M.shape[1]):
        p = next((i for i in range(r, M.shape[0]) if M[i, c]), None)
        if p is None:
            continue
        M[[r, p]] = M[[p, r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M):
    return len(rref(M)[1])


r1, r2 = rank(d1), rank(d2)
print(f"rank∂₁={r1} · rank∂₂={r2} · dim H₁={21 - r1 - r2}")

# 1-cycles basis (kernel of d1)
R, piv = rref(d1)
free = [c for c in range(21) if c not in piv]
Z = []
for f in free:
    v = np.zeros(21, dtype=np.uint8)
    v[f] = 1
    for row, pc in zip(R, piv):
        if row[f]:
            v[pc] = 1
    Z.append(v)
Z = np.array(Z)
B = d2.T.copy()  # boundaries as rows
assert rank(np.vstack([Z, B])) == len(Z)
# choose H1 basis: extend B to Z
basis = list(B)
H = []
for z in Z:
    if rank(np.array(basis + [z])) > len(basis):
        basis.append(z)
        H.append(z)
assert len(H) == 8


def mat_group():
    gens = []
    for M in itertools.product([0, 1], repeat=9):
        A = np.array(M, dtype=np.uint8).reshape(3, 3)
        if rank(A) == 3:
            gens.append(A)
    return gens


G = mat_group()
print(f"|GL(3,2)| = {len(G)}")


def act(A, chain):
    out = np.zeros(21, dtype=np.uint8)
    for k in np.nonzero(chain)[0]:
        a, b = edges[k]
        pa = tuple(int(x) for x in (A @ np.array(pts[a])) % 2)
        pb = tuple(int(x) for x in (A @ np.array(pts[b])) % 2)
        e = tuple(sorted((idx[pa], idx[pb])))
        out[eidx[e]] ^= 1
    return out


Bm = np.array(B)
full = 0
for coeffs in itertools.product([0, 1], repeat=8):
    if not any(coeffs):
        continue
    v = np.zeros(21, dtype=np.uint8)
    for c, h in zip(coeffs, H):
        if c:
            v ^= h
    span = [act(A, v) for A in G]
    if rank(np.vstack([Bm] + span)) - rank(Bm) == 8:
        full += 1
print(f"非零 H₁ 类生成全模：{full}/255")
