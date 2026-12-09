# -*- coding: utf-8 -*-
"""
antipode_quotient_creates_torsion.py

算什么
  把立方体表面按对径 sigma: v -> v+111 取商，并在商前商后各跑一次三栏读数：
    A 栏  rank H_n(X;Z)     B 栏  2-挠个数 t_n     C 栏  dim H_n(X;F_2)
  问一句可数的话：三栏在哪一步由「退化成一栏」变成「两两不同」。

  取商前：立方体表面 = S^2，无挠，三栏重合。
  取商后：f-向量减半，chi 由 2 变 1，出现 Z/2，三栏分开。
  ⟹ 挠不是对象自带的，是**自由对合取商这一步产生的**。

辖域
  有限单纯复形；三角剖分按 sigma 等变选取（对面上的对角线取另一面的 sigma-像），
  否则商不是单纯复形。Smith 标准形给 Z 侧不变因子，F_2 侧走秩。
  只统计 2-挠。不覆盖：上同调侧、cup 积、非自由作用。

  ⚠ 「自由」不够，四条可数条件逐条验：无不动顶点 · 无单形与自身的像相交 ·
  单形内无两顶点互为 sigma-像 · **逐维恰好减半**。
  ⚠ 第四条是本脚本第一版漏掉的那条：立方体表面的粗剖分自由但不正则，
  18 条边商成 6 条而非 9 条，得到的是圆盘不是 RP^2。修法是先做重心细分。

读数
  见同名 _results.txt。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')


# ---------- 立方体表面：sigma-等变三角剖分 ----------

def cube_surface_equivariant():
    """Q_3 surface, triangulated so that sigma(v)=v xor 111 permutes the triangles."""
    V = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    idx = {p: i for i, p in enumerate(V)}
    sig = lambda p: tuple(1 - c for c in p)

    top = []
    for axis in range(3):
        quad0 = [p for p in V if p[axis] == 0]
        quad0.sort(key=lambda p: tuple(c for a, c in enumerate(p) if a != axis))
        a, b, c, d = quad0[0], quad0[1], quad0[3], quad0[2]      # cyclic order
        # diagonal a-c on the val=0 face; its sigma-image on the val=1 face
        top += [frozenset((idx[a], idx[b], idx[c])),
                frozenset((idx[a], idx[c], idx[d])),
                frozenset((idx[sig(a)], idx[sig(b)], idx[sig(c)])),
                frozenset((idx[sig(a)], idx[sig(c)], idx[sig(d)]))]
    sigma = {i: idx[sig(p)] for i, p in enumerate(V)}
    return close_under_faces(top), sigma


def close_under_faces(top):
    faces = set()
    for t in top:
        s = sorted(t)
        for k in range(1, len(s) + 1):
            faces |= {frozenset(c) for c in combinations(s, k)}
    return sorted(faces, key=lambda s: (len(s), sorted(s)))


def barycentric(faces, sigma):
    """Barycentric subdivision; sigma is carried along on the new vertex set."""
    order = sorted(faces, key=lambda s: (len(s), sorted(s)))
    vid = {f: i for i, f in enumerate(order)}
    img = lambda f: frozenset(sigma[v] for v in f)
    new_sigma = {vid[f]: vid[img(f)] for f in order}
    top = []
    def chains(f, acc):
        acc = acc + [f]
        subs = [g for g in order if g < f]
        if not subs:
            top.append(frozenset(vid[x] for x in acc))
        for g in subs:
            chains(g, acc)
    maxd = max(len(f) for f in faces)
    for f in [x for x in order if len(x) == maxd]:
        chains(f, [])
    return close_under_faces(top), new_sigma


def check_regular(faces, sigma):
    """Four countable conditions for the quotient to be a simplicial complex."""
    fixed_v = [v for v in sigma if sigma[v] == v]
    img = lambda f: frozenset(sigma[v] for v in f)
    self_meet = [f for f in faces if f & img(f)]
    inner = [f for f in faces if any(sigma[u] in f for u in f)]
    bd, qd = by_dim(faces), by_dim(quotient(faces, sigma))
    halves = {d: (len(bd[d]), len(qd.get(d, [])), len(bd[d]) == 2 * len(qd.get(d, [])))
              for d in sorted(bd)}
    return dict(fixed_vertices=fixed_v, simplex_meets_image=len(self_meet),
                inner_sigma_pair=len(inner), halving_by_dim=halves,
                all_halved=all(v[2] for v in halves.values()))


def quotient(faces, sigma):
    rep = {v: min(v, sigma[v]) for v in sigma}
    label = {r: k for k, r in enumerate(sorted(set(rep.values())))}
    out = {frozenset(label[rep[v]] for v in f) for f in faces}
    return sorted(out, key=lambda s: (len(s), sorted(s)))


# ---------- 同调 ----------

def by_dim(faces):
    d = {}
    for f in faces:
        d.setdefault(len(f) - 1, []).append(f)
    for k in d:
        d[k] = sorted(d[k], key=lambda s: sorted(s))
    return d


def boundary(bd, d):
    if d not in bd or d - 1 not in bd:
        return []
    rows, cols = bd[d - 1], bd[d]
    idx = {f: i for i, f in enumerate(rows)}
    M = [[0] * len(cols) for _ in rows]
    for j, f in enumerate(cols):
        s = sorted(f)
        for k in range(len(s)):
            M[idx[frozenset(s[:k] + s[k + 1:])]][j] = (-1) ** k
    return M


def rank_mod2(M):
    if not M or not M[0]:
        return 0
    M = [[x % 2 for x in row] for row in M]
    r = 0
    for c in range(len(M[0])):
        piv = next((i for i in range(r, len(M)) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(len(M)):
            if i != r and M[i][c]:
                M[i] = [(a + b) % 2 for a, b in zip(M[i], M[r])]
        r += 1
    return r


def smith_invariants(M):
    if not M or not M[0]:
        return []
    A = [row[:] for row in M]
    rows, cols = len(A), len(A[0])
    inv, t = [], 0
    while t < rows and t < cols:
        piv, best = None, None
        for i in range(t, rows):
            for j in range(t, cols):
                if A[i][j] and (best is None or abs(A[i][j]) < best):
                    best, piv = abs(A[i][j]), (i, j)
        if piv is None:
            break
        i, j = piv
        A[t], A[i] = A[i], A[t]
        for r in A:
            r[t], r[j] = r[j], r[t]
        done = False
        while not done:
            done = True
            for i in range(t + 1, rows):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    A[i] = [a - q * b for a, b in zip(A[i], A[t])]
                    if A[i][t]:
                        A[t], A[i] = A[i], A[t]
                        done = False
            for j in range(t + 1, cols):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    for r in A:
                        r[j] -= q * r[t]
                    if A[t][j]:
                        for r in A:
                            r[t], r[j] = r[j], r[t]
                        done = False
        inv.append(abs(A[t][t]))
        t += 1
    return [x for x in inv if x]


def homology(faces):
    bd = by_dim(faces)
    maxd = max(bd)
    inv = {d: smith_invariants(boundary(bd, d)) for d in range(1, maxd + 1)}
    r2 = {d: rank_mod2(boundary(bd, d)) for d in range(1, maxd + 1)}
    out = {}
    for d in range(maxd + 1):
        n = len(bd[d])
        free = n - len(inv.get(d, [])) - len(inv.get(d + 1, []))
        tors = [x for x in inv.get(d + 1, []) if x > 1]
        out[d] = dict(free=free, tors=tors,
                      t2=sum(1 for x in tors if x % 2 == 0),
                      f2=n - r2.get(d, 0) - r2.get(d + 1, 0))
    return out, [len(bd[d]) for d in range(maxd + 1)]


def report(name, faces):
    H, fvec = homology(faces)
    chi = sum((-1) ** d * fvec[d] for d in range(len(fvec)))
    print("--- {} ---  f-vector {}   chi = {}".format(name, fvec, chi))
    hdr = "{:>2} | {:>13} | {:>8} | {:>5} | {:>14} | {}"
    print(hdr.format("n", "A rank H_n(Z)", "torsion", "B t_n", "C dim H_n(F2)", "A==C"))
    collapsed = True
    for d in range(max(H) + 1):
        h = H[d]
        ts = '-' if not h['tors'] else '+'.join("Z/" + str(x) for x in h['tors'])
        same = h['free'] == h['f2']
        collapsed &= same
        print(hdr.format(d, h['free'], ts, h['t2'], h['f2'], "yes" if same else "NO"))
    print("three columns collapse to one: {}".format(collapsed))
    print()
    return collapsed


def main():
    S0, sig0 = cube_surface_equivariant()
    print("coarse triangulation, four countable conditions")
    c0 = check_regular(S0, sig0)
    for k, v in c0.items():
        print("  {:<22} = {}".format(k, v))
    print("  -> regular? {}".format(c0["all_halved"]))
    print()

    S, sigma = barycentric(S0, sig0)
    print("after one barycentric subdivision")
    c1 = check_regular(S, sigma)
    for k, v in c1.items():
        print("  {:<22} = {}".format(k, v))
    print("  -> regular? {}".format(c1["all_halved"]))
    print()

    before = report("cube surface (subdivided)", S)
    Q = quotient(S, sigma)
    after = report("cube surface / sigma", Q)

    print("collapsed before quotient : {}".format(before))
    print("collapsed after  quotient : {}".format(after))
    print("torsion is produced by the quotient step, not carried by the object: {}"
          .format(before and not after))


if __name__ == "__main__":
    main()
