# -*- coding: utf-8 -*-
"""
three_ones_one_bridge.py

算什么
  对一组测试复形，并排给出三栏读数并检验把三栏串起来的那一条恒等式：
    A 栏  Z 系数：自由秩  rank H_n(X;Z)
    B 栏  Z 系数：2-挠个数 t_n   （即 H_n(X;Z) 里 Z/2^k 直和项的个数）
    C 栏  F_2 系数：dim H_n(X;F_2)
  检验（万有系数在 F_2 上的形状）：
      dim H_n(X;F_2)  ==  rank H_n(X;Z) + t_n + t_{n-1}
  t_n 项来自 H_n ⊗ F_2，t_{n-1} 项来自 Tor(H_{n-1}, F_2)。
  两项落在相邻两度 —— 这一位移即整 Bockstein 的方向。

辖域
  有限单纯复形；Smith 标准形给 Z 侧不变因子，F_2 侧走秩。
  只统计 2-挠（奇挠在 F_2 上不显形，本表不覆盖）。
  不覆盖：上同调侧、cup 积、Sq^1 与整 Bockstein 的区别（两者已在语料中分列）。

读数
  见同名 _results.txt。无挠对象三栏退化为一栏；
  RP^2 是本组里唯一三栏两两不同的对象，且差额恰由单个 Z/2 在相邻两度各贡献一次。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')


# ---------- complexes ----------

def simplex_boundary(n):
    """S^n as the boundary complex of an (n+1)-simplex."""
    V = list(range(n + 2))
    return [frozenset(c) for k in range(1, n + 2) for c in combinations(V, k)]


def icosahedron():
    """12 vertices as cyclic perms of (0,+-1,+-phi); edges = closest pairs."""
    phi = (1 + 5 ** 0.5) / 2
    pts = []
    for a in (1, -1):
        for b in (phi, -phi):
            pts += [(0, a, b), (a, b, 0), (b, 0, a)]
    pts = sorted(set(pts))
    d2 = lambda p, q: sum((x - y) ** 2 for x, y in zip(p, q))
    m = min(d2(p, q) for i, p in enumerate(pts) for q in pts[i + 1:])
    adj = {i: {j for j in range(len(pts)) if j != i and abs(d2(pts[i], pts[j]) - m) < 1e-6}
           for i in range(len(pts))}
    tris = [frozenset((i, j, k)) for i, j, k in combinations(range(len(pts)), 3)
            if j in adj[i] and k in adj[i] and k in adj[j]]
    return pts, tris


def close_under_faces(top):
    faces = set()
    for t in top:
        s = sorted(t)
        for k in range(1, len(s) + 1):
            faces |= {frozenset(c) for c in combinations(s, k)}
    return sorted(faces, key=lambda s: (len(s), sorted(s)))


def rp2():
    """RP^2 = icosahedron / antipodal map. 6 vertices, 15 edges, 10 faces."""
    pts, tris = icosahedron()
    idx = {p: i for i, p in enumerate(pts)}
    anti = {i: idx[tuple(-c for c in p)] for i, p in enumerate(pts)}
    rep = {i: min(i, anti[i]) for i in range(len(pts))}
    labels = {v: k for k, v in enumerate(sorted(set(rep.values())))}
    top = sorted({frozenset(labels[rep[v]] for v in t) for t in tris},
                 key=lambda s: sorted(s))
    return close_under_faces(top)


def cube_surface():
    """Surface of Q_3: each square face split into two triangles."""
    V = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    idx = {p: i for i, p in enumerate(V)}
    top = []
    for axis in range(3):
        for val in (0, 1):
            quad = [p for p in V if p[axis] == val]
            quad.sort(key=lambda p: tuple(c for a, c in enumerate(p) if a != axis))
            a, b, c, d = (idx[p] for p in [quad[0], quad[1], quad[3], quad[2]])
            top += [frozenset((a, b, c)), frozenset((a, c, d))]
    return close_under_faces(top)


# ---------- linear algebra ----------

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
    rows, cols = len(M), len(M[0])
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(rows):
            if i != r and M[i][c]:
                M[i] = [(a + b) % 2 for a, b in zip(M[i], M[r])]
        r += 1
    return r


def smith_invariants(M):
    """Nonzero invariant factors of an integer matrix."""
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
        t2 = sum(1 for x in tors if x % 2 == 0)
        f2 = n - r2.get(d, 0) - r2.get(d + 1, 0)
        out[d] = dict(free=free, tors=tors, t2=t2, f2=f2)
    return out


# ---------- report ----------

def main():
    objs = [("S^0", simplex_boundary(0)), ("S^1", simplex_boundary(1)),
            ("S^2", simplex_boundary(2)), ("S^3", simplex_boundary(3)),
            ("cube surface", cube_surface()), ("RP^2", rp2())]
    all_ok = True
    for name, F in objs:
        H = homology(F)
        print("--- " + name + " ---")
        header = "{:>2} | {:>14} | {:>10} | {:>6} | {:>14} | {:>15} | ok"
        print(header.format("n", "A rank H_n(Z)", "torsion", "B t_n",
                            "C dim H_n(F2)", "A + t_n + t_n-1"))
        for d in range(max(H) + 1):
            h = H[d]
            prev = H[d - 1]['t2'] if d >= 1 else 0
            pred = h['free'] + h['t2'] + prev
            ok = (pred == h['f2'])
            all_ok &= ok
            ts = '-' if not h['tors'] else '+'.join("Z/" + str(x) for x in h['tors'])
            print(header.replace(" | ok", " | {}").format(
                d, h['free'], ts, h['t2'], h['f2'], pred, "OK" if ok else "FAIL"))
        print()
    print("universal-coefficient identity holds on every row: " + str(all_ok))
    print()
    print("column collapse check  (A == C on every degree?)")
    for name, F in objs:
        H = homology(F)
        same = all(H[d]['free'] == H[d]['f2'] for d in H)
        print("  {:<14} A == C : {}".format(name, same))


if __name__ == "__main__":
    main()
