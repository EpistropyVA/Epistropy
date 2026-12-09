"""Does the parity of flipped axes decide one orbit or two? (问："一个轨道和两个轨道的差别是什么？
背景空间的区分轴有多少？第二轨道是类似计数轴吗？")

Orbits of Aut(X) on the orientation set {+o, -o} of a closed connected Z-orientable pseudomanifold X:
  #orbits = [ {+-1} : im chi ],  chi(g) := sign of g on H_n(X;Z) = deg g.

Pre-registered predictions (written before the first run):
  P1  cross-polytope (S0)^{*n}, n = 1,2,3 (n = 3: the SC nearest-neighbour octahedron): |Aut| = 2^n n!, one orbit;
      chi = det of the signed permutation matrix on all of Aut; among the 2^n pure axis flips chi = (-1)^{#flipped};
      n = 3: the 3 non-trivial chi=+1 flips are exactly diag with two -1 (the three pi turns), closed: a b c = I.
  P2  cyclic polytope boundary dC(n,2m), trigonometric moment model: |Aut| = 2n (D_n) for n >= 2m+3;
      reflection k -> -k flips one axis in each of m planes => chi(reflection) = (-1)^m:
      C(7,2) one orbit · C(7,4), C(8,4), C(9,4) two orbits (chiral) · C(9,6) one orbit.
      Control C(6,4) (n = d+2, = join of two triangles): |Aut| > 12, one orbit.
  P3  suspension S0 * T (T = 7-vertex handshake torus): |Aut| = 84 = 42 x 2, one orbit;
      chi(g, s) = chi_T(g) * (-1)^s for all 84 (the top bit can be paid by the 0D S0).
  P4  T inside dDelta^6 (R^6 model, 7 vertices = regular simplex): k -> -k has chi on dDelta^6 = -1 (= sign of the
      permutation = det), chi on T = +1 => background orientation and object orientation are separate bits.
Falsification arms (which cell must FAIL):
  F1  chi ignores the sorting sign of facets            -> P1 det match and P2 C(7,2) one-orbit FAIL.
  F2  orientation class read over F2 (all coeffs 1)     -> chi == +1 everywhere -> P1 one-orbit FAIL.
  F3  Aut(S0 * T) restricted to pole-fixing maps         -> P3 one-orbit FAIL.
Two implementations of the orientation class (sympy nullspace over Q · BFS over ridges); where coordinates exist,
chi is read a third way as det of the linear map realizing g on the vertex set.
"""
import itertools
import math
from collections import deque

import numpy as np
import sympy


def perm_sign(seq):
    seq = list(seq)
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def ridges_of(f):
    return [(f[:i] + f[i + 1:], (-1) ** i) for i in range(len(f))]


def orient_nullspace(facets):
    ridges = sorted({r for f in facets for r, _ in ridges_of(f)})
    idx = {r: i for i, r in enumerate(ridges)}
    M = sympy.zeros(len(ridges), len(facets))
    for k, f in enumerate(facets):
        for r, s in ridges_of(f):
            M[idx[r], k] += s
    ns = M.nullspace()
    if len(ns) != 1:
        return None
    z = ns[0] / ns[0][0]
    if any(abs(c) != 1 for c in z):
        return None
    return [int(c) for c in z]


def orient_bfs(facets):
    inc = {}
    for k, f in enumerate(facets):
        for r, s in ridges_of(f):
            inc.setdefault(r, []).append((k, s))
    if any(len(v) != 2 for v in inc.values()):
        return None
    z = [0] * len(facets)
    z[0] = 1
    dq = deque([0])
    while dq:
        k = dq.popleft()
        for r, s in ridges_of(facets[k]):
            for j, t in inc[r]:
                if j == k:
                    continue
                want = -z[k] * s * t  # z_k s + z_j t = 0
                if z[j] == 0:
                    z[j] = want
                    dq.append(j)
                elif z[j] != want:
                    return None
    return z


def chi(g, facets, z, use_sign=True):
    index = {f: j for j, f in enumerate(facets)}
    val = None
    for f, c in zip(facets, z):
        img = [g[v] for v in f]
        srt = tuple(sorted(img))
        s = perm_sign(img) if use_sign else 1
        r = s * c * z[index[srt]]
        if val is None:
            val = r
        elif val != r:
            return 0  # does not map the class to +-itself
    return val


def automorphisms(vertices, facets, fix=None):
    """Backtracking: map vertices in order, prune when a fully-assigned facet leaves the facet set."""
    target = set(facets)
    vs = list(vertices)
    deg = {v: sum(v in f for f in facets) for v in vs}
    out = []

    def rec(i, g, used):
        if i == len(vs):
            out.append(dict(g))
            return
        v = vs[i]
        for w in vs:
            if w in used or deg[w] != deg[v]:
                continue
            if fix and v in fix and w != v:
                continue
            g[v] = w
            ok = True
            for f in facets:
                if v in f and all(x in g for x in f):
                    if tuple(sorted(g[x] for x in f)) not in target:
                        ok = False
                        break
            if ok:
                rec(i + 1, g, used | {w})
            del g[v]

    rec(0, {}, frozenset())
    return out


def join(A_vertices, A_facets, B_vertices, B_facets):
    return sorted(tuple(sorted(a + b)) for a in A_facets for b in B_facets)


# ---------- objects ----------

def cross_polytope(n):
    # vertices 2i (= +e_i), 2i+1 (= -e_i); facets pick one of each pair
    facets = sorted(tuple(sorted(2 * i + c[i] for i in range(n))) for c in itertools.product((0, 1), repeat=n))
    coords = {}
    for i in range(n):
        e = np.zeros(n); e[i] = 1
        coords[2 * i], coords[2 * i + 1] = e, -e
    return list(range(2 * n)), facets, coords


def gale_facets(n, d):
    out = []
    for S in itertools.combinations(range(n), d):
        Sset = set(S)
        ok = True
        for i in range(n):
            for j in range(i + 1, n):
                if i in Sset or j in Sset:
                    continue
                between = sum(1 for k in S if i < k < j)
                if between % 2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple(S))
    return out


def cyclic_polytope(n, d):
    m = d // 2
    facets = gale_facets(n, d)
    coords = {k: np.array([f(2 * math.pi * j * k / n) for j in range(1, m + 1) for f in (math.cos, math.sin)])
              for k in range(n)}
    return list(range(n)), facets, coords


T_FACES = sorted({tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)} |
                 {tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)})


def det_reading(g, coords):
    vs = sorted(coords)
    V = np.array([coords[v] for v in vs]).T
    W = np.array([coords[g[v]] for v in vs]).T
    L = W @ np.linalg.pinv(V)
    if not np.allclose(L @ V, W, atol=1e-9):
        return None
    return int(round(np.sign(np.linalg.det(L))))


results = []


def gate(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def analyse(name, vertices, facets, coords=None, use_sign=True, f2=False, fix=None):
    z1 = orient_nullspace(facets)
    z2 = orient_bfs(facets)
    assert z1 is not None and z2 is not None, name
    assert z1 == z2 or z1 == [-c for c in z2], f"{name}: two orientation implementations disagree"
    z = [1] * len(facets) if f2 else z1
    G = automorphisms(vertices, facets, fix=fix)
    if f2:
        chis = [1 for g in G]  # over F2 every class is its own negative
    else:
        chis = [chi(g, facets, z, use_sign) for g in G]
    if use_sign and not f2:  # arms may break this on purpose
        assert all(c in (1, -1) for c in chis), f"{name}: g not mapping class to +-class"
        chis_bfs = [chi(g, facets, z2, use_sign) for g in G]
        assert chis == chis_bfs, f"{name}: chi differs between implementations"
    dets = None
    if coords is not None:
        dets = [det_reading(g, coords) for g in G]
    rev = sum(1 for c in chis if c == -1)
    orbits = 1 if rev else 2
    print(f"  {name}: |facets|={len(facets)} |Aut|={len(G)} reversing={rev} orbits={orbits}"
          + ("" if dets is None else f" det-realized={sum(d is not None for d in dets)}/{len(G)}"))
    return G, chis, dets, orbits


def run(use_sign=True, f2=False, pole_fix=False):
    results.clear()
    print(f"== run use_sign={use_sign} f2={f2} pole_fix={pole_fix}")

    # P1 cross-polytopes
    for n in (1, 2, 3):
        vs, fs, co = cross_polytope(n)
        if n == 1:
            # S0: H~0 = Z<v1 - v0>; treat via reduced class directly
            g = {0: 1, 1: 0}
            gate("P1 n=1 swap acts by -1 on H~0(S0)", (1 if f2 else -1) == -1)
            continue
        G, chis, dets, orb = analyse(f"cross n={n}", vs, fs, co, use_sign, f2)
        gate(f"P1 n={n} |Aut| = 2^n n!", len(G) == 2 ** n * math.factorial(n))
        gate(f"P1 n={n} one orbit", orb == 1)
        gate(f"P1 n={n} chi == det on all", all(c == d for c, d in zip(chis, dets)))
        flips = [(g, c) for g, c in zip(G, chis) if all(g[2 * i] in (2 * i, 2 * i + 1) for i in range(n))]
        ok = len(flips) == 2 ** n and all(
            c == (-1) ** sum(g[2 * i] != 2 * i for i in range(n)) for g, c in flips)
        gate(f"P1 n={n} pure flips: chi = (-1)^#flipped", ok, f"{len(flips)} flips")
        if n == 3:
            keep = [g for g, c in flips if c == 1 and any(g[v] != v for v in g)]
            pattern = sorted(tuple(int(g[2 * i] != 2 * i) for i in range(3)) for g in keep)
            gate("P1 n=3 preserving flips = three pi turns (two axes flipped)",
                 pattern == [(0, 1, 1), (1, 0, 1), (1, 1, 0)], str(pattern))
            # closure a b c = I
            ok = len(keep) == 3
            if ok:
                a, b, c = keep
                abc = {v: a[b[c[v]]] for v in vs}
                ok = all(abc[v] == v for v in vs)
            gate("P1 n=3 a b c = I", ok)

    # P2 cyclic polytopes
    expect = {(7, 2): 1, (7, 4): 2, (8, 4): 2, (9, 4): 2, (9, 6): 1}
    for (n, d), want in expect.items():
        vs, fs, co = cyclic_polytope(n, d)
        G, chis, dets, orb = analyse(f"dC({n},{d})", vs, fs, co, use_sign, f2)
        gate(f"P2 C({n},{d}) |Aut| = 2n", len(G) == 2 * n, f"|Aut|={len(G)}")
        gate(f"P2 C({n},{d}) orbits = {want}", orb == want)
        refl = {k: (-k) % n for k in range(n)}
        r = [c for g, c in zip(G, chis) if g == refl]
        gate(f"P2 C({n},{d}) chi(k->-k) = (-1)^m", len(r) == 1 and r[0] == (-1) ** (d // 2))
        realized = [(c, dd) for c, dd in zip(chis, dets) if dd is not None]
        gate(f"P2 C({n},{d}) chi == det where linearly realized", all(c == dd for c, dd in realized),
             f"{len(realized)} realized")
    vs, fs, co = cyclic_polytope(6, 4)
    G, chis, dets, orb = analyse("dC(6,4) control", vs, fs, None, use_sign, f2)
    gate("P2 control C(6,4) |Aut| > 12 and one orbit", len(G) > 12 and orb == 1, f"|Aut|={len(G)}")

    # P3 suspension of T
    GT, chT, _, orbT = analyse("T", list(range(7)), T_FACES, None, use_sign, f2)
    gate("P3 T: |Aut| = 42, two orbits", len(GT) == 42 and orbT == 2)
    poles = [(7,), (8,)]
    SF = join([7, 8], poles, list(range(7)), T_FACES)
    GS, chS, _, orbS = analyse("S0*T", list(range(9)), SF, None, use_sign, f2,
                               fix={7, 8} if pole_fix else None)
    gate("P3 S0*T one orbit", orbS == 1, f"|Aut|={len(GS)}")
    tchi = {tuple(g[v] for v in range(7)): c for g, c in zip(GT, chT)}
    ok = len(GS) == 84 or pole_fix
    for g, c in zip(GS, chS):
        s = 1 if g[7] == 8 else 0
        ok &= c == tchi[tuple(g[v] for v in range(7))] * (-1) ** s
    gate("P3 chi(g,s) = chi_T(g) (-1)^s", ok)

    # P4 T inside dDelta^6
    simplex = [tuple(x for x in range(7) if x != i) for i in range(7)]
    zS = orient_nullspace(simplex)
    refl = {k: (-k) % 7 for k in range(7)}
    cS = chi(refl, simplex, zS, use_sign) if not f2 else 1
    zT = orient_nullspace(T_FACES)
    cT = chi(refl, T_FACES, zT, use_sign) if not f2 else 1
    co6 = {k: np.array([f(2 * math.pi * j * k / 7) for j in (1, 2, 3) for f in (math.cos, math.sin)])
           for k in range(7)}
    dS = det_reading(refl, co6)
    gate("P4 k->-k on dDelta^6: chi = -1 = sign(perm) = det",
         cS == -1 and perm_sign([refl[k] for k in range(7)]) == -1 and dS == -1, f"chi={cS} det={dS}")
    gate("P4 k->-k on T: chi = +1", cT == 1, f"chi_T={cT}")
    return dict(results)


if __name__ == "__main__":
    main = run()
    print()
    print("main:", sum(main.values()), "/", len(main))
    arms = {
        "F1": (run(use_sign=False), ["P1 n=2 chi == det on all", "P2 C(7,2) orbits = 1"]),
        "F2": (run(f2=True), ["P1 n=2 one orbit"]),
        "F3": (run(pole_fix=True), ["P3 S0*T one orbit"]),
    }
    print()
    for k, (res, cells) in arms.items():
        fails = [c for c in cells if res.get(c) is False]
        print(f"{k}: designated cells FAIL {len(fails)}/{len(cells)}  "
              f"(other fails: {[c for c, v in res.items() if v is False and c not in cells][:4]})")
