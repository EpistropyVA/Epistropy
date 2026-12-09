"""Does orientation break isotropy? (question: 1 is isotropic; does orientation break it, via two 1s?)

Isotropy at a vertex v := the stabilizer H_v acts transitively on the directions out of v (neighbours).
Homogeneity := H acts transitively on vertices.
chi(g) := sign of g on the integral orientation class (H_n with Z coefficients).

Pre-registered predictions (written before the first run):
  P1  S0 : sigma acts on reduced H0(S0;Z) = Z<v1-v0> by -1, over F2 by +1; a single point has reduced H0 = 0.
  P2  C_n (n=3..8): |Aut| = 2n; chi = +1 on n rotations, -1 on n reflections; ker chi vertex-transitive;
      vertex stabilizer: in Aut order 2 transitive on 2 neighbours, in ker chi order 1, orbits [1,1].
  P3  cube surface: |Aut| = 48, chi = +1 on 24; ker chi vertex-transitive; vertex stabilizer 6 in Aut, 3 in ker chi,
      both transitive on 3 neighbours; on stabilizers, chi = +1 <=> link action is a rotation (6/6).
  P4  handshake torus T (A_i={i,i+1,i+3}, B_i={i,i+2,i+3} on Z/7): |Aut| = 42 = AGL(1,7); chi = +1 42/42;
      vertex stabilizer 6, transitive on 6 neighbours, link hexagon action = rotations 6/6.
  P5  edge order tau (x->y iff y-x in {1,2,4}) on T: 21 preserve, 21 reverse; tau-stabilizer vertex stabilizer 3,
      orbits on neighbours [3,3].
  P6  Fano (lines A_i): |Aut| = 168, point stabilizer 24 transitive on 6; tau-stabilizer 21, tau-reversers 0,
      its point stabilizer 3 with orbits [3,3].
  P7  every face of T is a directed 3-cycle under tau; o := tau-traversal x colour (A +, B -) equals the
      integral orientation up to global sign (reproduces spectral-sequence anchor 定向即三族循环序).
Falsification arms (which cell must FAIL):
  F1  chi replaced by constant +1  -> P2 reflection count and P3 24/24 split FAIL.
  F2  transitivity test replaced by "always transitive" -> P2 ker-chi orbits and P5/P6 [3,3] FAIL.
  F3  T with one face replaced (B_0 -> {0,2,4}) -> no integral orientation -> P4 FAIL.
Two implementations of the orientation class: BFS propagation vs sympy nullspace of boundary_2 over Q;
link rotation/reflection is a third, independent reading of chi on vertex stabilizers.
"""
import itertools
from collections import deque

import sympy


def same_cyclic(a, b):
    """+1 if b is a rotation of a, -1 if a rotation of reversed a, 0 otherwise."""
    a, b = list(a), list(b)
    n = len(a)
    if sorted(a) != sorted(b):
        return 0
    for r in range(n):
        if a[r:] + a[:r] == b:
            return 1
    ra = a[::-1]
    for r in range(n):
        if ra[r:] + ra[:r] == b:
            return -1
    return 0


def directed_edges(seq, s):
    q = list(seq) if s == 1 else list(seq)[::-1]
    return [(q[i], q[(i + 1) % len(q)]) for i in range(len(q))]


def orient_bfs(faces):
    edge_faces = {}
    for k, f in enumerate(faces):
        for (u, v) in directed_edges(f, 1):
            edge_faces.setdefault(frozenset((u, v)), []).append(k)
    if any(len(x) != 2 for x in edge_faces.values()):
        return None
    signs = [0] * len(faces)
    signs[0] = 1
    dq = deque([0])
    while dq:
        k = dq.popleft()
        for (u, v) in directed_edges(faces[k], signs[k]):
            for j in edge_faces[frozenset((u, v))]:
                if j == k:
                    continue
                sj = 1 if (v, u) in directed_edges(faces[j], 1) else -1
                if signs[j] == 0:
                    signs[j] = sj
                    dq.append(j)
                elif signs[j] != sj:
                    return None
    return signs


def orient_nullspace(faces):
    edges = sorted({tuple(sorted(e)) for f in faces for e in directed_edges(f, 1)})
    idx = {e: i for i, e in enumerate(edges)}
    M = sympy.zeros(len(edges), len(faces))
    for k, f in enumerate(faces):
        for (u, v) in directed_edges(f, 1):
            M[idx[tuple(sorted((u, v)))], k] += 1 if u < v else -1
    ns = M.nullspace()
    if len(ns) != 1:
        return None
    z = ns[0]
    z = z / z[0]
    if any(abs(c) != 1 for c in z):
        return None
    return [int(c) for c in z]


def chi(g, faces, signs):
    index = {frozenset(f): j for j, f in enumerate(faces)}
    val = None
    for f, s in zip(faces, signs):
        img = [g[v] for v in f]
        j = index[frozenset(img)]
        c = same_cyclic(faces[j], img)
        assert c != 0
        r = s * c * signs[j]
        if val is None:
            val = r
        elif val != r:
            raise AssertionError("g does not map the cycle to +-itself")
    return val


def automorphisms(vertices, blocks):
    target = {frozenset(b) for b in blocks}
    out = []
    for p in itertools.permutations(vertices):
        g = dict(zip(vertices, p))
        if all(frozenset(g[v] for v in b) in target for b in blocks):
            out.append(g)
    return out


def neighbours(blocks, v):
    nb = set()
    for b in blocks:
        if v in b:
            nb |= set(b)
    nb.discard(v)
    return nb


def orbits(group, points):
    points = set(points)
    seen, res = set(), []
    for x in sorted(points):
        if x in seen:
            continue
        orb = {g[x] for g in group}
        seen |= orb
        res.append(len(orb))
    return sorted(res)


def is_transitive(group, points):
    return len(orbits(group, points)) == 1


def link_cycle(faces, v):
    """Cyclic order of v's neighbours: a~b if some face has a, v, b consecutive."""
    adj = {}
    for f in faces:
        f = list(f)
        if v not in f:
            continue
        i = f.index(v)
        a, b = f[i - 1], f[(i + 1) % len(f)]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    start = min(adj)
    cyc, prev, cur = [start], None, start
    while True:
        nxt = min(x for x in adj[cur] if x != prev) if prev is not None else min(adj[cur])
        if nxt == start:
            break
        cyc.append(nxt)
        prev, cur = cur, nxt
    assert len(cyc) == len(adj)
    return cyc


def link_rotation(g, faces, v):
    cyc = link_cycle(faces, v)
    return same_cyclic(cyc, [g[x] for x in cyc])


results = []


def gate(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def run(CHI=None, TRANS=None, T_FACES=None):
    chi_f = CHI or chi
    trans_f = TRANS or is_transitive
    results.clear()

    # P1 S0
    # reduced H0(S0;Z) = ker(augmentation) = Z<v1 - v0>; sigma swaps v0, v1
    v = sympy.Matrix([-1, 1])
    sigma = sympy.Matrix([[0, 1], [1, 0]])
    img = sigma * v
    gate("P1 sigma on H~0(S0;Z) = -1", img == -v, f"sigma(v1-v0) = {list(img)}")
    gate("P1 sigma on H~0(S0;F2) = +1", [x % 2 for x in img] == [x % 2 for x in v])
    gate("P1 point: H~0 = 0", sympy.Matrix([[1]]).nullspace() == [])

    # P2 C_n
    ok_all = True
    for n in range(3, 9):
        V = list(range(n))
        E = [(i, (i + 1) % n) for i in V]
        G = automorphisms(V, E)
        ch = []
        for g in G:  # 1-cycle sum of directed (i, i+1)
            s = {(g[i] - g[(i + 1) % n]) % n for i in V}
            ch.append(1 if s == {n - 1} else -1)
        if CHI is not None:
            ch = [CHI(g, None, None) for g in G]
        K = [g for g, c in zip(G, ch) if c == 1]
        stab = [g for g in G if g[0] == 0]
        stabK = [g for g in K if g[0] == 0]
        nb = neighbours(E, 0)
        ok = (len(G) == 2 * n and ch.count(1) == n and ch.count(-1) == n and trans_f(K, V)
              and len(stab) == 2 and trans_f(stab, nb) and len(stabK) == 1 and not trans_f(stabK, nb))
        ok_all &= ok
        print(f"     C_{n}: |Aut|={len(G)} chi+={ch.count(1)} chi-={ch.count(-1)} |Stab|={len(stab)} "
              f"|Stab∩ker|={len(stabK)} orbits(ker-stab on nbrs)={orbits(stabK, nb)}")
    gate("P2 C_n: orientation leaves homogeneity, kills vertex isotropy", ok_all)

    # P3 cube surface
    V = list(range(8))
    faces = []
    for k in range(3):
        i, j = [x for x in range(3) if x != k]
        for b in (0, 1):
            cyc = [(b << k) | (x << i) | (y << j) for (x, y) in ((0, 0), (1, 0), (1, 1), (0, 1))]
            faces.append(tuple(cyc))
    s1, s2 = orient_bfs(faces), orient_nullspace(faces)
    gate("P3 cube orientation: two implementations agree", s1 is not None and s1 == s2)
    G = automorphisms(V, faces)
    ch = [chi_f(g, faces, s1) for g in G]
    K = [g for g, c in zip(G, ch) if c == 1]
    stab = [g for g in G if g[0] == 0]
    stabK = [g for g in K if g[0] == 0]
    nb = neighbours([tuple(sorted(e)) for f in faces for e in directed_edges(f, 1)], 0)
    link_ok = all((link_rotation(g, faces, 0) == 1) == (chi_f(g, faces, s1) == 1) for g in stab)
    gate("P3 cube: |Aut|=48, chi+ = 24", len(G) == 48 and ch.count(1) == 24, f"chi+={ch.count(1)}")
    gate("P3 cube: ker chi homogeneous; stabilizer 6 -> 3, both transitive on 3 nbrs",
         trans_f(K, V) and len(stab) == 6 and len(stabK) == 3 and trans_f(stab, nb) and trans_f(stabK, nb),
         f"|Stab|={len(stab)} |Stab∩ker|={len(stabK)} orbits={orbits(stabK, nb)}")
    gate("P3 cube: chi = +1 <=> link rotation, on stabilizer", link_ok)

    # P4 handshake torus
    V = list(range(7))
    A = [(i, (i + 1) % 7, (i + 3) % 7) for i in V]
    B = [(i, (i + 2) % 7, (i + 3) % 7) for i in V]
    facesT = T_FACES or (A + B)
    s1, s2 = orient_bfs(facesT), orient_nullspace(facesT)
    gate("P4 T orientation exists, two implementations agree", s1 is not None and s1 == s2)
    if s1 is None:
        return results
    G = automorphisms(V, facesT)
    agl = all(any(all(g[x] == (a * x + b) % 7 for x in V) for a in range(1, 7) for b in range(7)) for g in G)
    ch = [chi_f(g, facesT, s1) for g in G]
    stab = [g for g in G if g[0] == 0]
    nb = neighbours(facesT, 0)
    link = [link_rotation(g, facesT, 0) for g in stab]
    gate("P4 T: |Aut|=42 = AGL(1,7), chi = +1 on all", len(G) == 42 and agl and ch.count(1) == 42,
         f"|Aut|={len(G)} chi+={ch.count(1)}")
    gate("P4 T: vertex stabilizer 6, transitive on 6 nbrs, link action all rotations",
         len(stab) == 6 and trans_f(stab, nb) and link.count(1) == 6,
         f"orbits={orbits(stab, nb)} link rot/ref={link.count(1)}/{link.count(-1)}")

    # P5 tau on T
    QR = {1, 2, 4}
    tau = {(x, y) for x in V for y in V if (y - x) % 7 in QR}
    taur = {(y, x) for (x, y) in tau}
    keep = [g for g in G if {(g[x], g[y]) for (x, y) in tau} == tau]
    rev = [g for g in G if {(g[x], g[y]) for (x, y) in tau} == taur]
    stK = [g for g in keep if g[0] == 0]
    gate("P5 tau on T: 21 keep, 21 reverse; keep-stabilizer 3, orbits [3,3]",
         len(keep) == 21 and len(rev) == 21 and len(stK) == 3 and not trans_f(stK, nb) and orbits(stK, nb) == [3, 3],
         f"keep={len(keep)} rev={len(rev)} orbits={orbits(stK, nb)} out-nbrs of 0={sorted(QR)}")

    # P6 Fano
    F = automorphisms(V, A)
    stF = [g for g in F if g[0] == 0]
    keepF = [g for g in F if {(g[x], g[y]) for (x, y) in tau} == tau]
    revF = [g for g in F if {(g[x], g[y]) for (x, y) in tau} == taur]
    stKF = [g for g in keepF if g[0] == 0]
    nbF = neighbours(A, 0)
    gate("P6 Fano: |Aut|=168, point-stab 24 transitive on 6", len(F) == 168 and len(stF) == 24 and trans_f(stF, nbF))
    gate("P6 Fano: tau-stab 21, reversers 0, its point-stab 3 orbits [3,3]",
         len(keepF) == 21 and len(revF) == 0 and len(stKF) == 3 and not trans_f(stKF, nbF),
         f"keep={len(keepF)} rev={len(revF)} orbits={orbits(stKF, nbF)} keep transitive on points={trans_f(keepF, V)}")

    # P7 tau x colour = orientation
    cyc_ok = all(set(directed_edges(f, 1)) <= tau or set(directed_edges(f, -1)) <= tau for f in facesT)
    o = []
    for k, f in enumerate(facesT):
        t = 1 if set(directed_edges(f, 1)) <= tau else -1
        o.append(t * (1 if k < 7 else -1))
    gate("P7 every face a directed tau 3-cycle; tau x colour = +-orientation",
         cyc_ok and (o == s1 or o == [-x for x in s1]))
    return list(results)


if __name__ == "__main__":
    print("=== main run ===")
    main = run()
    print("\n=== F1: chi := +1 ===")
    f1 = run(CHI=lambda g, f, s: 1)
    print("\n=== F2: transitivity := always True ===")
    f2 = run(TRANS=lambda grp, pts: True)
    print("\n=== F3: T with B_0 -> (0,2,4) ===")
    V = range(7)
    bad = [(i, (i + 1) % 7, (i + 3) % 7) for i in V] + [(0, 2, 4)] + [(i, (i + 2) % 7, (i + 3) % 7) for i in range(1, 7)]
    f3 = run(T_FACES=bad)
    print("\n=== summary ===")
    print(f"main: {sum(ok for _, ok in main)}/{len(main)}")
    for tag, rs, must in (("F1", f1, ["P2", "P3 cube: |Aut|"]), ("F2", f2, ["P2", "P5", "P6 Fano: tau"]),
                          ("F3", f3, ["P4 T orientation"])):
        failed = [n for n, ok in rs if not ok]
        hit = all(any(n.startswith(m) for n in failed) for m in must)
        print(f"{tag}: failed={failed}  predicted cells all FAIL: {hit}")
