"""Next period plugs into this one: the collision centres become new vertices lifted off the 3D hyperplane along e4.
Does the subdivided handshake torus then embed in R^4, and do the up/down choices have to agree?

This period: T = F ∪ m(F) on F8^* (t^3+t^2+1), placed at K coordinates (normal-basis bits, `互洽（二） ⟦锚:洞即NULL的链接⟧` table)
in the hyperplane x4 = 0. Collision centres (which_centres_does_the_handshake_occupy): body centre + 3 face centres away
from 000; 9 blocked edges. Each blocked edge is cut at its centre; the cut point is lifted to (centre, s * 1/2), s = ±1.
    (a) shared interface: one new vertex per collision centre (4 signs, 16 configurations)
    (b) private interface: one new vertex per blocked edge (9 signs, 512 configurations)
Triangles containing blocked edges are re-triangulated through the new vertices; others stay in x4 = 0.
Embedding test: every pair of triangles meets only in their shared face (LP feasibility, scipy, EPS = 1e-4; rerun at 1e-3 for robustness).
Pre-registered: BASE pairs of untouched triangles that intersect improperly (config-independent) = 0, else no config can embed;
    (a)/(b): number of embedding configurations; V's guess: few, coordinated, ideally 2 (all up / all down).
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

EPS = 1e-4  # must sit well above HiGHS feasibility tolerance (1e-7); first run used 1e-7 and reported false hits

# coordinates of beta^k (k = 0..6) in the normal basis (beta, beta^2, beta^4)
coord = {1: (1, 0, 0), 2: (0, 1, 0), 4: (0, 0, 1), 5: (0, 1, 1), 3: (1, 0, 1), 6: (1, 1, 0), 0: (1, 1, 1)}
pts = {k: v for k, v in coord.items()}
xor = lambda a, b: tuple(x ^ y for x, y in zip(a, b))
inv_v = {v: k for k, v in coord.items()}
F = {frozenset(k for k in (a, b, inv_v[xor(coord[a], coord[b])])) for a in range(7) for b in range(7) if a != b}
G = {frozenset((-k) % 7 for k in L) for L in F}
assert len(F) == 7 and len(G) == 7 and not (F & G)
faces = [tuple(sorted(L)) for L in F | G]


def mid3(a, b):
    return tuple((x + y) / 2 for x, y in zip(coord[a], coord[b]))


edges = list(itertools.combinations(range(7), 2))
use = {}
for e in edges:
    use.setdefault(mid3(*e), []).append(e)
collision = sorted(c for c, es in use.items() if len(es) >= 2)
blocked = [e for e in edges if mid3(*e) in collision]
assert len(collision) == 4 and len(blocked) == 9


def build(signs, shared):
    """return vertex coordinates (dict) and triangle list for a sign assignment."""
    V = {k: np.array([*coord[k], 0.0]) for k in range(7)}
    newv = {}
    for i, e in enumerate(blocked):
        c = mid3(*e)
        key = ("c", collision.index(c)) if shared else ("e", i)
        s = signs[collision.index(c)] if shared else signs[i]
        newv[e] = key
        V[key] = np.array([*c, 0.5 * s])
    tris = []
    for (a, b, c) in faces:
        cut = {frozenset(e): newv[e] for e in blocked if set(e) <= {a, b, c}}
        m = lambda x, y: cut.get(frozenset((x, y)))
        mab, mbc, mca = m(a, b), m(b, c), m(c, a)
        n = sum(x is not None for x in (mab, mbc, mca))
        if n == 0:
            tris.append((a, b, c))
        elif n == 3:
            tris += [(a, mab, mca), (b, mbc, mab), (c, mca, mbc), (mab, mbc, mca)]
        else:
            # rotate so the uncut edges/cuts are in a fixed pattern
            # ⚠ the n == 2 diagonal (which cut vertex is the fan apex) follows the LABEL order of (a, b, c), not structure:
            #   on this carrier it mixes body/face apexes. Label-free: all apexes body → 10/16, all face → 0/16
            #   (`which_diagonals_make_the_parity_pair_unique.py`). The 2/16 below is this labelling's subdivision only.
            for (p, q, r, mpq, mqr, mrp) in ((a, b, c, mab, mbc, mca), (b, c, a, mbc, mca, mab), (c, a, b, mca, mab, mbc)):
                if n == 1 and mpq is not None:
                    tris += [(p, mpq, r), (mpq, q, r)]
                    break
                if n == 2 and mpq is not None and mqr is not None:
                    tris += [(mpq, q, mqr), (p, mpq, mqr), (p, mqr, r)]
                    break
    return V, tris


def bad_pair(V, t1, t2, eps=EPS):
    s = set(t1) & set(t2)
    P = [V[x] for x in t1]
    Q = [V[x] for x in t2]
    # variables: barycentric (l0,l1,l2) for P and (m0,m1,m2) for Q, equality sum l_i P_i = sum m_j Q_j
    A_eq = np.zeros((6, 6))
    b_eq = np.zeros(6)
    for d in range(4):
        A_eq[d, :3] = [p[d] for p in P]
        A_eq[d, 3:] = [-q[d] for q in Q]
    A_eq[4, :3] = 1
    b_eq[4] = 1
    A_eq[5, 3:] = 1
    b_eq[5] = 1
    # exclude the shared simplex: total weight on non-shared vertices of P >= eps
    ns = [i for i, x in enumerate(t1) if x not in s]
    A_ub = np.zeros((1, 6))
    for i in ns:
        A_ub[0, i] = -1
    res = linprog(np.zeros(6), A_ub=A_ub, b_ub=[-eps], A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * 6, method="highs")
    return res.status == 0


def improper_pairs(V, tris, only=None, eps=EPS):
    out = []
    for i, j in itertools.combinations(range(len(tris)), 2):
        if only is not None and not only(tris[i], tris[j]):
            continue
        if len(set(tris[i]) & set(tris[j])) == 3:
            continue
        if bad_pair(V, tris[i], tris[j], eps):
            out.append((tris[i], tris[j]))
    return out


if __name__ == "__main__":
    V0, tris0 = build([1] * 4, True)
    untouched = [t for t in tris0 if all(isinstance(x, int) for x in t)]
    base = improper_pairs(V0, untouched)
    print(f"faces 14 · blocked edges {len(blocked)} · untouched triangles {len(untouched)} · BASE improper pairs among them {len(base)}")
    for p in base[:6]:
        print("   ", p)
    for shared, n in ((True, 4), (False, 9)):
        good = []
        for signs in itertools.product((1, -1), repeat=n):
            V, tris = build(signs, shared)
            touched = lambda t1, t2: not (all(isinstance(x, int) for x in t1) and all(isinstance(x, int) for x in t2))
            if not base and not improper_pairs(V, tris, only=touched):
                good.append(signs)
        print(f"({'a' if shared else 'b'}) {'shared' if shared else 'private'} interfaces: embedding configurations {len(good)} / {2 ** n}")
        for g in good[:8]:
            print("   ", g)


# 补出处（v643）：EPS 稳健性——同一判据（BASE ＋ touched 对，bad_pair 单向，同 (a)/(b)）在 eps = 1e-3 下重数共享／私有界面的嵌入配置数
if __name__ == "__main__":
    EXPECTED = ["eps=1e-3 shared 2", "eps=1e-3 private 0"]           # 预注册：存档手附段逐字值
    E3 = 1e-3
    base3 = improper_pairs(V0, untouched, eps=E3)
    print(f"— 补出处（v643）：eps = {E3:g} rerun (code-produced) · BASE improper pairs at this eps {len(base3)}")
    for (shared, n), exp in zip(((True, 4), (False, 9)), EXPECTED):
        good3 = []
        for signs in itertools.product((1, -1), repeat=n):
            V, tris = build(signs, shared)
            touched = lambda t1, t2: not (all(isinstance(x, int) for x in t1) and all(isinstance(x, int) for x in t2))
            if not base3 and not improper_pairs(V, tris, only=touched, eps=E3):
                good3.append(signs)
        got = f"eps=1e-3 {'shared' if shared else 'private'} {len(good3)}"
        print(got)
        print(("    MATCH" if got == exp else f"    MISMATCH 预期 {exp} 实得 {got}") + (f" · configs {good3}" if good3 else ""))
