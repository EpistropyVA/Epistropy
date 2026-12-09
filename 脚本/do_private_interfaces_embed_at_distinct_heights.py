"""Private interfaces at distinct heights: is the 0/512 of `does_the_next_period_plug_in_through_the_body_centre` only the ±1/2 pigeonhole?

Same model (T = F ∪ m(F) at K coordinates in x4 = 0, 9 blocked edges cut at their collision centre, cut point lifted along e4),
but each blocked edge gets its own height  s_e * h_e,  s_e = ±1, and edges through the same centre get distinct magnitudes h_e.
    stage 1: 512 sign patterns × one fixed magnitude assignment (body edges 1/4, 1/2, 3/4 · face edges 1/3, 2/3)
    stage 2: every sign pattern × every ordering of magnitudes within each centre (3! · 2!^3 = 48 orderings)
Read: number of embedding (sign, ordering) configurations; and among embedders, the per-centre sign pattern —
    is every centre's edges same-signed, and is the body centre opposite to the three face centres (the shared-interface pair)?
Falsification arm (pre-registered FAIL cell): all magnitudes = 1/2 must give 0/512 (coincident points), else the harness is wrong.
"""
import itertools
import sys

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M

EPS = M.EPS
blocked, collision, coord, faces, mid3 = M.blocked, M.collision, M.coord, M.faces, M.mid3
cidx = [collision.index(mid3(*e)) for e in blocked]          # centre index of each blocked edge
body = next(i for i, c in enumerate(collision) if c == (0.5, 0.5, 0.5))
by_centre = {i: [k for k in range(9) if cidx[k] == i] for i in range(4)}


def build(heights):
    V = {k: np.array([*coord[k], 0.0]) for k in range(7)}
    newv = {}
    for i, e in enumerate(blocked):
        newv[e] = ("e", i)
        V[("e", i)] = np.array([*mid3(*e), heights[i]])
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
            for (p, q, r, mpq, mqr, mrp) in ((a, b, c, mab, mbc, mca), (b, c, a, mbc, mca, mab), (c, a, b, mca, mab, mbc)):
                if n == 1 and mpq is not None:
                    tris += [(p, mpq, r), (mpq, q, r)]
                    break
                if n == 2 and mpq is not None and mqr is not None:
                    tris += [(mpq, q, mqr), (p, mpq, mqr), (p, mqr, r)]
                    break
    return V, tris


def embeds(V, tris, eps=EPS):
    # coincident vertices are an immediate failure (LP below cannot see two labels at one point sharing no triangle otherwise)
    keys = list(V)
    for x, y in itertools.combinations(keys, 2):
        if np.allclose(V[x], V[y]):
            return False
    for i, j in itertools.combinations(range(len(tris)), 2):
        t1, t2 = tris[i], tris[j]
        if all(isinstance(x, int) for x in t1) and all(isinstance(x, int) for x in t2):
            continue  # untouched pairs: BASE = 0 checked once in M
        if M.bad_pair(V, t1, t2, eps) or M.bad_pair(V, t2, t1, eps):
            return False
    return True


def magnitudes(order):
    """order: per centre a permutation; body gets (1/4,1/2,3/4), faces (1/3,2/3)."""
    h = [0.0] * 9
    for i in range(4):
        vals = (0.25, 0.5, 0.75) if i == body else (1 / 3, 2 / 3)
        for k, v in zip(by_centre[i], order[i]):
            h[k] = vals[v]
    return h


def pattern(signs):
    """per-centre sign set, body first."""
    out = []
    for i in [body] + [i for i in range(4) if i != body]:
        out.append("".join(sorted({"+" if signs[k] > 0 else "-" for k in by_centre[i]})))
    return tuple(out)


if __name__ == "__main__":
    print(f"body centre index {body} · edges per centre {[len(by_centre[i]) for i in range(4)]}")
    # falsification arm
    arm = sum(embeds(*build([s * 0.5 for s in signs])) for signs in itertools.product((1, -1), repeat=9))
    print(f"ARM all magnitudes 1/2: {arm} / 512 (must be 0)")
    assert arm == 0
    # stage 1
    id_order = {i: tuple(range(len(by_centre[i]))) for i in range(4)}
    h0 = magnitudes(id_order)
    good1 = [s for s in itertools.product((1, -1), repeat=9) if embeds(*build([a * b for a, b in zip(s, h0)]))]
    print(f"stage 1 fixed magnitudes: {len(good1)} / 512")
    for s in good1[:12]:
        print("   ", s, pattern(s))
    if "--stage2" not in sys.argv:
        sys.exit()
    # stage 2
    perms = {i: list(itertools.permutations(range(len(by_centre[i])))) for i in range(4)}
    orders = [dict(zip(range(4), combo)) for combo in itertools.product(*(perms[i] for i in range(4)))]
    from collections import Counter
    pat_count, sign_any = Counter(), set()
    total = 0
    for signs in itertools.product((1, -1), repeat=9):
        for od in orders:
            h = magnitudes(od)
            if embeds(*build([a * b for a, b in zip(signs, h)])):
                total += 1
                sign_any.add(signs)
                pat_count[pattern(signs)] += 1
    print(f"stage 2: embedding (signs, ordering) {total} / {512 * len(orders)} · distinct sign patterns {len(sign_any)}")
    for p, n in pat_count.most_common():
        print(f"    body,face,face,face = {p} : {n}")
