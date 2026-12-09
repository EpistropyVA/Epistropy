# -*- coding: utf-8 -*-
"""
holonomy_and_sq_same_object.py

The reading "2*pi = ker(exp) = S^1 holonomy" is carried by analogy. This
script puts holonomy and Sq^i on the SAME objects, measured by the same
code, so the two are compared as readings rather than as images.

Three readings per object, all on one triangulation:

  orientation holonomy  -- the most literal holonomy available: walk the
      dual graph of top simplices, propagate the induced sign across each
      shared codim-1 face, and see whether some loop returns with the sign
      flipped. Flip exists  <=>  w_1 != 0  <=>  non-orientable.
  Sq^1 on H^1  -- cup square H^1 x H^1 -> H^2.
  Sq^2 on H^2  -- cup square H^2 x H^2 -> H^4.

PRE-REGISTERED, before the third object is built:
  RP^2 x RP^2  holonomy FLIPS (non-orientable) , Sq^2 FIRES
  S^2  x S^2   holonomy CLOSES (orientable)    , Sq^2 QUIET
  RP^2 x S^2   holonomy FLIPS (non-orientable) , Sq^2 QUIET
      -- the third arm is the separator. w_1(A x B) = w_1(A) + w_1(B) is
      nonzero, while H^*(RP^2 x S^2;F2) = F2[x]/x^3 (x) F2[s]/s^2 has
      H^2 spanned by x^2 and s, both of which square to zero.
      If it comes out this way, orientation holonomy and Sq^2 are two
      independent readings, not one reading twice. If instead the two
      always agree, the holonomy/Sq^2 identification survives one more
      round and should be pushed further.
"""

from collections import deque
from itertools import combinations


# ---------------------------------------------------------------- F2 linear algebra

def rref(rows, ncols):
    basis = []
    for v in rows:
        cur = list(v)
        for b in basis:
            p = next((i for i, x in enumerate(b) if x), None)
            if p is not None and cur[p]:
                cur = [(cur[i] + b[i]) % 2 for i in range(ncols)]
        if any(cur):
            basis.append(cur)
    return basis


def in_span(v, basis, ncols):
    cur = list(v)
    for b in basis:
        p = next((i for i, x in enumerate(b) if x), None)
        if p is not None and cur[p]:
            cur = [(cur[i] + b[i]) % 2 for i in range(ncols)]
    return not any(cur)


def kernel(M, nrows, ncols):
    A = [[x % 2 for x in row] for row in M]
    piv = {}
    r = 0
    for c in range(ncols):
        p = next((i for i in range(r, nrows) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(nrows):
            if i != r and A[i][c]:
                A[i] = [(A[i][j] + A[r][j]) % 2 for j in range(ncols)]
        piv[c] = r
        r += 1
    out = []
    for fc in [c for c in range(ncols) if c not in piv]:
        v = [0] * ncols
        v[fc] = 1
        for c, rr in piv.items():
            v[c] = A[rr][fc] % 2
        out.append(v)
    return out


# ---------------------------------------------------------------- complexes

def closure(top):
    by_dim, seen = {}, set()
    for s in top:
        s = tuple(sorted(s))
        for k in range(1, len(s) + 1):
            for f in combinations(s, k):
                if f not in seen:
                    seen.add(f)
                    by_dim.setdefault(k - 1, []).append(f)
    for d in by_dim:
        by_dim[d].sort()
    return by_dim


def simplicial_product(topA, topB):
    top = []
    for sa in topA:
        sa = tuple(sorted(sa))
        for sb in topB:
            sb = tuple(sorted(sb))
            p, q = len(sa) - 1, len(sb) - 1
            for asteps in combinations(range(p + q), p):
                i = j = 0
                path = [(sa[0], sb[0])]
                aset = set(asteps)
                for k in range(p + q):
                    if k in aset:
                        i += 1
                    else:
                        j += 1
                    path.append((sa[i], sb[j]))
                top.append(tuple(path))
    return top


def flatten(top):
    verts = sorted({v for s in top for v in s})
    m = {v: i + 1 for i, v in enumerate(verts)}
    return [tuple(sorted(m[v] for v in s)) for s in top]


# ---------------------------------------------------------------- orientation holonomy

def orientation_holonomy(top):
    """Propagate induced signs across the dual graph of top simplices.

    Two n-simplices sharing an (n-1)-face f, with f appearing in position i
    of one and j of the other, are coherently oriented iff
        eps_tau = -(-1)^(i-j) * eps_sigma.
    Walk the graph; a loop that forces eps != eps is a sign flip, i.e. a
    nontrivial Z/2 holonomy, i.e. w_1 != 0.
    """
    top = [tuple(sorted(s)) for s in top]
    n = len(top[0]) - 1
    face_of = {}
    for si, s in enumerate(top):
        for i in range(len(s)):
            face_of.setdefault(s[:i] + s[i + 1:], []).append((si, i))

    mult = {}
    for f, lst in face_of.items():
        mult[len(lst)] = mult.get(len(lst), 0) + 1

    adj = {}
    for f, lst in face_of.items():
        if len(lst) != 2:
            continue
        (a, i), (b, j) = lst
        rel = -1 * (-1) ** (i - j)          # eps_b = rel * eps_a
        adj.setdefault(a, []).append((b, rel))
        adj.setdefault(b, []).append((a, rel))

    sign = {}
    flipped = False
    for start in range(len(top)):
        if start in sign:
            continue
        sign[start] = 1
        dq = deque([start])
        while dq:
            u = dq.popleft()
            for v, rel in adj.get(u, []):
                want = rel * sign[u]
                if v not in sign:
                    sign[v] = want
                    dq.append(v)
                elif sign[v] != want:
                    flipped = True
    return flipped, mult


# ---------------------------------------------------------------- cohomology + cup

def analyse(name, top, expect):
    by_dim = closure(top)
    idx = {d: {s: i for i, s in enumerate(by_dim[d])} for d in by_dim}
    n = {d: len(by_dim[d]) for d in by_dim}
    top_dim = max(by_dim)

    def delta_matrix(d):
        if d + 1 not in by_dim or d not in by_dim:
            return [], 0, n.get(d, 0)
        M = [[0] * n[d] for _ in range(n[d + 1])]
        for s, r in idx[d + 1].items():
            for k in range(len(s)):
                M[r][idx[d][s[:k] + s[k + 1:]]] ^= 1
        return M, n[d + 1], n[d]

    def cocycles(d):
        M, r1, c1 = delta_matrix(d)
        if r1 == 0:
            return [[1 if i == j else 0 for i in range(n[d])] for j in range(n[d])]
        return kernel(M, r1, c1)

    def coboundaries(d):
        if d == 0:
            return []
        M, r0, c0 = delta_matrix(d - 1)
        if r0 == 0:
            return []
        return rref([[M[r][c] for r in range(r0)] for c in range(c0)], n[d])

    def classes(d):
        B = coboundaries(d)
        reps, span = [], list(B)
        for z in cocycles(d):
            if not in_span(z, span, n[d]):
                reps.append(z)
                span = rref(span + [z], n[d])
        return reps, B

    def cup(a, b, p, q):
        """(a cup b)(v_0..v_{p+q}) = a(v_0..v_p) * b(v_p..v_{p+q})"""
        out = [0] * n[p + q]
        for s, r in idx[p + q].items():
            if a[idx[p][s[0:p + 1]]] and b[idx[q][s[p:p + q + 1]]]:
                out[r] ^= 1
        return out

    def square_census(d):
        reps, _ = classes(d)
        if not reps:
            return 0, 0
        Btar = coboundaries(2 * d)
        k = len(reps)
        fired = 0
        for m in range(1, 2 ** k):
            v = [0] * n[d]
            for i in range(k):
                if m >> i & 1:
                    v = [(v[j] + reps[i][j]) % 2 for j in range(n[d])]
            if not in_span(cup(v, v, d, d), Btar, n[2 * d]):
                fired += 1
        return k, fired

    flip, mult = orientation_holonomy(top)
    h1, sq1 = square_census(1)
    h2, sq2 = square_census(2)

    print("")
    print("=" * 74)
    print("  %s" % name)
    print("=" * 74)
    print("  simplices by dim   : %s" % {d: n[d] for d in sorted(n)})
    print("  chi                : %d" % sum((-1) ** d * n[d] for d in n))
    print("  codim-1 face multiplicities : %s   (pseudomanifold needs {2: all})"
          % mult)
    print("  orientation holonomy : %s   (pre-registered %s)"
          % ("FLIPS  w_1 != 0" if flip else "CLOSES  w_1 = 0", expect["hol"]))
    print("  dim H^1 = %d   Sq^1 fires on %d/%d nonzero classes"
          % (h1, sq1, 2 ** h1 - 1 if h1 else 0))
    print("  dim H^2 = %d   Sq^2 fires on %d/%d nonzero classes   (pre-registered %s)"
          % (h2, sq2, 2 ** h2 - 1 if h2 else 0, expect["sq2"]))
    return {"flip": flip, "sq2": sq2 > 0, "h1": h1, "h2": h2,
            "sq1": sq1 > 0, "pseudo": list(mult) == [2]}


# ---------------------------------------------------------------- objects

RP2_6 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]

OCTA = [(1, 3, 5), (1, 5, 4), (1, 4, 6), (1, 6, 3),
        (2, 5, 3), (2, 4, 5), (2, 6, 4), (2, 3, 6)]


if __name__ == "__main__":
    print("Holonomy and Sq^i measured on the same objects by the same code.")
    print("Pre-registration is in the module docstring.")

    a = analyse("RP^2 x RP^2", flatten(simplicial_product(RP2_6, RP2_6)),
                {"hol": "FLIPS", "sq2": "FIRES"})
    b = analyse("S^2 x S^2", flatten(simplicial_product(OCTA, OCTA)),
                {"hol": "CLOSES", "sq2": "QUIET"})
    c = analyse("RP^2 x S^2   << separator arm >>",
                flatten(simplicial_product(RP2_6, OCTA)),
                {"hol": "FLIPS", "sq2": "QUIET"})

    print("")
    print("=" * 74)
    print("JOINT TABLE")
    print("=" * 74)
    print("  %-14s %-22s %s" % ("object", "orientation holonomy", "Sq^2"))
    for nm, r in (("RP^2 x RP^2", a), ("S^2 x S^2", b), ("RP^2 x S^2", c)):
        print("  %-14s %-22s %s" % (nm,
                                    "FLIPS" if r["flip"] else "CLOSES",
                                    "FIRES" if r["sq2"] else "quiet"))
    print("")
    agree = all((r["flip"] == r["sq2"]) for r in (a, b, c))
    if agree:
        print("  => the two readings agree on all three arms. The holonomy/Sq^2")
        print("     identification survives this round; push it further.")
    else:
        print("  => SEPARATED. Orientation holonomy and Sq^2 are two independent")
        print("     readings, not one reading measured twice. The arm that")
        print("     separates them is the one carrying information.")
    if not all(r["pseudo"] for r in (a, b, c)):
        print("  !! some codim-1 face is not in exactly 2 top simplices --")
        print("     the orientation reading is only valid on a pseudomanifold.")
