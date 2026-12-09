# -*- coding: utf-8 -*-
"""
wu_classes_four_arms.py

Total check on every 4D reading taken this session, plus the missing arm.

The session measured, on three closed 4-complexes, an orientation holonomy
and a cup-square census. Those are two separate pieces of code reading two
separate things. Wu's theorem ties them together: on a closed n-manifold
there are classes v_i with <v_i u x> = <Sq^i x>, and v_1 = w_1, v_2 = w_2 +
w_1^2. So v_1 and v_2 can be solved for directly from the cochain data and
compared against the holonomy and the census. Three routes, one answer, or
something this session is wrong.

Computed here, per object, from the triangulation alone:
  dim H^k, k = 0..4, and the Poincare duality check dim H^k = dim H^{4-k}
      -- if PD fails the object is not a closed manifold and every other
      reading on it is void. This check was never run this session.
  cup pairing H^2 x H^2 -> H^4 nondegenerate  (PD in the middle degree)
  x |-> x u x on H^2 is LINEAR                (measured, not assumed --
      the 4/7 count earlier depends on it)
  v_2 solved from  <v_2 u x> = <x u x>  for all x in H^2
  Sq^1 on H^3 via the integral Bockstein (lift F2 cochain to 0/1 integers,
      apply integer delta, divide by 2, reduce) -- independent of the
      cup-square code
  v_1 solved from  <v_1 u y> = <Sq^1 y>  for all y in H^3

Cross-checks, each of which can fail:
  (i)   v_1 != 0  <=>  orientation holonomy flips
  (ii)  v_2 != 0  <=>  the cup-square census fired
  (iii) Poincare duality holds in every degree

ARM 4, PRE-REGISTERED SEPARATELY. The session has (v1,v2) = (1,1), (1,0),
(0,0). Missing is (0,1): orientable, non-spin. No product of surfaces can
supply it -- w(A x B) = w(A)w(B), and a product of orientable surfaces is
spin. So arm 4 is built as a quotient: S^2 x S^2 modulo the diagonal
antipodal map (x,y) -> (-x,-y). That map is fixed-point free, and its
degree is (-1)(-1) = +1, so the quotient should be ORIENTABLE. Whether it
is spin is exactly what is not known in advance -- this script does not
predict v_2 for arm 4. If v_2 != 0 the missing corner is filled; if v_2 = 0
it is a second spin arm and the corner stays open. Both are reported.
"""

from collections import deque
from itertools import combinations, product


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
    piv, r = {}, 0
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


def solve(M, b, nrows, ncols):
    """solve M x = b over F2; return one solution or None"""
    A = [list(M[i]) + [b[i]] for i in range(nrows)]
    piv, r = {}, 0
    for c in range(ncols):
        p = next((i for i in range(r, nrows) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(nrows):
            if i != r and A[i][c]:
                A[i] = [(A[i][j] + A[r][j]) % 2 for j in range(ncols + 1)]
        piv[c] = r
        r += 1
    for i in range(nrows):
        if all(A[i][j] == 0 for j in range(ncols)) and A[i][ncols]:
            return None
    x = [0] * ncols
    for c, rr in piv.items():
        x[c] = A[rr][ncols]
    return x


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


def quotient(top, involution):
    """identify v ~ involution(v); requires the action to be strongly free
    (no simplex contains an orbit pair), which is checked and reported."""
    reps = {}
    for s in top:
        for v in s:
            w = involution(v)
            r = min(v, w)
            reps[v] = r
    ok = all(len({reps[v] for v in s}) == len(s) for s in top)
    out = sorted({tuple(sorted({reps[v] for v in s})) for s in top})
    return out, ok


# ---------------------------------------------------------------- orientation holonomy

def orientation_flips(top):
    top = [tuple(sorted(s)) for s in top]
    face_of = {}
    for si, s in enumerate(top):
        for i in range(len(s)):
            face_of.setdefault(s[:i] + s[i + 1:], []).append((si, i))
    mult = sorted({len(v) for v in face_of.values()})
    adj = {}
    for f, lst in face_of.items():
        if len(lst) != 2:
            continue
        (a, i), (b, j) = lst
        rel = -1 * (-1) ** (i - j)
        adj.setdefault(a, []).append((b, rel))
        adj.setdefault(b, []).append((a, rel))
    sign, flipped = {}, False
    for st in range(len(top)):
        if st in sign:
            continue
        sign[st] = 1
        dq = deque([st])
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


# ---------------------------------------------------------------- main analysis

def analyse(name, top, note=""):
    by_dim = closure(top)
    idx = {d: {s: i for i, s in enumerate(by_dim[d])} for d in by_dim}
    n = {d: len(by_dim[d]) for d in by_dim}
    N = max(by_dim)

    def dmat(d):
        if d + 1 not in by_dim or d not in by_dim:
            return [], 0, n.get(d, 0)
        M = [[0] * n[d] for _ in range(n[d + 1])]
        for s, r in idx[d + 1].items():
            for k in range(len(s)):
                M[r][idx[d][s[:k] + s[k + 1:]]] ^= 1
        return M, n[d + 1], n[d]

    def cobound(d):
        if d == 0:
            return []
        M, r0, c0 = dmat(d - 1)
        if r0 == 0:
            return []
        return rref([[M[r][c] for r in range(r0)] for c in range(c0)], n[d])

    def classes(d):
        M, r1, c1 = dmat(d)
        Z = (kernel(M, r1, c1) if r1 else
             [[1 if i == j else 0 for i in range(n[d])] for j in range(n[d])])
        B = cobound(d)
        reps, span = [], list(B)
        for z in Z:
            if not in_span(z, span, n[d]):
                reps.append(z)
                span = rref(span + [z], n[d])
        return reps, B

    H = {d: classes(d) for d in range(N + 1)}
    B4 = H[N][1]

    def cup(a, b, p, q):
        out = [0] * n[p + q]
        for s, r in idx[p + q].items():
            if a[idx[p][s[0:p + 1]]] and b[idx[q][s[p:p + q + 1]]]:
                out[r] ^= 1
        return out

    def ev(c):
        """<c,[M]> for c in C^4 : nonzero in H^4 <=> 1"""
        return 0 if in_span(c, B4, n[N]) else 1

    def bockstein(y, d):
        """Sq^1 on H^d via integral Bockstein: lift to 0/1, integer delta, /2"""
        M, r0, c0 = dmat(d)
        out = []
        for r in range(r0):
            s = sum(M2 for M2 in [])  # placeholder, replaced below
        # integer coboundary with signs
        res = [0] * n[d + 1]
        for s, r in idx[d + 1].items():
            tot = 0
            for k in range(len(s)):
                tot += ((-1) ** k) * y[idx[d][s[:k] + s[k + 1:]]]
            res[r] = tot
        assert all(t % 2 == 0 for t in res), "lift is not a cocycle mod 2"
        return [(t // 2) % 2 for t in res]

    flips, mult = orientation_flips(top)

    print("")
    print("=" * 74)
    print("  %s%s" % (name, ("   " + note) if note else ""))
    print("=" * 74)
    print("  simplices          : %s" % {d: n[d] for d in sorted(n)})
    print("  chi                : %d" % sum((-1) ** d * n[d] for d in n))
    print("  codim-1 multiplicities : %s   (closed manifold needs [2])" % mult)

    betti = [len(H[d][0]) for d in range(N + 1)]
    pd = all(betti[k] == betti[N - k] for k in range(N + 1))
    print("  dim H^k            : %s" % betti)
    print("  Poincare duality   : %s" % ("HOLDS" if pd else "*** FAILS ***"))

    print("  orientation holonomy : %s" % ("FLIPS" if flips else "closes"))

    # --- middle pairing, squaring linearity, v_2
    r2 = H[2][0]
    k2 = len(r2)
    P = [[ev(cup(r2[i], r2[j], 2, 2)) for j in range(k2)] for i in range(k2)]
    nondeg = len(rref([row[:] for row in P], k2)) == k2 if k2 else True
    q = [ev(cup(r2[i], r2[i], 2, 2)) for i in range(k2)]

    lin = True
    for m in range(1, 2 ** k2):
        v = [0] * n[2]
        acc = 0
        for i in range(k2):
            if m >> i & 1:
                v = [(v[j] + r2[i][j]) % 2 for j in range(n[2])]
                acc ^= q[i]
        if ev(cup(v, v, 2, 2)) != acc:
            lin = False
    print("  cup pairing H^2xH^2 nondegenerate : %s" % nondeg)
    print("  x -> x u x on H^2 is LINEAR       : %s   (measured)" % lin)

    v2coord = solve(P, q, k2, k2) if k2 else []
    v2nz = bool(v2coord) and any(v2coord)
    census2 = sum(1 for m in range(1, 2 ** k2)
                  if ev(cup(*(lambda v: (v, v))(
                      [sum(r2[i][j] for i in range(k2) if m >> i & 1) % 2
                       for j in range(n[2])]), 2, 2)))
    print("  v_2                : %s   (Sq^2 census fired on %d/%d)"
          % ("NONZERO" if v2nz else "zero", census2, 2 ** k2 - 1 if k2 else 0))

    # --- v_1 from the Bockstein on H^3
    r1, r3 = H[1][0], H[3][0]
    k1, k3 = len(r1), len(r3)
    v1nz = None
    if k1 and k3:
        R = [[ev(cup(r1[i], r3[j], 1, 3)) for j in range(k3)] for i in range(k1)]
        rhs = [ev(bockstein(r3[j], 3)) for j in range(k3)]
        Rt = [[R[i][j] for i in range(k1)] for j in range(k3)]
        v1coord = solve(Rt, rhs, k3, k1)
        v1nz = bool(v1coord) and any(v1coord)
        print("  v_1 (from Bockstein on H^3) : %s"
              % ("NONZERO" if v1nz else "zero"))
    else:
        v1nz = False
        print("  v_1                : zero  (H^1 or H^3 is 0)")

    ok_i = (v1nz == flips)
    ok_ii = (v2nz == (census2 > 0))
    print("  cross-check (i)  v_1 != 0  <=>  holonomy flips : %s" % ok_i)
    print("  cross-check (ii) v_2 != 0  <=>  census fired   : %s" % ok_ii)
    return {"pd": pd, "v1": v1nz, "v2": v2nz, "i": ok_i, "ii": ok_ii,
            "lin": lin, "nondeg": nondeg, "closed": mult == [2]}


# ---------------------------------------------------------------- objects

RP2_6 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]

OCTA = [(1, 3, 5), (1, 5, 4), (1, 4, 6), (1, 6, 3),
        (2, 5, 3), (2, 4, 5), (2, 6, 4), (2, 3, 6)]

ANTI = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5}


if __name__ == "__main__":
    print("Wu classes solved from cochain data; pre-registration in docstring.")

    res = {}
    res["RP2xRP2"] = analyse("RP^2 x RP^2",
                             flatten(simplicial_product(RP2_6, RP2_6)))
    res["S2xS2"] = analyse("S^2 x S^2",
                           flatten(simplicial_product(OCTA, OCTA)))
    res["RP2xS2"] = analyse("RP^2 x S^2",
                            flatten(simplicial_product(RP2_6, OCTA)))

    # WARNING: this arm-4 build (octahedral) was FALSIFIED -- chi = 14,
    # codim-1 multiplicity 4, Poincare duality fails, so its v_1/v_2 are
    # not manifold readings.  The octahedron is S^0 * S^0 * S^0, leaving
    # zero resolution margin under the antipodal map.  The live arm 4 uses
    # the icosahedron: see run_arm4_with_validated_code.py.  Kept here as
    # the recorded failure path; do not quote its output.
    prod = simplicial_product(OCTA, OCTA)
    qtop, strongly_free = quotient(prod, lambda uv: (ANTI[uv[0]], ANTI[uv[1]]))
    print("")
    print("  [arm 4]  diagonal antipodal action strongly free : %s"
          % strongly_free)
    res["quot"] = analyse("(S^2 x S^2) / diagonal antipodal",
                          flatten(qtop), "<< arm 4, v_2 not pre-registered >>")

    print("")
    print("=" * 74)
    print("TOTAL CHECK")
    print("=" * 74)
    print("  %-34s %-4s %-4s %s" % ("object", "v_1", "v_2", "PD / closed / checks"))
    for nm in ("RP2xRP2", "S2xS2", "RP2xS2", "quot"):
        r = res[nm]
        print("  %-34s %-4s %-4s %s"
              % (nm, int(r["v1"]), int(r["v2"]),
                 "PD=%s closed=%s (i)=%s (ii)=%s lin=%s nondeg=%s"
                 % (r["pd"], r["closed"], r["i"], r["ii"], r["lin"], r["nondeg"])))
    allok = all(r["pd"] and r["closed"] and r["i"] and r["ii"] and r["lin"]
                and r["nondeg"] for r in res.values())
    print("")
    print("  every check passed on every arm : %s" % allok)
    corners = {(int(r["v1"]), int(r["v2"])) for r in res.values()}
    print("  (v_1,v_2) corners realised      : %s of 4" % len(corners))
    print("  corners                         : %s" % sorted(corners))
    if (0, 1) in corners:
        print("  => the missing corner (orientable, non-spin) is FILLED.")
    else:
        print("  => the missing corner (0,1) is STILL OPEN. Arm 4 did not")
        print("     supply it; a genuinely non-spin orientable object is needed.")
