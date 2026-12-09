# -*- coding: utf-8 -*-
"""
does_the_twenty_one_family_split_beyond_q_two.py

What it computes
  On PG(2,q), q in {2,3,4} (F_4 exact, 2-bit polynomial basis, w^2 = w+1),
  three G-sets:
      PP = unordered point pairs,  FL = flags (point on line),  LP = unordered line pairs
  with G = PGL(3,q) (built as a permutation group on points by closure from
  generators; order asserted against q^3 (q^3-1)(q^2-1)); for q = 4 also
  PGammaL(3,4) = PGL(3,4) extended by coordinatewise Frobenius.
  For each set: size, orbit count, stabiliser order of each orbit rep.
  For each pair of sets: isomorphic as G-sets?  Test = orbit-by-orbit
  "exists y with Stab(y) == Stab(x_rep)" (exact, not a character test).
  Also: permutation-character equality (necessary condition only; reported
  separately so the two tests can disagree).
  Also: the "determination" matrix -- number of G-maps X -> Y for transitive X,
  i.e. #{y : Stab(x0) <= Stab(y)} -- over X,Y in {point, line, PP, FL, LP}.
  Also: the three q = 2 maps of why_one_subgroup_has_many_names.py and their
  natural q > 2 generalisations, each judged: defined / injective / surjective /
  equivariance violations over |X| * |G|.

Scope
  Only PG(2,q), q = 2,3,4, these three sets (plus points, lines as targets).
  No reading of what the split means for any other object.

Gates
  G1  q = 2 must reproduce the source script: sizes 21/21/21, the three maps
      bijective with 0 / 3528 equivariance violations (3528 = 21 * 168 =
      |domain| * |GL(3,2)|, the number of (x, g) pairs checked).
  G2  q = 3: |PP| = 78, |FL| = 52 -> PP ~ FL must be False; if the matcher
      reports True the implementation is wrong (run aborts).
  G3  matcher is not constant-False: at q = 2 it must report all three
      isomorphic; with H = {1} at q = 3 (every set = union of singleton
      orbits, so isomorphism = equal size) it must report PP ~ LP True and
      PP ~ FL False.
  G4  falsification arm: H = Stab(point) in PGL(3,3). Orbit counts under H
      must exceed those under G; if equal, the action is broken (abort).
"""
import sys
import itertools
from collections import Counter
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


# ---------------------------------------------------------------- fields
def make_field(q):
    if q in (2, 3):
        add = [[(a + b) % q for b in range(q)] for a in range(q)]
        mul = [[(a * b) % q for b in range(q)] for a in range(q)]
    elif q == 4:
        # element = 2-bit int b1*w + b0 ; w^2 = w + 1
        def m(a, b):
            r = 0
            for i in range(2):
                if (b >> i) & 1:
                    r ^= a << i
            if r & 4:
                r ^= 0b111  # w^2 -> w + 1
            return r
        add = [[a ^ b for b in range(4)] for a in range(4)]
        mul = [[m(a, b) for b in range(4)] for a in range(4)]
    else:
        raise ValueError
    inv = [None] + [next(b for b in range(1, q) if mul[a][b] == 1) for a in range(1, q)]
    neg = [next(b for b in range(q) if add[a][b] == 0) for a in range(q)]
    return add, mul, inv, neg


class Plane:
    def __init__(self, q):
        self.q = q
        self.add, self.mul, self.inv, self.neg = make_field(q)
        vecs = list(itertools.product(range(q), repeat=3))
        self.P = [v for v in vecs if any(v) and v[next(i for i in range(3) if v[i])] == 1]
        self.pidx = {v: i for i, v in enumerate(self.P)}
        n = len(self.P)
        assert n == q * q + q + 1
        self.n = n
        # lines: dual normalised vectors; incidence dot = 0
        self.L = []
        for u in self.P:
            pts = frozenset(i for i, v in enumerate(self.P) if self.dot(u, v) == 0)
            self.L.append(pts)
        assert all(len(l) == q + 1 for l in self.L)
        self.lidx = {l: i for i, l in enumerate(self.L)}
        self.line_of = {}
        for li, l in enumerate(self.L):
            for a, b in itertools.combinations(sorted(l), 2):
                self.line_of[(a, b)] = li
                self.line_of[(b, a)] = li

    def dot(self, u, v):
        r = 0
        for a, b in zip(u, v):
            r = self.add[r][self.mul[a][b]]
        return r

    def norm(self, v):
        i = next(k for k in range(3) if v[k])
        c = self.inv[v[i]]
        return tuple(self.mul[c][x] for x in v)

    def vadd(self, u, v):
        return tuple(self.add[a][b] for a, b in zip(u, v))

    def vsub(self, u, v):
        return tuple(self.add[a][self.neg[b]] for a, b in zip(u, v))

    def mat_perm(self, M):
        out = []
        for v in self.P:
            w = tuple(self.dot(M[i], v) for i in range(3))
            out.append(self.pidx[self.norm(w)])
        return tuple(out)


def closure(gens, n):
    idt = tuple(range(n))
    seen = {idt}
    frontier = [idt]
    while frontier:
        nxt = []
        for g in frontier:
            for h in gens:
                gh = tuple(h[g[i]] for i in range(n))
                if gh not in seen:
                    seen.add(gh)
                    nxt.append(gh)
        frontier = nxt
    return sorted(seen)


def build_group(pl, gamma=False):
    q = pl.q
    gens = []
    for i in range(3):
        for j in range(3):
            if i != j:
                M = [[1 if r == c else 0 for c in range(3)] for r in range(3)]
                M[i][j] = 1
                gens.append(pl.mat_perm(M))
    prim = next(a for a in range(1, q) if len({pow_(pl, a, k) for k in range(1, q)}) == q - 1)
    gens.append(pl.mat_perm([[prim, 0, 0], [0, 1, 0], [0, 0, 1]]))
    if gamma:
        # Frobenius x -> x^2 coordinatewise (q = 4)
        fr = [pl.mul[x][x] for x in range(q)]
        gens.append(tuple(pl.pidx[pl.norm(tuple(fr[c] for c in v))] for v in pl.P))
    G = closure(gens, pl.n)
    return np.array(G, dtype=np.int16)


def pow_(pl, a, k):
    r = 1
    for _ in range(k):
        r = pl.mul[r][a]
    return r


# ---------------------------------------------------------------- G-sets
class GSets:
    """Action arrays A[name] of shape (|G|, |X|): A[g, x] = g.x"""

    def __init__(self, pl, G):
        self.pl, self.G = pl, G
        n = pl.n
        lof = np.full((n, n), -1, dtype=np.int32)
        for (a, b), li in pl.line_of.items():
            lof[a, b] = li
        self.lof = lof
        two = np.array([sorted(l)[:2] for l in pl.L])
        GL = lof[G[:, two[:, 0]], G[:, two[:, 1]]]  # line action
        assert (GL >= 0).all()
        self.GL = GL
        self.objs, self.A = {}, {}
        self.objs['point'] = list(range(n))
        self.A['point'] = G.astype(np.int32)
        self.objs['line'] = list(range(n))
        self.A['line'] = GL.astype(np.int32)
        # PP
        PP = list(itertools.combinations(range(n), 2))
        ppi = np.full((n, n), -1, dtype=np.int32)
        for k, (a, b) in enumerate(PP):
            ppi[a, b] = ppi[b, a] = k
        I = np.array([p[0] for p in PP]); J = np.array([p[1] for p in PP])
        self.objs['PP'], self.ppi = PP, ppi
        self.A['PP'] = ppi[G[:, I], G[:, J]]
        # FL
        FL = [(p, l) for l in range(n) for p in sorted(pl.L[l])]
        fli = np.full((n, n), -1, dtype=np.int32)
        for k, (p, l) in enumerate(FL):
            fli[p, l] = k
        self.objs['FL'], self.fli = FL, fli
        Pp = np.array([f[0] for f in FL]); Ll = np.array([f[1] for f in FL])
        self.A['FL'] = fli[G[:, Pp], GL[:, Ll]]
        # LP
        LP = list(itertools.combinations(range(n), 2))
        self.objs['LP'] = LP
        I = np.array([p[0] for p in LP]); J = np.array([p[1] for p in LP])
        self.A['LP'] = ppi[GL[:, I], GL[:, J]]  # same index scheme on lines
        for k, A in self.A.items():
            assert (A >= 0).all(), k
            m = A.shape[1]
            assert (np.sort(A, axis=1) == np.arange(m)).all(), k  # perms


def orbits(A, rows):
    m = A.shape[1]
    lab = -np.ones(m, dtype=np.int64)
    reps = []
    for x in range(m):
        if lab[x] < 0:
            orb = np.unique(A[rows, x])
            lab[orb] = len(reps)
            reps.append(x)
    return lab, reps


def stab(A, rows, x):
    return rows[A[rows, x] == x]


def same_stab(A_Y, rows, S, y):
    """Stab_H(y) == S ?  (S given as row indices, a subgroup of H=rows)"""
    if not (A_Y[S, y] == y).all():
        return False
    return len(stab(A_Y, rows, y)) == len(S)


def orbit_types(gs, names, rows):
    """assign every orbit of every named set a type id; type = conjugacy class of stabiliser"""
    types = []  # list of (name, rep, S)
    table = {}
    for nm in names:
        A = gs.A[nm]
        lab, reps = orbits(A, rows)
        ids = []
        for x in reps:
            S = stab(A, rows, x)
            tid = None
            for t, (nm2, x2, S2) in enumerate(types):
                if len(S2) != len(S):
                    continue
                # is some y in orbit of x (in set nm) with Stab(y) == S2 ?
                orb = np.unique(A[rows, x])
                if any(same_stab(A, rows, S2, y) for y in orb):
                    tid = t
                    break
            if tid is None:
                tid = len(types)
                types.append((nm, x, S))
            ids.append((tid, len(S), int((lab == lab[x]).sum())))
        table[nm] = ids
    return types, table


def iso(table, a, b):
    return Counter(t for t, _, _ in table[a]) == Counter(t for t, _, _ in table[b])


def perm_char_equal(gs, a, b, rows):
    fa = (gs.A[a][rows] == np.arange(gs.A[a].shape[1])).sum(axis=1)
    fb = (gs.A[b][rows] == np.arange(gs.A[b].shape[1])).sum(axis=1)
    return bool((fa == fb).all())


# ---------------------------------------------------------------- maps
def judge_point_map(gs, f, X, Y, rows):
    """f: int array |X| -> Y indices"""
    AX, AY = gs.A[X][rows], gs.A[Y][rows]
    inj = len(set(f.tolist())) == len(f)
    surj = len(set(f.tolist())) == AY.shape[1]
    viol = int((f[AX] != AY[:, f]).sum())
    return inj, surj, viol, AX.size


def judge_set_map(gs, members, X, Yaction, rows):
    """members: int array (|X|, k) of element indices in a base set acted on by
    Yaction (|G|, base).  f(x) = set members[x].  Equivariance: f(g x) == g f(x)."""
    AX = gs.A[X][rows]
    Yb = Yaction[rows].astype(np.int64)
    k = members.shape[1]
    B = np.int64(Yb.shape[1])
    pw = B ** np.arange(k, dtype=np.int64)  # set -> sorted k-tuple -> base-B code (no overflow: B^k < 2^63)
    assert float(B) ** k < 2.0 ** 62
    code = (np.sort(members, axis=1).astype(np.int64) * pw).sum(axis=1)  # f(x)
    inj = len(set(code.tolist())) == len(code)
    viol = 0
    for s in range(0, len(rows), 8000):
        Ybs = Yb[s:s + 8000]
        AXs = AX[s:s + 8000]
        gf = (np.sort(Ybs[:, members], axis=2) * pw).sum(axis=2)  # g . f(x)
        fg = code[AXs]                                            # f(g . x)
        viol += int((gf != fg).sum())
    return inj, viol, AX.size, k


def maps_block(gs, rows, tag):
    pl = gs.pl
    q, n = pl.q, pl.n
    PP, FL, LP = gs.objs['PP'], gs.objs['FL'], gs.objs['LP']
    res = []
    # --- M1: point pair -> flag
    def third(a, b, op):
        v = pl.norm(op(pl.P[a], pl.P[b]))
        return pl.pidx[v]
    for name, op in [("PP->FL  p = norm(a+b)  [literal port of source addv]", pl.vadd),
                     ("PP->FL  p = norm(a-b)", pl.vsub)]:
        f = []
        ok = True
        for a, b in PP:
            c = third(a, b, op)
            c2 = third(b, a, op)
            if c != c2:
                ok = False
            li = pl.line_of[(a, b)]
            f.append(gs.fli[c, li])
        f = np.array(f)
        inj, surj, viol, tot = judge_point_map(gs, f, 'PP', 'FL', rows)
        res.append((name, "yes" if ok else "NO (order-dependent)", inj, surj, viol, tot))
    f = np.array([gs.fli[min(a, b), pl.line_of[(a, b)]] for a, b in PP])
    inj, surj, viol, tot = judge_point_map(gs, f, 'PP', 'FL', rows)
    res.append(("PP->FL  p = min index of {a,b}  [source's sorted()]", "yes (by label)", inj, surj, viol, tot))
    # set-valued: {a,b} -> {(a,L),(b,L)}  in 2-subsets of FL
    mem = np.array([[gs.fli[a, pl.line_of[(a, b)]], gs.fli[b, pl.line_of[(a, b)]]] for a, b in PP])
    inj, viol, tot, k = judge_set_map(gs, mem, 'PP', gs.A['FL'], rows)
    res.append(("PP->2-sets of FL  {a,b} -> {(a,L),(b,L)}", "yes", inj, "n/a (target = 2-subsets of FL)", viol, tot))
    # --- M2: flag -> point pair
    mem = np.array([sorted(pl.L[l] - {p}) for p, l in FL])
    inj, viol, tot, k = judge_set_map(gs, mem, 'FL', gs.A['point'], rows)
    res.append(("FL->%d-sets of points  (p,L) -> L\\{p}  [literal port]" % k, "yes", inj,
                "target is PP" if k == 2 else "n/a (target = %d-subsets, not pairs)" % k, viol, tot))
    f = np.array([gs.ppi[m[0], m[1]] for m in mem])
    inj, surj, viol, tot = judge_point_map(gs, f, 'FL', 'PP', rows)
    res.append(("FL->PP  two smallest indices of L\\{p}", "yes (by label)", inj, surj, viol, tot))
    # --- M3: flag -> line pair
    mem = np.array([sorted(li for li in range(n) if p in pl.L[li] and li != l) for p, l in FL])
    inj, viol, tot, k = judge_set_map(gs, mem, 'FL', gs.A['line'], rows)
    res.append(("FL->%d-sets of lines  (p,L) -> lines thru p other than L  [literal port]" % k, "yes", inj,
                "target is LP" if k == 2 else "n/a (target = %d-subsets, not pairs)" % k, viol, tot))
    f = np.array([gs.ppi[m[0], m[1]] for m in mem])
    inj, surj, viol, tot = judge_point_map(gs, f, 'FL', 'LP', rows)
    res.append(("FL->LP  two smallest lines thru p other than L", "yes (by label)", inj, surj, viol, tot))
    say("  maps (%s):" % tag)
    say("    %-72s | %-22s | inj   | surj | equiv. violations" % ("map", "well-defined"))
    for name, wd, inj, surj, viol, tot in res:
        say("    %-72s | %-22s | %-5s | %s | %d / %d" % (name, wd, inj, surj, viol, tot))
    return res


def gmap_matrix(gs, names, rows):
    """#G-maps X->Y for transitive X = #{y : Stab(x0) <= Stab(y)}"""
    out = {}
    for X in names:
        S = stab(gs.A[X], rows, 0)
        for Y in names:
            AY = gs.A[Y][S]
            out[(X, Y)] = int((AY == np.arange(AY.shape[1])).all(axis=0).sum())
    return out


# ---------------------------------------------------------------- run
say("does_the_twenty_one_family_split_beyond_q_two")
say("PG(2,q), q in {2,3,4}; G = PGL(3,q) (+ PGammaL(3,4)). Exact enumeration.")
say("3528 derivation (hand): 21 domain elements * 168 = |GL(3,2)| = |PGL(3,2)|")
say("  -> source script counts one check per (x, g) pair; 21*168 = 3528. Reconciled below (G1).")
say()

SETS = ['PP', 'FL', 'LP']
summary = {}
for q, gamma in [(2, False), (3, False), (4, False), (4, True)]:
    pl = Plane(q)
    G = build_group(pl, gamma)
    order = q ** 3 * (q ** 3 - 1) * (q ** 2 - 1) * (2 if gamma else 1)
    assert len(G) == order, (q, gamma, len(G), order)
    gname = ("PGammaL(3,%d)" % q) if gamma else ("PGL(3,%d)" % q)
    gs = GSets(pl, G)
    rows = np.arange(len(G))
    say("=" * 100)
    say("q = %d   G = %s   |G| = %d   points %d  lines %d" % (q, gname, len(G), pl.n, pl.n))
    types, table = orbit_types(gs, SETS, rows)
    for nm in SETS:
        say("  %-3s size %4d   orbits %d   [ (type, |Stab|, |orbit|) ] = %s"
            % (nm, gs.A[nm].shape[1], len(table[nm]), table[nm]))
    ntypes = len(types)
    say("  distinct stabiliser conjugacy classes among PP, FL, LP: %d" % ntypes)
    isos = {}
    for a, b in itertools.combinations(SETS, 2):
        isos[(a, b)] = iso(table, a, b)
        say("  %s ~ %s as G-sets: %-5s   | permutation characters equal: %s"
            % (a, b, isos[(a, b)], perm_char_equal(gs, a, b, rows)))
    if q == 3 and not gamma:
        assert not isos[('PP', 'FL')], "G2 FAIL: 78 vs 52 reported isomorphic"
        say("  G2 PASS: PP ~ FL False at q = 3 (78 vs 52)")
    if q == 2:
        assert all(isos.values()), "G3 FAIL at q=2"
        say("  G3a PASS: matcher reports all three isomorphic at q = 2")
    gm = gmap_matrix(gs, ['point', 'line', 'PP', 'FL', 'LP'], rows)
    say("  #G-maps X -> Y (row X, col Y); 0 = X does not determine any Y:")
    say("    %-6s" % "" + "".join("%7s" % y for y in ['point', 'line', 'PP', 'FL', 'LP']))
    for X in ['point', 'line', 'PP', 'FL', 'LP']:
        say("    %-6s" % X + "".join("%7d" % gm[(X, Y)] for Y in ['point', 'line', 'PP', 'FL', 'LP']))
    res = maps_block(gs, rows, gname)
    if q == 2:
        # G1: literal ports must match source
        lit = [r for r in res if "literal port" in r[0]]
        assert all(r[4] == 0 and r[2] for r in lit) and all(r[5] == 3528 for r in lit), "G1 FAIL"
        say("  G1 PASS: the three literal ports: injective, 0 / 3528 violations (source: 0 / 3528, bijective)")
    summary[(q, gname)] = (ntypes, [(nm, table[nm]) for nm in SETS], isos)

    # arms at q = 3
    if q == 3:
        say()
        say("  -- G4 falsification arm: H = Stab_G(point 0) --")
        H = stab(gs.A['point'], rows, 0)
        say("  |H| = %d (expected |G|/13 = %d)" % (len(H), len(G) // 13))
        typesH, tableH = orbit_types(gs, SETS, H)
        for nm in SETS:
            say("  %-3s under H: orbits %d   sizes %s" % (nm, len(tableH[nm]), sorted(o[2] for o in tableH[nm])))
        more = all(len(tableH[nm]) > len(table[nm]) for nm in SETS)
        assert more, "G4 FAIL: orbit counts under H not larger -> action broken"
        say("  G4 PASS: every set has more orbits under H than under G")
        for a, b in itertools.combinations(SETS, 2):
            say("  under H: %s ~ %s: %s" % (a, b, iso(tableH, a, b)))
        res = maps_block(gs, H, "H = Stab(point 0) in PGL(3,3)")
        say()
        say("  -- G3b: trivial group H = {1} (matcher must be able to say True) --")
        one = np.array([0])
        assert (G[0] == np.arange(pl.n)).all()
        types1, table1 = orbit_types(gs, SETS, one)
        t = iso(table1, 'PP', 'LP'); f = iso(table1, 'PP', 'FL')
        assert t and not f, "G3b FAIL"
        say("  G3b PASS: under {1}: PP ~ LP True (78 = 78), PP ~ FL False (78 vs 52)")
    say()

say("=" * 100)
say("SUMMARY  (the q = 2 'one subgroup, several names' row, read at q = 3, 4)")
say("  %-18s | #non-conj. Stab among PP/FL/LP | |Stab| PP, FL, LP | PP~FL  PP~LP  FL~LP" % "q, G")
for (q, gname), (nt, tabs, isos) in summary.items():
    st = ", ".join(str(t[0][1]) for _, t in tabs)
    say("  %-18s | %-30d | %-17s | %-5s  %-5s  %-5s"
        % ("q=%d %s" % (q, gname), nt, st,
           isos[('PP', 'FL')], isos[('PP', 'LP')], isos[('FL', 'LP')]))

with open("does_the_twenty_one_family_split_beyond_q_two_results.txt", "w", encoding="utf-8") as fh:
    fh.write(__doc__.strip() + "\n\n" + "\n".join(OUT) + "\n")
