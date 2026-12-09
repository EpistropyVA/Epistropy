"""Is "distinction up + identification" (one cut 2 = 0) the CAUSE of the 8-copy closure?

Claim W under test (proposed, not framework-registered):
  In the single cut 2 = 0, (i) distinction increases -- the 4 S⁰ {x, x+111} of one cube meet at
  (1/2,1/2,1/2) in R^3 but are pairwise disjoint in F2^3 -- and (ii) identification happens --
  the inversions about the 8 unit-cube centres merge into ONE involution x -> x+111; and this
  is exactly why the 8 handshake tori T close.
Sources: `互洽（二） ⟦锚:八个平移像闭合⟧ ⟦锚:缺席落在哪⟧ ⟦锚:共享的是甲板⟧ ⟦锚:护照球⟧`;
gluing constructions copied from `6D_bott_echo/do_the_eight_copies_share_one_deck.py`
(A, A', B, C, D, E); Q8 construction from `6D_bott_echo/does_the_handshake_close_under_q8.py`.

Columns (definitions are PROPOSALS where marked; the tree has no registered "distinction" measure).
  ①0  point layer, 0-cells: in the glued carrier the 4 S⁰ of each copy are 8 distinct
      locations (pairwise disjoint as point pairs).
  ①   point layer, spans [proposal]: the 4 affine lines spanned by the 4 S⁰ of a copy, taken in
      the projective closure P^3(K) of the coordinate field K of the carrier (K = Q for Z^3
      carriers, K = F2 for the mod-2 carrier).  ① = True  <=>  no two of the 4 lines share an
      AFFINE point (they are pairwise disjoint in the carrier).  Also read: the common
      projective point(s) and whether they are finite or at infinity.
  ②   direction layer: rank over K of the 4 direction vectors x' - x of one copy.
  ③   the 8 per-copy antipodal maps loc(b,x) -> loc(b,x+111) assemble into ONE involution of
      the location set (same test as `do_the_eight_copies_share_one_deck.py` one_deck).
  ④   closure: every face of the 8 glued copies has even multiplicity (odd-face count 0).
Rows: six gluings with T  +  A with Fano faces only  +  A with twin faces only  (A with T IS
"Fano + multiplicative twin").  Extension rows: A with T minus one face (falsification arm),
Q8 left multiplication (384 admissible bijections), mixed linear twists in F2^3.

Predictions registered before the run.
  P1  ①0 is True on every row (each copy's labels go to 8 distinct locations) -> no
      discrimination; ①0 <-> ④ fails on 5 of the 6 gluings.
  P2  ① True exactly on the F2 carrier rows (A, A-Fano, A-twin, A-minus-face); False on
      A', B, C, E (lines concurrent at the cube centre over Q); D has no coordinates (⬜).
  P3  ② = 1 over F2 on the A rows; = 3 over Q on A', C, E (4 body diagonals); B measured.
  P4  ③ True exactly on the A rows (A, A-Fano, A-twin, A-minus-face).
  P5  ④ True only on A (with T).  Hence ③ <-> ④ FAILS on A-Fano and A-twin, ① <-> ④ FAILS on
      the same rows, (① ∧ ③) <-> ④ FAILS on the same rows ==> "exactly the reason" collapses
      as a sufficiency claim.  Necessity ④ -> (① ∧ ③) predicted to hold on the 8 rows
      (one positive example only).
  P6  projective reading: in both K = Q and K = F2 each pair of the 4 lines meets in exactly
      one projective point and all 4 share exactly one; over Q it is finite (cube centre),
      over F2 it is at infinity (direction 111).  ==> point-layer "up" and direction-layer
      "down" are one event (the common point moves to infinity), not two.
  P7  Q8 rows: ③ True on all 384 (deck -1 central); ④ on 192 ==> ③ -> ④ fails inside ONE
      carrier with ONE deck.  ① on Q8 is carrier-dependent: in H = R^4 the 4 lines
      {q, -q} meet at 0 (① False) yet 192 close ==> ④ -> ① fails too (under that embedding).
  P8  the registered mechanism (orbit parity: ④ <=> every free orbit of triples under the
      gluing group holds an even number of faces; `⟦锚:护照球⟧`) matches ④ on every
      group-gluing row (A rows, minus-face arm, 384 Q8).
  Falsification arms (must react): A-minus-one-face must give ④ False with ①③ unchanged;
  the ③ checker must give False on some row; the ① checker must give both values.
  Expected FAIL cells: none of the gates below -- the W-collapse is itself the prediction;
  if ③ or ① turned out to discriminate A from A-Fano, P5 gates FAIL.
Mixed twists (measured, no prediction): loc(b,x) = M_b x + b with M_b in {I, M}, M in GL(3,2),
  all 168 * 256 choices: count configurations with ④ True and ③ False (necessity of ③).
Exact arithmetic only: Fraction over Q, ints mod 2 over F2.
"""
import sys
import io
import itertools
from fractions import Fraction as Fr
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


# ---------------- objects (copied construction)
def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
beta = 0b010
nb = [beta, mul(beta, beta), mul(mul(beta, beta), mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
ilab = {c: v for v, c in lab.items()}
wt = lambda x: sum(lab[x])
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
sgn = lambda c: tuple(1 - 2 * ci for ci in c)
E7 = 1
REPS = [x for x in range(8) if x < x ^ E7]          # 4 S⁰ representatives

# gluings; each returns (tag, coords) with coords a tuple over field K, or None (no coordinates)
def loc_A(b, x):   # mod-2 carrier F2^3
    return ('F2',) + lab[x ^ b]


def loc_Ap(b, x):
    return ('Z',) + tuple(xi - bi for xi, bi in zip(lab[x], lab[b]))


def loc_B(b, x):
    if wt(x) != 2:
        return ('Z',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('Za',) + tuple(v)


def loc_C(b, x):
    return ('Z',) + tuple(s * xi for s, xi in zip(sgn(lab[b]), lab[x]))


def loc_D(b, x):
    return ('o',) if x == 0 else ('w', b, x)


def loc_E(b, x):
    return ('Z',) + tuple(s * (xi - 1) for s, xi in zip(sgn(lab[b]), lab[x]))


def coords(L):
    """field name + coordinate vector, or (None, None)."""
    if L[0] == 'F2':
        return 'F2', tuple(L[1:])
    if L[0] in ('Z', 'Za'):
        return 'Q', tuple(Fr(c) for c in L[1:])
    return None, None


# ---------------- exact linear algebra over Q (Fraction) or F2 (ints mod 2)
def rref_null(cols, field):
    """cols: list of column vectors; returns (rank, basis of nullspace)."""
    n = len(cols)
    m = len(cols[0])
    A = [[cols[j][i] for j in range(n)] for i in range(m)]
    if field == 'F2':
        A = [[v % 2 for v in row] for row in A]
    piv, r = [], 0
    for j in range(n):
        p = next((i for i in range(r, m) if A[i][j] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        if field == 'Q':
            iv = 1 / A[r][j]
            A[r] = [v * iv for v in A[r]]
        for i in range(m):
            if i != r and A[i][j] != 0:
                f = A[i][j]
                A[i] = [(a - f * c) % 2 if field == 'F2' else a - f * c for a, c in zip(A[i], A[r])]
        piv.append(j)
        r += 1
    null = []
    for fj in (j for j in range(n) if j not in piv):
        v = [0] * n
        v[fj] = 1
        for k, pj in enumerate(piv):
            v[pj] = (-A[k][fj]) % 2 if field == 'F2' else -A[k][fj]
        null.append(v)
    return r, null


def rank(vecs, field):
    return rref_null([list(v) for v in vecs], field)[0] if vecs else 0


def proj_meet(p, q, r, s, field):
    """lines <(p,1),(q,1)> and <(r,1),(s,1)> in P^3(K): return list of meeting projective points
    (as normalised homogeneous 4-vectors; over F2 all points of the intersection subspace)."""
    hp = [list(p) + [1], list(q) + [1]]
    hr = [list(r) + [1], list(s) + [1]]
    neg = (lambda v: [(-c) % 2 for c in v]) if field == 'F2' else (lambda v: [-c for c in v])
    _, null = rref_null(hp + [neg(hr[0]), neg(hr[1])], field)
    pts_ = []
    for nv in null:
        w = [nv[0] * a + nv[1] * b for a, b in zip(hp[0], hp[1])]
        if field == 'F2':
            w = [c % 2 for c in w]
        pts_.append(w)
    if len(pts_) > 1:        # >=2-dim meet: lines coincide (not expected)
        return 'coincide'
    if not pts_:
        return []
    w = pts_[0]
    if field == 'Q':
        k = next(c for c in reversed(w) if c != 0)
        w = [c / k for c in w]
    return [tuple(w)]


def s0_of_copy(loc, b):
    return [(loc(b, x), loc(b, x ^ E7)) for x in REPS]


def col1_point(loc, b):
    """①0, ①, ② for one copy.  Returns dict."""
    pairs = s0_of_copy(loc, b)
    locs = [L for pr in pairs for L in pr]
    out = {'①0': len(set(locs)) == 8}
    f, _ = coords(locs[0])
    if f is None or any(coords(L)[0] != f for L in locs):
        out.update({'①': None, '②': None, 'field': None, 'meet': None})
        return out
    P = [(coords(u)[1], coords(v)[1]) for u, v in pairs]
    dirs = [tuple((b_ - a_) % 2 if f == 'F2' else b_ - a_ for a_, b_ in zip(u, v)) for u, v in P]
    meets = []
    for i, j in itertools.combinations(range(4), 2):
        meets.append(proj_meet(P[i][0], P[i][1], P[j][0], P[j][1], f))
    finite_shared = any(m and m != 'coincide' and m[0][3] != 0 for m in meets)
    common = set.intersection(*[set(m) for m in meets]) if all(m and m != 'coincide' for m in meets) else set()
    out.update({'field': f, '①': not finite_shared, '②': rank(dirs, f),
                'meet': (sum(1 for m in meets if m and m != 'coincide'),
                         tuple(sorted(('fin' if w[3] != 0 else 'inf') for w in common)))})
    return out


def one_deck(loc):
    phi, clash = {}, 0
    for b in range(8):
        for x in range(8):
            s, t = loc(b, x), loc(b, x ^ E7)
            if s in phi and phi[s] != t:
                clash += 1
            phi.setdefault(s, t)
    invol = all(phi.get(t) == s for s, t in phi.items())
    return clash == 0 and invol


def odd_faces(loc, faces):
    m = Counter(frozenset(loc(b, x) for x in f) for b in range(8) for f in faces)
    return sum(1 for v in m.values() if v % 2)


# ---------------- orbit parity (registered mechanism, `⟦锚:护照球⟧`)
triples = [frozenset(c) for c in itertools.combinations(range(8), 3)]


def orbit_parity(act, faces):
    oid, k = {}, 0
    for t in triples:
        if t in oid:
            continue
        for g in range(8):
            oid[frozenset(act(g, x) for x in t)] = k
        k += 1
    c = Counter(oid[f] for f in faces)
    return all(v % 2 == 0 for v in c.values())


# ---------------- the 8-row table
T_minus = set(T)
T_minus.discard(next(iter(sorted(fano, key=sorted))))
ROWS = [
    ("A' 平移共享角点 ℤ³ · T", loc_Ap, T),
    ("B  刚性 · T", loc_B, T),
    ("C  反射共享角点 · T", loc_C, T),
    ("D  楔和 · T", loc_D, T),
    ("E  反射共享 e₇ 角 · T", loc_E, T),
    ("A  mod 2 · T（＝Fano＋乘法孪生）", loc_A, T),
    ("A  mod 2 · 只用 Fano", loc_A, fano),
    ("A  mod 2 · 只用孪生", loc_A, twin),
]
ARMS = [("证伪臂 A mod 2 · T 去一面", loc_A, T_minus)]

fmt = lambda v: '⬜' if v is None else ('T' if v is True else ('F' if v is False else str(v)))
table = {}
print("\n  row | ①0 | ① (K; pair-meets, common pt) | ② rank/K | ③ | ④ (odd faces)")
for name, loc, faces in ROWS + ARMS:
    per = [col1_point(loc, b) for b in range(8)]
    uniform = all(p == per[0] for p in per)
    p = per[0]
    d3 = one_deck(loc)
    of = odd_faces(loc, faces)
    table[name] = {'①0': p['①0'], '①': p['①'], '②': p['②'], 'K': p['field'], '③': d3, '④': of == 0,
                   'meet': p['meet'], 'uniform': uniform, 'odd': of}
    print(f"  {name} | {fmt(p['①0'])} | {fmt(p['①'])} ({p['field']}; {p['meet']}) | "
          f"{fmt(p['②'])}/{p['field']} | {fmt(d3)} | {fmt(of == 0)} ({of})  [8 copies uniform: {uniform}]")

# A in its R^3 (+-1) representation: the claim's "meet at the centre" side
loc_A_R = lambda b, x: ('Z',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))
pAR = col1_point(loc_A_R, 0)
measured("A 的 ℝ³ 代表（±1 立方体）: ① / ②(Q) / meets", f"{pAR['①']} / {pAR['②']} / {pAR['meet']}")

names8 = [r[0] for r in ROWS]
g = lambda n, k: table[n][k]
A_rows = [n for n in table if n.startswith("A  ") or n.startswith("证伪臂")]
gate("P1 ①0 True on every row (no discrimination)", all(g(n, '①0') for n in table))
gate("P2 ① True exactly on the F2 rows; False on A', B, C, E; ⬜ on D",
     all(g(n, '①') is True for n in A_rows)
     and all(g(n, '①') is False for n in names8[:5] if not n.startswith("D"))
     and g(names8[3], '①') is None)
gate("P3 ② = 1 over F2 on A rows; = 3 over Q on A', C, E",
     all(g(n, '②') == 1 and g(n, 'K') == 'F2' for n in A_rows)
     and all(g(n, '②') == 3 and g(n, 'K') == 'Q' for n in (names8[0], names8[2], names8[4])))
measured("P3 ② on B", f"{g(names8[1], '②')} over {g(names8[1], 'K')}")
gate("P4 ③ True exactly on the A rows", all(g(n, '③') == (n in A_rows) for n in table))
gate("P5 ④ True only on A with T (8 rows)", [n for n in names8 if g(n, '④')] == [names8[5]])
gate("control: minus-one-face arm reacts (④ False, ①③ unchanged)",
     not g(ARMS[0][0], '④') and g(ARMS[0][0], '①') and g(ARMS[0][0], '③'))
gate("control: ③ and ① checkers each return both values",
     len({g(n, '③') for n in table}) == 2 and {True, False} <= {g(n, '①') for n in table})


def iff_report(key_fn, label):
    bad = [n for n in names8 if key_fn(n) is None or key_fn(n) != g(n, '④')]
    und = [n for n in names8 if key_fn(n) is None]
    fwd = [n for n in names8 if g(n, '④') and not key_fn(n)]     # ④ ∧ ¬X
    measured(f"{label} <-> ④ over 8 rows", f"mismatch rows {len(bad)} (⬜ {len(und)}): {bad}; "
             f"④∧¬X (necessity breaks): {fwd}")
    return bad, fwd


b1, f1 = iff_report(lambda n: g(n, '①'), "①")
b3, f3 = iff_report(lambda n: g(n, '③'), "③")
b13, f13 = iff_report(lambda n: None if g(n, '①') is None else (g(n, '①') and g(n, '③')), "(①∧③)")
gate("P5 ③ <-> ④ fails on A-Fano and A-twin", set(b3) == {names8[6], names8[7]})
gate("P5 (①∧③) <-> ④ fails on A-Fano and A-twin (plus ⬜ D)", {names8[6], names8[7]} <= set(b13)
     and set(b13) - {names8[6], names8[7]} <= {names8[3]})
gate("P5 necessity ④ -> (①∧③) holds on the 8 rows", not f13 and not f3 and not f1)

# ---------------- P6 projective reading
mA, mQ = g(names8[5], 'meet'), g(names8[0], 'meet')
gate("P6 all 6 pairs meet projectively, one common point: finite over Q (A'), at infinity over F2 (A)",
     mQ == (6, ('fin',)) and mA == (6, ('inf',)), f"Q {mQ} | F2 {mA}")
cp = set.intersection(*[set(proj_meet(*[coords(loc_A(0, y))[1] for y in (REPS[i], REPS[i] ^ E7)],
                                     *[coords(loc_A(0, y))[1] for y in (REPS[j], REPS[j] ^ E7)], 'F2'))
                        for i, j in itertools.combinations(range(4), 2)])
gate("P6 over F2 the common point is [1:1:1:0] = direction 111", cp == {(1, 1, 1, 0)}, str(cp))

# ---------------- P8 orbit parity on the A rows
act_F = lambda gg, x: gg ^ x
gate("P8 orbit parity == ④ on A rows + minus-face arm",
     all(orbit_parity(act_F, faces) == g(n, '④') for n, loc, faces in ROWS[5:] + ARMS))

# ---------------- P7 Q8
units = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
Q = [tuple(s * c for c in u) for u in units for s in (1, -1)]


def qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


qi = {q: i for i, q in enumerate(Q)}
QM = [[qi[qmul(Q[a], Q[b])] for b in range(8)] for a in range(8)]
NEG = qi[(-1, 0, 0, 0)]
neg = lambda i: QM[NEG][i]
reps_d = [x for x in range(8) if x < x ^ E7]
qpairs = [(i, neg(i)) for i in range(8) if i < neg(i)]
stats = Counter()
for perm in itertools.permutations(range(4)):
    for flips in itertools.product((0, 1), repeat=4):
        phi = {}
        for k, x in enumerate(reps_d):
            a, bq = qpairs[perm[k]]
            if flips[k]:
                a, bq = bq, a
            phi[x], phi[x ^ E7] = a, bq
        loc = lambda b, x, phi=phi: ('Q8', QM[b][phi[x]])
        d3 = one_deck(loc)
        c4 = odd_faces(loc, T) == 0
        op = orbit_parity(lambda gg, y: QM[gg][y], {frozenset(phi[x] for x in f) for f in T})
        # ① under the H = R^4 embedding: lines {q, -q} through Q[q] and -Q[q]
        pairs = [(Q[QM[0][phi[x]]], Q[QM[0][phi[x ^ E7]]]) for x in reps_d]
        concurrent = all(tuple(Fr(u + v, 2) for u, v in zip(*pr)) == (0, 0, 0, 0) for pr in pairs)
        dirs = [tuple(Fr(v - u) for u, v in zip(*pr)) for pr in pairs]
        stats[(d3, c4, op == c4, concurrent, rank(dirs, 'Q'))] += 1
measured("P7 Q8 384: (③, ④, orbit-parity==④, ①-lines concurrent at 0 in ℍ, ② rank/Q) -> count", dict(stats))
gate("P7 ③ True on all 384, ④ on exactly 192", sum(v for k, v in stats.items() if k[0]) == 384
     and sum(v for k, v in stats.items() if k[1]) == 192)
gate("P7 in ℍ embedding the 4 S⁰ lines are concurrent at 0 on all 384 (① False) while 192 close",
     sum(v for k, v in stats.items() if k[3]) == 384)
gate("P8 orbit parity == ④ on all 384 Q8 rows", sum(v for k, v in stats.items() if k[2]) == 384)

# ---------------- mixed linear twists in F2^3 (measured)
GL = []
for cols in itertools.product(range(1, 8), repeat=3):
    Mv = [lab[c] for c in cols]
    img = {tuple(sum(Mv[j][i] * v[j] for j in range(3)) % 2 for i in range(3)) for v in itertools.product((0, 1), repeat=3)}
    if len(img) == 8:
        GL.append(Mv)
gate("liveness |GL(3,2)| = 168", len(GL) == 168)


def apply(Mv, c):
    return tuple(sum(Mv[j][i] * c[j] for j in range(3)) % 2 for i in range(3))


I3 = [lab[ilab[(1, 0, 0)]], lab[ilab[(0, 1, 0)]], lab[ilab[(0, 0, 1)]]]
mix = Counter()
example = None
for Mv in GL:
    for S in range(256):
        Ms = [Mv if (S >> b) & 1 else I3 for b in range(8)]
        loc = lambda b, x, Ms=Ms: ('F2',) + tuple((u + w) % 2 for u, w in zip(apply(Ms[b], lab[x]), lab[b]))
        inj = all(len({loc(b, x) for x in range(8)}) == 8 for b in range(8))
        d3 = one_deck(loc)
        c4 = odd_faces(loc, T) == 0
        mix[(d3, c4)] += 1
        if c4 and not d3 and example is None:
            example = (Mv, S)
measured("mixed twists 168*256: (③, ④) -> count", dict(mix))
measured("mixed twists: first config with ④ ∧ ¬③", str(example))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
