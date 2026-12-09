"""Shared origin or shared axis: the eight translates of the handshake in the two R^3
realizations of the framework.

Question (`互洽（二） §1b.38 ⟦锚:八个平移像闭合⟧` CAUTION): the W³ conjecture reads "8 W² glued,
sharing 1 observation origin"; the translation model reads "8 copies, each with its own
origin, sharing the axis 111".  Are these two gluings, or one gluing read in two layers?

Constraint sources (nothing chosen by hand):
  * the 8 copies: `W³ §1` gluing datum 2, [B3:S3] = 8 = O_h / C3v, i.e. the sign-flip group
    Z2^3 about one centre (`W³ §1.6` lock "对称");
  * realization A: the complete cube {0,1}^3 in R^3 (`W² §4.2`, "度规由 F₂³ → {0,1}³ ⊂ R³
    嵌入继承"), label x of copy b at location x xor b;
  * realization B: the `W² §4.5a` S² rigid table (e7 north, 000 south, basis at z=-1/3,
    midpoints collapsed to an orthonormal frame), copies placed by `W³ §1.6`
    (e7 of copy sigma on body diagonal sigma, midpoints on face axes -sigma_k e_k);
  * the handshake torus T = Fano lines ∪ inversion twin (`W² §4.5c(3)`, one orbit).
Labels: F8 = F2[t]/(t^3+t^2+1), normal basis (beta, beta^2, beta^4), e7 = 1.

Identity (not a gate): 1 - 2(x xor b) = (1-2x) ⊙ (1-2b), so in A the F2^3 translation by b
IS the sign-flip reflection about the cube centre (1/2)(1,1,1), a point not in F2^3.

Predictions registered before the run.
  S1  B reproduces the `W³ §1.6` readings for 8 W² (Fano faces only): V = 14, E = 72,
      F = 32, chi = -26 (V-E+F on the face complex), face-edge multiplicities {1:48, 2:24},
      8 faces owned by one copy each, all with label set {110,101,011}; shared faces only
      between copies whose sign vectors differ in exactly 2 places.
  S2  the two realizations differ only at the three midpoints (weight-2 labels): for every
      copy and every label of weight != 2, the A-location and the B-location are the same
      body diagonal.
  S3  B passes the four inner-product blocks of `W² §4.5a` for every copy, and the
      basis-midpoint sign equals the F2 dot product (6 : 3).
  S4  "><" in B: copy -sigma's e7 sits at copy sigma's 000 (8/8, = §1.6 ①); but copy -sigma's
      e7-link is NOT copy sigma's hole: the two hexagons lie on antipodal vertex sets.
      (In A the link equals the hole exactly: `eight_translates_of_the_handshake.py` W5.)
  S5  measured (no prior): the 8 translates of T in B -- face multiplicities, whether the
      boundary sum vanishes (closure at the 3-cell layer), the Betti numbers of the union.
Control.  The closure test must be able to return "not closed": it is run on the 8 W²
  alone in B (predicted not closed, §1.6) and on the 8 T in A (known closed).
"""
import sys
import io
import itertools
from collections import Counter
import sympy as sp

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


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
gate("liveness: normal basis is a basis, e7 = 1 has label 111", len(lab) == 8 and lab[1] == (1, 1, 1))
wt = lambda x: sum(lab[x])

pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
gate("liveness: T has 14 faces, every edge of K7 in exactly 2", len(T) == 14 and
     set(Counter(frozenset(p) for f in T for p in itertools.combinations(sorted(f), 2)).values()) == {2})

R3 = sp.sqrt(3)
sgn = lambda c: tuple(1 - 2 * ci for ci in c)          # label bits -> ±1


def loc_A(b, x):
    return ('d', tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b]))))


def loc_B(b, x):
    if wt(x) != 2:
        return loc_A(b, x)
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))                # e7 of copy b sits on sigma
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a', tuple(v))


def vec(L):
    kind, v = L
    return sp.Matrix(v) / (R3 if kind == 'd' else 1)


# S2: e7 of copy b on sigma, 000 on -sigma, in both realizations
ok = all(loc_A(b, 1) == ('d', tuple(-s for s in sgn(lab[b]))) for b in range(8))
gate("check: e7 of copy b sits on sigma = -(1-2b)", ok)
gate("S2 A and B agree on every label of weight != 2 (identical by construction of loc_B; recorded, not evidence)",
     all(loc_A(b, x) == loc_B(b, x) for b in range(8) for x in range(8) if wt(x) != 2))

# S3: inner products of copy b in B against `W² §4.5a`
def ip_blocks(b):
    P = {x: vec(loc_B(b, x)) for x in range(1, 8)}
    blocks = Counter()
    signs = []
    for x, y in itertools.combinations(range(1, 8), 2):
        c = sp.nsimplify((P[x].T * P[y])[0])
        key = tuple(sorted((min(wt(x), 3), min(wt(y), 3))))
        blocks[(key, c)] += 1
        if {wt(x), wt(y)} == {1, 2}:
            dot = sum(i * j for i, j in zip(lab[x], lab[y])) % 2
            signs.append((c > 0) == (dot == 1))
    return blocks, signs


want = {((1, 1), sp.Rational(-1, 3)): 3, ((2, 2), 0): 3, ((1, 3), sp.Rational(-1, 3)): 3,
        ((2, 3), -1 / R3): 3, ((1, 2), R3 / 3): 6, ((1, 2), -R3 / 3): 3}
norm = lambda d: {(k, sp.nsimplify(c)): v for (k, c), v in d.items()}
bad = []
for b in range(8):
    bl, sg = ip_blocks(b)
    if norm(bl) != norm(want) or not all(sg):
        bad.append(b)
gate("S3 every copy in B has exactly the six inner-product blocks of W² §4.5a and the F2-dot sign rule",
     not bad, f"failing copies {bad}")
# control for S3: realization A must FAIL the W² block table (midpoints at face centres, not orthogonal)
blA = Counter()
for x, y in itertools.combinations(range(1, 8), 2):
    c = sp.nsimplify((vec(loc_A(0, x)).T * vec(loc_A(0, y)))[0])
    blA[(tuple(sorted((min(wt(x), 3), min(wt(y), 3)))), c)] += 1
gate("control: realization A does not match the W² block table", norm(blA) != norm(want),
     f"A midpoint-midpoint cosines {sorted({c for (k, c) in blA if k == (2, 2)})}")


def complex_of(face_set, loc):
    faces = Counter()
    owners = {}
    for b in range(8):
        for f in face_set:
            F = frozenset(loc(b, x) for x in f)
            faces[F] += 1
            owners.setdefault(F, []).append(b)
    return faces, owners


def edges_of(F):
    return {frozenset(p) for p in itertools.combinations(sorted(F), 2)}


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


def report(tag, face_set, loc, closure_expected=None):
    faces, owners = complex_of(face_set, loc)
    V = set().union(*faces)
    E = set().union(*(edges_of(F) for F in faces))
    em = Counter(sum(1 for F in faces if e <= F) for e in E)
    # boundary of the 3-chain sum of the 8 blocks = faces with odd total multiplicity
    odd = [F for F, m in faces.items() if m % 2]
    Fl = sorted(faces, key=lambda F: sorted(map(str, F)))
    El = sorted(E, key=lambda e: sorted(map(str, e)))
    ei = {e: i for i, e in enumerate(El)}
    Vl = sorted(V, key=str)
    vi = {v: i for i, v in enumerate(Vl)}
    d2 = [sum(1 << ei[e] for e in edges_of(F)) for F in Fl]
    d1 = [sum(1 << vi[v] for v in e) for e in El]
    r1, r2 = rank_f2(d1), rank_f2(d2)
    b0, b1, b2 = len(Vl) - r1, len(El) - r1 - r2, len(Fl) - r2
    measured(f"{tag}: V, E, F, chi, face multiplicities, face-edge multiplicities",
             f"V={len(V)} E={len(E)} F={len(faces)} chi={len(V) - len(E) + len(faces)} "
             f"face mult {dict(sorted(Counter(faces.values()).items()))} edge mult {dict(sorted(em.items()))}")
    measured(f"{tag}: Betti numbers of the union 2-complex (F2)", f"b0={b0} b1={b1} b2={b2}")
    closed = not odd
    measured(f"{tag}: faces with odd multiplicity (boundary of the 8-block 3-chain)", f"{len(odd)}")
    return faces, owners, closed


print("\n  --- 8 W² (Fano faces only) ---")
fB, oB, cB = report("B / W²", fano, loc_B)
own1 = [F for F in fB if len(oB[F]) == 1]
labs1 = {frozenset(x for x in f) for b in range(8) for f in fano if frozenset(loc_B(b, x) for x in f) in own1}
shared_pairs = Counter()
for F, os in oB.items():
    if len(os) == 2:
        d = sum(i != j for i, j in zip(lab[os[0]], lab[os[1]]))
        shared_pairs[d] += 1
V = set().union(*fB)
E = set().union(*(edges_of(F) for F in fB))
em = Counter(sum(1 for F in fB if e <= F) for e in E)
gate("S1 B reproduces §1.6: V=14 E=72 F=32 chi=-26, face-edge mult {1:48, 2:24}",
     (len(V), len(E), len(fB), len(V) - len(E) + len(fB)) == (14, 72, 32, -26) and dict(em) == {1: 48, 2: 24})
gate("S1 8 singly-owned faces, all with label set {110,101,011}; shared faces only between sign vectors at distance 2",
     len(own1) == 8 and {frozenset(lab[x] for x in L) for L in labs1} == {frozenset({(1, 1, 0), (1, 0, 1), (0, 1, 1)})}
     and set(shared_pairs) == {2}, f"distance histogram of sharing pairs {dict(shared_pairs)}")
gate("control: closure test returns 'not closed' on 8 W² in B", not cB)
fA0, _, cA0 = report("A / W²", fano, loc_A)

print("\n  --- 8 handshake tori T = Fano ∪ twin ---")
fA, oA, cA = report("A / T", T, loc_A)
gate("control: closure test returns 'closed' on 8 T in A (known)", cA)
fBT, oBT, cBT = report("B / T", T, loc_B)
measured("S5 closure of the 8 T in B (no prior)", "closed" if cBT else "NOT closed")
twin_shared = sum(1 for F, os in oBT.items() if len(os) == 2 and F not in fB)
measured("S5 B / T: shared faces that are twin faces", f"{twin_shared} (the 24 shared faces of B / T vs the 24 of B / W²: "
         f"{'same set' if {F for F, os in oBT.items() if len(os) == 2} == {F for F, os in oB.items() if len(os) == 2} else 'different'})")

# S4: "><" in B
def link(b, v_loc, loc, face_set):
    return {frozenset(loc(b, x) for x in f) - {v_loc} for f in face_set if v_loc in {loc(b, x) for x in f}}


def hole(b, loc):
    cyc = [0b010]
    for step in range(6):
        cur = cyc[-1]
        cyc.append(cur ^ 1 if step % 2 == 0 else inv(cur))
    return {frozenset((loc(b, cyc[i]), loc(b, cyc[i + 1]))) for i in range(6)}


anti = lambda b: b ^ 1                                   # + e7 (= 111) is the antipode
for tag, loc in (("A", loc_A), ("B", loc_B)):
    hub_at = all(loc(anti(b), 1) == loc(b, 0) for b in range(8))
    eq, disjoint = [], []
    for b in range(8):
        c = anti(b)
        L = link(c, loc(c, 1), loc, T)
        H = hole(b, loc)
        eq.append(L == H)
        disjoint.append(not (set().union(*L) & set().union(*H)))
    measured(f"S4 {tag}: hub of copy -sigma at copy sigma's 000 / link == hole / vertex sets disjoint",
             f"{hub_at} / {sum(eq)}/8 / {sum(disjoint)}/8")
    if tag == "B":
        gate("S4 B: hub sits at the hole centre 8/8, hub-link ≠ hole and on a disjoint vertex set 8/8",
             hub_at and not any(eq) and all(disjoint))
    else:
        gate("S4 A: hub-link == hole 8/8 (re-derivation of W5)", all(eq))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
