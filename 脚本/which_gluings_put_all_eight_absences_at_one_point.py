"""Which of the six framework gluings put all eight absences at one point?

`W³ §1.6.1` defines 「共享原点」 as a 0-cell-layer gluing condition.  Three literal readings of
「8 份拷贝有一个公共位置」 are separated here, on the six gluings of `⟦锚:缺席落在哪⟧`:
  (a) the 8 absences (label 000 of every copy) sit at one location;
  (b) some location carries a VISIBLE vertex (label != 000) of all 8 copies;
  (c) some location is reached by all 8 copies, absences included.
Closure column: every face of the 8 glued T (Fano lines ∪ multiplicative twin) has even
multiplicity (odd-face count 0) -- the closed₃ of `W³ §1.6`.

Gluings (constructions as in `6D_bott_echo/where_do_the_eight_absences_sit.py`):
  A   mod 2 image: label x of copy b at x xor b (cube about its centre, sign vectors).
  A'  Z^3 translation sharing a corner: unit cube -b + {0,1}^3, local coordinates.
  B   rigid placement (`W³ §1.6.6`): midpoints moved onto the face axes.
  C   reflection sharing a corner (`W³ §0` convention, all 000 at the shared corner).
  D   wedge sum (57-branch): copies identified only at their 000.
  E   reflection sharing e7: C with labels shifted x -> x xor 111 (e7 at the shared corner).

Predictions registered before the run.
  P1  (a) holds exactly on C and D.
  P2  (b) holds exactly on E (the eight e7 sit at the shared corner).
  P3  (c) holds on A, A', C, D, E and fails on B.
  P4  closure holds only on A.
  P5  consequences: every (a)-row is not closed; reading (c) admits a closed row (A);
      reading (b) selects a row different from the (a)-rows.
Falsification arms (must react).
  F1  C with copy 7's label 000 exchanged with one visible label: (a) must turn False.
  F2  eight identical copies (label x of every copy at lab[x]): (a), (b), (c) must all be True.
FAIL cells: any of P1-P4 differing; F1 still True; F2 not all True.
Exact arithmetic; no sampling.
"""
import sys
import io
import itertools
from collections import Counter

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
E7 = next(x for x in lab if lab[x] == (1, 1, 1))
wt = lambda x: sum(lab[x])
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_A(b, x):
    return ('d', tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b]))))


def loc_Ap(b, x):
    return ('z', tuple(xi - bi for xi, bi in zip(lab[x], lab[b])))


def loc_B(b, x):
    if wt(x) != 2:
        return loc_A(b, x)
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a', tuple(v))


def loc_C(b, x):
    return ('z', tuple(s * xi for s, xi in zip(sgn(lab[b]), lab[x])))


def loc_D(b, x):
    return ('o',) if x == 0 else ('w', b, x)


def loc_E(b, x):
    return loc_C(b, x ^ E7)


GLUINGS = {"A mod 2": loc_A, "A' Z3 平移": loc_Ap, "B 刚性": loc_B,
           "C 反射共享角点": loc_C, "D 楔和": loc_D, "E 共享 e7": loc_E}


def columns(loc):
    absent = {loc(b, 0) for b in range(8)}
    a = len(absent) == 1
    vis = {}
    allc = {}
    for b in range(8):
        for x in range(8):
            L = loc(b, x)
            allc.setdefault(L, set()).add(b)
            if x != 0:
                vis.setdefault(L, set()).add(b)
    bcol = any(len(s) == 8 for s in vis.values())
    ccol = any(len(s) == 8 for s in allc.values())
    faces = Counter(frozenset(loc(b, x) for x in f) for b in range(8) for f in T)
    odd = sum(1 for m in faces.values() if m % 2)
    return a, bcol, ccol, odd


print("\n[liveness]")
gate("lab is a bijection onto {0,1}^3 and e7 = 111 exists", len(set(lab.values())) == 8 and lab[E7] == (1, 1, 1))
gate("|T| = 14 (7 Fano lines + 7 twin lines, disjoint)", len(T) == 14 and not (fano & twin))

print("\n[table] gluing : (a) absences at one point · (b) visible location shared by 8 · (c) location shared by 8 incl. absences · odd faces")
res = {}
for name, loc in GLUINGS.items():
    a, bcol, ccol, odd = columns(loc)
    res[name] = (a, bcol, ccol, odd)
    measured(name, f"(a) {a} · (b) {bcol} · (c) {ccol} · odd faces {odd}")

rows_a = {n for n, v in res.items() if v[0]}
rows_b = {n for n, v in res.items() if v[1]}
rows_c = {n for n, v in res.items() if v[2]}
rows_closed = {n for n, v in res.items() if v[3] == 0}
gate("P1 (a) holds exactly on C and D", rows_a == {"C 反射共享角点", "D 楔和"}, str(sorted(rows_a)))
gate("P2 (b) holds exactly on E", rows_b == {"E 共享 e7"}, str(sorted(rows_b)))
gate("P3 (c) holds on A, A', C, D, E and fails on B",
     rows_c == set(GLUINGS) - {"B 刚性"}, str(sorted(rows_c)))
gate("P4 closure only on A", rows_closed == {"A mod 2"}, str(sorted(rows_closed)))
gate("P5 every (a)-row is not closed", not (rows_a & rows_closed))
gate("P5 reading (c) admits a closed row", bool(rows_c & rows_closed))
gate("P5 reading (b) selects rows disjoint from the (a)-rows", not (rows_b & rows_a))

print("\n[falsification arms]")


def loc_C_moved(b, x):
    if b == 7 and x in (0, 3):
        return loc_C(b, 3 if x == 0 else 0)
    return loc_C(b, x)


gate("F1 C with copy 7's 000 exchanged with a visible label: (a) turns False", columns(loc_C_moved)[0] is False)
same = lambda b, x: ('s', lab[x])
a, bcol, ccol, _ = columns(same)
gate("F2 eight identical copies: (a), (b), (c) all True", a and bcol and ccol, f"{(a, bcol, ccol)}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
