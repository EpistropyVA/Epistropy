"""The eight translates of the handshake torus, glued by the translation group F2^3.

Constraint source (not a chosen complex): `W³ §1` gluing datum 5 -- "平移搬得动 Singer
循环, 且输运平坦 ... 选择只需一次(起点块), 后 7 块被平移定死", with phi: u -> u xor t a
Fano-structure isomorphism (`W² L405`).  The handshake torus T itself is forced up to
symmetry (`W² §4.5c(3)`: 8 solutions, one GL(3,2)-orbit).  So the family {T + b : b in
F2^3} is determined by the framework's own data; nothing here is picked by hand.

Points: F8 elements 0..7 (normal basis of t^3+t^2+1), e7 = 1.

Predictions registered before the run.
  W1  the 8 translates of the Fano plane's 7 lines cover the 56 triples of F2^3 each
      exactly once (every triple {p,q,r} is a line translated by p+q+r).
  W2  the 8 translates of the inversion twin also cover the 56 triples each exactly once.
  W3  => the 8 translates of T cover every triple exactly twice; every face of every copy
      is shared with exactly one other copy; each PAIR of copies shares exactly 2 faces
      (consistent with the measured U = T ∪ (T+1): 2 shared faces).
  W4  => sum over b of the fundamental classes [T + b] = 0 in C2(F2): the eight tori close
      up with nothing left over.  The span of the eight classes has rank 7 (one relation).
  W5  hub-into-hole ("><") happens exactly for pairs {b, b+1}: copy b's virtual origin is
      b, its hub is b+1; the copy whose hub sits in copy b's hole is b+1... i.e. the 8
      copies form 4 double handshakes (the cosets of <1>).
  W6  measured: for copies b, b+c the two shared faces, as a function of c.
Control.  W1's counter must be able to see multiplicity != 1: translates of a single
  triangle that is not a line must be reported with its own multiplicity pattern.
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
pts = list(range(1, 8))
lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in lines}
T = lines | twin
tr = lambda F, b: {frozenset(v ^ b for v in f) for f in F}
triples = {frozenset(s) for s in itertools.combinations(range(8), 3)}
gate("liveness: 56 triples on the 8 points", len(triples) == 56)

cntF = Counter(f for b in range(8) for f in tr(lines, b))
cntW = Counter(f for b in range(8) for f in tr(twin, b))
cntT = Counter(f for b in range(8) for f in tr(T, b))
gate("W1 Fano translates cover every triple exactly once", set(cntF) == triples and set(cntF.values()) == {1})
gate("W2 twin translates cover every triple exactly once", set(cntW) == triples and set(cntW.values()) == {1},
     str(dict(Counter(cntW.values()))))
gate("W3 translates of T cover every triple exactly twice", set(cntT.values()) == {2} and set(cntT) == triples)
single = {frozenset((1, 2, 3))}
cnt_single = Counter(f for b in range(8) for f in tr(single, b))
measured("control: 8 translates of one triangle {1,2,3}", f"{len(cnt_single)} distinct triangles, multiplicities {dict(Counter(cnt_single.values()))}")

copies = {b: tr(T, b) for b in range(8)}
share = {(b, c): len(copies[b] & copies[c]) for b in range(8) for c in range(8) if b < c}
gate("W3 every pair of copies shares exactly 2 faces", set(share.values()) == {2}, str(Counter(share.values())))

fi = {f: i for i, f in enumerate(sorted(triples, key=sorted))}
cls = [sum(1 << fi[f] for f in copies[b]) for b in range(8)]
acc = 0
for c in cls:
    acc ^= c
gate("W4 the eight fundamental classes sum to zero in C2(F2)", acc == 0)


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


gate("W4 the eight classes span rank 7 (exactly one relation)", rank_f2(cls) == 7, f"rank {rank_f2(cls)}")

# W5: hub of copy b is 1^b, virtual origin is b.  hole of copy b = link of its virtual origin
def link(F, v):
    return {f - {v} for f in F if v in f}
loop = [0b010]
for step in range(6):
    cur = loop[-1]
    loop.append(cur ^ 1 if step % 2 == 0 else inv(cur))
hole0 = {frozenset((loop[i], loop[i + 1])) for i in range(6)}
pairs = []
for b in range(8):
    hole_b = {frozenset(v ^ b for v in e) for e in hole0}
    fillers = [c for c in range(8) if c != b and link(copies[c], b) == hole_b]
    pairs.append((b, fillers))
gate("W5 copy b's hole (link of its virtual origin b) is filled by exactly the copy b^1",
     all(f == [b ^ 1] for b, f in pairs), str(pairs))

# W6: shared faces between T and T+c, as a function of c
nm = {}
beta = 0b010
nb = [beta, mul(beta, beta), mul(mul(beta, beta), mul(beta, beta))]
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    nm[v] = ''.join(map(str, c))
for c in range(1, 8):
    sh = copies[0] & copies[c]
    measured(f"W6 T ∩ (T+{nm[c]})", str([sorted(nm[v] for v in f) for f in sh]))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
