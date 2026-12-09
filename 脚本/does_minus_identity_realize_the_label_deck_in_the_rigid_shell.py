"""Does −I realize the label deck x -> x xor 111 in the rigid shell?

`W³ §1.6.6` writes, after 「copy σ 的缺席点 (000) = copy −σ 的桥点 e₇ , 8/8」, that this is the
geometric realization of 「ε_deck = deck = 对径映射」.  The label deck (`同名登记` deck 三读 ①) is
the single involution x -> x xor 111 on labels; the geometric antipode is −I on positions.
Cell: over all 64 (copy b, label x), does loc(b, x xor 111) = −loc(b, x)?

Placements (as in `6D_bott_echo/where_do_the_eight_absences_sit.py`):
  A  cube-vertex realization: label x of copy b at sgn(x) ⊙ sgn(b)  (x -> 1 − 2x per copy).
  B  rigid placement (`W³ §1.6.6`): as A, but the three midpoints (wt 2) moved onto the
     face axes.

Predictions registered before the run.
  P1  B: 16/64 -- exactly the cells x ∈ {000, 111} in every copy; every other cell pairs a
      corner (base or e7 side) with an axis position, so −I cannot match.
  P2  B: −I still permutes the 8 copies, sending copy σ to copy −σ label by label:
      loc(b xor 111, x) = −loc(b, x), 64/64.
  P3  measured: the 48 failing cells, by label pair {x, x xor 111}.
Positive control (must react the other way): A gives 64/64 for the P1 test.
Falsification arm: the sign-flipped test loc(b, x xor 111) = +loc(b, x) gives 0/64 on B.
FAIL cells: P1 count != 16 or the 16 not exactly {000, 111}; P2 < 64; control A != 64;
arm != 0.
Exact integer arithmetic.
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
E7 = ilab[(1, 1, 1)]
wt = lambda x: sum(lab[x])
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_A(b, x):
    return ('d', tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b]))))


def loc_B(b, x):
    if wt(x) != 2:
        return loc_A(b, x)
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a', tuple(v))


neg = lambda L: (L[0], tuple(-c for c in L[1]))
deck = lambda x: x ^ E7
cells = [(b, x) for b in range(8) for x in range(8)]

print("\n[liveness]")
gate("lab linear: lab[x xor y] = lab[x] + lab[y] mod 2 (so x xor E7 flips every coordinate)",
     all(tuple((p + q) % 2 for p, q in zip(lab[x], lab[y])) == lab[x ^ y] for x in range(8) for y in range(8)))
gate("B is injective per copy and uses 14 locations",
     all(len({loc_B(b, x) for x in range(8)}) == 8 for b in range(8))
     and len({loc_B(b, x) for b, x in cells}) == 14)

print("\n[P1] loc(b, x xor 111) = −loc(b, x)")
hitB = [(b, x) for b, x in cells if loc_B(b, deck(x)) == neg(loc_B(b, x))]
labels_hit = {lab[x] for _, x in hitB}
gate("P1 rigid: 16/64, exactly the cells x ∈ {000, 111}",
     len(hitB) == 16 and labels_hit == {(0, 0, 0), (1, 1, 1)}, f"{len(hitB)}/64 · labels {sorted(labels_hit)}")
fail_pairs = Counter(tuple(sorted((lab[x], lab[deck(x)]))) for b, x in cells if (b, x) not in hitB)
measured("P3 failing cells by label pair {x, x xor 111}", str(dict(sorted(fail_pairs.items()))))
kinds = Counter((loc_B(b, x)[0], loc_B(b, deck(x))[0]) for b, x in cells if (b, x) not in hitB)
measured("P3 failing cells by (position kind of x, of x xor 111): d corner / a axis", str(dict(kinds)))

print("\n[P2] −I as a deck-group element: copy σ -> copy −σ")
antip = sum(loc_B(b ^ E7, x) == neg(loc_B(b, x)) for b, x in cells)
gate("P2 rigid: loc(b xor 111, x) = −loc(b, x), 64/64", antip == 64, f"{antip}/64")

print("\n[control and arm]")
hitA = sum(loc_A(b, deck(x)) == neg(loc_A(b, x)) for b, x in cells)
gate("control A (cube-vertex realization): 64/64", hitA == 64, f"{hitA}/64")
plus = sum(loc_B(b, deck(x)) == loc_B(b, x) for b, x in cells)
gate("arm: sign-flipped test on B gives 0/64", plus == 0, f"{plus}/64")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
