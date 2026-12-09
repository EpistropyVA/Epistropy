"""The passport sphere in every dimension: F2^n, forbid the S⁰ pairing, keep the rest.

F2^n carries one pairing, x <-> x + (1,...,1) (the deck; its R^n midpoint (1/2,...,1/2) is
not in F2^n).  Forbid exactly those 2^(n-1) chords and take the flag complex of what is
left (`forbid_the_chords_through_the_centre.py` did n = 3).  Standard fact: this is the
boundary of the cross-polytope in R^(2^(n-1)), a sphere S^(2^(n-1) - 1).

Registered (these are textbook; the run confirms the construction, it is not a discovery).
  P1  n = 1, 2, 3, 4: F2 Betti numbers are those of S^0, S^1, S^3, S^7.
  P2  the passport sphere S^(2^(n-1)-1) fits in the cube's own R^n  <=>  2^(n-1) - 1 <= n - 1
      <=>  n <= 2.  (S^m does not embed in R^m.)  n = 3 is the first n where it does not
      fit; the excess 2^(n-1) - n is 0, 0, 1, 4.
Control.  The homology routine must be able to return a non-sphere: the flag complex of
  K_{2^n} minus a matching that is NOT the deck pairing but a non-perfect one (only half
  the chords forbidden) is reported next to it.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    piv = {}
    for v in rows:
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                r += 1
                break
    return r


def flag(N, forbidden):
    ok = lambda c: not any(frozenset(p) in forbidden for p in itertools.combinations(c, 2))
    S, layer = {0: [frozenset((v,)) for v in range(N)]}, [(v,) for v in range(N)]
    d = 0
    while layer:
        nxt = [c + (w,) for c in layer for w in range(c[-1] + 1, N) if ok(c + (w,))]
        d += 1
        if nxt:
            S[d] = [frozenset(c) for c in nxt]
        layer = nxt
    return S


def betti(S):
    idx = {d: {s: i for i, s in enumerate(S[d])} for d in S}
    rk = {0: 0}
    for d in S:
        if d:
            rk[d] = rank_f2([sum(1 << idx[d - 1][s - {v}] for v in s) for s in S[d]])
    return [len(S[d]) - rk[d] - rk.get(d + 1, 0) for d in sorted(S)]


for n in range(1, 5):
    N = 1 << n
    ones = N - 1
    deck = {frozenset((x, x ^ ones)) for x in range(N)}
    b = betti(flag(N, deck))
    m = (1 << (n - 1)) - 1
    want = [1 if k in (0, m) else 0 for k in range(m + 1)]
    if m == 0:
        want = [2]
    gate(f"P1 n={n}: F2 Betti of the passport complex = S^{m}", b == want, str(b))
    measured(f"P2 n={n}: sphere S^{m} in R^{m + 1}; cube in R^{n}; excess {m + 1 - n}",
             "fits" if m <= n - 1 else "does NOT fit")
    if n >= 2:
        half = set(list(sorted(deck, key=sorted))[: len(deck) // 2])
        measured(f"control n={n}: only half the deck chords forbidden -> Betti", str(betti(flag(N, half))))
gate("P2 first n where the passport sphere does not fit in R^n is n = 3",
     [n for n in range(1, 5) if (1 << (n - 1)) - 1 > n - 1][0] == 3)

n_ = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n_} | FAIL: {len(VERDICTS) - n_} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
