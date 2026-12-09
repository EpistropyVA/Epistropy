# -*- coding: utf-8 -*-
"""
can_one_upstream_datum_mark_e7_in_all_seven_planes.py

Taskboard ("界面的两条造法" · 7 个 Fano 平面各出一个 e7：标记规则缺失). Fano机制 §6b (ex S0 §1b.34): through a fixed
point P0 of PG(3,2) pass exactly 7 planes (each a Fano plane); "each plane gives an e7, together Clifford's
seven" lacks a marking rule: e7 = polar(L_inf), L_inf a gauge choice -> 7 independent choices.

Claim space (exhaustive): one upstream datum = (symmetric bilinear form B on F2^4, plane pi_inf not through P0).
  For each of the 7 planes W through P0:  L_inf(W) := W ∩ pi_inf (a line, P0 not on it);
  pole(W) := L_inf(W)^perp ∩ W  w.r.t. B|_W, defined iff B|_W nondegenerate.
Questions:
  Q1  does pi_inf alone fix all 7 L_inf coherently?  (each W ∩ pi_inf is a line of W not through P0)
  Q2  how many data (B, pi_inf) give 7 well-defined poles?  how many of those give 7 pairwise distinct poles?
  Q3  when distinct, are the 7 poles = the 7 points of some plane / line structure? (report their span)
Gates:
  G1  |planes through P0| = 7, |planes not through P0| = 8;  every W ∩ pi_inf is a 2-dim subspace not containing P0
  G2  falsification arm: alternating forms (B(x,x)=0 for all x) never give a nondegenerate restriction to a
      3-dim W (odd dimension) -> 0 data pass;  if any passes, the pole routine is wrong
  G3  report counts for Q2/Q3 (search space = claim space: all 1024 symmetric B x all 8 pi_inf, P0 fixed WLOG
      since GL(4,2) is transitive on points)
Arithmetic: F2 bitmasks, exhaustive.
"""
from itertools import product, combinations

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


N = 4
pts = list(range(1, 16))


def span(vs):
    S = {0}
    for v in vs:
        S |= {s ^ v for s in S}
    return S


subspaces3 = set()
for a, b, c in combinations(pts, 3):
    S = span((a, b, c))
    if len(S) == 8:
        subspaces3.add(frozenset(S))
subspaces3 = list(subspaces3)
P0 = 1
through = [W for W in subspaces3 if P0 in W]
notthrough = [W for W in subspaces3 if P0 not in W]

g1 = len(through) == 7 and len(notthrough) == 8
for Pi in notthrough:
    for W in through:
        U = W & Pi
        g1 &= len(U) == 4 and P0 not in U
print("=" * 72)
print("can_one_upstream_datum_mark_e7_in_all_seven_planes.py")
print("=" * 72)
gate("G1 7 planes through P0, 8 not; pi_inf cuts each W in a line avoiding P0 (Q1: one choice fixes all 7 L_inf)", g1)


def bil(Bm, x, y):  # Bm: 4x4 symmetric over F2 as list of row bitmasks
    r = 0
    for i in range(N):
        if (x >> i) & 1:
            r ^= bin(Bm[i] & y).count("1") & 1
    return r


def sym_forms():
    idx = [(i, j) for i in range(N) for j in range(i, N)]
    for bits in product((0, 1), repeat=len(idx)):
        Bm = [0] * N
        for (i, j), b in zip(idx, bits):
            if b:
                Bm[i] |= 1 << j
                Bm[j] |= 1 << i
        yield Bm


def pole(Bm, W, U):
    # perp of U inside W
    perp = [w for w in W if all(bil(Bm, w, u) == 0 for u in U)]
    # nondegenerate restriction to W  <=>  radical of B|W is {0}
    rad = [w for w in W if all(bil(Bm, w, x) == 0 for x in W)]
    if len(rad) != 1:
        return None
    nz = [w for w in perp if w]
    return nz[0] if len(nz) == 1 else None


total = defined = distinct = alt_pass = 0
span_sizes = {}
for Bm in sym_forms():
    alternating = all(bil(Bm, x, x) == 0 for x in pts)
    for Pi in notthrough:
        total += 1
        poles = [pole(Bm, W, W & Pi) for W in through]
        if all(p is not None for p in poles):
            defined += 1
            if alternating:
                alt_pass += 1
            if len(set(poles)) == 7:
                distinct += 1
                s = len(span(poles)) - 1
                span_sizes[s] = span_sizes.get(s, 0) + 1
print(f"  data (B, pi_inf): {total};  all 7 poles defined: {defined};  7 pairwise distinct: {distinct}")
print(f"  span of the 7 distinct poles (points): {span_sizes}")
gate("G3 search covered the claim space (1024 symmetric forms x 8 planes)", total == 1024 * 8)
# liveness (the first G2 was a zero-baseline arm: nothing passed, so "alternating never passes" carried 0 bit)
best, alt_best, live = 0, 0, 0
for Bm in sym_forms():
    alternating = all(bil(Bm, x, x) == 0 for x in pts)
    for Pi in notthrough:
        k = sum(1 for W in through if pole(Bm, W, W & Pi) is not None)
        live += k
        best = max(best, k)
        if alternating:
            alt_best = max(alt_best, k)
print(f"  liveness: (B, pi_inf, W) triples with a defined pole: {live};  max planes marked at once: {best};"
      f"  alternating forms max: {alt_best}")
gate("G2 liveness: the pole routine does return defined poles (count > 0)", live > 0)
gate("G4 mechanism: at most 4 of the 7 planes can be marked by one symmetric form, and 4 is attained "
     "(x -> B(x,x) is F2-linear, vanishes on >= 3 of the 7 normals)", best == 4)
gate("G5 falsification arm (now live): alternating forms mark 0 planes (odd-dim restriction degenerate)",
     alt_best == 0)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
