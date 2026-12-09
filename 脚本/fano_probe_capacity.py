"""
fano_probe_capacity.py

WHAT IS COMPUTED
----------------
Capacity accounting for attaching one binary probe to each point of the Fano
plane PG(2, F_2).

  SETUP   points  = F_2^3 \ {0}, 7 of them
          a probe configuration = a map (points -> F_2), i.e. a vector in F_2^7
          raw configuration count = 2^7 = 128

  S1  Naive addressing capacity of one Fano interface: how many probes can be
      attached before the raw state count exceeds the interface's own cell
      count (7 points + 1 origin = 8 = 2^3)?

  S2  Collineation group G = PGL(3,2) built explicitly as the invertible
      3x3 matrices over F_2 acting on the 7 nonzero vectors. |G| verified.

  S3  Orbits of the 128 configurations under G, by direct orbit computation.
      Two configurations in the same orbit differ only by a relabelling that
      the Fano structure itself cannot see -> they are the same landing class.
      Orbit count, orbit sizes, and a weight-indexed breakdown are reported.

  S4  Burnside cross-check: orbit count recomputed as
      (1/|G|) * sum over g of 2^(number of cycles of g on the 7 points).
      S3 and S4 are independent routes to the same integer.

  S5  Effective capacity in bits: log2(orbit count) against the raw 7 bits.

  FALSIFICATION ARM  Hamming weight is tested as a complete orbit invariant.
      If weight alone separated the orbits, the group action would be adding
      nothing beyond a counting argument. A weight class splitting into more
      than one orbit is the wanted outcome; the split classes are named.

  Expectation registered before running: S2 gives |G| = 168; S3 and S4 agree;
  the ARM reports at least one weight class splitting. FAIL is reported as-is.

SCOPE
-----
Establishes: how many probe configurations a single Fano interface can tell
apart, and how much of the raw input is labelling redundancy.

Does NOT establish: what a probe is, what it means physically or in the
cascade, or any relation between these probes and the seven lines. The
configuration model (one independent bit per point) is an assumption stated
here, not a derived fact.
"""

import sys
import itertools
from math import log2

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


POINTS = list(range(1, 8))          # nonzero vectors of F_2^3 as ints 1..7
IDX = {p: i for i, p in enumerate(POINTS)}


# ------------------------------------------------------------------ group

def invertible_3x3_f2():
    """All invertible 3x3 matrices over F_2, as triples of column ints."""
    out = []
    for c0, c1, c2 in itertools.product(POINTS, repeat=3):
        # invertible iff the three columns are linearly independent over F_2,
        # i.e. all 7 nonzero combinations are nonzero and distinct
        span = {0}
        for a, b, c in itertools.product((0, 1), repeat=3):
            v = (c0 if a else 0) ^ (c1 if b else 0) ^ (c2 if c else 0)
            span.add(v)
        if len(span) == 8:
            out.append((c0, c1, c2))
    return out


def perm_of_matrix(M):
    """Permutation of POINTS induced by matrix M (columns c0,c1,c2)."""
    c0, c1, c2 = M
    img = {}
    for p in POINTS:
        v = 0
        if p & 1:
            v ^= c0
        if p & 2:
            v ^= c1
        if p & 4:
            v ^= c2
        img[p] = v
    return tuple(img[p] for p in POINTS)


def apply_perm(perm, cfg):
    """cfg is a 7-tuple of bits indexed by POINTS order.
    perm[i] = image of POINTS[i]. Push cfg forward along perm."""
    out = [0] * 7
    for i, p in enumerate(POINTS):
        out[IDX[perm[i]]] = cfg[i]
    return tuple(out)


def cycles_count(perm):
    seen = set()
    n = 0
    for i, p in enumerate(POINTS):
        if p in seen:
            continue
        n += 1
        q = p
        while q not in seen:
            seen.add(q)
            q = perm[IDX[q]]
    return n


# ------------------------------------------------------------------- fano

def fano_lines():
    lines = set()
    for a, b in itertools.combinations(POINTS, 2):
        lines.add(frozenset((a, b, a ^ b)))
    return sorted(lines, key=sorted)


LINES = fano_lines()
LINE_SETS = [set(l) for l in LINES]


def support(cfg):
    return frozenset(p for i, p in enumerate(POINTS) if cfg[i])


def name_class(cfg):
    """Descriptive name for a support set, using Fano structure only."""
    S = support(cfg)
    w = len(S)
    if w == 3:
        return "line" if set(S) in LINE_SETS else "triangle"
    if w == 4:
        comp = set(POINTS) - set(S)
        return "line-complement" if comp in LINE_SETS else "triangle-complement"
    return f"weight-{w}"


# -------------------------------------------------------------------- run

def main():
    emit("=" * 68)
    emit("fano_probe_capacity.py")
    emit("=" * 68)
    emit()

    # ---- S1
    emit("S1 . naive addressing capacity of one interface")
    cells = 8                       # 7 points + origin
    emit(f"   interface cells (7 points + origin) = {cells} = 2^{int(log2(cells))}")
    kmax = 0
    while 2 ** (kmax + 1) <= cells:
        kmax += 1
    emit(f"   probes attachable with no raw overflow : k <= {kmax}")
    emit(f"   with k = 7 probes : raw states = {2**7}, "
         f"raw overflow factor = {2**7 // cells}")
    emit()

    # ---- S2
    emit("S2 . collineation group")
    mats = invertible_3x3_f2()
    perms = sorted({perm_of_matrix(M) for M in mats})
    emit(f"   invertible 3x3 matrices over F_2 : {len(mats)}")
    emit(f"   distinct induced permutations of the 7 points : {len(perms)}")
    ok_g = (len(perms) == 168)
    emit(f"   |PGL(3,2)| == 168 : {'PASS' if ok_g else 'FAIL'}")
    # sanity: every permutation preserves the line set
    preserves = all(
        sorted(sorted(frozenset(perm[IDX[p]] for p in l)) for l in LINES)
        == sorted(sorted(l) for l in LINES)
        for perm in perms
    )
    emit(f"   every permutation preserves the 7 lines : "
         f"{'PASS' if preserves else 'FAIL'}")
    emit()

    # ---- S3
    emit("S3 . orbits of the 128 configurations")
    all_cfg = list(itertools.product((0, 1), repeat=7))
    unseen = set(all_cfg)
    orbits = []
    while unseen:
        c = next(iter(unseen))
        orb = {apply_perm(perm, c) for perm in perms}
        orbits.append(orb)
        unseen -= orb
    orbits.sort(key=lambda o: (sum(next(iter(o))), len(o)))
    emit(f"   total configurations : {len(all_cfg)}")
    emit(f"   orbit count          : {len(orbits)}")
    emit()
    emit("   weight  size   class")
    total = 0
    for orb in orbits:
        rep = next(iter(orb))
        w = sum(rep)
        total += len(orb)
        emit(f"     {w}     {len(orb):>4}   {name_class(rep)}")
    emit(f"   orbit sizes sum to {total} : "
         f"{'PASS' if total == 128 else 'FAIL'}")
    emit()

    # ---- S4
    emit("S4 . Burnside cross-check")
    s = sum(2 ** cycles_count(perm) for perm in perms)
    burnside = s / len(perms)
    emit(f"   (1/|G|) * sum_g 2^cycles(g) = {s} / {len(perms)} = {burnside}")
    ok_b = abs(burnside - len(orbits)) < 1e-9
    emit(f"   agrees with S3 orbit count : {'PASS' if ok_b else 'FAIL'}")
    emit()

    # ---- S5
    emit("S5 . effective capacity")
    raw = 7.0
    eff = log2(len(orbits))
    emit(f"   raw input          : {raw:.4f} bit  (7 independent probes)")
    emit(f"   distinguishable    : {eff:.4f} bit  (log2 of orbit count)")
    emit(f"   labelling redundancy: {raw - eff:.4f} bit")
    emit()

    # ---- ARM
    emit("ARM . is Hamming weight a complete orbit invariant?")
    byw = {}
    for orb in orbits:
        w = sum(next(iter(orb)))
        byw.setdefault(w, []).append(orb)
    split = {w: v for w, v in byw.items() if len(v) > 1}
    emit(f"   weights present : {sorted(byw)}")
    emit(f"   weights splitting into >1 orbit : {sorted(split)}")
    for w in sorted(split):
        names = [name_class(next(iter(o))) for o in split[w]]
        emit(f"      weight {w} -> {names}")
    arm = len(split) > 0
    emit(f"   weight alone is NOT complete : {'PASS' if arm else 'FAIL'}")
    emit()

    # ---- summary
    emit("=" * 68)
    emit("SUMMARY")
    for name, v in [
        ("S2 |PGL(3,2)| = 168", ok_g),
        ("S2 line set preserved", preserves),
        ("S3 orbit sizes partition 128", total == 128),
        ("S4 Burnside agrees with direct orbit count", ok_b),
        ("ARM weight is not a complete invariant", arm),
    ]:
        emit(f"   {'PASS' if v else 'FAIL'}  {name}")
    emit(f"   READING  orbit count = {len(orbits)}, "
         f"effective capacity = {eff:.4f} bit of 7")
    emit("=" * 68)

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
