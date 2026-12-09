"""
fano_probe_2d_constrained.py

WHAT IS COMPUTED
----------------
The same probe-configuration count as fano_probe_capacity.py, but with the
free model replaced by models that respect a 2D rule. A configuration is a
map  F_2^3 \ {0} -> F_2, i.e. one bit per Fano point; the free model admits
all 2^7 = 128 of them.

  R0  FREE            no constraint                              2^7 = 128
  R1  ADDITIVE        f(u XOR v) = f(u) XOR f(v) whenever u, v,
                      u XOR v are all nonzero
  R2  LINE-EVEN       for every one of the 7 lines L,
                      sum over p in L of f(p) = 0  (mod 2)
  R3  LINE-ODD        for every line L, that sum = 1  (mod 2)

  For each rule: the admitted count, the dimension over F_2 if the admitted
  set is a subspace, the Hamming weights present, and which of the 10
  collineation orbits of the free model the admitted set decomposes into
  (orbit names reused from fano_probe_capacity.py).

  INTERFACE  cells = 7 points + origin = 8. A rule is called EXACT when its
  admitted count equals cells, UNDER when smaller, OVER when larger.

  CROSS-CHECK  R1's admitted set is compared element-by-element with the
  8 linear functionals a -> (v -> a . v), a ranging over F_2^3, built
  independently by dot product rather than by testing the additivity
  equation.

  R2 additionally reports the F_2 rank of the 7x7 point-line incidence
  matrix and its kernel dimension, since R2's solution space is that kernel.

  FALSIFICATION ARM  R3 is included as a rule of the same syntactic form as
  R2 but with the opposite parity. If R2 and R3 both landed on the interface
  size, "exactness" would be carrying no information about which rule is the
  right one.

SCOPE
-----
Establishes: how many probe configurations each stated rule admits, and
whether that count matches the interface cell count.

Does NOT establish: that any of these rules is the rule the cascade actually
imposes, nor anything about probes outside this configuration model.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


POINTS = list(range(1, 8))
IDX = {p: i for i, p in enumerate(POINTS)}


def fano_lines():
    s = set()
    for a, b in itertools.combinations(POINTS, 2):
        s.add(frozenset((a, b, a ^ b)))
    return sorted(s, key=sorted)


LINES = fano_lines()
LINE_SETS = [set(l) for l in LINES]


def support(cfg):
    return frozenset(p for i, p in enumerate(POINTS) if cfg[i])


def orbit_name(cfg):
    S = set(support(cfg))
    w = len(S)
    if w == 3:
        return "line" if S in LINE_SETS else "triangle"
    if w == 4:
        comp = set(POINTS) - S
        return "line-complement" if comp in LINE_SETS else "triangle-complement"
    return f"weight-{w}"


ALL_CFG = list(itertools.product((0, 1), repeat=7))


def r0(cfg):
    return True


def r1(cfg):
    f = {p: cfg[IDX[p]] for p in POINTS}
    for u, v in itertools.combinations(POINTS, 2):
        w = u ^ v
        if w == 0:
            continue
        if f[w] != (f[u] ^ f[v]):
            return False
    return True


def r2(cfg):
    f = {p: cfg[IDX[p]] for p in POINTS}
    return all(sum(f[p] for p in L) % 2 == 0 for L in LINES)


def r3(cfg):
    f = {p: cfg[IDX[p]] for p in POINTS}
    return all(sum(f[p] for p in L) % 2 == 1 for L in LINES)


def is_subspace(cfgs):
    S = set(cfgs)
    if tuple([0] * 7) not in S:
        return False, None
    for a in S:
        for b in S:
            if tuple(x ^ y for x, y in zip(a, b)) not in S:
                return False, None
    d = 0
    while (1 << d) < len(S):
        d += 1
    return (1 << d) == len(S), d


def f2_rank(rows, ncols):
    rows = [list(r) for r in rows]
    rank = 0
    for c in range(ncols):
        piv = None
        for r in range(rank, len(rows)):
            if rows[r][c]:
                piv = r
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][c]:
                rows[r] = [x ^ y for x, y in zip(rows[r], rows[rank])]
        rank += 1
    return rank


def main():
    emit("=" * 70)
    emit("fano_probe_2d_constrained.py")
    emit("=" * 70)
    emit()

    cells = 8
    emit(f"INTERFACE cells (7 points + origin) = {cells}")
    emit()

    results = {}
    for tag, fn, desc in [
        ("R0", r0, "FREE      no constraint"),
        ("R1", r1, "ADDITIVE  f(u^v) = f(u)^f(v)"),
        ("R2", r2, "LINE-EVEN sum over each line = 0"),
        ("R3", r3, "LINE-ODD  sum over each line = 1"),
    ]:
        adm = [c for c in ALL_CFG if fn(c)]
        sub, d = is_subspace(adm)
        verdict = ("EXACT" if len(adm) == cells
                   else "UNDER" if len(adm) < cells else "OVER")
        names = {}
        for c in adm:
            names[orbit_name(c)] = names.get(orbit_name(c), 0) + 1
        results[tag] = adm
        emit(f"{tag} . {desc}")
        emit(f"     admitted        : {len(adm)}")
        emit(f"     subspace over F2: {sub}"
             + (f", dim = {d}" if sub else ""))
        emit(f"     vs interface    : {verdict}")
        emit(f"     orbit breakdown : {names}")
        emit()

    emit("CROSS-CHECK . R1 against dot-product functionals built independently")
    functionals = []
    for a in range(8):
        cfg = tuple(bin(a & p).count("1") % 2 for p in POINTS)
        functionals.append(cfg)
    same = set(functionals) == set(results["R1"])
    emit(f"   functionals a -> (v -> a.v), a in F_2^3 : {len(set(functionals))}")
    emit(f"   set equality with R1 : {'PASS' if same else 'FAIL'}")
    if same:
        emit("   supports of the 7 nonzero functionals:")
        for a in range(1, 8):
            cfg = tuple(bin(a & p).count("1") % 2 for p in POINTS)
            ker = sorted(p for p in POINTS if not (bin(a & p).count("1") % 2))
            emit(f"      a={a:03b}  support={sorted(support(cfg))}  "
                 f"ker={ker}  ker is a line: {set(ker) in LINE_SETS}")
    emit()

    emit("R2 detail . incidence matrix over F_2")
    M = [[1 if p in L else 0 for p in POINTS] for L in LINES]
    rk = f2_rank(M, 7)
    emit(f"   7x7 point-line incidence matrix, F_2 rank = {rk}")
    emit(f"   kernel dimension = {7 - rk}, kernel size = {1 << (7 - rk)}")
    emit(f"   matches R2 admitted count : "
         f"{'PASS' if (1 << (7 - rk)) == len(results['R2']) else 'FAIL'}")
    emit(f"   image size 2^rank = {1 << rk}  "
         f"(the 2^7 -> 2^{rk} compression)")
    emit()

    emit("ARM . does the opposite parity also land on the interface size?")
    emit(f"   R2 admitted = {len(results['R2'])}, "
         f"R3 admitted = {len(results['R3'])}")
    arm = len(results["R2"]) != len(results["R3"])
    emit(f"   R2 and R3 differ : {'PASS' if arm else 'FAIL'}")
    emit()

    emit("=" * 70)
    emit("SUMMARY")
    for tag in ("R0", "R1", "R2", "R3"):
        n = len(results[tag])
        emit(f"   {tag}: {n:>4} admitted   "
             f"{'EXACT' if n == cells else ('UNDER' if n < cells else 'OVER')}")
    emit(f"   CROSS-CHECK R1 == functionals : {'PASS' if same else 'FAIL'}")
    emit(f"   ARM R2 != R3 : {'PASS' if arm else 'FAIL'}")
    emit("=" * 70)

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
