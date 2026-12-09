# -*- coding: utf-8 -*-
r"""What is an empty filtration level on the 126 build paths?

Scope: the 126 paths of `rerun_126_under_corrected_page_routine.build_paths`,
F2, the three level schemes of `what_survives_when_the_empty_levels_are_compressed_out`.
A level scheme is a priority list of vertex sets: level(v) is the first set in
the list holding v, and a cell takes the max level of its vertices.

Q1  Identity: level i carries no vertex <=> its set is contained in the union of
    the sets listed before it. Checked on every path and scheme, since the schemes
    are written as lambdas and not as lists.
Q2  Which containments occur, jointly, over the 126.
Q3  Set sizes behind Q2, and whether S14 | S15 exhausts the admissible vertices.
Q4  The other way E^s can vanish: level s holds cells (gr^s != 0) and every class
    there is killed, so E_inf^s = 0. Counted under L-max, on rank bookkeeping from
    the page routine: dim E_inf^{s,q} = dim gr^{s,q} - sum rank d leaving - sum rank
    d arriving. Zero outcome on every path is a reportable result.

The hypothesis under test (V): an empty level is not absence; it is either full
or a failed S^0 reading.
"""
import sys
from collections import Counter

from rerun_126_under_corrected_page_routine import SimpCarrier, build_paths
from what_survives_when_the_empty_levels_are_compressed_out import (
    SCHEMES, bigraded_d, cell_levels,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT = __file__.replace(".py", "_results.txt")
LINES = []


def emit(s=""):
    LINES.append(s)
    print(s)


PRIORITY = {
    "L-max": lambda a, b, c: [c, b, a],
    "L-sym": lambda a, b, c: [b & c, c, b, a],
    "L-14": lambda a, b, c: [b, c, a],
}


def main():
    paths = build_paths()[3]
    emit(f"paths: {len(paths)}")

    joint = Counter()
    sizes = Counter()
    id_fail = Counter()
    id_checked = Counter()
    full_levels = Counter()
    level_e = Counter()

    for s13, s14, s15, sc in paths:
        a, b, c = set(s13), set(s14), set(s15)
        verts = sorted(sc.vertices)
        T = SimpCarrier(sc)
        admissible_pool = set(verts) - {8, 12, 15}
        joint[(b <= c, a <= (b | c))] += 1
        sizes[(len(a), len(b), len(c), len(b | c), len(a | b | c),
               len(admissible_pool))] += 1

        for name, fn in SCHEMES.items():
            used = {fn(a, b, c, v) for v in verts}
            prior = PRIORITY[name](a, b, c)
            seen = set()
            for i, A in enumerate(prior):
                covered = A <= seen
                id_checked[name] += 1
                if (i not in used) != covered:
                    id_fail[name] += 1
                seen |= A

        lv = cell_levels(T, {v: SCHEMES["L-max"](a, b, c, v) for v in verts})
        prof = bigraded_d(T, lv)
        gr = Counter()
        for q, layer in enumerate(lv):
            for L in layer:
                gr[(L, q)] += 1
        e_inf = Counter(gr)
        for (r, s, q), rank in prof.items():
            e_inf[(s, q)] -= rank
            e_inf[(s - r, q - 1)] -= rank
        occupied = {s for s, _ in gr}
        per_level = {s: sum(v for (t, _), v in e_inf.items() if t == s)
                     for s in occupied}
        for s, val in per_level.items():
            level_e[(s, val)] += 1
        full_levels[tuple(sorted(s for s, v in per_level.items() if v == 0))] += 1

    emit()
    emit("Q1 level empty <=> set contained in the union of earlier sets")
    for name in SCHEMES:
        emit(f"  {name:6s} checked {id_checked[name]:4d}   mismatches {id_fail[name]}")
    emit(f"[{'PASS' if not any(id_fail.values()) else 'FAIL'}] Q1 identity")

    emit()
    emit("Q2 (S14 <= S15, S13 <= S14|S15) over the 126")
    for k, v in sorted(joint.items()):
        emit(f"  {k}: {v}")
    exactly_one = sum(v for (x, y), v in joint.items() if x != y)
    emit(f"[{'PASS' if exactly_one == 126 else 'NOTED'}] Q2 exactly one containment "
         f"on each path: {exactly_one}/126")

    emit()
    emit("Q3 (|S13|,|S14|,|S15|,|S14|S15|,|S13|S14|S15|, pool) : paths")
    for k, v in sorted(sizes.items()):
        emit(f"  {k}: {v}")

    emit()
    emit("Q4 occupied levels with E_inf = 0, L-max (tuple of such levels : paths)")
    for k, v in sorted(full_levels.items()):
        emit(f"  {k}: {v}")
    emit("  (level, total dim E_inf) : paths")
    for k, v in sorted(level_e.items()):
        emit(f"  {k}: {v}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
