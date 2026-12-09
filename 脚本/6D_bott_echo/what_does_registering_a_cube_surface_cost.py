# -*- coding: utf-8 -*-
r"""
What does registering the cube's surface cost, and does the XOR label separate it?

THE QUESTION (V, this session)
------------------------------
"立方体有8个表面吧？这个会被2D记录吗？同时因为这是外地人，且1D没有支持，所以
 在1D也注册了表面的正方形的4个边。每一个边在1D里对应两个S⁰？... 不过好像由于
 立方体的点还是 e1-e7 + e7观察原点。fano点原本其有一个S⁰支持了。"

Two arithmetic corrections are asserted in the reply and are checked here rather
than asserted: a cube has 6 faces (8 is its VERTEX count), and one edge carries
ONE S^0, not two, because `W²:36-44` verbatim has "S⁰ = ∂D¹ 是推论 ... D¹ 既被
逼出，其边界即 S⁰" -- the edge is the D¹, the pair of endpoints is the S⁰.

The part that is not arithmetic, and is the reason for this script:

  `W² §4.5b` 度分层表 verbatim gives the face label of a two-Fano merge as
  "顶点异或和，恒定 · 完备 · π 保持", and it is the ONLY degree that retains a
  "which sheet" invariant (degree 0 and 1 retain none).  V reads that invariant
  as the local/foreigner tag.

  But a Fano LINE is exactly a triple with XOR = 0, and a cube SQUARE face
  {v, v+e_i, v+e_j, v+e_i+e_j} has XOR = 0 identically.  If both read 0, the XOR
  label cannot be what separates the cube's squares from the Fano triangles, and
  the "square = 2D foreigner, tagged by XOR" reading loses its tag.

WHAT IS MEASURED
----------------
  1. the f-vector of the solid cube and of its surface, against (8,12,6,1)
  2. the registration cost of the cube surface, by degree, split into
     "already present as Fano data" vs "new"
       - 0-cells: the 8 vertices = F_2^3 = e_1..e_7 plus the origin
       - 1-cells: the 12 cube edges, checked against the 21 Fano-complex edges
         and against the 27 edges of the two-Fano pushout (`W²:487`: 27 =
         C(8,2) - 1, the missing pair being the residual S^0 {000, t})
       - 2-cells: the 6 squares, checked against the 7 Fano lines
  3. the XOR label of every Fano line and of every cube square, to see whether
     it separates them at all

PRE-REGISTERED FALSIFICATION
----------------------------
  T-0  f-vector != (8,12,6,1), or the surface != (8,12,6).
       => the object built here is not a cube; void.
  T-1  Some cube edge is NOT among the 27 pushout edges.
       => registering the surface would need an edge the two-Fano merge does
          not supply, i.e. genuinely new 1D data beyond `W²:487`.
  T-2  The missing pushout edge {000, t} IS a cube edge for some t.
       => the residual S^0 is consumed by the cube surface, which would tie the
          two constructions together; report which t.
  T-3  XOR separates Fano lines from cube squares.
       => the label survives as a local/foreigner tag and V's reading stands.
  T-4  XOR does NOT separate them (both identically 0).
       => the tag is blind here; whatever distinguishes squares from lines, it
          is not the XOR sum, and `W² §4.5b`'s invariant must not be quoted for
          this purpose.  Report what DOES separate them (cardinality is the
          obvious candidate and must be stated, not implied).
"""

import sys
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def main():
    print("=" * 78)
    print("Registering the cube surface: what it costs, and what tags it")
    print("=" * 78)

    V = list(range(8))                      # F_2^3, 000..111
    E = [(a, b) for a, b in combinations(V, 2)
         if bin(a ^ b).count("1") == 1]     # cube edges: Hamming distance 1
    F = []
    for v in V:
        for i, j in combinations([1, 2, 4], 2):
            f = frozenset({v, v ^ i, v ^ j, v ^ i ^ j})
            if f not in F:
                F.append(f)

    print(f"cube f-vector: V={len(V)} E={len(E)} F={len(F)} (body 1)")
    record("T-0: cube f-vector is (8, 12, 6, 1)",
           (8, 12, 6), (len(V), len(E), len(F)),
           "PASS" if (len(V), len(E), len(F)) == (8, 12, 6)
           else "FAIL -> not a cube; void")
    if (len(V), len(E), len(F)) != (8, 12, 6):
        return

    # ---- Fano data --------------------------------------------------------
    fano_pts = [v for v in V if v != 0]                       # e_1..e_7
    fano_lines = [frozenset({a, b, c})
                  for a, b, c in combinations(fano_pts, 3) if a ^ b ^ c == 0]
    fano_edges = set(frozenset(p) for p in combinations(fano_pts, 2))
    print(f"\nFano: {len(fano_pts)} points, {len(fano_lines)} lines, "
          f"{len(fano_edges)} point-pairs")

    # ---- 1D cost ----------------------------------------------------------
    cube_edges = [frozenset(e) for e in E]
    in_fano = [e for e in cube_edges if e <= set(fano_pts)]
    touch_origin = [e for e in cube_edges if 0 in e]
    print(f"\n1D: 12 cube edges = {len(in_fano)} inside the Fano 7 points "
          f"+ {len(touch_origin)} touching the origin 000")

    # the two-Fano pushout supplies C(8,2) - 1 = 27 edges, missing {000, t}
    for t in fano_pts:
        missing = frozenset({0, t})
        pushout = set(frozenset(p) for p in combinations(V, 2)) - {missing}
        outside = [e for e in cube_edges if e not in pushout]
        if outside:
            record(f"T-1/T-2 (t={t:03b}): every cube edge is supplied by the "
                   f"pushout", 0, len(outside),
                   f"ANOMALY -> T-2: the residual S^0 {{000,{t:03b}}} IS a cube "
                   f"edge; the surface consumes it")
    if not any(frozenset({0, t}) in cube_edges for t in fano_pts):
        record("T-1: every cube edge is among the 27 pushout edges, for every t",
               "yes for all 7 t", "no exception found",
               "PASS")
    else:
        hit = [f"{t:03b}" for t in fano_pts if frozenset({0, t}) in cube_edges]
        record("T-2: the residual S^0 {000,t} is a cube edge for some t",
               "none", hit,
               "ANOMALY -> T-2: for those t the residual S^0 is consumed by "
               "the cube surface")

    # ---- 2D: does XOR separate squares from Fano lines? -------------------
    line_xor = {0}
    for L in fano_lines:
        x = 0
        for p in L:
            x ^= p
        line_xor.add(x)
    line_xor = sorted({0} if not fano_lines else
                      {eval("0")} | {  # noqa: S307  -- literal 0 only
                          __import__("functools").reduce(
                              lambda a, b: a ^ b, L) for L in fano_lines})
    sq_xor = sorted({__import__("functools").reduce(lambda a, b: a ^ b, s)
                     for s in F})
    print(f"\n2D: XOR of each Fano line   -> {line_xor}")
    print(f"    XOR of each cube square -> {sq_xor}")
    separates = set(line_xor).isdisjoint(set(sq_xor))
    record("T-3/T-4: the XOR label separates Fano lines from cube squares",
           "disjoint value sets", (line_xor, sq_xor),
           "PASS -> T-3: the tag survives" if separates else
           "ANOMALY -> T-4: both read the same value; XOR is blind here. "
           "What separates them is CARDINALITY (3-point line vs 4-point "
           "square), not the XOR sum")

    # ---- registration cost, stated ----------------------------------------
    print("\n" + "-" * 78)
    print("registration cost of the cube surface, by degree")
    print("-" * 78)
    print(f"  0D  8 vertices  = F_2^3 = e_1..e_7 + origin   "
          f"-> already resident (Fano 7) + 1 origin, NOT new")
    print(f"  1D  12 edges    = 12 D^1, i.e. 12 S^0 as their boundaries "
          f"(one per edge, not two)")
    print(f"        of which {len(in_fano)} lie inside the Fano 7 points and "
          f"{len(touch_origin)} touch the origin")
    print(f"  2D  6 squares   = 6 four-point cells; the Fano lines are "
          f"3-point cells, so no square is a line")
    print(f"  3D  1 body")

    print("\n" + "=" * 78)
    n_pass = sum(1 for *_, v in RESULTS if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in RESULTS if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in RESULTS if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | "
          f"TOTAL: {len(RESULTS)}")
    print("=" * 78)
    for name, exp, got, verdict in RESULTS:
        print(f"  {verdict} | {name} | expected={exp} got={got}")


if __name__ == "__main__":
    main()
