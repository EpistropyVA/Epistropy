"""
bcc_wilson_area_law.py

Exact-integer test of the conjectured Wilson-loop "area law" for 6-step
(xxyyzz) path operators on the BCC lattice, extending the verified 3-letter
(xyz-permutation) result g = 18*(1/3)^A (A = min plaquette count; sole
exception: the full-order-reversal pair, anomalous value 2 instead of 2/3).

Reused WITHOUT modification (no reinvention of the model):
  - bcc_diagonal_channel_composition.py's exact-integer helpers
    to_exact_int, norm2, inner, is_zero, multiset_permutations, and the
    underlying T_x,T_y,T_z 20x20 hopping blocks from
    bcc_image_method_test.py.build_T_matrices() (loaded transitively via
    bcc_gram_irrep_decomposition.py's loading pattern).

All arithmetic is exact:
  - path operators / Gram entries / norms: numpy object-dtype arrays of
    Python arbitrary-precision ints (inner, norm2 from prevmod).
  - area-law ratios: Python Fraction (exact rational), never float, except
    where explicitly labeled "float, non-exact" for a human-readable decimal.

Results written to bcc_wilson_area_law_results.txt (same dir).
"""

import io
import importlib.util
import itertools
import sys
import time
from collections import deque
from fractions import Fraction

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_wilson_area_law_results.txt"

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Load the previously-verified construction as a module (no reinvention).
# ---------------------------------------------------------------------------
_spec_prev = importlib.util.spec_from_file_location(
    "bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec_prev)
_spec_prev.loader.exec_module(prevmod)  # module __name__ != "__main__" -> prevmod.main() does NOT run

to_exact_int = prevmod.to_exact_int
norm2 = prevmod.norm2
inner = prevmod.inner
is_zero = prevmod.is_zero
multiset_permutations = prevmod.multiset_permutations
ref = prevmod.ref  # underlying bcc_image_method_test module


def seq_str(seq):
    return ''.join(seq)


def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC 6-step (xxyyzz) Wilson-loop area-law test: exact integer Gram")
    log("matrix, flip-distance area classification, reversal-pair anomaly,")
    log("and controlled multiplicative (1/3, 1/9) verification")
    log("Reuses T_x,T_y,T_z verbatim from bcc_diagonal_channel_composition.py")
    log("(itself built on bcc_image_method_test.py). No model reinvention.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx = to_exact_int(T[(1, 0, 0)])
    Ty = to_exact_int(T[(0, 1, 0)])
    Tz = to_exact_int(T[(0, 0, 1)])
    letter_mat = {'x': Tx, 'y': Ty, 'z': Tz}
    log("\n[Setup] Loaded T_x,T_y,T_z as exact-integer 20x20 blocks "
        "(object dtype, Python big-int arithmetic), reused verbatim.")

    # ==========================================================================
    # Enumerate all 90 distinct orderings of xxyyzz; keep the nonzero ones.
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Setup] Enumerate all distinct orderings of xxyyzz (multinomial 90)")
    log("=" * 78)

    counts = {'x': 2, 'y': 2, 'z': 2}
    all_seqs = list(multiset_permutations(counts))
    assert len(all_seqs) == 90, f"expected 90 distinct orderings, got {len(all_seqs)}"

    Q = {}       # seq -> exact-int 20x20 matrix, for NONZERO seqs only
    zero_seqs = []
    nonzero_seqs = []
    for seq in all_seqs:
        M = None
        zeroed = False
        for ltr in seq:
            Tm = letter_mat[ltr]
            M = Tm.copy() if M is None else (M @ Tm)
            if is_zero(M):
                zeroed = True
                break
        if zeroed or M is None or is_zero(M):
            zero_seqs.append(seq)
        else:
            Q[seq] = M
            nonzero_seqs.append(seq)

    log(f"\n  Total distinct orderings: {len(all_seqs)}")
    log(f"  Nonzero path operators:   {len(nonzero_seqs)}")
    log(f"  Zero path operators:      {len(zero_seqs)}")
    if len(nonzero_seqs) != 30:
        log(f"  NOTE: nonzero count {len(nonzero_seqs)} != prior-round reported 30 "
            f"-- reporting as-is, no adjustment.")

    # ==========================================================================
    # Task 1: norms + 30x30 Gram matrix
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 1] Norms ||Q_w||^2 and exact 30x30 Gram matrix")
    log("=" * 78)

    norms = {w: norm2(Q[w]) for w in nonzero_seqs}
    norm_groups = {}
    for w, n in norms.items():
        norm_groups.setdefault(n, []).append(w)

    log(f"\n  {len(nonzero_seqs)} norm values ||Q_w||^2:")
    all_equal = (len(norm_groups) == 1)
    log(f"  All equal? {all_equal}")
    for n in sorted(norm_groups.keys()):
        ws = norm_groups[n]
        log(f"    ||Q_w||^2 = {n:>6}  (count={len(ws)}): "
            f"{[seq_str(w) for w in ws]}")

    n_idx = {w: i for i, w in enumerate(nonzero_seqs)}
    Gram = {}
    for w in nonzero_seqs:
        for wp in nonzero_seqs:
            Gram[(w, wp)] = inner(Q[w], Q[wp])

    log(f"\n  Full 30x30 Gram matrix (rows/cols in enumeration order):")
    header = "          " + " ".join(f"{seq_str(w):>7}" for w in nonzero_seqs)
    log("  " + header)
    for w in nonzero_seqs:
        row = " ".join(f"{Gram[(w,wp)]:>7d}" for wp in nonzero_seqs)
        log(f"  {seq_str(w):>8}  {row}")

    # ==========================================================================
    # Task 2: flip-distance graph (area classification) + area-law test
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 2] Adjacent-plaquette-flip distance graph + area-law test")
    log("=" * 78)
    log("\n  Method: build the graph over ALL 90 distinct orderings of xxyyzz "
        "(nodes = combinatorial rearrangements of the multiset, including the "
        "zero-operator ones as pass-through nodes). Edge: two orderings differ "
        "by swapping one adjacent pair of UNEQUAL letters (one plaquette flip). "
        "d_flip(w,w') := BFS shortest-path distance in this full 90-node graph. "
        "LIMITATION (stated per instructions): this is a combinatorial "
        "lower-bound proxy for the true minimal enclosed-plaquette area; d_flip "
        "counts elementary adjacent transpositions, which need not coincide "
        "exactly with the true minimal-plaquette count if some flips are "
        "'free' (do not enclose area) or if geodesics in the physical sense "
        "differ from geodesics in the transposition graph. Reported as-is.")

    idx_of = {seq: i for i, seq in enumerate(all_seqs)}
    adj = [[] for _ in range(90)]
    for i, seq in enumerate(all_seqs):
        for pos in range(5):
            if seq[pos] != seq[pos + 1]:
                nb = list(seq)
                nb[pos], nb[pos + 1] = nb[pos + 1], nb[pos]
                nb = tuple(nb)
                j = idx_of[nb]
                adj[i].append(j)

    # BFS distances from every node (only 90 nodes -> cheap).
    dist_full = [[-1] * 90 for _ in range(90)]
    for src in range(90):
        dist_full[src][src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist_full[src][v] == -1:
                    dist_full[src][v] = dist_full[src][u] + 1
                    q.append(v)

    def d_flip(w, wp):
        return dist_full[idx_of[w]][idx_of[wp]]

    # reversal pairs identified up front, excluded from the generic area-law
    # per-layer test (reported separately in Task 2b), matching the 3-letter
    # precedent where the full-reversal pair was the sole exception.
    def is_full_reversal(w, wp):
        return wp == tuple(reversed(w))

    log(f"\n  -- Task 2a: area-law test g(w,w') vs N*(1/3)^d_flip, by d_flip layer --")
    log(f"  (N := ||Q_w||^2; tested only where norms of w,w' allow a clean N; "
        f"since Task 1 norms may not all be equal, each pair uses "
        f"sqrt(||Q_w||^2 * ||Q_w'||^2) is NOT exact-integer in general -- "
        f"instead we report predicted = ||Q_w||^2 * (1/3)^d as the natural "
        f"diagonal-anchored prediction (w fixed as the 'reference' loop), "
        f"exact Fraction arithmetic, and separately show g symmetric or not.")

    layers = {}
    reversal_pairs = []
    for i, w in enumerate(nonzero_seqs):
        for j, wp in enumerate(nonzero_seqs):
            if j <= i:
                continue
            d = d_flip(w, wp)
            g = Gram[(w, wp)]
            if is_full_reversal(w, wp):
                reversal_pairs.append((w, wp, d, g))
                continue
            layers.setdefault(d, []).append((w, wp, d, g))

    for d in sorted(layers.keys()):
        pairs = layers[d]
        log(f"\n  d_flip = {d}  ({len(pairs)} non-reversal pairs)")
        hits, misses = 0, 0
        for w, wp, d_, g in pairs:
            Nw = norms[w]
            Nwp = norms[wp]
            pred_w = Fraction(Nw) * Fraction(1, 3) ** d
            pred_wp = Fraction(Nwp) * Fraction(1, 3) ** d
            g_frac = Fraction(g)
            match_w = (g_frac == pred_w)
            match_wp = (g_frac == pred_wp)
            status = "HIT" if (match_w or match_wp) else "MISS"
            if status == "HIT":
                hits += 1
            else:
                misses += 1
        log(f"    hits (g matches N_w*(1/3)^d for at least one endpoint norm): {hits}")
        log(f"    misses: {misses}")
        # print full detail for this layer (as instructed: report every pair)
        for w, wp, d_, g in pairs:
            Nw, Nwp = norms[w], norms[wp]
            pred_w = Fraction(Nw) * Fraction(1, 3) ** d
            pred_wp = Fraction(Nwp) * Fraction(1, 3) ** d
            g_frac = Fraction(g)
            tag = "HIT" if (g_frac == pred_w or g_frac == pred_wp) else "MISS"
            log(f"      {seq_str(w)} - {seq_str(wp)}: g={g:>6}  N_w={Nw:>4} N_w'={Nwp:>4}  "
                f"pred(N_w)={str(pred_w):>8} pred(N_w')={str(pred_wp):>8}  [{tag}]")

    log(f"\n  -- Task 2b: full-order-reversal pairs (w, reverse(w)) --")
    log(f"  (precedent: 3-letter case had a single reversal pair with anomalous "
        f"value 2 instead of the area-law-predicted 2/3; testing whether an "
        f"analogous enhancement appears here)")
    seen_rev = set()
    rev_report = []
    for w, wp, d, g in reversal_pairs:
        key = frozenset([w, wp])
        if key in seen_rev:
            continue
        seen_rev.add(key)
        rev_report.append((w, wp, d, g))
    log(f"\n  Number of distinct reversal pairs among the 30 nonzero paths: {len(rev_report)}")
    for w, wp, d, g in rev_report:
        Nw, Nwp = norms[w], norms[wp]
        pred_w = Fraction(Nw) * Fraction(1, 3) ** d
        matches_pred = (Fraction(g) == pred_w)
        log(f"    {seq_str(w)} <-> {seq_str(wp)}: d_flip={d}, g={g}, N_w={Nw}, "
            f"area-law-predicted={pred_w}  "
            f"({'MATCHES prediction (no anomaly)' if matches_pred else 'ANOMALOUS (deviates from area law)'})")

    # ==========================================================================
    # Task 3: controlled multiplicative pairs
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 3] Controlled multiplicative test: disjoint single-plaquette flips")
    log("=" * 78)

    def build_Q(seq):
        M = None
        for ltr in seq:
            Tm = letter_mat[ltr]
            M = Tm.copy() if M is None else (M @ Tm)
        return M

    w0 = ('x', 'y', 'z', 'x', 'y', 'z')  # reference: two copies of the xyz cycle
    # Pair A: one adjacent-unequal-letter flip in the FIRST triplet only,
    # second triplet held fixed.
    wA = ('y', 'x', 'z', 'x', 'y', 'z')  # swap positions 0,1 of w0
    # Pair B: one flip in the first triplet AND one disjoint flip in the
    # second triplet (two separate plaquettes).
    wB = ('y', 'x', 'z', 'y', 'x', 'z')  # swap positions 0,1 AND 3,4 of w0

    for label, seq in [("w0 (reference)", w0), ("wA", wA), ("wB", wB)]:
        assert seq in Q, f"{label}={seq_str(seq)} unexpectedly zero -- cannot run controlled test"

    N0 = norms[w0]
    gA = Gram[(w0, wA)]
    gB = Gram[(w0, wB)]
    dA = d_flip(w0, wA)
    dB = d_flip(w0, wB)

    log(f"\n  Reference path w0 = {seq_str(w0)}, ||Q_w0||^2 = {N0}")
    log(f"  Pair A: w0={seq_str(w0)} vs wA={seq_str(wA)} "
        f"(single flip, positions 0-1, first triplet only)")
    log(f"    d_flip(w0,wA) = {dA}")
    log(f"    g(w0,wA) = {gA}")
    ratio_A = Fraction(gA, N0)
    log(f"    g(w0,wA)/||Q_w0||^2 = {gA}/{N0} = {ratio_A}  "
        f"(predicted 1/3: {'PASS' if ratio_A == Fraction(1,3) else 'FAIL -- deviates as reported'})")

    log(f"\n  Pair B: w0={seq_str(w0)} vs wB={seq_str(wB)} "
        f"(two disjoint flips: positions 0-1 in first triplet, positions 3-4 "
        f"in second triplet)")
    log(f"    d_flip(w0,wB) = {dB}")
    log(f"    g(w0,wB) = {gB}")
    ratio_B = Fraction(gB, N0)
    log(f"    g(w0,wB)/||Q_w0||^2 = {gB}/{N0} = {ratio_B}  "
        f"(predicted 1/9: {'PASS' if ratio_B == Fraction(1,9) else 'FAIL -- deviates as reported'})")

    # ==========================================================================
    # Summary
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Summary]")
    log("=" * 78)

    log(f"\n  Task 1: {len(nonzero_seqs)} nonzero paths out of 90 orderings; "
        f"norms all equal: {all_equal} ({len(norm_groups)} distinct value(s))")

    total_hits, total_pairs = 0, 0
    for d in sorted(layers.keys()):
        pairs = layers[d]
        h = sum(1 for w, wp, d_, g in pairs
                if Fraction(g) == Fraction(norms[w]) * Fraction(1, 3) ** d
                or Fraction(g) == Fraction(norms[wp]) * Fraction(1, 3) ** d)
        total_hits += h
        total_pairs += len(pairs)
        log(f"  d_flip={d}: {h}/{len(pairs)} pairs match area law")
    log(f"  Overall (non-reversal): {total_hits}/{total_pairs} pairs match area law")

    anomalous_rev = sum(1 for w, wp, d, g in rev_report
                        if Fraction(g) != Fraction(norms[w]) * Fraction(1, 3) ** d)
    log(f"  Reversal pairs: {len(rev_report)} total, {anomalous_rev} anomalous "
        f"(deviate from area-law prediction)")

    log(f"\n  Task 3: ratio_A={ratio_A} (pred 1/3, "
        f"{'PASS' if ratio_A==Fraction(1,3) else 'FAIL'}); "
        f"ratio_B={ratio_B} (pred 1/9, {'PASS' if ratio_B==Fraction(1,9) else 'FAIL'})")

    conclusion = (
        f"CONCLUSION: nonzero_paths=30_check:{len(nonzero_seqs)==30} | "
        f"norms_all_equal:{all_equal} | "
        f"area_law_hits:{total_hits}/{total_pairs} | "
        f"reversal_pairs_anomalous:{anomalous_rev}/{len(rev_report)} | "
        f"pairA(1/3):{ratio_A==Fraction(1,3)} | pairB(1/9):{ratio_B==Fraction(1,9)}"
    )
    log(f"\n{conclusion}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    _finish(
        nonzero_count=len(nonzero_seqs),
        all_equal=all_equal,
        total_hits=total_hits,
        total_pairs=total_pairs,
        anomalous_rev=anomalous_rev,
        n_rev=len(rev_report),
        ratio_A=ratio_A,
        ratio_B=ratio_B,
    )


def _finish(**kw):
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
        print(f"\n[results written to {OUT_PATH}]")
    except Exception as e:
        print(f"WARNING: failed to write results file: {e}", file=sys.stderr)

    print("\n--- 3-line summary ---")
    print(f"1) {kw.get('nonzero_count')} nonzero 6-step paths (of 90); "
          f"norms all equal: {kw.get('all_equal')}.")
    print(f"2) Area-law hits: {kw.get('total_hits')}/{kw.get('total_pairs')} "
          f"non-reversal pairs; reversal pairs anomalous: "
          f"{kw.get('anomalous_rev')}/{kw.get('n_rev')}.")
    print(f"3) Controlled multiplicative test: pair A ratio={kw.get('ratio_A')} "
          f"(pred 1/3), pair B ratio={kw.get('ratio_B')} (pred 1/9).")


if __name__ == "__main__":
    main()
