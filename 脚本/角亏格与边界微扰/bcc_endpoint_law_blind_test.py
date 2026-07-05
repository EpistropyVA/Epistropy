"""
bcc_endpoint_law_blind_test.py

Blind test of the "endpoint law" hypothesis for BCC path-operator Gram
entries:

    g(w, w') = Tr(Q_w^T Q_w') ?=  N * (1/3)^m

where N = ||Q||^2 (assumed common across nonzero paths of a fixed
multiset/length; verified, not assumed, in Task 2), and

    m = [w[0] != w'[0]] + [w[-1] != w'[-1]]  in {0, 1, 2}

i.e. Gram interference is claimed to depend ONLY on whether the first
letters agree and whether the last letters agree -- internal ordering
of the path is claimed irrelevant.

Prediction formula is fixed BEFORE any data is inspected (this docstring
IS the pre-registration). No post-hoc redefinition of m is permitted.

Reused WITHOUT modification (no reinvention of the model), per prior
round's precedent (bcc_wilson_area_law.py):
  - to_exact_int, norm2, inner, is_zero, multiset_permutations from
    bcc_diagonal_channel_composition.py
  - T_x, T_y, T_z 20x20 exact-integer hopping blocks via
    ref.build_T_matrices() (ref = bcc_image_method_test module, loaded
    transitively)

All arithmetic exact:
  - path operators / Gram entries / norms: numpy object-dtype arrays of
    Python arbitrary-precision ints
  - area-law-style ratios: Python Fraction, never float

Task 1: 6-step (xxyyzz) recall -- 30 nonzero paths, full 30x30 Gram,
        classify all C(30,2)=435 pairs by m, judge g == 18*(1/3)^m.
Task 2: 9-step (xxxyyyzzz) blind test -- enumerate all nonzero paths
        (expect 174 of 1680), verify/report norms, compute full Gram,
        classify all pairs by m, judge against N*(1/3)^m, report the
        actual g-value distribution per m-layer including any value
        outside {N, N/3, N/9}.
Task 3: verdict line -- CONFIRMED / PARTIAL / REFUTED, with structural
        characterization of any breaking pairs.

Results written to bcc_endpoint_law_blind_test_results.txt (same dir).
"""

import io
import importlib.util
import sys
import time
from fractions import Fraction
from itertools import combinations

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_endpoint_law_blind_test_results.txt"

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


# ---------------------------------------------------------------------------
# PRE-REGISTERED endpoint-law m function. Fixed before any data seen.
# ---------------------------------------------------------------------------
def m_of(w, wp):
    return (1 if w[0] != wp[0] else 0) + (1 if w[-1] != wp[-1] else 0)


def build_nonzero_paths(letter_mat, counts):
    """Enumerate all distinct multiset orderings, return dict seq->Q for
    the nonzero path operators (product of T-matrices in path order),
    plus lists of nonzero/zero sequences. No reinvention: same
    accumulate-and-check-zero-early method as bcc_wilson_area_law.py."""
    all_seqs = list(multiset_permutations(counts))
    Q = {}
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
    return all_seqs, Q, nonzero_seqs, zero_seqs


def classify_and_judge(nonzero_seqs, Q, norms_lookup, label):
    """Compute full Gram over nonzero_seqs, classify every unordered pair
    by m in {0,1,2}, judge g == N*(1/3)^m (N from norms_lookup, a
    per-path dict; when norms are not all equal, judge against BOTH
    endpoints' N and flag pair as MIXED-NORM if they disagree).
    Returns dict with layers, hits/misses, anomaly list, g-value sets."""
    layers = {0: [], 1: [], 2: []}
    anomalies = []
    gval_sets = {0: {}, 1: {}, 2: {}}  # m -> {g_value: count}

    n = len(nonzero_seqs)
    total_pairs = n * (n - 1) // 2
    log(f"\n  [{label}] {n} nonzero paths -> {total_pairs} unordered pairs to classify.")

    for w, wp in combinations(nonzero_seqs, 2):
        g = inner(Q[w], Q[wp])
        m = m_of(w, wp)
        Nw = norms_lookup[w]
        Nwp = norms_lookup[wp]
        pred_w = Fraction(Nw) * Fraction(1, 3) ** m
        pred_wp = Fraction(Nwp) * Fraction(1, 3) ** m
        g_frac = Fraction(g)
        hit = (g_frac == pred_w) or (g_frac == pred_wp)
        layers[m].append((w, wp, g, hit, Nw, Nwp))
        gval_sets[m][g] = gval_sets[m].get(g, 0) + 1
        if not hit:
            anomalies.append((w, wp, m, g, Nw, Nwp, pred_w, pred_wp))

    return layers, anomalies, gval_sets


def report_layers(layers, gval_sets, label):
    total_hits, total_pairs = 0, 0
    for m in (0, 1, 2):
        pairs = layers[m]
        hits = sum(1 for (_, _, _, hit, _, _) in pairs if hit)
        misses = len(pairs) - hits
        total_hits += hits
        total_pairs += len(pairs)
        log(f"\n  [{label}] m={m}: {len(pairs)} pairs, hits={hits}, misses={misses}")
        gv = gval_sets[m]
        log(f"    g-value distribution (value: count): "
            f"{sorted(gv.items(), key=lambda kv: -kv[1])}")
    log(f"\n  [{label}] TOTAL: {total_hits}/{total_pairs} pairs match endpoint law")
    return total_hits, total_pairs


def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC endpoint-law BLIND TEST: g(w,w') = N*(1/3)^m, m = endpoint")
    log("mismatch count in {0,1,2} (first-letter mismatch + last-letter")
    log("mismatch). Pre-registered BEFORE data inspection (see docstring).")
    log("Reuses T_x,T_y,T_z and helper functions verbatim from")
    log("bcc_diagonal_channel_composition.py. No model reinvention.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx = to_exact_int(T[(1, 0, 0)])
    Ty = to_exact_int(T[(0, 1, 0)])
    Tz = to_exact_int(T[(0, 0, 1)])
    letter_mat = {'x': Tx, 'y': Ty, 'z': Tz}
    log("\n[Setup] Loaded T_x,T_y,T_z as exact-integer 20x20 blocks "
        "(object dtype, Python big-int arithmetic), reused verbatim.")

    # =========================================================================
    # TASK 1: 6-step recall (xxyyzz) -- verify endpoint law fully explains
    # the already-known 30-nonzero-path, 435-pair dataset.
    # =========================================================================
    log("\n" + "=" * 78)
    log("[Task 1] 6-step recall: xxyyzz, endpoint-law completeness check")
    log("=" * 78)

    counts6 = {'x': 2, 'y': 2, 'z': 2}
    all_seqs6, Q6, nonzero6, zero6 = build_nonzero_paths(letter_mat, counts6)
    log(f"\n  Total distinct orderings (multinomial 6!/(2!2!2!)): {len(all_seqs6)}")
    log(f"  Nonzero path operators: {len(nonzero6)}  (expected 30)")
    log(f"  Zero path operators:    {len(zero6)}")
    assert len(nonzero6) == 30, f"UNEXPECTED: nonzero6 count = {len(nonzero6)} != 30"

    norms6 = {w: norm2(Q6[w]) for w in nonzero6}
    norm_groups6 = {}
    for w, n in norms6.items():
        norm_groups6.setdefault(n, []).append(w)
    all_equal6 = (len(norm_groups6) == 1)
    N6 = next(iter(norm_groups6.keys())) if all_equal6 else None
    log(f"\n  ||Q_w||^2 all equal across 30 nonzero paths? {all_equal6}")
    for n in sorted(norm_groups6.keys()):
        log(f"    N={n}: count={len(norm_groups6[n])}")
    if all_equal6:
        log(f"  Common N = {N6} (expected 18 per prior round)")

    log(f"\n  Full 30x30 Gram (exact int), listing every pair for reference:")
    for w in nonzero6:
        row = " ".join(f"{inner(Q6[w], Q6[wp]):>4d}" for wp in nonzero6)
        log(f"  {seq_str(w):>8}  {row}")

    layers6, anomalies6, gval6 = classify_and_judge(nonzero6, Q6, norms6, "Task1/6-step")
    total6 = sum(len(layers6[m]) for m in (0, 1, 2))
    assert total6 == 435, f"UNEXPECTED: total classified pairs = {total6} != 435"
    log(f"\n  Total pairs classified across m=0,1,2: {total6} (expected 435, C(30,2))")

    hits6, pairs6 = report_layers(layers6, gval6, "Task1/6-step")

    # Special report: m=0 pairs -- internal-flip pairs AND palindromic-reversal
    # pairs (same first & last letter). Instructions ask specifically whether
    # ALL of these equal N (=18).
    log(f"\n  -- [Task 1 special] m=0 pairs (same first letter AND same last "
        f"letter) -- are ALL g == N=18? --")
    m0_pairs = layers6[0]
    m0_hit = sum(1 for (_, _, _, hit, _, _) in m0_pairs if hit)
    log(f"    m=0 pairs: {len(m0_pairs)}, hits: {m0_hit}, misses: {len(m0_pairs)-m0_hit}")
    for w, wp, g, hit, Nw, Nwp in m0_pairs:
        is_rev = (wp == tuple(reversed(w)))
        tag = "REVERSAL" if is_rev else "internal-flip"
        status = "HIT" if hit else "MISS"
        log(f"      {seq_str(w)} - {seq_str(wp)} [{tag}]: g={g}  N_w={Nw} N_w'={Nwp}  [{status}]")

    if anomalies6:
        log(f"\n  [Task 1] {len(anomalies6)} anomalous (non-matching) pairs:")
        for (w, wp, m, g, Nw, Nwp, pred_w, pred_wp) in anomalies6:
            log(f"    {seq_str(w)} - {seq_str(wp)}: m={m}, g={g}, "
                f"pred(N_w)={pred_w}, pred(N_w')={pred_wp}")
    else:
        log(f"\n  [Task 1] NO anomalies -- all 435 pairs match endpoint law exactly.")

    # =========================================================================
    # TASK 2: 9-step BLIND TEST (xxxyyyzzz)
    # =========================================================================
    log("\n" + "=" * 78)
    log("[Task 2] 9-step BLIND TEST: xxxyyyzzz")
    log("=" * 78)

    counts9 = {'x': 3, 'y': 3, 'z': 3}
    all_seqs9, Q9, nonzero9, zero9 = build_nonzero_paths(letter_mat, counts9)
    expected_total9 = 1680  # 9! / (3!3!3!)
    log(f"\n  Total distinct orderings (multinomial 9!/(3!3!3!)): {len(all_seqs9)} "
        f"(expected {expected_total9})")
    assert len(all_seqs9) == expected_total9, "multinomial count mismatch"
    log(f"  Nonzero path operators: {len(nonzero9)}  (prediction to verify: 174)")
    log(f"  Zero path operators:    {len(zero9)}")
    n9_check = (len(nonzero9) == 174)
    log(f"  174-count verified: {n9_check}")

    # Task 2a: norms
    log(f"\n  -- Task 2a: ||Q_w||^2 for all {len(nonzero9)} nonzero 9-step paths --")
    norms9 = {w: norm2(Q9[w]) for w in nonzero9}
    norm_groups9 = {}
    for w, n in norms9.items():
        norm_groups9.setdefault(n, []).append(w)
    all_equal9 = (len(norm_groups9) == 1)
    log(f"  All norms equal? {all_equal9}  ({len(norm_groups9)} distinct value(s))")
    for n in sorted(norm_groups9.keys()):
        ws = norm_groups9[n]
        sample = [seq_str(w) for w in ws[:10]]
        more = "" if len(ws) <= 10 else f" ... (+{len(ws)-10} more)"
        log(f"    N={n}: count={len(ws)}  sample={sample}{more}")
    if all_equal9:
        N9 = next(iter(norm_groups9.keys()))
        log(f"  Common N = {N9}")

    # Task 2b: full Gram, classify by m, judge
    log(f"\n  -- Task 2b: full {len(nonzero9)}x{len(nonzero9)} Gram, classify by m, "
        f"judge g ?= N*(1/3)^m --")
    layers9, anomalies9, gval9 = classify_and_judge(nonzero9, Q9, norms9, "Task2/9-step")
    total9 = sum(len(layers9[m]) for m in (0, 1, 2))
    expected_pairs9 = len(nonzero9) * (len(nonzero9) - 1) // 2
    log(f"\n  Total pairs classified: {total9} (expected C({len(nonzero9)},2)={expected_pairs9})")

    hits9, pairs9 = report_layers(layers9, gval9, "Task2/9-step")

    # Task 2c: any g outside {N, N/3, N/9}? (only meaningful if norms all equal
    # to a single N; if not, report per-path-N allowed set instead)
    log(f"\n  -- Task 2c: out-of-set g values (outside {{N, N/3, N/9}}) --")
    if all_equal9:
        allowed = {N9: 0, Fraction(N9, 3): 1, Fraction(N9, 9): 2}
        allowed_vals = set(allowed.keys())
        out_of_set = []
        for m in (0, 1, 2):
            for (w, wp, g, hit, Nw, Nwp) in layers9[m]:
                if Fraction(g) not in allowed_vals:
                    out_of_set.append((w, wp, m, g))
        log(f"    Out-of-set pairs (g not in {{{N9}, {Fraction(N9,3)}, {Fraction(N9,9)}}}): "
            f"{len(out_of_set)}")
        for w, wp, m, g in out_of_set[:50]:
            log(f"      {seq_str(w)} - {seq_str(wp)}: m={m}, g={g}  "
                f"(first_w={w[0]} last_w={w[-1]} first_w'={wp[0]} last_w'={wp[-1]})")
        if len(out_of_set) > 50:
            log(f"      ... (+{len(out_of_set)-50} more, truncated in console; "
                f"see anomalies list below for full detail)")
    else:
        log(f"    Norms not all equal -- reporting per-m g-value sets already "
            f"shown in Task 2b distribution above (each path judged against "
            f"its own N).")
        out_of_set = []

    if anomalies9:
        log(f"\n  [Task 2] {len(anomalies9)} anomalous pairs (full list):")
        for (w, wp, m, g, Nw, Nwp, pred_w, pred_wp) in anomalies9:
            log(f"    {seq_str(w)} - {seq_str(wp)}: m={m}, g={g}, N_w={Nw}, N_w'={Nwp}, "
                f"pred(N_w)={pred_w}, pred(N_w')={pred_wp}  "
                f"[first_w={w[0]},last_w={w[-1]} | first_w'={wp[0]},last_w'={wp[-1]}]")
    else:
        log(f"\n  [Task 2] NO anomalies -- all {total9} pairs match endpoint law exactly.")

    # =========================================================================
    # TASK 3: verdict
    # =========================================================================
    log("\n" + "=" * 78)
    log("[Task 3] VERDICT")
    log("=" * 78)

    miss9 = total9 - hits9
    miss_rate9 = miss9 / total9 if total9 else 0.0

    if miss9 == 0:
        verdict = "CONFIRMED"
    elif hits9 / total9 >= 0.9:
        verdict = "PARTIAL"
    else:
        verdict = "REFUTED"

    log(f"\n  9-step endpoint law: {hits9}/{total9} pairs match "
        f"(miss rate {miss_rate9:.4%}).")
    log(f"  VERDICT: {verdict}")

    if verdict != "CONFIRMED":
        # Candidate alternative grouping variables, suggested ONLY from the
        # actual observed g-value distribution / anomaly structure (not
        # invented ahead of data).
        log(f"\n  Breaking-pattern structural characterization (from anomalies "
            f"list above): inspect first/last letter identity pattern and "
            f"m-value of anomalous pairs printed above for candidate "
            f"alternative grouping variables (e.g. interior-letter multiset "
            f"overlap, second/second-to-last letters, cyclic vs acyclic "
            f"letter sequences) -- reported empirically, not asserted.")

    log("\n" + "=" * 78)
    log("[Summary]")
    log("=" * 78)
    log(f"\n  Task 1 (6-step recall): 30/30 nonzero paths confirmed, "
        f"435/435 pairs classified, {hits6}/{pairs6} match endpoint law "
        f"(N=18 assumed: {all_equal6}).")
    log(f"  Task 2 (9-step blind):  174-count verified: {n9_check} "
        f"({len(nonzero9)} actual); norms all equal: {all_equal9}; "
        f"{hits9}/{total9} pairs match endpoint law.")
    log(f"  Task 3 verdict: {verdict}")

    conclusion = (
        f"CONCLUSION: nonzero6=30_check:{len(nonzero6)==30} | "
        f"task1_hits:{hits6}/{pairs6} | "
        f"nonzero9=174_check:{n9_check}({len(nonzero9)}) | "
        f"norms9_all_equal:{all_equal9} | "
        f"task2_hits:{hits9}/{total9} | "
        f"out_of_set_count:{len(out_of_set)} | "
        f"VERDICT:{verdict}"
    )
    log(f"\n{conclusion}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    _finish(
        nonzero6=len(nonzero6),
        hits6=hits6, pairs6=pairs6,
        all_equal6=all_equal6,
        nonzero9=len(nonzero9),
        n9_check=n9_check,
        all_equal9=all_equal9,
        hits9=hits9, total9=total9,
        verdict=verdict,
    )


def _finish(**kw):
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
        print(f"\n[results written to {OUT_PATH}]")
    except Exception as e:
        print(f"WARNING: failed to write results file: {e}", file=sys.stderr)

    print("\n--- 3-line summary ---")
    print(f"1) 6-step recall: {kw.get('nonzero6')} nonzero paths, "
          f"{kw.get('hits6')}/{kw.get('pairs6')} pairs match endpoint law "
          f"(norms all equal: {kw.get('all_equal6')}).")
    print(f"2) 9-step blind test: 174-count verified: {kw.get('n9_check')} "
          f"({kw.get('nonzero9')} actual); norms all equal: {kw.get('all_equal9')}; "
          f"{kw.get('hits9')}/{kw.get('total9')} pairs match endpoint law.")
    print(f"3) VERDICT: {kw.get('verdict')}")
    print(f"\n[results file: {OUT_PATH}]")


if __name__ == "__main__":
    main()
