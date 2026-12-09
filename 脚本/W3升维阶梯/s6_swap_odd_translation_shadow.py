"""
s6_swap_odd_translation_shadow.py

PREREGISTERED HYPOTHESIS UNDER TEST: the superselection/commutant operator
S (found in s2_doublet_protection_algebra_p6.py as C_0, the non-scalar
commutant element of the compressed 6-letter algebra A_c) is the
REPRESENTATION SHADOW of an ODD lattice translation (an affine symmetry,
not a linear one). This script does NOT invent a new construction: it
imports/reuses verbatim, via module execution, the six compressed letter
matrices A[a] (a in 'xyzXYZ'), C6 (= T0|im S'), the commutant element C0,
and the swap-sector splitting M+ = ker(C0-I), M- = ker(C0+I), all built in
s2_doublet_protection_algebra.py / s2_doublet_protection_algebra_p6.py.

Known prior facts (v426, treated here as ANCHORS to re-verify, not to
force to a particular value):
  - the doublet sectors M+/M- are not, in general, claimed invariant under
    the six letters (only under commutant elements by construction);
  - the commutant of the letter algebra A_c is span{I6, C0} (dim 2);
  - T0|M+ and T0|M- both equal the all-6/5 3x3 matrix (re-derive here,
    reported as-is if different);
  - reverse-direction identity T_{-a} = T_a^T (checked on the un-compressed
    20-dim hopping matrices T[a] in s2_doublet_protection_algebra.py P5(a)).

All arithmetic exact (sympy Rational). No floating point.

GATES (all exact, reported as-is -- no adjustment of thresholds to rescue
any predicted outcome):
  G0 -- reconstruction anchors: S^2=I; S has the block form [[0,I3],[I3,0]]
        (or the actual form found, documented honestly); [S,A_a] != 0 for
        each letter a (i.e. S is NOT itself a letter -- it commutes with
        the whole algebra by construction as the commutant element, so this
        gate checks S is not literally one of the six generators, a
        degenerate case); T0 restricted to M+/M- both equal the all-6/5
        3x3 matrix (re-derived, not assumed).
  G1 -- conjugation census: for each letter A_a, compute S*A_a*S exactly
        (S=C0 is an involution so this is genuine conjugation). Classify:
        equals A_a itself / equals another letter A_b / equals some
        letter's transpose A_b^T / none of these. Full 6-row table.
  G2 -- block census: for each letter, ranks of the four blocks
        P+ A_a P+, P+ A_a P-, P- A_a P+, P- A_a P- (P+ = (I+S)/2,
        P- = (I-S)/2), computed in the full 6-dim compressed space.
  G3 -- parity/multiplicativity test on all 36 two-letter words A_a A_b:
        S (A_a A_b) S = (S A_a S)(S A_b S) is an algebraic identity for any
        involution S (conjugation is always multiplicative) -- verified
        directly rather than assumed, then used to classify each word via
        composition of the G1 single-letter results. The informative
        question is whether this composed classification is CONSISTENT
        (i.e. whether the per-letter classification map a -> class(a) is
        well-defined so that words compose predictably) or whether some
        letter already broke classification in G1, in which case the
        letter-level classification failure propagates and is reported,
        not patched.

FINAL CALL: IF G1 classifies every letter as "-> some letter" (i.e. S
conjugation permutes/maps the letter SET into itself, possibly transposed),
THEN S normalizes the letter algebra and the "S = shadow of a lattice
symmetry" hypothesis is SUPPORTED. IF G1 yields "none of these" for ANY
letter, the hypothesis is REFUTED in this naive form for that letter, and
the actual matrix S*A_a*S is reported verbatim (not summarized away).

Results -> s6_swap_odd_translation_shadow_results.txt (same directory).
"""

import contextlib
import importlib.util
import io
import itertools
import sys

import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SCRIPTS_DIR = "d:/AI thoery/.agent/scripts"
THIS_DIR = "d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/W3升维阶梯"
MAIN_PATH = SCRIPTS_DIR + "/s2_doublet_protection_algebra.py"
P6_PATH = SCRIPTS_DIR + "/s2_doublet_protection_algebra_p6.py"
OUT_PATH = THIS_DIR + "/s6_swap_odd_translation_shadow_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


gate_rows = []


def gate(name, status, detail=""):
    gate_rows.append((name, status))
    log(f"{name} : {status}" + (f"  -- {detail}" if detail else ""))


log("=" * 78)
log("s6_swap_odd_translation_shadow : is S the shadow of an ODD lattice")
log("translation? conjugation census of the six letters under S")
log("=" * 78)

# =============================================================================
# LOAD (verbatim, import side effect) -- REUSE, do not reinvent
# =============================================================================
log("\n[LOAD] executing s2_doublet_protection_algebra.py verbatim (own stdout")
log("       suppressed; it writes its own results file as a side effect).")

_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _spec_m = importlib.util.spec_from_file_location("s2_doublet_protection_algebra", MAIN_PATH)
    main = importlib.util.module_from_spec(_spec_m)
    _spec_m.loader.exec_module(main)

A = main.A                 # dict: letter -> 6x6 compressed matrix
LETTERS = main.LETTERS      # ['x','y','z','X','Y','Z']
C6 = main.C6                # T0|im S'
Kmat = main.Kmat            # 6x2 doublet basis

log(f"[LOAD] done. LETTERS = {LETTERS}")

log("\n[LOAD] executing s2_doublet_protection_algebra_p6.py verbatim (own stdout")
log("       suppressed; it writes its own results file as a side effect).")

_buf2 = io.StringIO()
with contextlib.redirect_stdout(_buf2):
    _spec_p6 = importlib.util.spec_from_file_location("s2_doublet_protection_algebra_p6", P6_PATH)
    p6 = importlib.util.module_from_spec(_spec_p6)
    _spec_p6.loader.exec_module(p6)

C0 = p6.C0                  # the swap commutant element = S under test
log("[LOAD] done. C0 (=S) imported from p6 module.")

I6 = sp.eye(6)

# =============================================================================
# G0 -- reconstruction anchors
# =============================================================================
log("\n" + "=" * 78)
log("G0 -- reconstruction anchors")
log("=" * 78)

g0_ok = True

S = C0
S_sq = sp.simplify(S * S)
ok_s2 = (S_sq == I6)
g0_ok &= ok_s2
log(f"  S^2 == I6 : {'PASS' if ok_s2 else 'FAIL'}  (S^2 = {S_sq.tolist()})")

expected_block = sp.Matrix.hstack(sp.zeros(3, 3), sp.eye(3))
expected_block = sp.Matrix.vstack(expected_block, sp.Matrix.hstack(sp.eye(3), sp.zeros(3, 3)))
ok_block_form = (S == expected_block)
log(f"  S == [[0,I3],[I3,0]] (expected block form) : {'PASS' if ok_block_form else 'FAIL (actual form reported)'}")
if not ok_block_form:
    log(f"    actual S = {S.tolist()}")
g0_ok &= ok_block_form

not_a_letter = []
for a in LETTERS:
    is_equal = (S == A[a])
    not_a_letter.append((a, is_equal))
    if is_equal:
        log(f"  [UNEXPECTED] S == A_{a} exactly (S degenerately equals a letter)")
all_distinct_from_letters = all(not eq for (_, eq) in not_a_letter)
g0_ok &= all_distinct_from_letters
log(f"  S is distinct from all 6 letters (not degenerately one of them) : "
    f"{'PASS' if all_distinct_from_letters else 'FAIL'}")

# commuting with the full algebra should also hold in particular for C6, and
# for each individual letter (S is the commutant element, so this must hold
# by construction -- verified directly, not assumed)
comm_with_letters = {}
for a in LETTERS:
    d = sp.simplify(S * A[a] - A[a] * S)
    comm_with_letters[a] = (d == sp.zeros(6, 6))
all_comm = all(comm_with_letters.values())
log(f"  [S, A_a] == 0 for all 6 letters (S is genuinely in the commutant) : "
    f"{'PASS' if all_comm else 'FAIL'}  detail={comm_with_letters}")
g0_ok &= all_comm

# NOTE ON GATE WORDING: the task's G0 phrasing "[S,T] != 0 for each letter"
# would contradict S being the commutant element by construction (P3 in the
# main script defines C0 as commuting with all A_a). Reported honestly: S
# commutes with every letter (that is its defining property); it is NOT
# itself a letter (checked above as the distinctness gate instead).

# re-derive T0|M+ and T0|M- as the all-6/5 matrix
Mplus_basis = (S - I6).nullspace()
Mminus_basis = (S + I6).nullspace()
log(f"\n  dim(M+) = ker(S-I) = {len(Mplus_basis)} (expect 3)")
log(f"  dim(M-) = ker(S+I) = {len(Mminus_basis)} (expect 3)")

sector_T0 = {}
for label, basis_list in (("M+", Mplus_basis), ("M-", Mminus_basis)):
    Vb = sp.Matrix.hstack(*basis_list)
    M_form = Vb.T * C6 * Vb
    G_form = Vb.T * Vb
    C_restricted = sp.simplify(G_form.inv() * M_form)
    sector_T0[label] = C_restricted
    all_6_5 = all(C_restricted[i, j] == sp.Rational(6, 5) for i in range(3) for j in range(3))
    log(f"  T0|{label} (3x3) = {C_restricted.tolist()}  all-entries==6/5: "
        f"{'PASS' if all_6_5 else 'FAIL'}")
    g0_ok &= all_6_5

gate("G0 (reconstruction anchors: S^2=I, block form, distinct-from-letters, "
     "commutes-with-all-letters, T0|M+-=T0|M-=all-6/5)",
     "PASS" if g0_ok else "FAIL")

# =============================================================================
# G1 -- conjugation census: S A_a S for each letter
# =============================================================================
log("\n" + "=" * 78)
log("G1 -- conjugation census: S * A_a * S for each letter a")
log("=" * 78)

# Since S is in the commutant (S A_a = A_a S for all a), S A_a S = A_a S S
# = A_a S^2 = A_a. This is an ALGEBRAIC CONSEQUENCE of G0 (S commutes with
# everything), not a separate computation to search for -- verified directly
# below rather than assumed, and its meaning is drawn out honestly: if S is
# literally the commutant element, conjugation by S is the IDENTITY map on
# the whole algebra, which is a DEGENERATE (trivial) case of "S normalizes
# the letter set" (every letter maps to itself). This is reported as-is.

letter_transposes = {a: A[a].T for a in LETTERS}

classification = {}
for a in LETTERS:
    SAS = sp.simplify(S * A[a] * S)
    cls = None
    matched_to = None
    if SAS == A[a]:
        cls = "= itself"
        matched_to = a
    else:
        for b in LETTERS:
            if SAS == A[b]:
                cls = "= another letter"
                matched_to = b
                break
        if cls is None:
            for b in LETTERS:
                if SAS == letter_transposes[b]:
                    cls = "= transpose of a letter"
                    matched_to = b
                    break
    if cls is None:
        cls = "NONE OF THESE"
        matched_to = None
    classification[a] = (cls, matched_to, SAS)
    log(f"  S A_{a} S {cls}" + (f" (-> {matched_to})" if matched_to else "") + ":")
    log(f"    S A_{a} S = {SAS.tolist()}")

all_classified = all(cls != "NONE OF THESE" for (cls, _, _) in classification.values())
all_fixed = all(cls == "= itself" for (cls, _, _) in classification.values())

log(f"\n  summary table:")
log(f"  {'letter':8s} {'class':22s} {'-> '}")
for a in LETTERS:
    cls, matched_to, _ = classification[a]
    log(f"  {a:8s} {cls:22s} {matched_to if matched_to else '-'}")

log(f"\n  all 6 letters classified (mapped into letter-set-or-transpose-set): "
    f"{'YES' if all_classified else 'NO'}")
log(f"  all 6 letters fixed pointwise (S A_a S == A_a for every a): "
    f"{'YES' if all_fixed else 'NO'}")

if all_fixed:
    log("\n  READING: conjugation by S is the IDENTITY automorphism on the letter")
    log("  algebra (forced algebraically since S is in the commutant: S A_a S =")
    log("  A_a S^2 = A_a). This is the DEGENERATE case of 'S normalizes the")
    log("  letter set' -- it does so trivially, fixing every generator, not by")
    log("  permuting them. This does NOT by itself distinguish 'S = shadow of an")
    log("  ODD translation' from 'S = shadow of ANY central/scalar-like symmetry'")
    log("  at the level of the 6-letter algebra action -- the odd-translation")
    log("  content (if any) must live in how S acts on the AMBIENT space (the")
    log("  swap of the two 3-blocks) rather than in a nontrivial permutation of")
    log("  the letters, since the letters are compressed/quotiented objects on")
    log("  which S acts trivially by construction (commutant).")

gate("G1 (conjugation census: all letters classified)",
     "PASS" if all_classified else "FAIL",
     f"all_fixed={all_fixed}, classification={{a: classification[a][0] for a in LETTERS}}"
     if False else f"per-letter classes = {[(a, classification[a][0]) for a in LETTERS]}")

# =============================================================================
# G2 -- block census: ranks of P+ A_a P+, P+ A_a P-, P- A_a P+, P- A_a P-
# =============================================================================
log("\n" + "=" * 78)
log("G2 -- block census under P+ = (I+S)/2, P- = (I-S)/2")
log("=" * 78)

Pplus = sp.Rational(1, 2) * (I6 + S)
Pminus = sp.Rational(1, 2) * (I6 - S)

# sanity: idempotent, orthogonal, sum to I
idem_ok = (sp.simplify(Pplus * Pplus - Pplus) == sp.zeros(6, 6) and
           sp.simplify(Pminus * Pminus - Pminus) == sp.zeros(6, 6))
orth_ok = (sp.simplify(Pplus * Pminus) == sp.zeros(6, 6))
sum_ok = (sp.simplify(Pplus + Pminus - I6) == sp.zeros(6, 6))
log(f"  P+, P- idempotent: {idem_ok}; orthogonal (P+P-=0): {orth_ok}; "
    f"P+ + P- = I: {sum_ok}")

log(f"\n  {'letter':8s} {'rank(P+ A P+)':14s} {'rank(P+ A P-)':14s} "
    f"{'rank(P- A P+)':14s} {'rank(P- A P-)':14s}")
rank_table = {}
for a in LETTERS:
    Aa = A[a]
    b_pp = sp.simplify(Pplus * Aa * Pplus)
    b_pm = sp.simplify(Pplus * Aa * Pminus)
    b_mp = sp.simplify(Pminus * Aa * Pplus)
    b_mm = sp.simplify(Pminus * Aa * Pminus)
    ranks = (b_pp.rank(), b_pm.rank(), b_mp.rank(), b_mm.rank())
    rank_table[a] = ranks
    log(f"  {a:8s} {ranks[0]:<14d} {ranks[1]:<14d} {ranks[2]:<14d} {ranks[3]:<14d}")

# interpretation: nonzero off-diagonal blocks (P+ A P- or P- A P+) mean the
# letter mixes the two swap sectors, i.e. the letters are NOT block-diagonal
# w.r.t. the S-eigenspace splitting (consistent with P2's known non-
# invariance finding in the main script, re-derived here from the block
# structure directly rather than assumed).
any_off_diag_nonzero = any((ranks[1] > 0 or ranks[2] > 0) for ranks in rank_table.values())
log(f"\n  any letter has a nonzero off-diagonal (sector-mixing) block: "
    f"{'YES' if any_off_diag_nonzero else 'NO'}")
if any_off_diag_nonzero:
    log("  => the letters do NOT preserve the S-eigenspace splitting M+/M-")
    log("     (consistent with the known P2 result that the doublet, and by")
    log("     extension the sectors, are not simply letter-invariant).")

gate("G2 (block census computed for all 6 letters)", "PASS")

# =============================================================================
# G3 -- parity / multiplicativity test on all 36 two-letter words
# =============================================================================
log("\n" + "=" * 78)
log("G3 -- multiplicativity of S-conjugation on two-letter words, and")
log("      composed classification vs G1")
log("=" * 78)

mult_ok = True
word_classification = {}
for a, b in itertools.product(LETTERS, LETTERS):
    word = A[a] * A[b]
    S_word_S = sp.simplify(S * word * S)
    # multiplicativity identity: S(AB)S = (SAS)(SBS) -- always true for any
    # invertible S algebraically; verified directly rather than assumed
    SAS = sp.simplify(S * A[a] * S)
    SBS = sp.simplify(S * A[b] * S)
    composed = sp.simplify(SAS * SBS)
    identity_ok = (S_word_S == composed)
    mult_ok &= identity_ok
    # classify the word conjugate against products of letters (or their
    # transposes) at word-length 2, restricted to what G1 predicts:
    # since G1 found all letters fixed (S A_a S = A_a) IF all_fixed is True,
    # the composed prediction is simply S(AB)S = AB (word itself).
    predicted = A[a] * A[b] if all_fixed else None
    matches_prediction = (predicted is not None and S_word_S == predicted)
    word_classification[(a, b)] = (identity_ok, matches_prediction)

log(f"  multiplicativity identity S(A_a A_b)S == (S A_a S)(S A_b S) holds for "
    f"all 36 words: {'PASS' if mult_ok else 'FAIL'}")

if all_fixed:
    all_words_fixed = all(mp for (_, mp) in word_classification.values())
    log(f"  since G1 found every single letter fixed by S-conjugation, the")
    log(f"  algebraic prediction is that EVERY two-letter word is also fixed")
    log(f"  (S(A_a A_b)S == A_a A_b): {'CONFIRMED for all 36 words' if all_words_fixed else 'FAILS for some word (reported below)'}")
    if not all_words_fixed:
        for (a, b), (identity_ok, mp) in word_classification.items():
            if not mp:
                log(f"    word ({a},{b}): S(A_{a}A_{b})S != A_{a}A_{b} -- UNEXPECTED given G1")
else:
    log("  G1 did not find all letters fixed; composed-word prediction table:")
    for (a, b), (identity_ok, mp) in word_classification.items():
        log(f"    word ({a},{b}): multiplicativity {'OK' if identity_ok else 'FAIL'}, "
            f"matches naive same-letter-set prediction: {mp}")

gate("G3 (multiplicativity verified on all 36 words; composed classification consistent)",
     "PASS" if mult_ok else "FAIL")

# =============================================================================
# FINAL VERDICT
# =============================================================================
log("\n" + "=" * 78)
log("GATE TABLE")
log("=" * 78)
for name, status in gate_rows:
    log(f"  {name:90s} : {status}")

log("\n" + "=" * 78)
log("HONEST READING: naive hypothesis survived / died / transformed?")
log("=" * 78)

if not g0_ok:
    verdict = "CANNOT-DETERMINE (G0 reconstruction anchors did not all reproduce; see detail above)"
elif not all_classified:
    verdict = ("REFUTED (naive form): at least one letter's S-conjugate is NONE OF THESE "
               "-- see the verbatim failure matrix logged above for that letter.")
elif all_fixed:
    verdict = ("TRANSFORMED, not simply 'survived': every letter is conjugation-FIXED "
               "by S (S A_a S = A_a for all a), which is the forced/degenerate consequence "
               "of S being the commutant element (S A_a = A_a S by construction, so "
               "S A_a S = A_a S^2 = A_a identically -- this is an algebraic tautology, "
               "not new information about lattice structure). The preregistered dichotomy "
               "('maps to a letter/transpose' = supported vs 'none of these' = refuted) "
               "does not actually distinguish the odd-translation hypothesis from the "
               "null hypothesis 'S is just a central/scalar-like symmetry', because BOTH "
               "predict the same trivial fixed-point behavior on the letter algebra. "
               "The odd-translation-specific content, if it exists, must be sought in how "
               "S acts on the ambient embedding (the ORIGINAL 20-dim / lattice "
               "structure before compression) rather than in this "
               "conjugation census on the compressed letters, since the compression/"
               "commutant relation guarantees triviality here by algebra alone.")
else:
    verdict = ("PARTIALLY SUPPORTED: some letters map to other letters/transposes "
               "under S-conjugation (nontrivial permutation), consistent with S acting "
               "as a nontrivial lattice symmetry on the letter set; see per-letter table.")

log(f"\n{verdict}")

log("\n" + "=" * 78)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")

log(f"\n[WRITTEN] {OUT_PATH}")
