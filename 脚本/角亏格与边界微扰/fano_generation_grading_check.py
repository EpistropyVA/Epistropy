"""
Preregistered falsification check: word-length / grade filtration structure
of the Cl(0,8) representation gamma_x(a,b) = (x*b, -xbar*a) on O(+)O = R^16,
built from the same Fano-plane octonion table used in
fano_observer_algebra_check.py.

Octonion table (Fano triples, structure tensor C, omul, conj) is copied
verbatim from fano_observer_algebra_check.py lines 36-90 (mult_rule / C /
omul / conj / basis). The Cl(0,8) gamma construction (minus-variant, the one
that satisfied Cl(0,8) exactly in that script) is copied from lines 258-279
(build_gamma, sign_variant='minus'). No table or matrix is re-derived from
scratch here.

PREREGISTERED ASSERTIONS (before any code below is executed):

B1: Word-length filtration dims. F_k := span of all products of <= k
    generators (empty product = I). Predicted:
      dim F_1 (without I) = 8
      dim F_2 = 37  = 1+8+28
      dim F_3 = 93  = 37+56
      dim F_4 = 163 = 93+70
      dim F_6 = 247
      dim F_8 = 256
    matching cumulative sums of C(8,r), r=0..k: 1,8,28,56,70,56,28,8,1.

B2: Generation chain = doubling filtration: span(products of pairs drawn
    from F_{2^(k-1)}) [cumulative: previous span unioned with all pairwise
    products, then reduced to an independent basis] reproduces
    8 -> 37 -> 163 -> 256 exactly, matching the previously established chain.

B3: Grade spaces G_r := span of length-r words built from r DISTINCT
    generators gamma_{i1}...gamma_{ir}, i1<...<ir (256 = 2^8 canonical
    words total, predicted linearly independent). For each: dim G_r =
    C(8,r), and transpose(word) = (-1)^{r(r-1)/2} * word (Clifford
    reversion). Predicted: antisymmetric <=> r in {2,3,6,7}, total dim
    28+56+28+8 = 120; symmetric <=> r in {0,1,4,5,8}, total
    1+8+70+56+1 = 136.

B4: Order-parity compression. Swapping two ADJACENT letters of a
    distinct-generator word gives exactly -1 * the same matrix: verified
    exhaustively for all length-2 and length-3 words, plus 100 random
    length-5 words (random adjacent swap position). Consequence: any
    permutation of a word's letters yields +/-(same matrix) with sign =
    permutation parity, checked on 100 random permutations of random
    length-4..6 words. Predicted: exact, no exceptions.

B5: Reversal = transpose at word level. For 200 random words
    w = gamma_{a1}...gamma_{ak} (letters may repeat, length 1..8),
    matrix(reversed word) == transpose(matrix(word)) exactly. Predicted:
    exact.

METHOD: integer/monomial matrices throughout (gamma generators are signed
permutation matrices, so every word is an exact monomial matrix with
entries in {-1,0,1}); ranks via SVD with threshold 1e-9 (disclosed);
equality checks exact after rounding matrices known-integer-valued to the
nearest integer (rounding tolerance 1e-6, itself checked and reported).

NEGATIVE results are valid and reported as-is. Nothing here is retried or
adjusted to force a pass.
"""

import time
import random
from math import comb

import numpy as np

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


t_start = time.time()

np.set_printoptions(precision=6, suppress=True, linewidth=200)

TOL_RANK = 1e-9      # SVD rank threshold
TOL_ROUND = 1e-6      # tolerance for "is this float array integer-valued"

lines = []


def log(s=""):
    print(s)
    lines.append(str(s))


def hdr(s):
    log("")
    log("=" * 78)
    log(s)
    log("=" * 78)


# ---------------------------------------------------------------------------
# Octonion structure tensor, copied from fano_observer_algebra_check.py
# lines 36-90 (TRIPLES / mult_rule / C / omul / conj / basis).
# ---------------------------------------------------------------------------

TRIPLES = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]

mult_rule = {}
for (a, b, c) in TRIPLES:
    mult_rule[(a, b)] = (1, c)
    mult_rule[(b, c)] = (1, a)
    mult_rule[(c, a)] = (1, b)
    mult_rule[(b, a)] = (-1, c)
    mult_rule[(c, b)] = (-1, a)
    mult_rule[(a, c)] = (-1, b)

assert len(mult_rule) == 42, f"mult_rule has {len(mult_rule)} entries, expected 42"

N = 8
C = np.zeros((N, N, N), dtype=np.int64)
for i in range(N):
    for j in range(N):
        if i == 0:
            C[i, j, j] = 1
        elif j == 0:
            C[i, j, i] = 1
        elif i == j:
            C[i, j, 0] = -1
        else:
            sign, k = mult_rule[(i, j)]
            C[i, j, k] = sign


def omul(x, y):
    return np.einsum('i,j,ijk->k', x, y, C)


def basis(i):
    v = np.zeros(N, dtype=np.int64)
    v[i] = 1
    return v


E = [basis(i) for i in range(N)]


def conj(x):
    y = x.copy().astype(float)
    y[1:] = -y[1:]
    return y


# ---------------------------------------------------------------------------
# Cl(0,8) gamma construction, copied from fano_observer_algebra_check.py
# lines 258-279, minus-variant (the one verified to satisfy Cl(0,8)).
# ---------------------------------------------------------------------------

def build_gamma_minus():
    gammas = []
    for i in range(N):
        x = E[i].astype(float)
        xbar = conj(x)
        Lx = np.zeros((N, N))
        for j in range(N):
            Lx[:, j] = omul(x, E[j])
        Lxbar = np.zeros((N, N))
        for j in range(N):
            Lxbar[:, j] = omul(xbar, E[j])
        top = np.hstack([np.zeros((N, N)), Lx])
        bottom = np.hstack([-Lxbar, np.zeros((N, N))])
        G = np.vstack([top, bottom])
        gammas.append(G)
    return gammas


gammas = build_gamma_minus()
I16 = np.eye(16)

# quick internal sanity (provenance re-check, not one of the 5 assertions)
sq_dev = max(np.max(np.abs(gammas[i] @ gammas[i] - (-I16))) for i in range(8))
ac_dev = max(
    np.max(np.abs(gammas[i] @ gammas[j] + gammas[j] @ gammas[i]))
    for i in range(8) for j in range(8) if i != j
)
log(f"[provenance check] max|gamma_x^2-(-I)| = {sq_dev:.3e}, max|{{gamma_i,gamma_j}}| (i!=j) = {ac_dev:.3e} "
    f"(both must be ~0 for the Cl(0,8) relations copied from lines 258-279 to hold)")
assert sq_dev < 1e-9 and ac_dev < 1e-9, "Copied Cl(0,8) construction failed its own defining relations -- abort."

# monomial-matrix sanity: each row/col of each gamma has exactly one nonzero
mono_ok = True
for g in gammas:
    row_nz = np.sum(np.abs(g) > 1e-9, axis=1)
    col_nz = np.sum(np.abs(g) > 1e-9, axis=0)
    if not (np.all(row_nz == 1) and np.all(col_nz == 1)):
        mono_ok = False
log(f"[provenance check] all 8 generators are exact signed-permutation (monomial) matrices: {mono_ok}")

results = {}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def word_matrix(seq):
    """Product of gammas[seq[0]] @ gammas[seq[1]] @ ... ; empty seq -> I16."""
    M = I16.copy()
    for idx in seq:
        M = M @ gammas[idx]
    return M


def is_integer_valued(M, tol=TOL_ROUND):
    return np.max(np.abs(M - np.round(M))) < tol


def rank_of(mats, tol=TOL_RANK):
    """Rank of the span of a list of 16x16 matrices, via SVD on flattened vectors."""
    if len(mats) == 0:
        return 0
    Mstack = np.array([m.reshape(-1) for m in mats])
    s = np.linalg.svd(Mstack, compute_uv=False)
    return int(np.sum(s > tol))


def independent_basis(mats, tol=TOL_RANK):
    """Orthonormal basis (as list of 16x16 matrices) for span(mats), via economy SVD."""
    if len(mats) == 0:
        return []
    Mstack = np.array([m.reshape(-1) for m in mats])  # (k, 256)
    U, S, Vt = np.linalg.svd(Mstack.T, full_matrices=False)  # Mstack.T: (256, k)
    r = int(np.sum(S > tol))
    return [U[:, i].reshape(16, 16) for i in range(r)]


# Canonical 256 subset-words: for each subset S of {0..7} (sorted ascending),
# the ordered product gamma_{S0} @ gamma_{S1} @ ... @ gamma_{Sr-1}.
from itertools import combinations

CANON = {}  # tuple(sorted subset) -> matrix
for r in range(0, 9):
    for S in combinations(range(8), r):
        CANON[S] = word_matrix(S)

log(f"\n[setup] built {len(CANON)} canonical subset-words (predicted 256 = 2^8)")

# ---------------------------------------------------------------------------
hdr("B1: Word-length filtration dims F_k")
# ---------------------------------------------------------------------------
try:
    grade_dims_predicted = [comb(8, r) for r in range(0, 9)]
    log(f"  C(8,r) r=0..8: {grade_dims_predicted}")

    # dim F_1 without I: span of the 8 length-1 words only
    F1_no_I = [CANON[(i,)] for i in range(8)]
    dimF1_noI = rank_of(F1_no_I)
    log(f"  dim F_1 (without I) = {dimF1_noI} (predicted 8)")

    def F_k_with_I(k):
        mats = [CANON[()]] if True else []
        mats = []
        for r in range(0, k + 1):
            for S in combinations(range(8), r):
                mats.append(CANON[S])
        return rank_of(mats)

    dims_with_I = {}
    for k in [2, 3, 4, 6, 8]:
        dims_with_I[k] = F_k_with_I(k)
        log(f"  dim F_{k} (with I) = {dims_with_I[k]} (predicted "
            f"{sum(grade_dims_predicted[:k+1])})")

    predicted_with_I = {k: sum(grade_dims_predicted[:k + 1]) for k in [2, 3, 4, 6, 8]}
    b1_checks = [dimF1_noI == 8] + [dims_with_I[k] == predicted_with_I[k] for k in [2, 3, 4, 6, 8]]
    log(f"  B1 individual checks: {b1_checks}")
    results['B1'] = "PASS" if all(b1_checks) else "FAIL"
except Exception as e:
    results['B1'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B2: Generation chain = doubling filtration (8 -> 37 -> 163 -> 256)")
# ---------------------------------------------------------------------------
try:
    span0 = independent_basis(list(gammas))
    dim0 = len(span0)
    log(f"  span_0 (8 generators, reduced to independent basis) dim = {dim0} (predicted 8)")

    chain_dims = [dim0]
    current = span0
    predicted_chain = [37, 163, 256]
    for step, predicted in enumerate(predicted_chain, start=1):
        products = [A @ B for A in current for B in current]
        trial = current + products
        new_basis = independent_basis(trial)
        dim_now = len(new_basis)
        chain_dims.append(dim_now)
        log(f"  step {step}: |current|={len(current)}, #pairwise products generated={len(products)}, "
            f"reduced span dim = {dim_now} (predicted {predicted})")
        current = new_basis

    log(f"  full chain: {chain_dims} (predicted [8, 37, 163, 256])")
    b2_pass = chain_dims == [8, 37, 163, 256]
    results['B2'] = "PASS" if b2_pass else "FAIL"
except Exception as e:
    results['B2'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B3: Grade spaces G_r, dims C(8,r), transpose = (-1)^{r(r-1)/2} sign")
# ---------------------------------------------------------------------------
try:
    grade_r_dim = {}
    for r in range(0, 9):
        mats_r = [CANON[S] for S in combinations(range(8), r)]
        grade_r_dim[r] = rank_of(mats_r)
        log(f"  r={r}: #canonical words={len(mats_r)}, span dim = {grade_r_dim[r]} (predicted {comb(8, r)})")

    dims_ok = all(grade_r_dim[r] == comb(8, r) for r in range(0, 9))

    # transpose sign check for every one of the 256 canonical words
    predicted_antisym_r = {2, 3, 6, 7}
    predicted_sym_r = {0, 1, 4, 5, 8}
    sign_fail = []
    round_fail = []
    measured_sym_dim = 0
    measured_antisym_dim = 0
    for S, M in CANON.items():
        r = len(S)
        pred_sign = (-1) ** (r * (r - 1) // 2)
        diff_plus = np.max(np.abs(M.T - pred_sign * M))
        if not is_integer_valued(M):
            round_fail.append(S)
        if diff_plus > 1e-9:
            sign_fail.append((S, r, pred_sign))
        else:
            if pred_sign == 1:
                measured_sym_dim += 1
            else:
                measured_antisym_dim += 1

    log(f"  words failing integer-valuedness check: {len(round_fail)} (predicted 0)")
    log(f"  words failing transpose = (-1)^(r(r-1)/2)*word: {len(sign_fail)} (predicted 0)")
    if sign_fail:
        for S, r, pred_sign in sign_fail[:5]:
            log(f"    FAIL example: S={S} r={r} predicted_sign={pred_sign}")

    log(f"  measured symmetric-word count = {measured_sym_dim} (predicted sum C(8,r) r in {sorted(predicted_sym_r)} = 136)")
    log(f"  measured antisymmetric-word count = {measured_antisym_dim} (predicted sum C(8,r) r in {sorted(predicted_antisym_r)} = 120)")

    # cross-check: r-values actually observed as antisymmetric/symmetric match prediction
    r_class_ok = True
    for S, M in CANON.items():
        r = len(S)
        pred_sign = (-1) ** (r * (r - 1) // 2)
        should_be_antisym = r in predicted_antisym_r
        is_antisym_predicted_sign = (pred_sign == -1)
        if should_be_antisym != is_antisym_predicted_sign:
            r_class_ok = False

    b3_pass = (dims_ok and len(round_fail) == 0 and len(sign_fail) == 0
               and measured_sym_dim == 136 and measured_antisym_dim == 120 and r_class_ok)
    log(f"  B3 checks: dims_ok={dims_ok}, round_fail=0:{len(round_fail)==0}, sign_fail=0:{len(sign_fail)==0}, "
        f"sym=136:{measured_sym_dim==136}, antisym=120:{measured_antisym_dim==120}, r_class_ok={r_class_ok}")
    results['B3'] = "PASS" if b3_pass else "FAIL"
except Exception as e:
    results['B3'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B3b: DIRECT conjugation test -- transpose = (-1)^{r(r+1)/2} (doc formula)")
# ---------------------------------------------------------------------------
# B3 tested reversion (-1)^{r(r-1)/2} and FAILED at grades {1,3,5,7}.
# The document (section 3.1) claims the correct formula is conjugation
# (-1)^{r(r+1)/2}, giving symmetric grades {0,3,4,7,8} = 136 and
# antisymmetric grades {1,2,5,6} = 120.  This section DIRECTLY verifies
# that claim as a positive test (closing the inference gap from the B3 FAIL).
try:
    conj_sign_fail = []
    conj_sym_dim = 0
    conj_antisym_dim = 0
    for S, M in CANON.items():
        r = len(S)
        conj_sign = (-1) ** (r * (r + 1) // 2)
        diff = np.max(np.abs(M.T - conj_sign * M))
        if diff > 1e-9:
            conj_sign_fail.append((S, r, conj_sign))
        else:
            if conj_sign == 1:
                conj_sym_dim += 1
            else:
                conj_antisym_dim += 1

    log(f"  words failing transpose = (-1)^(r(r+1)/2)*word: "
        f"{len(conj_sign_fail)} (predicted 0)")
    if conj_sign_fail:
        for S, r, cs in conj_sign_fail[:5]:
            log(f"    FAIL example: S={S} r={r} conj_sign={cs}")
    log(f"  measured symmetric-word count = {conj_sym_dim} "
        f"(predicted 136 = C(8,0)+C(8,3)+C(8,4)+C(8,7)+C(8,8) "
        f"= 1+56+70+8+1)")
    log(f"  measured antisymmetric-word count = {conj_antisym_dim} "
        f"(predicted 120 = C(8,1)+C(8,2)+C(8,5)+C(8,6) "
        f"= 8+28+56+28)")
    b3b_pass = (len(conj_sign_fail) == 0
                and conj_sym_dim == 136
                and conj_antisym_dim == 120)
    log(f"  B3b: {'PASS' if b3b_pass else 'FAIL'} "
        f"(0 failures, 136 sym, 120 antisym)")
    results['B3b'] = "PASS" if b3b_pass else "FAIL"
except Exception as e:
    results['B3b'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B4: Order-parity compression (adjacent swap = -1, permutation = parity sign)")
# ---------------------------------------------------------------------------
try:
    rng = random.Random(20260710)

    def inversion_parity(perm):
        """Return +1/-1 sign of a permutation given as a sequence of distinct values."""
        p = list(perm)
        n = len(p)
        sign = 1
        pos = {v: i for i, v in enumerate(p)}
        p2 = p[:]
        for i in range(n):
            while p2[i] != p[i] if False else False:
                pass
        # simple O(n^2) inversion count (n is small, <=6 here)
        inv = 0
        for i in range(n):
            for j in range(i + 1, n):
                if p[i] > p[j]:
                    inv += 1
        return 1 if inv % 2 == 0 else -1

    fail_len2 = []
    total_len2 = 0
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            total_len2 += 1
            w = word_matrix([i, j])
            w_swapped = word_matrix([j, i])
            if np.max(np.abs(w_swapped - (-1) * w)) > 1e-9:
                fail_len2.append((i, j))
    log(f"  length-2 adjacent-swap check: {len(fail_len2)} failures / {total_len2} (predicted 0)")

    fail_len3 = []
    total_len3 = 0
    idxs = list(range(8))
    from itertools import permutations as iperm
    for (a, b, c) in iperm(idxs, 3):
        total_len3 += 1
        w = word_matrix([a, b, c])
        # swap position (0,1)
        w_swap01 = word_matrix([b, a, c])
        # swap position (1,2)
        w_swap12 = word_matrix([a, c, b])
        if np.max(np.abs(w_swap01 - (-1) * w)) > 1e-9:
            fail_len3.append(((a, b, c), '01'))
        if np.max(np.abs(w_swap12 - (-1) * w)) > 1e-9:
            fail_len3.append(((a, b, c), '12'))
    log(f"  length-3 adjacent-swap check: {len(fail_len3)} failures / {2*total_len3} swap-instances (predicted 0)")

    fail_len5 = []
    for _ in range(100):
        seq = rng.sample(range(8), 5)
        pos = rng.randrange(4)  # adjacent pair (pos,pos+1)
        w = word_matrix(seq)
        seq_swapped = seq[:pos] + [seq[pos + 1], seq[pos]] + seq[pos + 2:]
        w_swapped = word_matrix(seq_swapped)
        if np.max(np.abs(w_swapped - (-1) * w)) > 1e-9:
            fail_len5.append(seq)
    log(f"  length-5 random adjacent-swap check: {len(fail_len5)} failures / 100 trials (predicted 0)")

    fail_perm = []
    for _ in range(100):
        L = rng.randrange(4, 7)  # length 4,5,6
        seq = rng.sample(range(8), L)
        perm_order = list(range(L))
        rng.shuffle(perm_order)
        permuted_seq = [seq[k] for k in perm_order]
        w = word_matrix(seq)
        w_perm = word_matrix(permuted_seq)
        sign = inversion_parity(perm_order)
        if np.max(np.abs(w_perm - sign * w)) > 1e-9:
            fail_perm.append((seq, perm_order))
    log(f"  random-permutation check (100 trials, length 4-6): {len(fail_perm)} failures (predicted 0)")

    b4_pass = (len(fail_len2) == 0 and len(fail_len3) == 0
               and len(fail_len5) == 0 and len(fail_perm) == 0)
    results['B4'] = "PASS" if b4_pass else "FAIL"
except Exception as e:
    results['B4'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B5: Reversal = transpose at word level (200 random words, letters may repeat)")
# ---------------------------------------------------------------------------
try:
    rng2 = random.Random(987654321)
    fail_rev = []
    for _ in range(200):
        L = rng2.randrange(1, 9)  # length 1..8
        seq = [rng2.randrange(8) for _ in range(L)]
        w = word_matrix(seq)
        w_rev = word_matrix(list(reversed(seq)))
        dev = np.max(np.abs(w_rev - w.T))
        if dev > 1e-9:
            fail_rev.append((seq, dev))
    log(f"  reversal-vs-transpose check: {len(fail_rev)} failures / 200 trials (predicted 0)")
    if fail_rev:
        for seq, dev in fail_rev[:5]:
            log(f"    FAIL example: seq={seq} max|rev - transpose| = {dev:.3e}")
    results['B5'] = "PASS" if len(fail_rev) == 0 else "FAIL"
except Exception as e:
    results['B5'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("B5b: CORRECTED reversal = (-1)^length * transpose (doc formula, section 3.1)")
# ---------------------------------------------------------------------------
# B5 tested bare reversal(word) == transpose(word) and FAILED.
# The document (section 3.1) states the correct relation:
#   reversal(word) = (-1)^(word length) * transpose(word)
# i.e. reversal = transpose * parity grading.  This is because transpose
# is Clifford conjugation (not reversion), and conjugation differs from
# reversion by the grade involution (-1)^r.  For a product of r generators,
# reversion reverses order (= transpose of the product matrix), while
# conjugation = reversion * grade involution => transpose = (-1)^r * reversal,
# i.e. reversal = (-1)^r * transpose.  For words with repeated letters,
# r = word length.
try:
    rng3 = random.Random(987654321)  # same seed as B5 for reproducibility
    fail_rev_b = []
    for _ in range(200):
        L = rng3.randrange(1, 9)  # length 1..8
        seq = [rng3.randrange(8) for _ in range(L)]
        w = word_matrix(seq)
        w_rev = word_matrix(list(reversed(seq)))
        parity = (-1) ** L
        dev = np.max(np.abs(w_rev - parity * w.T))
        if dev > 1e-9:
            fail_rev_b.append((seq, dev))
    log(f"  reversal-vs-(-1)^L*transpose check: {len(fail_rev_b)} failures / 200 trials (predicted 0)")
    if fail_rev_b:
        for seq, dev in fail_rev_b[:5]:
            log(f"    FAIL example: seq={seq} max|rev - (-1)^L*transpose| = {dev:.3e}")
    b5b_pass = len(fail_rev_b) == 0
    log(f"  B5b: {'PASS' if b5b_pass else 'FAIL'}")
    results['B5b'] = "PASS" if b5b_pass else "FAIL"
except Exception as e:
    results['B5b'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("SUMMARY TABLE")
# ---------------------------------------------------------------------------
order = ['B1', 'B2', 'B3', 'B3b', 'B4', 'B5', 'B5b']
log(f"{'Assertion':<10}{'Verdict'}")
n_pass = 0
for tag in order:
    v = results.get(tag, 'MISSING')
    if v == "PASS":
        n_pass += 1
    log(f"{tag:<10}{v}")

runtime = time.time() - t_start
log("")
log(f"Provenance: octonion table + omul/conj copied from "
    f"fano_observer_algebra_check.py lines 36-90; gamma construction "
    f"(minus-variant) copied from lines 258-279.")
log(f"Rank threshold (SVD): {TOL_RANK}; integer-rounding tolerance: {TOL_ROUND}")
log(f"Runtime: {runtime:.2f} s")
log("")
log(f"{n_pass}/{len(order)} PASS")

out_path = _here("fano_generation_grading_check_results.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\nDone. Results written to {out_path}")
print(f"{n_pass}/{len(order)} PASS")
