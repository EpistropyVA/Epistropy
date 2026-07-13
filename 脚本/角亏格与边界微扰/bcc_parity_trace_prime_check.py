"""
bcc_parity_trace_prime_check.py

Numerical falsification test: cross-parity trace prime-factor check on the
BCC word-operator family (T_i hopping matrices, six-letter alphabet
{x,y,z,X,Y,Z}, T_{-i} = T_i^T).

CLAIM UNDER TEST (intel_theory.md sec I.c, "素数=维度协边铸币·维度阶梯",
v414): "纯有理几何层应恒{2,3}-光滑,素数只能从无理/扩域侧进场——跨奇偶迹
素因子检查是该箍最后验证点(未做,小脚本)." I.e. all nonzero exact integer
invariants of this purely-rational hopping-matrix layer (trace of a word
operator, Gram/cross-trace between two same-length words, squared
Frobenius norm) should factor as +-2^a * 3^b only. A prime factor >=5
surfacing in an exact invariant would be a structural finding (evidence
that the boundary/expansion layer, not the flat bulk, is where primes
>=5 first enter) -- NOT an error, and must be reported as-is.

Construction reused WITHOUT modification from bcc_endpoint_law_full_alphabet.py,
which itself reuses bcc_diagonal_channel_composition.py -> bcc_image_method_test.py
(ref.build_T_matrices(), 20x20 face-adjacency blocks on the BC lattice).
T['x'],T['y'],T['z'] are exact 0/1 integer matrices; T['X']=T['x'].T etc.
(this equals T_{-i}=T_i^T per doc Sec 2.1 "平移对偶(L1)").

Computation (operational spec, full 6-letter alphabet, "adjacent repeat"
means same letter twice in a row -- the unique zero mechanism T_a^2=0,
doc Sec 2.2 (Z); bounce pairs i,-i are NOT adjacent-repeat and are NOT
skipped):
  words(L) = all length-L strings over {x,y,z,X,Y,Z} with no immediately
             repeated letter (skips the guaranteed-zero words).
  Q_w = T_{w1} @ T_{w2} @ ... @ T_{wL}   (exact int64; overflow-guarded)
  (a) trace(Q_w)                        for every nonzero word, L=1..8
  (c) ||Q_w||_F^2 = sum(Q_w * Q_w)       for every nonzero word, L=1..8
  (b) Tr(Q_w^T Q_w')                    for same-length word pairs:
        L=1..5: EXHAUSTIVE all pairs (a<=b, upper triangle incl diagonal)
        L=6,7,8: deterministic stride sample (see STRIDE_TARGET below;
                 exact stride printed to the results file) then exhaustive
                 pairs within the sampled subset.

Every nonzero integer value collected is factored into its prime
decomposition (sign stripped first). Prediction: the prime-factor set
across ALL of (a),(b),(c) and ALL L is subset of {2,3}. Report, split by
L odd vs L even (this is the operator alphabet's own even/odd-length
parity structure, doc Sec 2.2 normal form Q_w = 3^b * E^{L mod 2}):
  - the set of prime factors observed at each L
  - ANY prime >=5: exact word(s)/pair(s), value, full factorization,
    reported as-is (WANTED outcome, not suppressed).

Single script, single run, no delegation, no existing file modified.
"""

import importlib.util
import itertools
import os
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_parity_trace_prime_check_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


def flush_log():
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG_LINES) + "\n")


# ---------------------------------------------------------------------------
# Reuse verified T-matrix construction (no reinvention) -- identical import
# chain to bcc_endpoint_law_full_alphabet.py.
# ---------------------------------------------------------------------------
PREV = os.path.join(HERE, "bcc_diagonal_channel_composition.py")
_spec = importlib.util.spec_from_file_location("prev_dcc", PREV)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
_Td = prevmod.ref.build_T_matrices()

T = {}
T['x'] = np.array(prevmod.to_exact_int(_Td[(1, 0, 0)]).tolist(), dtype=np.int64)
T['y'] = np.array(prevmod.to_exact_int(_Td[(0, 1, 0)]).tolist(), dtype=np.int64)
T['z'] = np.array(prevmod.to_exact_int(_Td[(0, 0, 1)]).tolist(), dtype=np.int64)
T['X'] = T['x'].T.copy()
T['Y'] = T['y'].T.copy()
T['Z'] = T['z'].T.copy()
LET = "xyzXYZ"
n = T['x'].shape[0]

log("[setup] T-matrix construction reused verbatim from "
    "bcc_diagonal_channel_composition.py -> bcc_image_method_test.py "
    "(ref.build_T_matrices()); T[X]=T[x].T etc. (T_{-i}=T_i^T).")
log("[setup] block size n=%d, alphabet=%s" % (n, LET))
log("")


def repeat_free(w):
    """No immediately-repeated letter -- the unique T_a^2=0 zero mechanism
    (doc Sec 2.2 (Z)). Bounce pairs i,-i are allowed (not skipped)."""
    return all(w[i] != w[i + 1] for i in range(len(w) - 1))


def words(L):
    for tup in itertools.product(LET, repeat=L):
        w = "".join(tup)
        if repeat_free(w):
            yield w


# int64 overflow guard: numpy int64 max ~9.22e18. Given the normal-form
# theorem (doc Sec 2.2) entries scale as 3^b (b<=L/2<=4 for L<=8), values
# stay tiny; guard is defensive.
INT64_MAX = np.iinfo(np.int64).max


def matmul_guarded(A, B):
    """Matrix product with an explicit overflow check; falls back to
    Python-int object arrays if int64 range would be exceeded."""
    # cheap pre-check via float64 magnitude estimate
    prod = A.astype(np.float64) @ B.astype(np.float64)
    if np.max(np.abs(prod)) < INT64_MAX / 4096:  # generous safety margin
        return (A.astype(np.int64) @ B.astype(np.int64))
    # exact fallback: Python arbitrary-precision ints
    Ao = A.astype(object)
    Bo = B.astype(object)
    return Ao @ Bo


def Qmat(w):
    M = np.eye(n, dtype=np.int64)
    overflowed = False
    for ch in w:
        Mnew = matmul_guarded(M, T[ch])
        if Mnew.dtype == object:
            overflowed = True
        M = Mnew
    return M, overflowed


def factorize(k):
    """Prime factorization of a nonzero integer (sign stripped)."""
    k = abs(int(k))
    if k == 0:
        return {}
    factors = {}
    d = 2
    while d * d <= k:
        while k % d == 0:
            factors[d] = factors.get(d, 0) + 1
            k //= d
        d += 1 if d == 2 else 2
    if k > 1:
        factors[k] = factors.get(k, 0) + 1
    return factors


def is_smooth_23(factors):
    return all(p in (2, 3) for p in factors)


def fmt_factors(factors):
    if not factors:
        return "1"
    return "*".join("%d^%d" % (p, e) if e > 1 else "%d" % p
                    for p, e in sorted(factors.items()))


t_start = time.time()

any_overflow = False
prime_ge5_witnesses = []          # list of dicts describing violations
prime_factors_by_L = {}           # L -> set of primes seen (a,b,c combined)
prime_factors_by_L_odd_even = {"odd": set(), "even": set()}

STRIDE_TARGET = 900   # target subsample size for L=6,7,8 pair audit (b)

log("=" * 78)
log("PREDICTION (preregistered): every nonzero exact integer invariant "
    "below factors as +-2^a * 3^b only (2,3-smooth). A prime factor >=5 "
    "is a WANTED structural finding, reported as-is, not suppressed.")
log("=" * 78)
log("")

# ---------------------------------------------------------------------------
# (a) trace(Q_w) and (c) ||Q_w||_F^2, for every nonzero word, L=1..8
#     (linear in word count -- exhaustive for all L, no sampling needed)
# ---------------------------------------------------------------------------
log("### (a)+(c): trace(Q_w) and ||Q_w||_F^2, full alphabet, all nonzero "
    "words, L=1..8 (exhaustive)")
log("")

word_cache = {}  # L -> list of (w, Qmat)

for L in range(1, 9):
    t0 = time.time()
    trace_vals = set()
    norm_vals = set()
    prime_set_L = set()
    nz = 0
    wlist = []
    for w in words(L):
        M, ovf = Qmat(w)
        if ovf:
            any_overflow = True
        if not np.any(M):
            continue  # zero operator (shouldn't happen given repeat_free, but guard)
        nz += 1
        wlist.append((w, M))
        tr = int(np.trace(M)) if M.dtype != object else int(sum(M[i, i] for i in range(n)))
        frob2 = int(np.tensordot(M, M, axes=2)) if M.dtype != object else int(np.sum(M * M))
        for val, tag in ((tr, "trace"), (frob2, "norm2")):
            if val == 0:
                continue
            f = factorize(val)
            prime_set_L |= set(f.keys())
            if not is_smooth_23(f):
                bad_primes = sorted(p for p in f if p not in (2, 3))
                prime_ge5_witnesses.append({
                    "source": "(a) trace" if tag == "trace" else "(c) norm2",
                    "L": L, "word": w, "value": val,
                    "factorization": fmt_factors(f), "bad_primes": bad_primes,
                })
        if tr != 0:
            trace_vals.add(tr)
        if frob2 != 0:
            norm_vals.add(frob2)
    word_cache[L] = wlist
    prime_factors_by_L[L] = prime_set_L
    tag = "odd" if L % 2 == 1 else "even"
    prime_factors_by_L_odd_even[tag] |= prime_set_L
    log("L=%d  nonzero words=%d  distinct trace values=%d  distinct norm2 "
        "values=%d  prime factors seen={%s}  (%.2fs)"
        % (L, nz, len(trace_vals), len(norm_vals),
           ",".join(str(p) for p in sorted(prime_set_L)), time.time() - t0))
    log("     sample trace values: %s" % sorted(trace_vals)[:12])
    log("     sample norm2 values: %s" % sorted(norm_vals)[:12])

log("")

# ---------------------------------------------------------------------------
# (b) Gram cross-trace Tr(Q_w^T Q_w') for same-length pairs
#     L=1..5 exhaustive; L=6,7,8 deterministic stride sample
# ---------------------------------------------------------------------------
log("### (b): Tr(Q_w^T Q_w') for same-length word pairs")
log("")

for L in range(1, 9):
    t0 = time.time()
    wlist = word_cache[L]
    N = len(wlist)
    if L <= 5:
        idx = list(range(N))
        mode = "EXHAUSTIVE"
        stride = 1
    else:
        stride = max(1, N // STRIDE_TARGET)
        idx = list(range(0, N, stride))
        mode = "STRIDE-SAMPLED (deterministic, stride=%d, start=0)" % stride

    npairs = len(idx) * (len(idx) + 1) // 2
    prime_set_pairs = set()
    gram_vals = set()
    count_checked = 0
    for ai in range(len(idx)):
        wa, qa = wlist[idx[ai]]
        for bi in range(ai, len(idx)):
            wb, qb = wlist[idx[bi]]
            if qa.dtype == object or qb.dtype == object:
                g = int(np.sum(qa.astype(object) * qb.astype(object)))
            else:
                g = int(np.tensordot(qa, qb, axes=2))
            count_checked += 1
            if g == 0:
                continue
            gram_vals.add(g)
            f = factorize(g)
            prime_set_pairs |= set(f.keys())
            if not is_smooth_23(f):
                bad_primes = sorted(p for p in f if p not in (2, 3))
                prime_ge5_witnesses.append({
                    "source": "(b) gram", "L": L,
                    "word": "%s , %s" % (wa, wb), "value": g,
                    "factorization": fmt_factors(f), "bad_primes": bad_primes,
                })
    prime_factors_by_L[L] |= prime_set_pairs
    tag = "odd" if L % 2 == 1 else "even"
    prime_factors_by_L_odd_even[tag] |= prime_set_pairs
    log("L=%d  %s  sampled words=%d/%d  pairs checked=%d  distinct nonzero "
        "gram values=%d  prime factors seen={%s}  (%.2fs)"
        % (L, mode, len(idx), N, count_checked, len(gram_vals),
           ",".join(str(p) for p in sorted(prime_set_pairs)), time.time() - t0))
    log("     sample gram values: %s" % sorted(gram_vals)[:12])

log("")
log("any int64 overflow encountered (fallback to Python ints used): %s"
    % any_overflow)
log("")

# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------
log("=" * 78)
log("ODD/EVEN PRIME-FACTOR TABLE (union of (a) trace, (b) gram, (c) norm2)")
log("=" * 78)
for L in range(1, 9):
    tag = "odd" if L % 2 == 1 else "even"
    ps = sorted(prime_factors_by_L[L])
    log("  L=%d (%s):  primes={%s}  smooth-2,3-only: %s"
        % (L, tag, ",".join(str(p) for p in ps),
           all(p in (2, 3) for p in ps)))
log("")
log("  ODD  L union:  primes={%s}  smooth: %s"
    % (",".join(str(p) for p in sorted(prime_factors_by_L_odd_even["odd"])),
       all(p in (2, 3) for p in prime_factors_by_L_odd_even["odd"])))
log("  EVEN L union:  primes={%s}  smooth: %s"
    % (",".join(str(p) for p in sorted(prime_factors_by_L_odd_even["even"])),
       all(p in (2, 3) for p in prime_factors_by_L_odd_even["even"])))
log("")

log("=" * 78)
if not prime_ge5_witnesses:
    verdict = "PREDICTION HELD"
    log("VERDICT: %s -- every nonzero exact invariant checked across (a) "
        "trace(Q_w), (b) Tr(Q_w^T Q_w'), (c) ||Q_w||_F^2, for L=1..8 "
        "(full 6-letter alphabet, L<=5 pairs exhaustive, L=6..8 pairs "
        "stride-sampled with stride stated above), factors as +-2^a*3^b "
        "only. No prime >=5 observed anywhere in this purely-rational "
        "hopping-matrix layer." % verdict)
else:
    verdict = "PREDICTION VIOLATED"
    log("VERDICT: %s -- %d witness(es) with a prime factor >=5 found. "
        "This is the WANTED/reportable outcome per the operational spec "
        "(boundary-coinage evidence), NOT an error. Exact witnesses:"
        % (verdict, len(prime_ge5_witnesses)))
    for w in prime_ge5_witnesses:
        log("    [%s] L=%d word(s)=%s value=%d factorization=%s bad_primes=%s"
            % (w["source"], w["L"], w["word"], w["value"],
               w["factorization"], w["bad_primes"]))
log("=" * 78)
log("")
log("total runtime %.1fs" % (time.time() - t_start))

flush_log()
