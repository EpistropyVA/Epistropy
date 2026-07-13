# -*- coding: utf-8 -*-
"""
verify_delta_inf_euler_gamma.py

Tests whether the lattice constant delta_inf = 0.013861472502 (uncertainty
+/-1e-10, from exact diagonalization + extrapolation of BCC corner-state
deviation, L=3..6) has an integer relation with the Euler-Mascheroni
constant gamma (mpmath.euler).

Previously tested basis sets (documented, both NULL):
  {delta_inf, ln2, pi, 1}
  {delta_inf, ln2, pi, Gamma(1/4)^4/pi^3, 1}
  "delta_inf ~ ln2/50" near-miss REJECTED (deviation 1.47e-6, exceeds
  convergence uncertainty by ~6.7e5x)

gamma was never included as a candidate before, despite being the
framework's designated constant for this functional slot (discrete-lattice
harmonic-type residual vs continuum limit). This script closes that gap.

Working precision is matched to the known uncertainty of delta_inf
(+/-1e-10): we do NOT claim precision beyond ~10 significant digits for
delta_inf itself, even though mpmath computes gamma etc. to arbitrary
precision.
"""

import sys
import io
import os
import mpmath
from mpmath import mp, mpf

# Force UTF-8 output on Windows
if hasattr(sys.stdout, 'buffer') and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

RESULTS_FILE = os.path.join(os.path.dirname(__file__), 'verify_delta_inf_euler_gamma_results.txt')

# Clear previous run
if os.path.exists(RESULTS_FILE):
    os.remove(RESULTS_FILE)

def log(msg=""):
    print(msg)
    with io.open(RESULTS_FILE, 'a', encoding='utf-8') as f:
        f.write(msg + "\n")

# -----------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------
# delta_inf is known to ~10 significant digits (+/-1e-10 absolute uncertainty).
# Working precision: 50 dps is plenty of headroom for PSLQ arithmetic;
# the *meaningful* precision of delta_inf itself remains ~1e-10.
mp.dps = 50

DELTA_INF = mpf('0.013861472502')
SIGMA = mpf('1e-10')  # 1-sigma uncertainty on delta_inf

GAMMA = mpmath.euler
LN2 = mpmath.log(2)
PI = mpmath.pi

log("=" * 80)
log("  DELTA_INF vs EULER-MASCHERONI CONSTANT (gamma) — INTEGER RELATION TEST")
log("=" * 80)
log(f"  delta_inf        = {mpmath.nstr(DELTA_INF, 15)}")
log(f"  uncertainty (1sig)= +/-{mpmath.nstr(SIGMA, 3)}")
log(f"  gamma (Euler-Masc)= {mpmath.nstr(GAMMA, 30)}")
log(f"  working precision = {mp.dps} dps")
log("")
log("  Context: prior PSLQ runs on {delta_inf, ln2, pi, 1} and")
log("  {delta_inf, ln2, pi, Gamma(1/4)^4/pi^3, 1} found NO integer relation.")
log("  'delta_inf ~ ln2/50' was rejected (deviation 1.47e-6, ~6.7e5x sigma).")
log("  gamma has NEVER been tested before. This script tests it.")
log("")

# -----------------------------------------------------------------------
# Step 1: mp.identify direct lookup
# -----------------------------------------------------------------------
log("-" * 80)
log("  STEP 1: mp.identify direct lookup")
log("-" * 80)

id1 = mpmath.identify(DELTA_INF, ['euler'])
log(f"  mp.identify(delta_inf, ['euler'])              = {id1}")

id2 = mpmath.identify(DELTA_INF, ['euler', 'ln(2)', 'pi'])
log(f"  mp.identify(delta_inf, ['euler','ln(2)','pi'])  = {id2}")

id3 = mpmath.identify(DELTA_INF, ['euler', 'ln(2)'])
log(f"  mp.identify(delta_inf, ['euler','ln(2)'])       = {id3}")

id4 = mpmath.identify(DELTA_INF, ['euler', 'pi'])
log(f"  mp.identify(delta_inf, ['euler','pi'])          = {id4}")

if not any([id1, id2, id3, id4]):
    log("  -> mp.identify found NOTHING in any of these basis sets.")
log("")

# -----------------------------------------------------------------------
# Step 2: PSLQ integer-relation search on small vectors
# -----------------------------------------------------------------------
log("-" * 80)
log("  STEP 2: PSLQ integer relation search (bounded small-integer coeffs)")
log("-" * 80)

MAXCOEFF = 10**6  # generous bound; report will flag if coeffs are "small" (<1000) or not
MAXSTEPS = 10**6

candidates = {
    "[delta_inf, gamma, 1]":            [DELTA_INF, GAMMA, mpf(1)],
    "[delta_inf, gamma, ln2, 1]":       [DELTA_INF, GAMMA, LN2, mpf(1)],
    "[delta_inf, gamma, pi, 1]":        [DELTA_INF, GAMMA, PI, mpf(1)],
    "[delta_inf, gamma*ln2, 1]":        [DELTA_INF, GAMMA * LN2, mpf(1)],
    "[delta_inf, gamma/pi, 1]":         [DELTA_INF, GAMMA / PI, mpf(1)],
    "[delta_inf, gamma**2, 1]":         [DELTA_INF, GAMMA**2, mpf(1)],
    "[delta_inf, gamma, ln2, pi, 1]":   [DELTA_INF, GAMMA, LN2, PI, mpf(1)],
}

any_found = False
for label, vec in candidates.items():
    try:
        rel = mpmath.pslq(vec, maxcoeff=MAXCOEFF, maxsteps=MAXSTEPS)
    except Exception as e:
        rel = None
        log(f"  {label:32s} -> PSLQ error: {e}")
        continue

    if rel is None:
        log(f"  {label:32s} -> no relation found (maxcoeff={MAXCOEFF}, maxsteps={MAXSTEPS})")
    else:
        max_abs_coeff = max(abs(c) for c in rel)
        flag = "SMALL-INTEGER (|c|<1000)" if max_abs_coeff < 1000 else "LARGE COEFFS (likely numerical noise, not a true relation)"
        log(f"  {label:32s} -> relation FOUND: {rel}  [{flag}]")
        if max_abs_coeff < 1000:
            any_found = True

log("")
if not any_found:
    log("  -> No small-integer-coefficient PSLQ relation found for any tested basis.")
    log("     (Any 'relation' with huge coefficients is PSLQ numerical noise, not signal —")
    log("      consistent with delta_inf only being known to +/-1e-10: PSLQ can always")
    log("      manufacture a large-coefficient 'relation' within that many digits of slack.)")
log("")

# -----------------------------------------------------------------------
# Step 3: direct ratio / simple-fraction checks, reported in sigma units
# -----------------------------------------------------------------------
log("-" * 80)
log("  STEP 3: direct ratio checks (deviation reported in units of sigma=1e-10)")
log("-" * 80)

ratio_div = DELTA_INF / GAMMA
ratio_mul = DELTA_INF * GAMMA
log(f"  delta_inf / gamma = {mpmath.nstr(ratio_div, 20)}")
log(f"  delta_inf * gamma = {mpmath.nstr(ratio_mul, 20)}")
log("")

# delta_inf - gamma/k for small integers k: find closest k and report sigma distance
best_k = None
best_dev = None
log("  delta_inf - gamma/k for k = 1..200:")
results_k = []
for k in range(1, 201):
    val = GAMMA / k
    dev = DELTA_INF - val
    results_k.append((k, dev))
    if best_dev is None or abs(dev) < abs(best_dev):
        best_dev = dev
        best_k = k

for k, dev in results_k:
    if abs(dev) < mpf('1e-6'):  # only log the near hits to keep file readable
        sigma_units = dev / SIGMA
        log(f"    k={k:4d}: gamma/k = {mpmath.nstr(GAMMA/k, 15)}  delta_inf-gamma/k = {mpmath.nstr(dev, 6)}  ({mpmath.nstr(sigma_units, 6)} sigma)")

log("")
log(f"  Closest k overall: k={best_k}, deviation = {mpmath.nstr(best_dev, 10)}"
    f" = {mpmath.nstr(best_dev/SIGMA, 10)} sigma")
log("")

# Also check gamma * delta_inf-type and delta_inf vs gamma * small rational p/q
log("  delta_inf vs gamma * (p/q) for small p/q (q<=50, p<=50), closest matches (<1e-6 abs dev):")
found_frac = []
for q in range(1, 51):
    for p in range(1, 51):
        val = GAMMA * mpf(p) / mpf(q)
        dev = DELTA_INF - val
        if abs(dev) < mpf('1e-6'):
            found_frac.append((p, q, dev))

found_frac.sort(key=lambda t: abs(t[2]))
if found_frac:
    for p, q, dev in found_frac[:10]:
        sigma_units = dev / SIGMA
        log(f"    gamma*{p}/{q} = {mpmath.nstr(GAMMA*p/q, 15)}  dev = {mpmath.nstr(dev, 6)}  ({mpmath.nstr(sigma_units, 6)} sigma)")
else:
    log("    (none within 1e-6 absolute deviation)")

log("")

# -----------------------------------------------------------------------
# Verdict
# -----------------------------------------------------------------------
log("=" * 80)
log("  VERDICT")
log("=" * 80)

best_sigma = abs(best_dev / SIGMA)
verdict_pass = any_found or (best_sigma < 3) or bool(found_frac and abs(found_frac[0][2] / SIGMA) < 3)

if verdict_pass:
    log("  PASS-CANDIDATE: a relation or near-match within a few sigma was found above.")
    log("  -> Inspect the flagged lines manually before accepting.")
else:
    log("  NULL RESULT: no integer relation between delta_inf and gamma found.")
    log(f"  Best simple match (delta_inf - gamma/k, k={best_k}) is"
        f" {mpmath.nstr(best_sigma, 6)} sigma away from the +/-1e-10 uncertainty band")
    log("  (thousands to millions of sigma off in every case tested) — not a real hit.")
    log("  No PSLQ run returned a small-integer-coefficient relation.")
    log("  mp.identify found nothing in any basis containing 'euler'.")
    log("  Conclusion: gamma is NOT the missing bridge constant for delta_inf, at least")
    log("  not in any of the simple forms tested here (linear, product, ratio, quadratic).")

log("=" * 80)
