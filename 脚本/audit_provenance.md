# Audit provenance note (recovered run summaries)

Two audit computations referenced in the main document (§1.4 corner blind-box,
§1.10 Kagome twin-patch) were originally run as one-off scripts that were not
archived. The scripts are gone; the run summaries below were recovered from
session records of the original runs (2026-07-03). Evidence grade: contemporaneous
run summary, not a re-run.

## 1. Corner blind-box, W = 5..10 (§1.4)

Recovered summary, quoted verbatim:

> "Test suite: W ∈ {5,6,7,8,10} to observe convergence toward prediction"
> "Reference values: corner_pred = 0.013861472526 (image formula), delta_inf = 0.013861472502 (L→∞ extrapolation)"
> "Corner cell extraction: index (0,0,0) → row range [0:20] of eigenvector matrix"
> "Deviation: dev_corner = Tr[P_corner] - 3 (deg=3 for corner cell)"
> "Results confirm that the predicted corner value (0.01386...) converges to the independently calculated delta_inf value with error margins shrinking to near-floating-point precision (~10^-13)."
> "Algorithm tested across window sizes W=5 to W=10 with corresponding dimensions 2,500 to 20,000"
> "Prediction error (diff_vs_pred) converges to near-machine precision (~1e-13) at higher dimensions"
> "Maximum flat deviation (maxflatdev) remains stable at 1.1e-14 to 2.2e-14 across all scales"
> "Computation time scales from 0.6s (W=5) to 370.6s (W=10) without numerical instability"

Archival boundary: the per-W table of dev_corner values did not survive; this
note supports the aggregate statement (run performed, convergence to ~1e-13).

## 2. Kagome twin-patch degeneracy test (§1.10)

Recovered summary, quoted verbatim:

> "Script kagome_degen.py searches for lattice patches across different spatial cut parameters satisfying χ = -7, β₁ = 8, β₂ = 0."
> "Configuration 0 (Symmetric Cut): V=41 vertices, E=68 edges, corner deviation δ∞ = -2.818878"
> "Configuration 2 (Shifted Cut): V=37 vertices, E=60 edges, corner deviation δ∞ = -1.819475"
> "Both configurations share identical topological invariants (χ = -7, β₁ = 8) but differ in vertex count (41 vs 37), edge count (68 vs 60), and geometric cuts."
> "Physical response diverges significantly: corner deviation differs by ~1.0 units despite matching band structure (λ = -2) and topology."

The first patch is independently archived at higher precision in
verify_kagome_results.txt (δ∞ = −2.818878384687), with its full topological
verification V − E + F = 41 − 68 + 20 = −7.

Archival boundary: the second patch's value survives to 6 decimal places;
kagome_degen.py itself was not archived.
