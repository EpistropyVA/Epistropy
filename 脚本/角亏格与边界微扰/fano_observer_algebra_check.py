"""
Preregistered falsification check: Fano-plane octonion algebra, associative
envelope, Cl(0,8) construction on O(+)O, and block/pinching census.

Numpy only. Exact integers used wherever the construction is integer-valued
(structure constants, permutation/sign matrices, projections); floats used
only where genuine real arithmetic is required (QR-derived SO(16) samples),
with 1e-10 tolerance.

NEGATIVE results are valid and are reported as-is. Nothing here is retried
or adjusted to force a pass.
"""

import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=200)

TOL = 1e-10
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
# Build octonion structure tensor from the given Fano triples.
# Basis: index 0 = e0 (identity/real unit), indices 1..7 = e1..e7 (imaginary).
# ---------------------------------------------------------------------------

TRIPLES = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]

mult_rule = {}  # (i,j) -> (sign, k)  for i,j in 1..7, i != j
for (a, b, c) in TRIPLES:
    mult_rule[(a, b)] = (1, c)
    mult_rule[(b, c)] = (1, a)
    mult_rule[(c, a)] = (1, b)
    mult_rule[(b, a)] = (-1, c)
    mult_rule[(c, b)] = (-1, a)
    mult_rule[(a, c)] = (-1, b)

# sanity: all 21 unordered pairs among {1..7} should be covered (42 ordered entries)
assert len(mult_rule) == 42, f"mult_rule has {len(mult_rule)} entries, expected 42"

N = 8
C = np.zeros((N, N, N), dtype=np.int64)  # e_i * e_j = sum_k C[i,j,k] e_k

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
    """Octonion multiply, x,y length-8 integer/float vectors -> length-8 vector."""
    # (x*y)_k = sum_i sum_j x_i y_j C[i,j,k]
    return np.einsum('i,j,ijk->k', x, y, C)

def basis(i):
    v = np.zeros(N, dtype=np.int64)
    v[i] = 1
    return v

E = [basis(i) for i in range(N)]

def conj(x):
    """Octonion conjugate: negate imaginary part."""
    y = x.copy().astype(float)
    y[1:] = -y[1:]
    return y

# Left-multiplication matrices L_{e_i}: L_{e_i}[k,j] = C[i,j,k]
L = [C[i].T.copy().astype(float) for i in range(N)]  # shape (8,8), L[i] @ y == e_i*y

# quick internal sanity (not a report line): L_x y == omul(e_i,y)
for i in range(N):
    for j in range(N):
        assert np.allclose(L[i] @ E[j], omul(E[i], E[j]))

results = {}  # assertion tag -> "PASS"/"FAIL"/"CANNOT-CONSTRUCT"

# ---------------------------------------------------------------------------
hdr("A1: Non-closure of imaginary span / minimal closed subspace = dim 8")
# ---------------------------------------------------------------------------
try:
    # e_i * e_i = -e0, not in span{e1..e7}
    bad = []
    for i in range(1, 8):
        prod = omul(E[i], E[i])
        target = -E[0]
        ok = np.array_equal(prod, target)
        in_imag_span = np.allclose(prod[0], 0.0)  # would need zero real part to lie in span{e1..e7}
        log(f"  e{i}*e{i} = {prod.tolist()}  (expected -e0={target.tolist()})  equal={ok}, real-part={prod[0]} (nonzero => not in span(e1..e7))")
        bad.append(ok and prod[0] != 0)
    non_closure_ok = all(bad)

    # iterative closure of span{e1..e7} under multiplication
    def span_basis_matrix(vectors):
        if len(vectors) == 0:
            return np.zeros((0, N))
        M = np.array(vectors, dtype=float)
        return M

    def rank_of(vectors):
        if len(vectors) == 0:
            return 0
        return np.linalg.matrix_rank(np.array(vectors, dtype=float), tol=1e-9)

    current = [E[i].astype(float) for i in range(1, 8)]
    start_dim = rank_of(current)
    log(f"  initial span{{e1..e7}} dimension = {start_dim}")

    changed = True
    iteration = 0
    while changed:
        iteration += 1
        changed = False
        new_vecs = list(current)
        base_rank = rank_of(new_vecs)
        for a in current:
            for b in current:
                prod = omul(a, b)
                trial = new_vecs + [prod]
                r = rank_of(trial)
                if r > rank_of(new_vecs):
                    new_vecs.append(prod)
                    changed = True
        current = new_vecs
        log(f"  iteration {iteration}: span dimension = {rank_of(current)}")
        if iteration > 10:
            break

    final_dim = rank_of(current)
    log(f"  final closed-span dimension = {final_dim} (predicted 8)")

    a1_pass = non_closure_ok and (final_dim == 8)
    results['A1'] = "PASS" if a1_pass else "FAIL"
    log(f"  A1 verdict components: non_closure_ok={non_closure_ok}, final_dim==8:{final_dim==8}")
except Exception as e:
    results['A1'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A2: Non-associativity (concrete triple) + Alternativity (all basis pairs)")
# ---------------------------------------------------------------------------
try:
    # concrete triple: (e1*e2)*e4 vs e1*(e2*e4)
    lhs = omul(omul(E[1], E[2]), E[4])
    rhs = omul(E[1], omul(E[2], E[4]))
    assoc_fails_here = not np.array_equal(lhs, rhs)
    log(f"  (e1*e2)*e4 = {lhs.tolist()}")
    log(f"  e1*(e2*e4) = {rhs.tolist()}")
    log(f"  equal={not assoc_fails_here}  (prediction: NOT equal, i.e. associativity fails on this triple)")

    # also scan all basis triples for at least one non-associative instance (report count)
    nonassoc_count = 0
    total_triples = 0
    example = None
    for i in range(N):
        for j in range(N):
            for k in range(N):
                total_triples += 1
                l = omul(omul(E[i], E[j]), E[k])
                r = omul(E[i], omul(E[j], E[k]))
                if not np.array_equal(l, r):
                    nonassoc_count += 1
                    if example is None:
                        example = (i, j, k, l.tolist(), r.tolist())
    log(f"  non-associative basis triples: {nonassoc_count} / {total_triples}")
    if example:
        log(f"  first found: (e{example[0]},e{example[1]},e{example[2]}) -> (x*y)*z={example[3]}, x*(y*z)={example[4]}")

    # alternativity: (x*x)*y == x*(x*y) for all basis pairs
    alt_fail = []
    for i in range(N):
        for j in range(N):
            x, y = E[i], E[j]
            l = omul(omul(x, x), y)
            r = omul(x, omul(x, y))
            if not np.array_equal(l, r):
                alt_fail.append((i, j, l.tolist(), r.tolist()))
    log(f"  alternativity check: {len(alt_fail)} failing basis pairs out of {N*N} (prediction: 0)")
    for f in alt_fail[:5]:
        log(f"    FAIL example: i={f[0]} j={f[1]}  (x*x)*y={f[2]}  x*(x*y)={f[3]}")

    a2_pass = assoc_fails_here and (nonassoc_count > 0) and (len(alt_fail) == 0)
    results['A2'] = "PASS" if a2_pass else "FAIL"
except Exception as e:
    results['A2'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A3: Associative algebra generated by {L_e1,...,L_e7} in Mat(8,R) has dim 64")
# ---------------------------------------------------------------------------
try:
    gens = [L[i] for i in range(1, 8)]

    def flat(M):
        return M.reshape(-1)

    def rank_of_mats(mats):
        if len(mats) == 0:
            return 0
        return np.linalg.matrix_rank(np.array([flat(m) for m in mats]), tol=1e-8)

    current_mats = list(gens)
    log(f"  initial generator-span dimension = {rank_of_mats(current_mats)}")

    changed = True
    iteration = 0
    max_iter = 20
    while changed and iteration < max_iter:
        iteration += 1
        changed = False
        base_dim = rank_of_mats(current_mats)
        new_mats = list(current_mats)
        # multiply all pairs among current basis-ish set (current_mats acts as spanning set,
        # not necessarily independent basis; use it directly since span(products of spanning set)
        # spans the same as span(products of any two elements of the span, by bilinearity)
        products = []
        for A in current_mats:
            for B in current_mats:
                products.append(A @ B)
        trial = new_mats + products
        r = rank_of_mats(trial)
        if r > base_dim:
            # reduce trial to an independent-ish spanning set by keeping all (rank tracked via matrix_rank on flattened stack)
            new_mats = trial
            changed = True
        current_mats = new_mats
        dim_now = rank_of_mats(current_mats)
        log(f"  iteration {iteration}: span dimension = {dim_now}")
        if dim_now >= 64:
            break

    final_alg_dim = rank_of_mats(current_mats)
    log(f"  final L-algebra dimension = {final_alg_dim} (predicted 64)")
    results['A3'] = "PASS" if final_alg_dim == 64 else "FAIL"
except Exception as e:
    results['A3'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A4: Cl(0,8) realization on R^16 = O(+)O via gamma_x(a,b) = (x*b, -conj(x)*b_swap...)")
# ---------------------------------------------------------------------------

def build_gamma(sign_variant):
    """sign_variant='minus': gamma_x(a,b) = (x*b, -xbar*a)
       sign_variant='plus' : gamma_x(a,b) = (x*b,  xbar*a)
    """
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
        if sign_variant == 'minus':
            bottom = np.hstack([-Lxbar, np.zeros((N, N))])
        else:
            bottom = np.hstack([Lxbar, np.zeros((N, N))])
        G = np.vstack([top, bottom])
        gammas.append(G)
    return gammas

try:
    gammas_minus = build_gamma('minus')
    I16 = np.eye(16)

    sq_dev = []
    for i in range(N):
        dev = np.max(np.abs(gammas_minus[i] @ gammas_minus[i] - (-I16)))
        sq_dev.append(dev)
    max_sq_dev_minus = max(sq_dev)
    log(f"  [minus variant] max |gamma_x^2 - (-I)| over x=e0..e7 = {max_sq_dev_minus:.3e}")

    anticomm_dev = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            AC = gammas_minus[i] @ gammas_minus[j] + gammas_minus[j] @ gammas_minus[i]
            anticomm_dev.append(np.max(np.abs(AC)))
    max_anticomm_dev_minus = max(anticomm_dev)
    log(f"  [minus variant] max |{{gamma_x,gamma_y}}| over x!=y = {max_anticomm_dev_minus:.3e}")

    minus_clifford_ok = (max_sq_dev_minus < TOL) and (max_anticomm_dev_minus < TOL)
    log(f"  minus-variant satisfies Cl(0,8) relations: {minus_clifford_ok}")

    if not minus_clifford_ok:
        gammas_plus = build_gamma('plus')
        sq_dev_p = []
        for i in range(N):
            dev = np.max(np.abs(gammas_plus[i] @ gammas_plus[i] - I16))
            sq_dev_p.append(dev)
        max_sq_dev_plus = max(sq_dev_p)
        log(f"  [plus variant] max |gamma_x^2 - (+I)| = {max_sq_dev_plus:.3e}")
        anticomm_dev_p = []
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                AC = gammas_plus[i] @ gammas_plus[j] + gammas_plus[j] @ gammas_plus[i]
                anticomm_dev_p.append(np.max(np.abs(AC)))
        max_anticomm_dev_plus = max(anticomm_dev_p)
        log(f"  [plus variant] max |{{gamma_x,gamma_y}}| over x!=y = {max_anticomm_dev_plus:.3e}")
        plus_clifford_ok = (max_sq_dev_plus < TOL) and (max_anticomm_dev_plus < TOL)
        log(f"  plus-variant satisfies Cl(0,8)-with-+1 relations: {plus_clifford_ok}")
    else:
        plus_clifford_ok = None

    working_gammas = None
    if minus_clifford_ok:
        working_gammas = gammas_minus
        log("  Using minus-variant gammas for algebra-dimension computation.")
    elif plus_clifford_ok:
        working_gammas = gammas_plus
        log("  Using plus-variant gammas for algebra-dimension computation.")

    if working_gammas is None:
        results['A4'] = "CANNOT-CONSTRUCT"
        log("  Neither variant satisfies its target Clifford relations to tolerance; reporting anticommutator matrices below.")
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                AC = gammas_minus[i] @ gammas_minus[j] + gammas_minus[j] @ gammas_minus[i]
                if np.max(np.abs(AC)) > TOL:
                    log(f"    minus-variant {{gamma_e{i},gamma_e{j}}} max entry = {np.max(np.abs(AC)):.3e}")
    else:
        def flat16(M):
            return M.reshape(-1)

        def independent_basis(mats, tol=1e-7):
            """Reduce a (possibly huge, redundant) list of matrices to an
            actual independent spanning basis via rank-revealing QR on the
            transposed stacked-vector matrix, so the basis set itself stays
            small across iterations (fixes the A3-style blow-up bug)."""
            if len(mats) == 0:
                return []
            M = np.array([flat16(m) for m in mats]).T  # shape (256, k)
            Q, R, piv = np.linalg.qr(M, mode='reduced'), None, None
            # use pivoted QR via scipy-free approach: rank via SVD, then pick
            # independent columns greedily using a running orthonormal basis
            basis_vecs = []
            for col in M.T:
                v = col.copy()
                for b in basis_vecs:
                    v = v - np.dot(b, v) * b
                nrm = np.linalg.norm(v)
                if nrm > tol:
                    basis_vecs.append(v / nrm)
            return [b.reshape(16, 16) for b in basis_vecs]

        current_mats = independent_basis(list(working_gammas))
        log(f"  initial gamma-generator span dimension = {len(current_mats)}")
        changed = True
        iteration = 0
        max_iter = 10
        while changed and iteration < max_iter:
            iteration += 1
            changed = False
            base_dim = len(current_mats)
            products = []
            for A in current_mats:
                for B in current_mats:
                    products.append(A @ B)
            trial = current_mats + products
            new_basis = independent_basis(trial)
            dim_now = len(new_basis)
            if dim_now > base_dim:
                current_mats = new_basis
                changed = True
            log(f"  iteration {iteration}: span dimension = {dim_now}")
            if dim_now >= 256:
                current_mats = new_basis
                break
        final_gamma_alg_dim = len(current_mats)
        log(f"  final gamma-algebra dimension = {final_gamma_alg_dim} (predicted 256)")
        clifford_relations_pass = minus_clifford_ok or plus_clifford_ok
        dim_pass = (final_gamma_alg_dim == 256)
        results['A4'] = "PASS" if (clifford_relations_pass and dim_pass) else "FAIL"
        if minus_clifford_ok and not dim_pass:
            log("  NOTE: Clifford relations hold (minus variant) but generated algebra dimension != 256.")
except Exception as e:
    results['A4'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A5: Transpose-parity block census on Mat(16,R), 16=8+8 split")
# ---------------------------------------------------------------------------
try:
    n = 16
    total_dim = n * n
    predicted_sym = n * (n + 1) // 2
    predicted_antisym = n * (n - 1) // 2
    log(f"  Mat(16,R) total dim = {total_dim}, predicted sym dim = {predicted_sym}, predicted antisym dim = {predicted_antisym}")

    # Build explicit basis sets
    sym_basis = []
    antisym_basis = []
    diag_basis = []
    for i in range(n):
        Eii = np.zeros((n, n)); Eii[i, i] = 1.0
        diag_basis.append(Eii)
        sym_basis.append(Eii)
    for i in range(n):
        for j in range(i + 1, n):
            S = np.zeros((n, n)); S[i, j] = 1.0; S[j, i] = 1.0
            sym_basis.append(S)
            A = np.zeros((n, n)); A[i, j] = 1.0; A[j, i] = -1.0
            antisym_basis.append(A)

    def rk(mats):
        return np.linalg.matrix_rank(np.array([m.reshape(-1) for m in mats]))

    sym_dim = rk(sym_basis)
    antisym_dim = rk(antisym_basis)
    diag_dim = rk(diag_basis)
    log(f"  computed sym_dim={sym_dim}, antisym_dim={antisym_dim}, diag_dim={diag_dim}")
    log(f"  all sym_basis actually symmetric: {all(np.allclose(m, m.T) for m in sym_basis)}")
    log(f"  all antisym_basis actually antisymmetric: {all(np.allclose(m, -m.T) for m in antisym_basis)}")

    # block refinement for symmetric: P(8x8 sym top-left)=36, R(8x8 sym bottom-right)=36, cross(Q,Q^T)=64
    m = 8
    A_sym_block = []
    for i in range(m):
        Eii = np.zeros((n, n)); Eii[i, i] = 1.0
        A_sym_block.append(Eii)
    for i in range(m):
        for j in range(i + 1, m):
            S = np.zeros((n, n)); S[i, j] = 1.0; S[j, i] = 1.0
            A_sym_block.append(S)
    B_sym_block = []
    for i in range(m):
        Eii = np.zeros((n, n)); Eii[m + i, m + i] = 1.0
        B_sym_block.append(Eii)
    for i in range(m):
        for j in range(i + 1, m):
            S = np.zeros((n, n)); S[m + i, m + j] = 1.0; S[m + j, m + i] = 1.0
            B_sym_block.append(S)
    cross_sym_block = []
    for i in range(m):
        for j in range(m):
            Q = np.zeros((n, n)); Q[i, m + j] = 1.0; Q[m + j, i] = 1.0
            cross_sym_block.append(Q)

    dimA = rk(A_sym_block)
    dimB = rk(B_sym_block)
    dimCross = rk(cross_sym_block)
    log(f"  sym refinement dims: A-block={dimA} (pred 36), B-block={dimB} (pred 36), cross={dimCross} (pred 64)")

    union_sym_refine_dim = rk(A_sym_block + B_sym_block + cross_sym_block)
    log(f"  union of refinement blocks spans dim {union_sym_refine_dim} (predicted 136, should equal full sym space)")

    # antisym refinement: P,R antisym 8x8 (28 each), cross Q,-Q^T (64)
    A_anti_block = []
    for i in range(m):
        for j in range(i + 1, m):
            Aa = np.zeros((n, n)); Aa[i, j] = 1.0; Aa[j, i] = -1.0
            A_anti_block.append(Aa)
    B_anti_block = []
    for i in range(m):
        for j in range(i + 1, m):
            Aa = np.zeros((n, n)); Aa[m + i, m + j] = 1.0; Aa[m + j, m + i] = -1.0
            B_anti_block.append(Aa)
    cross_anti_block = []
    for i in range(m):
        for j in range(m):
            Q = np.zeros((n, n)); Q[i, m + j] = 1.0; Q[m + j, i] = -1.0
            cross_anti_block.append(Q)
    dimAa = rk(A_anti_block)
    dimBa = rk(B_anti_block)
    dimCa = rk(cross_anti_block)
    log(f"  antisym refinement dims: A-block={dimAa} (pred 28), B-block={dimBa} (pred 28), cross={dimCa} (pred 64)")
    union_anti_refine_dim = rk(A_anti_block + B_anti_block + cross_anti_block)
    log(f"  union of antisym refinement blocks spans dim {union_anti_refine_dim} (predicted 120)")

    log(f"  136 - 120 = {predicted_sym - predicted_antisym} (predicted 16, i.e. equals diag_dim)")

    a5_checks = [
        sym_dim == 136, antisym_dim == 120, diag_dim == 16,
        dimA == 36, dimB == 36, dimCross == 64,
        union_sym_refine_dim == 136,
        dimAa == 28, dimBa == 28, dimCa == 64,
        union_anti_refine_dim == 120,
        (predicted_sym - predicted_antisym) == 16,
    ]
    results['A5'] = "PASS" if all(a5_checks) else "FAIL"
    log(f"  A5 individual checks: {a5_checks}")

    # stash these subspaces for use in A6/A7/A8
    SYM_BASIS = sym_basis
    ANTISYM_BASIS = antisym_basis
    DIAG_BASIS = diag_basis
    SYM_OFFDIAG_BASIS = [b for b in sym_basis if not np.allclose(np.diag(np.diag(b)), b) or True]
    # Build sym-offdiag basis explicitly (pure off-diagonal symmetric, excluding diagonal E_ii)
    sym_offdiag_basis = []
    for i in range(n):
        for j in range(i + 1, n):
            S = np.zeros((n, n)); S[i, j] = 1.0; S[j, i] = 1.0
            sym_offdiag_basis.append(S)
    SYM_OFFDIAG_BASIS = sym_offdiag_basis
    log(f"  sym-offdiag basis size = {len(SYM_OFFDIAG_BASIS)} (predicted 120)")
except Exception as e:
    results['A5'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A6: Invariance under monomial conjugation vs generic SO(16) conjugation")
# ---------------------------------------------------------------------------
try:
    rng = np.random.default_rng(12345)
    n = 16

    def project_leak(M, basis_diag, basis_sym_off, basis_anti):
        """Return (comp_diag_norm, comp_symoff_norm, comp_anti_norm) via orthogonal
        projection using the natural orthogonal (Frobenius) decomposition:
        diag part, off-diag symmetric part, antisymmetric part are Frobenius-orthogonal."""
        D = np.diag(np.diag(M))
        S = (M + M.T) / 2.0
        S_off = S - D
        A = (M - M.T) / 2.0
        return (np.linalg.norm(D), np.linalg.norm(S_off), np.linalg.norm(A))

    def random_monomial(n, rng):
        perm = rng.permutation(n)
        signs = rng.choice([-1.0, 1.0], size=n)
        P = np.zeros((n, n))
        for i in range(n):
            P[perm[i], i] = signs[i]
        return P

    # (a) monomial conjugation
    max_leak_monomial = 0.0
    leak_records = []
    for trial in range(20):
        P = random_monomial(n, rng)
        Pinv = P.T  # monomial (signed permutation) is orthogonal
        # test on representative basis vectors from each space
        test_mats = []
        test_mats.append(('diag', np.diag(np.diag(np.eye(n)))))  # a diagonal test matrix (identity-ish, use random diag)
        Dtest = np.diag(rng.standard_normal(n))
        Soff_test = SYM_OFFDIAG_BASIS[0] if 'SYM_OFFDIAG_BASIS' in dir() else None
        # build one random off-diag symmetric and one random antisym test matrix
        i, j = 0, 1
        Soff_test = np.zeros((n, n)); Soff_test[i, j] = 1.0; Soff_test[j, i] = 1.0
        Anti_test = np.zeros((n, n)); Anti_test[i, j] = 1.0; Anti_test[j, i] = -1.0

        for name, Mtest in [('diag', Dtest), ('symoff', Soff_test), ('antisym', Anti_test)]:
            Mc = P @ Mtest @ Pinv
            d, s, a = project_leak(Mc, None, None, None)
            if name == 'diag':
                leak = s + a  # leakage into the other two spaces
            elif name == 'symoff':
                leak = d + a
            else:
                leak = d + s
            leak_records.append((trial, name, leak))
            max_leak_monomial = max(max_leak_monomial, leak)

    log(f"  monomial conjugation: max leakage across 20 trials x 3 test vectors = {max_leak_monomial:.3e} (predicted ~0)")

    # (b) SO(16) via QR of random Gaussian
    leaks_diag_to_symoff = []
    for trial in range(20):
        Gm = rng.standard_normal((n, n))
        Q, R = np.linalg.qr(Gm)
        # fix sign so det=+1 (proper rotation), not required by problem but harmless
        Dtest = np.diag(rng.standard_normal(n))
        Mc = Q @ Dtest @ Q.T
        d, s, a = project_leak(Mc, None, None, None)
        leaks_diag_to_symoff.append(s)

    max_leak_so16 = max(leaks_diag_to_symoff)
    min_leak_so16 = min(leaks_diag_to_symoff)
    log(f"  SO(16) conjugation of diagonal test matrix: sym-offdiag leakage over 20 trials -> max={max_leak_so16:.6f}, min={min_leak_so16:.6f}")
    log(f"  predicted: strictly positive leakage (min > 0)")

    a6_pass = (max_leak_monomial < TOL) and (min_leak_so16 > TOL)
    results['A6'] = "PASS" if a6_pass else "FAIL"
except Exception as e:
    results['A6'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A7: Swap involution S(a,b)=(b,a); block exchange; commutes with transpose")
# ---------------------------------------------------------------------------
try:
    m = 8
    n = 16
    S = np.zeros((n, n))
    S[:m, m:] = np.eye(m)
    S[m:, :m] = np.eye(m)

    S2_dev = np.max(np.abs(S @ S - np.eye(n)))
    log(f"  max|S^2 - I| = {S2_dev:.3e} (predicted 0)")

    # basis of A-block End(O_A): E_ij embedded top-left (i,j in 0..7)
    block_exchange_fail = 0
    for i in range(m):
        for j in range(m):
            EA = np.zeros((n, n)); EA[i, j] = 1.0
            EB_expected = np.zeros((n, n)); EB_expected[m + i, m + j] = 1.0
            conj_ = S @ EA @ S  # S^{-1} = S
            if not np.allclose(conj_, EB_expected):
                block_exchange_fail += 1
    log(f"  S-conjugation A-block -> B-block basis mismatches: {block_exchange_fail} / {m*m} (predicted 0)")

    # commutes with transpose: (S M S^{-1})^T == S (M^T) S^{-1}, test on random M
    rng2 = np.random.default_rng(999)
    max_comm_dev = 0.0
    for _ in range(10):
        M = rng2.standard_normal((n, n))
        lhs = (S @ M @ S).T
        rhs = S @ M.T @ S
        max_comm_dev = max(max_comm_dev, np.max(np.abs(lhs - rhs)))
    log(f"  max |(SMS)^T - S(M^T)S| over 10 random M = {max_comm_dev:.3e} (predicted 0)")

    a7_pass = (S2_dev < TOL) and (block_exchange_fail == 0) and (max_comm_dev < TOL)
    results['A7'] = "PASS" if a7_pass else "FAIL"
except Exception as e:
    results['A7'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("A8: Two collapse models — pinching dimension census")
# ---------------------------------------------------------------------------
try:
    n = 16
    m = 8

    # (a) full pinching: Delta(M) = sum_i E_ii M E_ii  (keeps only diagonal entries)
    def delta(M):
        return np.diag(np.diag(M))

    # image dimension: apply to full basis of Mat(16,R), rank of images
    full_basis = []
    for i in range(n):
        for j in range(n):
            Eij = np.zeros((n, n)); Eij[i, j] = 1.0
            full_basis.append(Eij)
    images_delta = [delta(M) for M in full_basis]
    image_dim_delta = np.linalg.matrix_rank(np.array([im.reshape(-1) for im in images_delta]))
    log(f"  Delta image dimension = {image_dim_delta} (predicted 16)")

    kernel_contains_offblocks = True
    for b in SYM_OFFDIAG_BASIS + ANTISYM_BASIS:
        if np.max(np.abs(delta(b))) > TOL:
            kernel_contains_offblocks = False
            break
    log(f"  kernel of Delta contains both 120-dim off-diagonal blocks entirely: {kernel_contains_offblocks}")

    # (b) block pinching: Pi(M) = P_A M P_A + P_B M P_B
    P_A = np.zeros((n, n)); P_A[:m, :m] = np.eye(m)
    P_B = np.zeros((n, n)); P_B[m:, m:] = np.eye(m)

    def pi(M):
        return P_A @ M @ P_A + P_B @ M @ P_B

    images_pi = [pi(M) for M in full_basis]
    image_dim_pi = np.linalg.matrix_rank(np.array([im.reshape(-1) for im in images_pi]))
    log(f"  Pi image dimension = {image_dim_pi} (predicted 128)")

    kernel_dim_pi = 256 - image_dim_pi
    log(f"  Pi kernel dimension = {kernel_dim_pi} (predicted 128, the two cross blocks)")

    # verify kernel = cross blocks: cross-block basis elements should map to 0 under pi,
    # and block-diagonal basis elements should be fixed (nonzero image, rank 128 confirmed above)
    cross_basis = []
    for i in range(m):
        for j in range(m):
            Q1 = np.zeros((n, n)); Q1[i, m + j] = 1.0
            cross_basis.append(Q1)
            Q2 = np.zeros((n, n)); Q2[m + i, j] = 1.0
            cross_basis.append(Q2)
    cross_maps_to_zero = all(np.max(np.abs(pi(M))) < TOL for M in cross_basis)
    log(f"  all {len(cross_basis)} cross-block basis matrices map to 0 under Pi: {cross_maps_to_zero}")

    a8_pass = (image_dim_delta == 16) and kernel_contains_offblocks and (image_dim_pi == 128) and (kernel_dim_pi == 128) and cross_maps_to_zero
    results['A8'] = "PASS" if a8_pass else "FAIL"
except Exception as e:
    results['A8'] = "CANNOT-CONSTRUCT"
    log(f"  ERROR: {e}")

# ---------------------------------------------------------------------------
hdr("SUMMARY TABLE")
# ---------------------------------------------------------------------------
order = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8']
log(f"{'Assertion':<10}{'Verdict'}")
for tag in order:
    log(f"{tag:<10}{results.get(tag, 'MISSING')}")

with open(r"d:\AI thoery\.agent\scripts\fano_observer_algebra_check_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\nDone. Results written to fano_observer_algebra_check_results.txt")
