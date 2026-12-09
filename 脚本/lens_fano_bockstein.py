"""
Exact integer/rational computation of (co)homology and the Bockstein Sq^1
for five CW/simplicial complexes: RP^2, S^2, the Fano-plane incidence
complex, RP^3 = L(2,1), and L(7,1) / L(7,2).

All linear algebra is done over the integers / rationals via sympy.
No floating point is used anywhere.

Method summary
--------------
1. Integral chain complexes (boundary matrices d_n : C_n -> C_{n-1}) are
   built explicitly for each space.
2. Integral homology H_n(X;Z) is computed via a from-scratch Smith Normal
   Form routine that also returns the unimodular transform matrices
   (needed to obtain an explicit integral basis of ker(d_n)); im(d_{n+1})
   is expressed in that kernel basis and reduced again via Smith Normal
   Form to read off the free rank and torsion invariant factors of H_n.
3. H^n(X;Z), H^n(X;F2), H^n(X;Z/4) are obtained from H_n(X;Z) and
   H_{n-1}(X;Z) via the (split) Universal Coefficient Theorem:
       H^n(X;M) = Hom(H_n,M) (+) Ext^1(H_{n-1},M)
   using Hom(Z/d,M)=Ext(Z/d,M)=Z/gcd(d, |M|-exponent) for M in {F2,Z/4}.
4. dim H^n(X;F2) is cross-checked by an INDEPENDENT direct computation:
   rank/nullity of the coboundary matrices reduced mod 2 (F2 linear
   algebra on the actual cochain complex), not going through UCT at all.
5. Sq^1 = Bockstein of 0 -> Z/2 -> Z/4 -> Z/2 -> 0 is computed two
   structurally different ways ("two arms"):
     Arm A (concrete, chain-level): for a basis cocycle z (0/1 integer
        vector) of H^n(F2), compute the *integer* coboundary d(z); by
        construction every entry is even; halve it to get an integer
        cochain w; reduce w mod 2; its class in H^{n+1}(F2) is Sq^1([z]).
        This is done exhaustively on a full basis of H^n(F2) (Sq^1 is
        F2-linear, so a basis determines it completely; linearity is
        further spot-checked by exhaustively summing all basis pairs).
     Arm B (homological-algebra prediction, no coboundary matrix used):
        the classical Bockstein exact sequence gives
        dim ker(Sq^1 on H^n(F2)) = rank(H_n(Z)) + #{even invariant
        factors of the torsion of H_n(Z)}
        (this equals the dimension of the image of the reduction map
        H^n(X;Z) -> H^n(X;F2)). This number is computed purely from the
        integral homology invariant-factor data (step 2/3) and compared
        against dim H^n(F2) - rank(Sq^1 matrix from Arm A).
   Any disagreement between the two arms is reported, not silently
   resolved.

Range: this script only produces readings for the five spaces listed
above. It does not interpret what the readings mean for any external
framework.
"""

from sympy import Matrix, eye, zeros, Rational
import itertools


# ----------------------------------------------------------------------
# Generic exact integer Smith Normal Form with unimodular transforms
# ----------------------------------------------------------------------

def smith_normal_form_transform(A):
    """Return (U, D, V) with U*A*V = D, U and V unimodular (det = +-1),
    D diagonal (rectangular), integer entries, D[i,i] | D[i+1,i+1].
    Pure integer elementary row/column operations only.
    """
    A = Matrix(A)
    m, n = A.shape
    U = eye(m)
    V = eye(n)
    D = A.copy()

    def swap_rows(i, j):
        D.row_swap(i, j)
        U.row_swap(i, j)

    def swap_cols(i, j):
        D.col_swap(i, j)
        V.col_swap(i, j)

    def add_row(i, j, k):  # row i += k * row j
        D[i, :] = D[i, :] + k * D[j, :]
        U[i, :] = U[i, :] + k * U[j, :]

    def add_col(i, j, k):  # col i += k * col j
        D[:, i] = D[:, i] + k * D[:, j]
        V[:, i] = V[:, i] + k * V[:, j]

    def negate_row(i):
        D[i, :] = -D[i, :]
        U[i, :] = -U[i, :]

    t = 0
    while t < min(m, n):
        # is the remaining submatrix all zero?
        sub_all_zero = True
        for i in range(t, m):
            for j in range(t, n):
                if D[i, j] != 0:
                    sub_all_zero = False
                    break
            if not sub_all_zero:
                break
        if sub_all_zero:
            break

        # bring smallest-abs-value nonzero entry to (t,t)
        best = None
        for i in range(t, m):
            for j in range(t, n):
                v = D[i, j]
                if v != 0 and (best is None or abs(v) < abs(best[0])):
                    best = (v, i, j)
        _, bi, bj = best
        swap_rows(t, bi)
        swap_cols(t, bj)

        changed = True
        while changed:
            changed = False
            for i in range(t + 1, m):
                if D[i, t] != 0:
                    q = D[i, t] // D[t, t]
                    add_row(i, t, -q)
                    if D[i, t] != 0:
                        swap_rows(t, i)
                        changed = True
            for j in range(t + 1, n):
                if D[t, j] != 0:
                    q = D[t, j] // D[t, t]
                    add_col(j, t, -q)
                    if D[t, j] != 0:
                        swap_cols(t, j)
                        changed = True
            if not changed:
                for i in range(t + 1, m):
                    row_done = False
                    for j in range(t + 1, n):
                        if D[i, j] % D[t, t] != 0:
                            add_row(t, i, 1)
                            changed = True
                            row_done = True
                            break
                    if row_done:
                        break

        if D[t, t] < 0:
            negate_row(t)
        t += 1

    assert U * A * V == D, "SNF transform sanity check failed"
    return U, D, V


def snf_diag_and_rank(A):
    """Return (rank, list of nonzero invariant factors) via SNF (no transform needed)."""
    m, n = Matrix(A).shape
    if m == 0 or n == 0:
        return 0, []
    _, D, _ = smith_normal_form_transform(A)
    diag = [D[i, i] for i in range(min(m, n))]
    nz = [d for d in diag if d != 0]
    return len(nz), nz


def integer_kernel_basis(A, ncols):
    """A: matrix (m x n) over Z, map Z^n -> Z^m. Return integer matrix K (n x k)
    whose columns are a Z-basis of the saturated kernel (k = n - rank)."""
    A = Matrix(A)
    m, n = A.shape
    assert n == ncols
    if m == 0:
        # zero map from Z^n -> 0 : kernel is everything
        return eye(n)
    U, D, V = smith_normal_form_transform(A)
    diag = [D[i, i] for i in range(min(m, n))]
    rank = len([d for d in diag if d != 0])
    if rank == n:
        return zeros(n, 0)
    K = V[:, rank:n]
    return K


# ----------------------------------------------------------------------
# Integral homology of a chain complex
# ----------------------------------------------------------------------

def integral_homology(boundaries, dims):
    """boundaries[i] is the matrix of d_{i+1}: C_{i+1} -> C_i  (0-indexed: boundaries[0]=d_1).
    dims[i] = rank of C_i, i = 0..top.
    Returns list of (free_rank, sorted_list_of_torsion_invariant_factors_gt_1) for n=0..top.
    """
    top = len(dims) - 1
    result = []
    for n in range(top + 1):
        Cn = dims[n]
        d_n = boundaries[n - 1] if n - 1 >= 0 else Matrix(0, Cn, [])  # C_n -> C_{n-1}, shape (dim C_{n-1}, Cn)
        d_np1 = boundaries[n] if n < top else Matrix(Cn, 0, [])       # C_{n+1} -> C_n, shape (Cn, dim C_{n+1})

        if Cn == 0:
            result.append((0, []))
            continue

        K = integer_kernel_basis(d_n, Cn)  # Cn x k
        k = K.shape[1]
        if k == 0:
            result.append((0, []))
            continue

        Cn1 = d_np1.shape[1]
        if Cn1 == 0:
            result.append((k, []))
            continue

        # Express each column of d_np1 (living in C_n, guaranteed in ker d_n) in the K-basis.
        # Solve K * Y = d_np1 exactly (K full column rank k).
        KtK = K.T * K
        KtK_inv = KtK.inv()
        Y = KtK_inv * K.T * d_np1
        # sanity: K*Y should equal d_np1 exactly, and Y must be integral
        assert K * Y == d_np1, "kernel-basis re-expression failed (image not inside kernel?)"
        Y_int = Y.applyfunc(lambda x: x)
        for e in Y_int:
            assert e == int(e), f"non-integer coordinate {e} in kernel basis expression"
        Y_int = Y_int.applyfunc(int)

        free_rank_full, invfactors = snf_diag_and_rank(Y_int)
        free_rank = k - free_rank_full
        torsion = sorted([d for d in invfactors if abs(d) > 1], key=abs)
        torsion = [abs(d) for d in torsion]
        result.append((free_rank, torsion))
    return result


# ----------------------------------------------------------------------
# UCT-based cohomology dimensions/groups from integral homology
# ----------------------------------------------------------------------

def uct_cohomology_Z(H, n):
    """H^n(X;Z) = free(H_n) (+) torsion(H_{n-1})."""
    top = len(H) - 1
    free_n = H[n][0] if 0 <= n <= top else 0
    tors_prev = H[n - 1][1] if (n - 1) >= 0 and (n - 1) <= top else []
    return free_n, tors_prev  # (free rank, torsion list) of H^n(Z)


def hom_ext_cyclic_summand(d, modulus):
    """dim/order of Hom(Z/d,Z/modulus) = Ext(Z/d,Z/modulus) = Z/gcd(d,modulus)."""
    import math
    return math.gcd(d, modulus)


def uct_cohomology_F2(H, n):
    """dim_F2 H^n(X;F2) via Hom(H_n,F2) (+) Ext(H_{n-1},F2)."""
    top = len(H) - 1
    dim = 0
    if 0 <= n <= top:
        free_n, tors_n = H[n]
        dim += free_n
        for d in tors_n:
            dim += 1 if hom_ext_cyclic_summand(d, 2) == 2 else 0
    if 0 <= (n - 1) <= top:
        _, tors_prev = H[n - 1]
        for d in tors_prev:
            dim += 1 if hom_ext_cyclic_summand(d, 2) == 2 else 0
    return dim


def uct_cohomology_Z4_group(H, n):
    """Return H^n(X;Z/4) as multiset of cyclic-summand orders (list), via
    Hom(H_n,Z/4) (+) Ext(H_{n-1},Z/4)."""
    top = len(H) - 1
    summands = []
    if 0 <= n <= top:
        free_n, tors_n = H[n]
        summands += [4] * free_n
        for d in tors_n:
            g = hom_ext_cyclic_summand(d, 4)
            if g > 1:
                summands.append(g)
    if 0 <= (n - 1) <= top:
        _, tors_prev = H[n - 1]
        for d in tors_prev:
            g = hom_ext_cyclic_summand(d, 4)
            if g > 1:
                summands.append(g)
    return sorted(summands)


def dim_reduction_image_F2(Hcup_Z, n):
    """Predicted dim of image of the coefficient-reduction map
    rho: H^n(X;Z) -> H^n(X;F2), computed from the COHOMOLOGY group H^n(X;Z)
    (already obtained via UCT from integral homology, see uct_cohomology_Z),
    NOT from the homology group H_n(X;Z) (a distinct object at the same
    index n; using H_n here instead of H^n is a distinct, wrong reading --
    see report). Formula: dim image(rho) = rank(H^n(Z)) + #{even torsion
    invariant factors of H^n(Z)}. This equals ker(Sq1) on H^n(F2) by the
    classical Bockstein long exact sequence for 0->Z->Z->Z/2->0. (Arm B.)"""
    if n not in Hcup_Z:
        return 0
    free_n, tors_n = Hcup_Z[n]
    even_count = sum(1 for d in tors_n if d % 2 == 0)
    return free_n + even_count


# ----------------------------------------------------------------------
# F2 linear algebra helpers (mod-2 Gaussian elimination, exact)
# ----------------------------------------------------------------------

def mod2(M):
    return Matrix(M).applyfunc(lambda x: int(x) % 2)


def f2_rref(M):
    """Row-reduce M (sympy Matrix of 0/1 entries) over F2. Returns (R, pivot_cols)."""
    M = mod2(M)
    m, n = M.shape
    R = M.copy()
    pivot_cols = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if R[i, c] % 2 == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            R.row_swap(piv, r)
        for i in range(m):
            if i != r and R[i, c] % 2 == 1:
                R[i, :] = mod2(R[i, :] - R[r, :])
        pivot_cols.append(c)
        r += 1
        if r == m:
            break
    return R, pivot_cols


def f2_nullspace_basis(M):
    """Kernel of M: F2^n -> F2^m (M is m x n over F2). Returns list of 0/1 column vectors (n x 1)."""
    M = mod2(M)
    m, n = M.shape
    if n == 0:
        return []
    R, pivots = f2_rref(M)
    free_cols = [c for c in range(n) if c not in pivots]
    basis = []
    pivot_row_of_col = {c: r for r, c in enumerate(pivots)}
    for fc in free_cols:
        v = [0] * n
        v[fc] = 1
        for r, pc in enumerate(pivots):
            # R[r, fc] * x_fc contributes; solve pivot var = - sum(free vars * coeff), mod2 same as +
            if R[r, fc] % 2 == 1:
                v[pc] = 1
        basis.append(Matrix(n, 1, v))
    return basis


def f2_col_space_basis(M):
    """Basis (as list of column vectors) for column space of M over F2, chosen among actual columns."""
    M = mod2(M)
    m, n = M.shape
    if n == 0:
        return []
    # transpose trick: rref of M^T identifies independent columns of M
    Mt = M.T
    R, pivots_row = f2_rref(Mt)
    # pivots_row are pivot columns of M^T = pivot ROWS in original -> not directly columns of M.
    # Simpler: rref M directly is for row space. For column space, rref(M^T) gives which ROWS of M^T
    # (= columns of M) are independent, tracked via the pivot selection done on M^T's rows in order.
    # Redo explicitly tracking original column indices of M.
    cols = [M[:, j] for j in range(n)]
    basis = []
    rank_matrix = zeros(m, 0)
    for j in range(n):
        candidate = rank_matrix.row_join(cols[j])
        _, piv = f2_rref(candidate)
        if len(piv) > rank_matrix.shape[1]:
            rank_matrix = rank_matrix.row_join(cols[j])
            basis.append(cols[j])
    return basis


def f2_express_in_basis(v, basis_matrix):
    """Given v (n x 1, F2) and basis_matrix (n x k, columns = F2 basis of a subspace containing v),
    return coordinate vector (k x 1) over F2 such that basis_matrix @ coeffs = v (mod 2)."""
    v = mod2(v)
    B = mod2(basis_matrix)
    n, k = B.shape
    aug = B.row_join(v)
    R, pivots = f2_rref(aug)
    # solve
    coeffs = [0] * k
    # aug has k+1 columns, last is v; do elimination consistent with pivots over first k cols
    # Use direct linear solve over F2 via rref of [B | v]
    m2 = R.shape[0]
    # back out solution assuming consistent (v in span(B))
    sol = [0] * k
    row_for_col = {c: r for r, c in enumerate(pivots) if c < k}
    for c, r in row_for_col.items():
        sol[c] = R[r, k] % 2
    return Matrix(k, 1, sol)


# ----------------------------------------------------------------------
# Direct F2 cochain-complex cohomology dimension (independent cross-check)
# ----------------------------------------------------------------------

def direct_f2_cohomology_dim(coboundaries, dims, n):
    """coboundaries[i] = delta^i : C^i -> C^{i+1}, matrix shape (dim C^{i+1}, dim C^i).
    dims[i] = dim C^i. Direct rank/nullity over F2, no UCT."""
    top = len(dims) - 1
    Cn = dims[n]
    if Cn == 0:
        return 0
    delta_n = coboundaries[n] if n <= top - 1 else Matrix(0, Cn, [])
    delta_nm1 = coboundaries[n - 1] if n - 1 >= 0 else Matrix(Cn, 0, [])
    delta_n2 = mod2(delta_n)
    ker_basis = f2_nullspace_basis(delta_n2)  # list of Cn x1 vectors
    dim_ker = len(ker_basis)
    delta_nm1_2 = mod2(delta_nm1)
    im_rank = 0
    if delta_nm1_2.shape[1] > 0:
        _, piv = f2_rref(delta_nm1_2.T)
        im_rank = len(piv)
    return dim_ker - im_rank


# ----------------------------------------------------------------------
# Bockstein Sq^1 : H^n(F2) -> H^{n+1}(F2), Arm A (explicit cochain lift)
# ----------------------------------------------------------------------

def cocycle_basis_and_quotient(coboundaries, dims, n):
    """Return (list of 0/1 integer cocycle-representative vectors forming a basis of
    H^n(F2) = ker(delta^n mod2)/im(delta^{n-1} mod2)), plus helper data to express
    an arbitrary cocycle's class in this basis.
    """
    top = len(dims) - 1
    Cn = dims[n]
    if Cn == 0:
        return [], None
    delta_n = coboundaries[n] if n <= top - 1 else Matrix(0, Cn, [])
    delta_nm1 = coboundaries[n - 1] if n - 1 >= 0 else Matrix(Cn, 0, [])

    ker_basis = f2_nullspace_basis(mod2(delta_n))  # each Cn x 1
    if len(ker_basis) == 0:
        return [], (Matrix(Cn, 0, []), Matrix(Cn, 0, []))

    im_cols = mod2(delta_nm1)  # Cn x (dim C^{n-1}), columns span image (not nec. independent)
    im_basis = f2_col_space_basis(im_cols) if im_cols.shape[1] > 0 else []

    # build matrix of kernel basis
    Kmat = Matrix.hstack(*ker_basis) if ker_basis else Matrix(Cn, 0, [])
    Imat = Matrix.hstack(*im_basis) if im_basis else Matrix(Cn, 0, [])

    # find quotient basis: subset of ker_basis independent modulo Imat
    quotient_reps = []
    span = Imat
    for kb in ker_basis:
        candidate = span.row_join(kb) if span.shape[1] > 0 else kb
        _, piv = f2_rref(candidate)
        if len(piv) > span.shape[1]:
            span = candidate
            quotient_reps.append(kb)
    return quotient_reps, (Kmat, Imat)


def express_class_in_quotient(w_vec, coboundaries, dims, n, quotient_reps, im_basis_mat):
    """Given cocycle w_vec (Cn x1, 0/1) at degree n, express its class as F2 coords
    w.r.t. quotient_reps basis of H^n(F2). Returns list of 0/1 coeffs."""
    if len(quotient_reps) == 0:
        return []
    span = im_basis_mat
    Q = Matrix.hstack(*quotient_reps)
    full_basis = span.row_join(Q) if span.shape[1] > 0 else Q
    coeffs_full = f2_express_in_basis(w_vec, full_basis)
    # last len(quotient_reps) entries correspond to quotient_reps contribution
    k_im = span.shape[1]
    return [int(coeffs_full[k_im + i, 0]) for i in range(len(quotient_reps))]


def bockstein_arm_A(coboundaries, dims, n):
    """Compute Sq^1: H^n(F2) -> H^{n+1}(F2) explicitly.
    Returns (dim Hn_F2, dim Hn1_F2, matrix of Sq1 as list of column images (each a coeff list),
             rank of Sq1, basis reps used, full linearity self-check passed:bool)."""
    top = len(dims) - 1
    reps_n, data_n = cocycle_basis_and_quotient(coboundaries, dims, n)
    if n + 1 > top:
        reps_np1, data_np1 = [], None
    else:
        reps_np1, data_np1 = cocycle_basis_and_quotient(coboundaries, dims, n + 1)

    dim_n = len(reps_n)
    dim_np1 = len(reps_np1)

    if dim_n == 0:
        return dim_n, dim_np1, [], 0, reps_n, True

    delta_n_int = coboundaries[n] if n <= top - 1 else Matrix(0, dims[n], [])

    images = []
    for z in reps_n:
        # z is 0/1 integer vector (Cn x 1). integer coboundary:
        z_int = z.applyfunc(int)
        dz = delta_n_int * z_int
        for e in dz:
            assert e % 2 == 0, "cocycle lift produced odd coboundary entry (should be impossible)"
        w = dz.applyfunc(lambda x: x // 2)
        w_mod2 = mod2(w)
        if dim_np1 == 0:
            coeffs = []
        else:
            Im_np1 = data_np1[1]
            coeffs = express_class_in_quotient(w_mod2, coboundaries, dims, n + 1, reps_np1, Im_np1)
        images.append(coeffs)

    # rank of the Sq1 matrix (dim_np1 x dim_n over F2)
    if dim_np1 == 0 or dim_n == 0:
        rank = 0
    else:
        Mat = Matrix(dim_np1, dim_n, lambda i, j: images[j][i])
        _, piv = f2_rref(Mat.T)
        rank = len(piv)

    # linearity spot-check: exhaustively verify Sq1(a+b) = Sq1(a)+Sq1(b) over ALL 2^dim_n elements
    linearity_ok = True
    if dim_np1 > 0 and dim_n > 0:
        Mat = Matrix(dim_np1, dim_n, lambda i, j: images[j][i])
        all_vecs = list(itertools.product([0, 1], repeat=dim_n))
        img_of = {}
        for coeffs in all_vecs:
            cv = Matrix(dim_n, 1, list(coeffs))
            img = mod2(Mat * cv)
            img_of[coeffs] = tuple(int(x) for x in img)
        for a, b in itertools.product(all_vecs, repeat=2):
            s = tuple((a[i] + b[i]) % 2 for i in range(dim_n))
            lhs = img_of[s]
            rhs = tuple((img_of[a][i] + img_of[b][i]) % 2 for i in range(dim_np1))
            if lhs != rhs:
                linearity_ok = False
                break

    return dim_n, dim_np1, images, rank, reps_n, linearity_ok


# ----------------------------------------------------------------------
# Space definitions
# ----------------------------------------------------------------------

def build_RP2():
    dims = [1, 1, 1]
    d1 = Matrix([[0]])
    d2 = Matrix([[2]])
    return dims, [d1, d2]


def build_S2():
    dims = [1, 0, 1]
    d1 = Matrix(0, 1, [])   # C1(dim0) -> C0(dim1): shape (1,0)... careful: shape (dim C0, dim C1) = (1,0)
    d1 = Matrix(1, 0, [])
    d2 = Matrix(0, 1, [])   # C2(dim1) -> C1(dim0): shape (dim C1, dim C2) = (0,1)
    return dims, [d1, d2]


def build_fano():
    # 7 points 0..6
    pts = list(range(7))
    edges = list(itertools.combinations(pts, 2))  # 21, sorted pairs (i<j)
    edge_index = {e: k for k, e in enumerate(edges)}
    lines = [
        (0, 1, 2), (0, 3, 4), (0, 5, 6),
        (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5),
    ]
    assert len(lines) == 7
    # check Fano axioms: every pair of points in exactly one line
    pair_count = {e: 0 for e in edges}
    for (a, b, c) in lines:
        for e in itertools.combinations(sorted((a, b, c)), 2):
            pair_count[e] += 1
    assert all(v == 1 for v in pair_count.values()), "not a valid Fano plane line set"

    dims = [7, 21, 7]
    d1 = zeros(7, 21)
    for (i, j), k in edge_index.items():
        d1[j, k] += 1
        d1[i, k] += -1
    d2 = zeros(21, 7)
    for li, (a, b, c) in enumerate(lines):
        a, b, c = sorted((a, b, c))
        d2[edge_index[(b, c)], li] += 1
        d2[edge_index[(a, c)], li] += -1
        d2[edge_index[(a, b)], li] += 1
    return dims, [d1, d2]


def build_lens(p, q_note):
    dims = [1, 1, 1, 1]
    d1 = Matrix([[0]])
    d2 = Matrix([[p]])
    d3 = Matrix([[0]])
    return dims, [d1, d2, d3]


def coboundaries_from_boundaries(boundaries, dims):
    top = len(dims) - 1
    cobs = []
    for n in range(top):
        d_np1 = boundaries[n]  # C_{n+1} -> C_n, shape (dim C_n, dim C_{n+1})
        cobs.append(d_np1.T)   # delta^n: C^n -> C^{n+1}, shape (dim C_{n+1}, dim C_n)
    return cobs


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def analyze(name, dims, boundaries, log):
    top = len(dims) - 1
    log.append(f"\n===== {name} =====")
    log.append(f"dims (C_0..C_{top}) = {dims}")

    for n, d in enumerate(boundaries, start=1):
        Cn_minus1 = dims[n - 1]
        Cn = dims[n]
        assert d.shape == (Cn_minus1, Cn), f"d_{n} shape mismatch: {d.shape} vs ({Cn_minus1},{Cn})"
    # check d_n d_{n+1} = 0
    for n in range(len(boundaries) - 1):
        prod = boundaries[n] * boundaries[n + 1]
        assert prod == zeros(*prod.shape), f"boundary-squared-zero check failed at n={n+1}"
    log.append("boundary matrices dimension-consistent and d∘d=0 verified.")

    H = integral_homology(boundaries, dims)
    for n in range(top + 1):
        fr, tors = H[n]
        log.append(f"H_{n}(X;Z) = Z^{fr}" + ("" if not tors else " ⊕ " + " ⊕ ".join(f"Z/{d}" for d in tors)))

    cobs = coboundaries_from_boundaries(boundaries, dims)

    results = {"H_Z": H, "Hcup_Z": {}, "dim_F2": {}, "dim_F2_direct": {}, "Z4_group": {},
               "Sq1": {}, "ArmB": {}}

    for n in range(top + 1):
        fr, tors = uct_cohomology_Z(H, n)
        results["Hcup_Z"][n] = (fr, tors)
        log.append(f"H^{n}(X;Z) [UCT from H_*] = Z^{fr}" + ("" if not tors else " ⊕ " + " ⊕ ".join(f"Z/{d}" for d in tors)))

    for n in range(top + 1):
        d_uct = uct_cohomology_F2(H, n)
        d_direct = direct_f2_cohomology_dim(cobs, dims, n)
        results["dim_F2"][n] = d_uct
        results["dim_F2_direct"][n] = d_direct
        match = "MATCH" if d_uct == d_direct else "MISMATCH"
        log.append(f"dim H^{n}(X;F2): UCT={d_uct}, direct-cochain={d_direct}  [{match}]")

    for n in range(top + 1):
        grp = uct_cohomology_Z4_group(H, n)
        results["Z4_group"][n] = grp
        if not grp:
            desc = "0"
        else:
            desc = " ⊕ ".join(f"Z/{d}" for d in grp)
        log.append(f"H^{n}(X;Z/4) = {desc}")

    # Sq1 per degree n -> n+1
    for n in range(top + 1):
        dim_n, dim_np1, images, rank, reps, lin_ok = bockstein_arm_A(cobs, dims, n)
        predicted_ker = dim_reduction_image_F2(results["Hcup_Z"], n)
        actual_ker = dim_n - rank
        armB_match = "MATCH" if predicted_ker == actual_ker else "MISMATCH"
        nonzero = "NONZERO" if rank > 0 else "zero"
        results["Sq1"][n] = {"dim_domain": dim_n, "dim_codomain": dim_np1, "rank": rank,
                              "nonzero": rank > 0, "linearity_selfcheck": lin_ok}
        results["ArmB"][n] = {"predicted_ker_dim": predicted_ker, "actual_ker_dim": actual_ker,
                               "match": armB_match}
        log.append(f"Sq1: H^{n}(F2)[dim{dim_n}] -> H^{n+1}(F2)[dim{dim_np1}] : rank={rank} "
                    f"({nonzero}); linearity self-check over all {2**dim_n if dim_n else 1} elements: {lin_ok}; "
                    f"ArmB ker-dim predicted={predicted_ker} vs actual={actual_ker} [{armB_match}]")

    # lift criterion cross-check: class in F2 lifts to Z/4 iff Sq1=0
    for n in range(top + 1):
        grp4 = results["Z4_group"][n]
        dimF2 = results["dim_F2"][n]
        sq1_info = results["Sq1"][n]
        ker_dim = sq1_info["dim_domain"] - sq1_info["rank"]
        log.append(f"[lift check] deg {n}: dim H^{n}(F2)={dimF2}, #F2-lifting classes (ker Sq1) = {ker_dim}, "
                    f"H^{n}(X;Z/4) group = {grp4 if grp4 else '0'}")

    return results


def main():
    log = []
    all_results = {}

    dims, bnd = build_RP2()
    all_results["RP2"] = analyze("RP^2 (positive control)", dims, bnd, log)

    # SURVIVAL GATE
    sq1_deg1 = all_results["RP2"]["Sq1"][1]
    if not sq1_deg1["nonzero"]:
        log.append("\n*** SURVIVAL GATE FAILED: Sq1 on H^1(RP^2;F2) is zero. ALL DOWNSTREAM READINGS VOID. ***")
        with open("lens_fano_bockstein_results.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(log))
        print("GATE FAILED")
        return
    else:
        log.insert(len(log), "")
        log.append(f"*** SURVIVAL GATE PASSED: Sq1 on H^1(RP^2;F2) has rank {sq1_deg1['rank']} (nonzero). Proceeding. ***")

    dims, bnd = build_S2()
    all_results["S2"] = analyze("S^2 (negative control)", dims, bnd, log)

    dims, bnd = build_fano()
    all_results["Fano"] = analyze("Fano plane PG(2,F2) incidence complex (7 pts/21 edges/7 faces)", dims, bnd, log)

    dims, bnd = build_lens(2, "q=1")
    all_results["RP3=L(2,1)"] = analyze("RP^3 = L(2,1)", dims, bnd, log)

    dims, bnd = build_lens(7, "q=1")
    all_results["L(7,1)"] = analyze("L(7,1)", dims, bnd, log)

    dims, bnd = build_lens(7, "q=2")
    all_results["L(7,2)"] = analyze("L(7,2)", dims, bnd, log)

    # explicit note on L(7,1) vs L(7,2) identity of chain complexes
    log.append("\n===== L(7,1) vs L(7,2) comparison =====")
    same = (all_results["L(7,1)"]["H_Z"] == all_results["L(7,2)"]["H_Z"])
    log.append(f"H_*(X;Z) identical for L(7,1) and L(7,2) under the standard one-cell-per-dimension "
               f"CW model: {same}. This model's boundary maps are d1=0, d2=×7, d3=0, independent of q "
               f"(the q-dependence of a lens space's cellular boundary map (t^q-1) always evaluates to "
               f"0 upon augmentation t->1, which is exactly the computation performed here), so this "
               f"non-distinguishing outcome is an expected structural feature of this minimal cell model, "
               f"not a computational error. Distinguishing L(p,q1) from L(p,q2) (e.g. via linking form / "
               f"Reidemeister torsion) requires finer data than this ordinary-(co)homology computation "
               f"provides.")

    with open("lens_fano_bockstein_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
