"""
Nilpotent flag periods: how many stages of "image lands inside kernel" a carrier supports.

Question computed here
----------------------
An involution sigma over char 2 satisfies (sigma - id)^2 = 0, so the chain
im(N) subset ker(N) has exactly ONE nesting stage (N := sigma - id).
If a carrier is to support SEVERAL stages -- image of stage j sitting inside
the kernel of a later stage -- the operator must be nilpotent of index > 2.

This script measures, on the framework's own carrier GL(3,F2) (168 elements,
the same object used by involution_census), the full flag

    0 = im N^k  subset ... subset im N^1 subset im N^0 = V
    0 = ker N^0 subset ... subset ker N^k = V     (when N nilpotent of index k)

and reports, per stage j:
    dim im N^j , dim ker N^(k-j) , and the residue  dim ker N^(k-j) - dim im N^j.

The residue is the "no-source remainder" quantity: it is zero exactly when the
flag is exact at that stage.

Scope / caveats
---------------
* N = g - id is nilpotent over F2 iff g has 2-power order. Elements of order 3
  and 7 in GL(3,F2) are excluded from the flag statistics for that reason, and
  are counted separately.
* char-0 control reproduces the standard splitting: when 2 is invertible the
  involution case gives ker + im = V as a direct sum, residue 0, H = 0.
* The n-sweep constructs a single Jordan block of size n directly rather than
  enumerating GL(n,F2), which is infeasible past n = 4.
* No claim is made here about transcendence or about interfaces. This script
  reports dimensions only.
"""

from fractions import Fraction


OUT = []


def emit(line=""):
    OUT.append(str(line))


# ---------------------------------------------------------------- F2 linear algebra
# A matrix over F2 is a tuple of n ints; row i is a bitmask over columns.

def mat_mul(a, b, n):
    out = []
    for i in range(n):
        acc = 0
        row = a[i]
        for j in range(n):
            if (row >> j) & 1:
                acc ^= b[j]
        out.append(acc)
    return tuple(out)


def mat_add(a, b, n):
    return tuple(a[i] ^ b[i] for i in range(n))


def identity(n):
    return tuple(1 << i for i in range(n))


def rank_f2(mat, n):
    rows = [r for r in mat]
    rank = 0
    for col in range(n):
        pivot = None
        for i in range(rank, n):
            if (rows[i] >> col) & 1:
                pivot = i
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(n):
            if i != rank and ((rows[i] >> col) & 1):
                rows[i] ^= rows[rank]
        rank += 1
    return rank


def mat_order(g, n, cap=64):
    idm = identity(n)
    cur = g
    for k in range(1, cap + 1):
        if cur == idm:
            return k
        cur = mat_mul(cur, g, n)
    return None


def nilpotency_index(nmat, n):
    """smallest k with N^k = 0, or None if N is not nilpotent."""
    zero = tuple(0 for _ in range(n))
    cur = identity(n)
    for k in range(0, n + 2):
        if cur == zero:
            return k
        cur = mat_mul(cur, nmat, n)
    return None


def power_ranks(nmat, n, upto):
    """rank of N^j for j = 0..upto"""
    ranks = []
    cur = identity(n)
    for j in range(upto + 1):
        ranks.append(rank_f2(cur, n))
        cur = mat_mul(cur, nmat, n)
    return ranks


def jordan_type(ranks, n):
    """block sizes of a nilpotent operator, from the rank sequence.
    #(blocks of size >= j) = r_(j-1) - r_j"""
    counts = []
    for j in range(1, len(ranks)):
        counts.append(ranks[j - 1] - ranks[j])
    sizes = []
    for j in range(len(counts)):
        nxt = counts[j + 1] if j + 1 < len(counts) else 0
        sizes.extend([j + 1] * (counts[j] - nxt))
    return tuple(sorted(sizes, reverse=True))


def enumerate_gl(n):
    total = 1 << (n * n)
    out = []
    for code in range(total):
        rows = tuple((code >> (n * i)) & ((1 << n) - 1) for i in range(n))
        if rank_f2(rows, n) == n:
            out.append(rows)
    return out


# ---------------------------------------------------------------- part 1
def part1():
    n = 3
    gl = enumerate_gl(n)
    emit("=" * 72)
    emit("PART 1 -- GL(3,F2): flag depth per element order")
    emit("=" * 72)
    emit("|GL(3,F2)| = %d   (expected 168)" % len(gl))
    emit("")

    by_order = {}
    for g in gl:
        o = mat_order(g, n)
        by_order.setdefault(o, []).append(g)

    emit("element order -> count")
    for o in sorted(by_order):
        emit("  order %-2d : %3d" % (o, len(by_order[o])))
    emit("")

    emit("N := g - id  (= g + id over F2).  N nilpotent iff order is a power of 2.")
    emit("")
    header = ("order", "count", "nilp k", "Jordan type", "flag: dim im N^j (j=0..k)",
              "flag: dim ker N^(k-j)", "residue per stage")
    emit("%-6s %-6s %-7s %-12s %-26s %-22s %s" % header)
    emit("-" * 118)

    summary = {}
    for o in sorted(by_order):
        sigs = {}
        for g in by_order[o]:
            nm = mat_add(g, identity(n), n)
            k = nilpotency_index(nm, n)
            if k is None:
                sigs.setdefault(("not nilpotent",), 0)
                sigs[("not nilpotent",)] += 1
                continue
            ranks = power_ranks(nm, n, k)
            jt = jordan_type(ranks, n)
            im_dims = tuple(ranks[j] for j in range(k + 1))
            ker_dims = tuple(n - ranks[k - j] for j in range(k + 1))
            resid = tuple(ker_dims[j] - im_dims[j] for j in range(k + 1))
            sigs.setdefault((k, jt, im_dims, ker_dims, resid), 0)
            sigs[(k, jt, im_dims, ker_dims, resid)] += 1
        for sig, cnt in sorted(sigs.items(), key=lambda kv: -kv[1]):
            if sig == ("not nilpotent",):
                emit("%-6d %-6d %-7s %-12s %-26s %-22s %s"
                     % (o, cnt, "-", "-", "N not nilpotent", "-", "-"))
                continue
            k, jt, im_dims, ker_dims, resid = sig
            emit("%-6d %-6d %-7d %-12s %-26s %-22s %s"
                 % (o, cnt, k, str(jt), str(im_dims), str(ker_dims), str(resid)))
            summary[(o, jt)] = (k, im_dims, ker_dims, resid, cnt)
    emit("")
    emit("Reading key:")
    emit("  residue[j] = dim ker N^(k-j) - dim im N^j.")
    emit("  residue[j] = 0  <=>  im N^j = ker N^(k-j) exactly, i.e. flag exact at stage j.")
    emit("  residue[j] > 0  <=>  a subspace of the kernel with no source in that image.")
    emit("")
    return summary


# ---------------------------------------------------------------- part 2
def part2():
    emit("=" * 72)
    emit("PART 2 -- char-0 control: does the same phenomenon survive when 1/2 exists?")
    emit("=" * 72)
    emit("Reproduces the transposition (e1 e2) acting on Z^3 / Q^3.")
    emit("")

    # sigma = transposition (e1 e2) on Q^3
    sigma = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    idm = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
    nmat = [[Fraction(sigma[i][j] - idm[i][j]) for j in range(3)] for i in range(3)]

    def rank_q(m):
        rows = [r[:] for r in m]
        r = 0
        for c in range(3):
            piv = None
            for i in range(r, 3):
                if rows[i][c] != 0:
                    piv = i
                    break
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            pv = rows[r][c]
            rows[r] = [x / pv for x in rows[r]]
            for i in range(3):
                if i != r and rows[i][c] != 0:
                    f = rows[i][c]
                    rows[i] = [rows[i][j] - f * rows[r][j] for j in range(3)]
            r += 1
        return r

    def matmul_q(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    rk1 = rank_q(nmat)
    n2 = matmul_q(nmat, nmat)
    rk2 = rank_q(n2)
    emit("over Q:  dim im(sigma-id) = %d   dim ker(sigma-id) = %d   rank((sigma-id)^2) = %d"
         % (rk1, 3 - rk1, rk2))
    emit("  (sigma-id)^2 = -2(sigma-id)  =>  nonzero whenever 2 is invertible")
    emit("  => N is NOT nilpotent over Q; there is no flag, only a direct-sum splitting.")
    emit("  dim im + dim ker = %d + %d = 3  => ker (+) im = V, residue 0, H = 0  [cancelling type]"
         % (rk1, 3 - rk1))
    emit("")

    # over Z with 2 not invertible: reproduce the H = Z/2 reading
    emit("over Z (2 not invertible): ker(sigma-id) = {(a,a,c)}, im(sigma-id) = {(t,-t,0)}")
    emit("  ker/im is not free; the obstruction is exactly the missing 1/2.")
    emit("")
    emit("over F2: (sigma-id)^2 = 2(id-sigma) = 0  => N IS nilpotent, index 2, flag appears.")
    emit("")
    emit("=> the multi-stage flag is a char-2 phenomenon. Switch of coefficient ring,")
    emit("   not switch of operator.")
    emit("")


# ---------------------------------------------------------------- part 3
def part3():
    emit("=" * 72)
    emit("PART 3 -- how deep can the flag go as the carrier dimension grows?")
    emit("=" * 72)
    emit("Single Jordan block J_n over F2, g = I + J_n.")
    emit("")
    emit("%-4s %-10s %-8s %-28s %-24s %s"
         % ("n", "ord(g)", "nilp k", "dim im N^j (j=0..k)", "dim ker N^(k-j)", "residue"))
    emit("-" * 104)
    for n in range(2, 9):
        nm = tuple((1 << (i - 1)) if i >= 1 else 0 for i in range(n))
        g = mat_add(nm, identity(n), n)
        o = mat_order(g, n, cap=512)
        k = nilpotency_index(nm, n)
        ranks = power_ranks(nm, n, k)
        im_dims = tuple(ranks[j] for j in range(k + 1))
        ker_dims = tuple(n - ranks[k - j] for j in range(k + 1))
        resid = tuple(ker_dims[j] - im_dims[j] for j in range(k + 1))
        emit("%-4d %-10s %-8d %-28s %-24s %s"
             % (n, str(o), k, str(im_dims), str(ker_dims), str(resid)))
    emit("")
    emit("Reading: for a SINGLE Jordan block the residue vector is identically zero")
    emit("  => im N^j = ker N^(k-j) at every stage: the flag is exact throughout.")
    emit("  Flag depth k = n: capped by the carrier dimension, not by the operator.")
    emit("  Element order = 2^ceil(log2(n)): order grows only at powers of 2.")
    emit("")


# ---------------------------------------------------------------- part 4
def part4(summary):
    emit("=" * 72)
    emit("PART 4 -- where the residue comes from: block count")
    emit("=" * 72)
    emit("For nilpotent N of index k on F2^n with Jordan type (b1 >= b2 >= ...):")
    emit("  dim ker N = number of blocks.")
    emit("  CLAIM (scoped): for k >= 2, residue vanishes at every stage <=> exactly one block.")
    emit("")
    emit("  SCOPE IS LOAD-BEARING. N = 0 (index k = 1) has as many blocks as n and still")
    emit("  reports zero residue, because a k = 1 flag has no intermediate stage at which")
    emit("  it could fail. The unscoped claim is false and the counterexample is in the")
    emit("  table below, not outside it.")
    emit("")
    emit("Checked exhaustively on all nilpotent N arising in GL(3,F2):")
    n_in, n_out = 0, 0
    for (o, jt), (k, im_d, ker_d, resid, cnt) in sorted(summary.items()):
        blocks = len(jt)
        allzero = all(x == 0 for x in resid)
        if k >= 2:
            agrees = (blocks == 1) == allzero
            n_in += 1
            tag = "in scope, agrees" if agrees else "IN SCOPE, DISAGREES"
        else:
            n_out += 1
            tag = "out of scope (k=1, degenerate)"
        emit("  order %-2d  type %-10s  k=%d  blocks=%d  count=%-4d  residue=%-14s exact=%-6s %s"
             % (o, str(jt), k, blocks, cnt, str(resid), allzero, tag))
    emit("")
    emit("  in-scope cases checked: %d   out-of-scope: %d" % (n_in, n_out))
    emit("  Within GL(3,F2) the in-scope cases are only k=2 and k=3, i.e. n=3 admits")
    emit("  exactly two nondegenerate flag depths. This is a small sample, not a proof.")
    emit("")


def part5():
    emit("=" * 72)
    emit("PART 5 -- at which carrier size do kernel and image stop being the same set?")
    emit("=" * 72)
    emit("Single Jordan block J_n over F2, N = J_n. Compares ker N against im N directly")
    emit("(stage 1 only, not the k-j pairing used above).")
    emit("")
    emit("%-4s %-10s %-10s %-14s %-10s %s"
         % ("n", "dim ker N", "dim im N", "ker == im ?", "gap", "im subset ker ?"))
    emit("-" * 76)
    for n in range(2, 9):
        nm = tuple((1 << (i - 1)) if i >= 1 else 0 for i in range(n))
        rk = rank_f2(nm, n)
        dim_im, dim_ker = rk, n - rk
        # basis of im N is e_0..e_{n-2}; ker N is <e_0>. compare as sets via containment tests.
        n2 = mat_mul(nm, nm, n)
        im_in_ker = (rank_f2(n2, n) == 0)
        same = (dim_im == dim_ker) and im_in_ker
        emit("%-4d %-10d %-10d %-14s %-10d %s"
             % (n, dim_ker, dim_im, str(same), abs(dim_im - dim_ker), str(im_in_ker)))
    emit("")
    emit("Reading: for a single block, dim ker N = 1 always (one block = one kernel line),")
    emit("  while dim im N = n-1. They coincide only at n = 2, and the gap is n-2.")
    emit("  im N subset ker N requires N^2 = 0, which for a single block holds only at n <= 2.")
    emit("  So at n = 2 the kernel and the image are literally the same one-dimensional")
    emit("  subspace; from n = 3 on they are distinct subspaces, and neither contains the")
    emit("  other (im has dim n-1 > 1 = dim ker).")
    emit("")
    emit("  NOT concluded here: whether this n = 2 -> n = 3 transition is the same event as")
    emit("  any framework statement about A0. This section reports dimensions only.")
    emit("")


def part6():
    emit("=" * 72)
    emit("PART 6 -- scoped claim retested exhaustively on GL(4,F2)")
    emit("=" * 72)
    emit("HISTORY OF THIS TEST -- the first claim was falsified here, by this table.")
    emit("  claim v1: for k >= 2, residue vanishes everywhere <=> exactly ONE Jordan block.")
    emit("  FALSIFIED on n=4 by Jordan type (2,2): two blocks, residue (0,0,0), exact.")
    emit("  210 elements of GL(4,F2) violate v1. n=3 could not see this: (2,2) needs n>=4.")
    emit("")
    emit("  claim v2 (tested below): residue vanishes at every stage")
    emit("                           <=> all Jordan blocks have EQUAL size.")
    emit("  v2 needs no k>=2 scope guard: the k=1 case (1,1,...,1) has equal sizes too.")
    emit("")
    n = 4
    gl = enumerate_gl(n)
    emit("|GL(4,F2)| = %d   (expected 20160)" % len(gl))
    emit("")
    sigs = {}
    nonnilp = 0
    for g in gl:
        nm = mat_add(g, identity(n), n)
        k = nilpotency_index(nm, n)
        if k is None:
            nonnilp += 1
            continue
        ranks = power_ranks(nm, n, k)
        jt = jordan_type(ranks, n)
        im_dims = tuple(ranks[j] for j in range(k + 1))
        ker_dims = tuple(n - ranks[k - j] for j in range(k + 1))
        resid = tuple(ker_dims[j] - im_dims[j] for j in range(k + 1))
        o = mat_order(g, n, cap=64)
        key = (k, jt, o, resid)
        sigs[key] = sigs.get(key, 0) + 1

    emit("%-7s %-14s %-7s %-8s %-24s %-8s %s"
         % ("nilp k", "Jordan type", "ord(g)", "blocks", "residue per stage", "exact", "verdict"))
    emit("-" * 100)
    agree = disagree = out_of_scope = 0
    for (k, jt, o, resid), cnt in sorted(sigs.items()):
        blocks = len(jt)
        allzero = all(x == 0 for x in resid)
        uniform = (len(set(jt)) == 1)
        ok = uniform == allzero
        if ok:
            agree += cnt
            verdict = "v2 agrees  (x%d)" % cnt
        else:
            disagree += cnt
            verdict = "v2 DISAGREES  (x%d)" % cnt
        if (blocks == 1) != allzero:
            out_of_scope += cnt
        emit("%-7d %-14s %-7s %-8d %-24s %-8s %s"
             % (k, str(jt), str(o), blocks, str(resid), str(allzero), verdict))
    emit("")
    emit("nilpotent elements: %d   non-nilpotent (order not a power of 2): %d"
         % (len(gl) - nonnilp, nonnilp))
    emit("v2 agreeing: %d   v2 DISAGREEING: %d   (elements that falsified v1: %d)"
         % (agree, disagree, out_of_scope))
    emit("")
    emit("Also recorded: ord(g) vs k. Prediction ord(g) = 2^ceil(log2 k).")
    seen = {}
    for (k, jt, o, resid), cnt in sigs.items():
        seen.setdefault(k, set()).add(o)
    for k in sorted(seen):
        pred = 1
        while pred < k:
            pred *= 2
        emit("  k=%d -> observed ord(g) in %s   predicted %d   %s"
             % (k, sorted(seen[k]), pred,
                "match" if seen[k] == {pred} else "MISMATCH"))
    emit("")
    emit("  => the element order is NOT the flag depth. It is the smallest power of 2")
    emit("     that covers the depth, because g^(2^s) = I + N^(2^s) in characteristic 2.")
    emit("     k = 3 and k = 4 both give order 4; the order cannot tell them apart.")
    emit("")


def main():
    emit("nilpotent_flag_periods.py -- measured output")
    emit("")
    summary = part1()
    part2()
    part3()
    part4(summary)
    part5()
    part6()
    emit("=" * 72)
    emit("NOT COMPUTED HERE (registered, not answered)")
    emit("=" * 72)
    emit("* whether any of these flag stages corresponds to an interface in the")
    emit("  framework sense; this script measures dimensions only.")
    emit("* any statement about transcendental numbers. Nothing in this file")
    emit("  touches transcendence.")
    emit("* the char-0 side beyond the single transposition control above.")

    text = "\n".join(OUT) + "\n"
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
