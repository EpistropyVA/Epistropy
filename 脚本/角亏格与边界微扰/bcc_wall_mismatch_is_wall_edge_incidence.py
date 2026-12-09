"""bcc_wall_mismatch_is_wall_edge_incidence.py

算什么
    单墙湮灭引理（边界层析 §1.5 桥引理 M·V = 0）的一般 L 证明所用的两条恒等式，在有限 L 上整数逐元核对：
      (E1)  A_open + 3I = NᵀN
            N := 开盒面复形的边–面关联阵（行 = 边，即两顶点；列 = 三角面）。
            依据：面邻接 A_open 定义为「两面共两顶点」（bcc_lemma_A_prime_exact.build_open，
            与 bcc_exact_rational_L4L5_saturation.py 同一规则）；三角面恰三条边，两面至多共一边。
      (E2)  B_x = N_wallᵀ N_wall
            B_x := 单轴镜像 S=(x) 的失配分量 B_S[i,j] = A_torus(face_i, g_x·face_j)（环面 N=2L，
            构造逐字取自 bcc_lemma_A_prime_exact.py，不改）；N_wall := N 中两顶点都落在墙平面
            x=0 或 x=L（角点坐标）上的那些边的行。依据：g_x 逐点固定墙平面 ⟹ 开面与镜像面共一边
            ⟺ 两面共一条墙边。y、z 两轴同法。
    由 (E1)(E2) 与 |S|≥2 的 B_S ≡ 0（跳跃纯轴向，同时核对）得：
      V := ker(A_open+3I) = ker N ⟹ N_wall V = 0 ⟹ B_S V = 0 ⟹ M·V = 0；
      A_quot + 3I = NᵀN + M，两项半正定 ⟹ ker(A_quot+3I) = ker N ∩ ker M = V。
    另报两侧 −3 本征空间维数（mod p 秩；L=3 另以 QQ 精确秩复核）作数值对账。

辖域
    L = 3, 4, 5, 6 核 (E1)(E2) 与 |S|≥2 为零（整数逐元，精确，稀疏存储）；维数对账 L = 3, 4
    （mod p，p = 1000003；L=3 另 QQ）。两条恒等式由构造成立、不依赖 L；所测 L 核的是构造如所述，
    不是引理的辖域。复用 bcc_lemma_A_prime_exact.py 的 build_open / build_torus / reflect_face_multi /
    NONTRIVIAL_SUBSETS（同目录，不改）。

预注册（先写后跑）
    G1  每个 L、每个轴：A_open+3I == NᵀN 且 B_axis == N_wall(axis)ᵀ N_wall(axis)，整数逐元。FAIL 格：任一 False。
    G2  每个 L：|S|≥2 的 B_S 全零。FAIL 格：任一 nnz > 0。
    G3  L=3,4：nullity(A_quot+3I) == nullity(A_open+3I) == 6L²(L−1)。FAIL 格：任一不等。
    G4  B_x 的胞块：近墙胞 (0,j,k) 的 20×20 块 == T_xᵀT_x/3，远墙胞 (L−1,j,k) 的块 == T_xT_xᵀ/3，
        对全部 j,k（T_x[f,g] := 胞 (0,0,0) 与 (1,0,0) 的面共一边，面序 ＝ bc_faces 序）。FAIL 格：任一胞不等。
    ARM（证伪臂）墙平面换成内部平面 x=1：N_intᵀN_int == B_x 必须为 False。
        为 True ⟹ (E2) 的比对无判别力，G1 作废。
结果写 bcc_wall_mismatch_is_wall_edge_incidence_results.txt（同目录），首行为判词。
"""
import io
import itertools
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcc_lemma_A_prime_exact as m  # noqa: E402  (same-directory reuse, unmodified)

OUT = os.path.join(HERE, "bcc_wall_mismatch_is_wall_edge_incidence_results.txt")
LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def build_BS(L):
    open_faces, owner_bc, A_open = m.build_open(L)
    n = A_open.shape[0]
    A_open = sp.csr_matrix(A_open)
    tidx, tadj, canon = m.build_torus(2 * L)
    otidx = [tidx[canon(f)] for f in open_faces]
    B = {}
    for S in m.NONTRIVIAL_SUBSETS:
        img = [tidx[canon(m.reflect_face_multi(f, S))] for f in open_faces]
        pos = {t: j for j, t in enumerate(img)}
        r, c = [], []
        for i in range(n):
            for t in tadj[otidx[i]]:
                j = pos.get(t)
                if j is not None:
                    r.append(i)
                    c.append(j)
        B[S] = sp.csr_matrix((np.ones(len(r), dtype=np.int64), (r, c)), shape=(n, n))
    return open_faces, A_open, B


def incidence(faces, keep):
    rows = {}
    for idx, f in enumerate(faces):
        for e in itertools.combinations(sorted(f, key=repr), 2):
            if keep(e):
                rows.setdefault(frozenset(e), []).append(idx)
    r, c = [], []
    for k, fl in enumerate(rows.values()):
        r.extend([k] * len(fl))
        c.extend(fl)
    return sp.csr_matrix((np.ones(len(r), dtype=np.int64), (r, c)), shape=(len(rows), len(faces)))


def same(X, Y):
    D = (X - Y).tocsr()
    D.eliminate_zeros()
    return D.nnz == 0


def on_plane(e, axis, val):
    # corner vertex tag ('c', x, y, z); bc vertices never lie on a corner-coordinate plane
    return all(v[0] == 'c' and v[1 + axis] == val for v in e)


def nullity_modp(Mt, p=1000003):
    A = (np.asarray(Mt) % p).astype(np.int64).copy()
    nr, nc = A.shape
    r = 0
    for c in range(nc):
        piv = None
        for i in range(r, nr):
            if A[i, c] % p:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        col = A[:, c].copy()
        col[r] = 0
        nz = np.nonzero(col)[0]
        if len(nz):
            A[nz] = (A[nz] - np.outer(col[nz], A[r])) % p
        r += 1
        if r == nr:
            break
    return nc - r


def nullity_QQ(Mt):
    from sympy import Rational
    from sympy.polys.domains import QQ
    from sympy.polys.matrices import DomainMatrix
    Mt = np.asarray(Mt)
    n = Mt.shape[0]
    dm = DomainMatrix.from_list_sympy(n, n, [[Rational(int(x)) for x in row] for row in Mt]).convert_to(QQ)
    return n - dm.rank()


def main():
    t0 = time.time()
    log("BCC single-wall mismatch = wall-edge incidence Gram; open face adjacency = edge-face incidence Gram")
    log("Preregistered: G1 (E1,E2 per axis) · G2 (|S|>=2 zero) · G3 (nullity equality, L=3,4) · G4 (wall cell blocks = T_x^T T_x/3, T_x T_x^T/3) · ARM (x=1 plane must NOT match)")
    verdict = {"G1": True, "G2": True, "G3": True, "G4": True, "ARM": True}
    for L in (3, 4, 5, 6):
        t1 = time.time()
        faces, A_open, B = build_BS(L)
        n = A_open.shape[0]
        I3 = 3 * sp.identity(n, dtype=np.int64, format="csr")
        N = incidence(faces, lambda e: True)
        e1 = same((N.T @ N).tocsr(), A_open + I3)
        line = f"L={L}: n={n} edges={N.shape[0]} | E1 A_open+3I==N^T N: {e1}"
        g1 = e1
        for axis, S in enumerate(m.NONTRIVIAL_SUBSETS[:3]):
            Nw = incidence(faces, lambda e, a=axis: on_plane(e, a, 0) or on_plane(e, a, L))
            e2 = same((Nw.T @ Nw).tocsr(), B[S])
            g1 = g1 and e2
            line += f" | E2 axis{axis} (wall edges {Nw.shape[0]}): {e2}"
        log(line)
        hi = {S: int(B[S].nnz) for S in m.NONTRIVIAL_SUBSETS[3:]}
        g2 = all(v == 0 for v in hi.values())
        log(f"      |S|>=2 nnz: {hi} -> {'zero' if g2 else 'NONZERO'}")
        Ni = incidence(faces, lambda e: on_plane(e, 0, 1))
        arm_equal = same((Ni.T @ Ni).tocsr(), B[m.NONTRIVIAL_SUBSETS[0]])
        log(f"      ARM interior plane x=1: N_int^T N_int == B_x ? {arm_equal} (must be False)")
        verdict["G1"] &= g1
        verdict["G2"] &= g2
        verdict["ARM"] &= (not arm_equal)
        f0, f1 = m.bc_faces(0, 0, 0), m.bc_faces(1, 0, 0)
        Tx = np.array([[1 if len(a & b) == 2 else 0 for b in f1] for a in f0], dtype=np.int64)
        near, far = (Tx.T @ Tx), (Tx @ Tx.T)
        assert (near % 3 == 0).all() and (far % 3 == 0).all()
        near, far = near // 3, far // 3
        Bx = B[m.NONTRIVIAL_SUBSETS[0]].tocsr()
        g4 = True
        for j, k in itertools.product(range(L), repeat=2):
            for i, ref in ((0, near), (L - 1, far)):
                c = (i * L + j) * L + k
                blk = Bx[20 * c:20 * c + 20, 20 * c:20 * c + 20].toarray()
                g4 = g4 and np.array_equal(blk, ref)
        log(f"      G4 B_x cell blocks: near-wall == T_x^T T_x/3 and far-wall == T_x T_x^T/3 for all {L*L} (j,k): {g4}")
        verdict["G4"] = verdict.get("G4", True) and g4
        if L in (3, 4):
            Mmis = sum(B.values())
            open3 = (A_open + I3).toarray()
            quot3 = (A_open + Mmis + I3).toarray()
            no = nullity_modp(open3)
            nq = nullity_modp(quot3)
            target = 6 * L * L * (L - 1)
            msg = f"      G3 nullity mod p: open={no} quot={nq} 6L^2(L-1)={target}"
            ok = (no == nq == target)
            if L == 3:
                nqq = nullity_QQ(quot3)
                msg += f" | quot exact QQ={nqq}"
                ok = ok and (nqq == target)
            log(msg)
            verdict["G3"] &= ok
        log(f"      elapsed {time.time() - t1:.1f}s")
    allpass = all(verdict.values())
    head = ("VERDICT: " + ("ALL PASS" if allpass else "FAIL") + " -- " +
            " · ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict.items()))
    log("")
    log(head)
    log("Reading: E1,E2 hold entrywise at every tested L and axis; with |S|>=2 zero and both summands PSD,")
    log("ker(A_quot+3I) = ker N ∩ ker M = ker N = ker(A_open+3I). E1,E2 are by construction (L enters only")
    log("through which faces exist); the tested L check the construction, they are not the scope of the lemma.")
    log(f"Total {time.time() - t0:.1f}s")
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join([head] + LOG) + "\n")


if __name__ == "__main__":
    main()
