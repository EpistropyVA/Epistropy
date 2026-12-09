# -*- coding: utf-8 -*-
r"""
does_torus_homology_rank_forbid_the_W2_168.py

算什么：W^2 单份 K1（7 顶点环面 T，V7/E21/F14）的 966 个不相交非空对 (A,B)，
令 X = K1[A] ∪ K1[B]（诱导子复形之并），算
    r(A,B) = rank_F2 ( im( H_1(X;F2) -> H_1(T;F2) ) ) ∈ {0,1,2}，
并问：168 签名成员是否恰是 r = 2 的那些；r = 2 的对在真嵌入下是否一律「存在 O」为假。

判据（推导，非脚本产出）：
  T ⊂ S^3 把 S^3 分成 W1, W2。Mayer–Vietoris 且 H_1(S^3)=H_2(S^3)=0 ⟹
  H_1(T) ≅ H_1(W1) ⊕ H_1(W2)，F2 系数下两边各秩 1 ⟹ ker(H_1(T)->H_1(W_i)) 秩 1。
  若 L = K1 ∪ O*K1[A] ∪ O*K1[B] 实在化（弱口径），O*X 只在 X 处碰 T、其余落在 O 所在的一侧 W，
  且可缩 ⟹ im(H_1(X)->H_1(T)) ⊂ ker(H_1(T)->H_1(W)) ⟹ r ≤ 1。
  ⟹ 定理形：r = 2 ⟹ 对 K1 的任一嵌入、任一 O，L 不实在化。
  辖域：只对闸 0 PASS 的真嵌入成立（K1 自身穿模的实现 A/B 不适用）。

公式：
  Z1(X) = ker(∂1 限制在 X 的棱上)，B1(T) = im(∂2)（14 面边界），
  r = rank(Z1(X) + B1(T)) − rank(B1(T))。

臂：
  位掩码消元 与 galois.GF(2) 矩阵秩 两条独立实现，逐对比对。
  掩码对账：对若干真嵌入坐标（does_W2_168_stay_out_under_every_torus_embedding_results.txt
  第 2 节，类 1 = Császár）现算 966 位「存在 O」掩码（弱口径，调该脚本的 run_eval），
  检查 r = 2 的对是否全为 0。

预注册 · 哪一格会 FAIL：
  闸 H1：rank H_1(T;F2) ≠ 2 ⟹ FAIL（K1 读错或不是环面）
  手算例：单个面三角形 r = 0；|A|=|B|=1 的对 r = 0；一个非面三角形（若本质）r = 1
  两臂：任一对位掩码秩 ≠ galois 秩 ⟹ FAIL
  定理对账：任一坐标下 r = 2 且掩码为 1 ⟹ FAIL（推导错或流水线错，照报）
  对账有牙：非签名中 r ≤ 1 且掩码为 1 的对 > 0（否则对账只看到全 0，无鉴别力）
"""
import contextlib
import io
import itertools
import re
import sys
import time
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_torus_homology_rank_forbid_the_W2_168_results.txt"
SWEEP_RES = BASE + "/does_W2_168_stay_out_under_every_torus_embedding_results.txt"
N_COORDS = 5

_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank_bits(vecs):
    basis = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                break
    return len(basis)


def cycle_basis_bits(verts, edges, eidx):
    """X 的 1-骨架（verts, edges）的 F2 圈空间基：生成树外每条棱给一个基本圈。"""
    adj = {v: [] for v in verts}
    for (a, b) in edges:
        adj[a].append(b)
        adj[b].append(a)
    parent = {}
    for r in verts:
        if r in parent:
            continue
        parent[r] = None
        stack = [r]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in parent:
                    parent[w] = u
                    stack.append(w)

    def path_to_root(v):
        p = [v]
        while parent[p[-1]] is not None:
            p.append(parent[p[-1]])
        return p

    tree = set()
    for v, p in parent.items():
        if p is not None:
            tree.add(tuple(sorted((v, p))))
    cyc = []
    for e in edges:
        if e in tree:
            continue
        a, b = e
        m = 1 << eidx[e]
        for path in (path_to_root(a), path_to_root(b)):   # 公共段 F2 下抵消
            for i in range(len(path) - 1):
                m ^= 1 << eidx[tuple(sorted((path[i], path[i + 1])))]
        cyc.append(m)
    return cyc


def main():
    T0 = time.time()
    sys.path.insert(0, BASE)
    with contextlib.redirect_stdout(io.StringIO()):
        import does_W2_168_stay_out_under_every_torus_embedding as SW
    D = SW.D
    V, E, F, pairs, is_sig = D["V"], D["E"], D["F"], D["pairs"], D["is_sig"]
    eidx = {e: i for i, e in enumerate(E)}
    NE = len(E)
    log(f"K1：V{len(V)} E{len(E)} F{len(F)} · 对 {len(pairs)} · 签名 {sum(is_sig)}")

    def bd2(f):
        a, b, c = f
        return (1 << eidx[(a, b)]) | (1 << eidx[(a, c)]) | (1 << eidx[(b, c)])
    B1 = [bd2(f) for f in F]
    rB = rank_bits(B1)
    Z1T = cycle_basis_bits(V, E, eidx)
    h1 = rank_bits(Z1T + B1) - rB
    ok_h1 = (len(Z1T) == 15 and rB == 13 and h1 == 2)
    log(f"闸 H1：dim Z1(T)={len(Z1T)} · rank B1={rB} · rank H1(T;F2)={h1} (期望 15/13/2) : {'PASS' if ok_h1 else 'FAIL'}")

    def r_bits(A, B):
        cyc = []
        for S in (A, B):
            vs = sorted(S)
            es = [e for e in E if e[0] in S and e[1] in S]
            cyc += cycle_basis_bits(vs, es, eidx)
        return rank_bits(cyc + B1) - rB

    import galois
    import numpy as np
    GF = galois.GF(2)

    def tomat(vs):
        return GF(np.array([[(v >> i) & 1 for i in range(NE)] for v in vs], dtype=int)) if vs else None

    B1m = tomat(B1)
    rB_g = int(np.linalg.matrix_rank(B1m))

    def r_gal(A, B):
        # 第二臂：Z1(X) 直接取 ∂1 限制到 X 棱上的零空间（不经生成树）
        es = [e for e in E if (e[0] in A and e[1] in A) or (e[0] in B and e[1] in B)]
        if not es:
            return 0
        vs = sorted(set(A) | set(B))
        d1 = GF(np.array([[1 if v in e else 0 for e in es] for v in vs], dtype=int))
        ns = d1.null_space()
        if ns.shape[0] == 0:
            return 0
        rows = []
        for z in ns:
            full = np.zeros(NE, dtype=int)
            for k, e in enumerate(es):
                full[eidx[e]] = int(z[k])
            rows.append(full)
        M = GF(np.vstack([np.array(rows)] + [np.array(B1m)]))
        return int(np.linalg.matrix_rank(M)) - rB_g

    # 手算例
    f0 = F[0]
    nf = next(t for t in itertools.combinations(V, 3) if tuple(sorted(t)) not in set(F))
    rest = [v for v in V if v not in f0]
    ex = [("单面三角形", frozenset(f0), frozenset([rest[0]]), 0),
          ("|A|=|B|=1", frozenset([V[0]]), frozenset([V[1]]), 0)]
    hand_ok = True
    for nm, A, B, want in ex:
        got = r_bits(A, B)
        hand_ok &= (got == want)
        log(f"手算例 {nm} {sorted(A)}|{sorted(B)}：r={got} (期望 {want})")
    rest_nf = [v for v in V if v not in nf]
    got = r_bits(frozenset(nf), frozenset([rest_nf[0]]))
    log(f"手算例 非面三角形 {nf}：r={got}（本质 ⟹ 1，可缩 ⟹ 0；只报不判）")

    R = []
    mism = 0
    for (A, B) in pairs:
        a, g = r_bits(A, B), r_gal(A, B)
        mism += (a != g)
        R.append(a)
    log(f"两臂（位掩码 vs galois）逐对不一致：{mism}/{len(pairs)} : {'PASS' if mism == 0 else 'FAIL'}")

    sig_r = Counter(R[i] for i in range(len(pairs)) if is_sig[i])
    non_r = Counter(R[i] for i in range(len(pairs)) if not is_sig[i])
    log(f"r 分布 · 签名 168：{dict(sorted(sig_r.items()))}")
    log(f"r 分布 · 非签名 798：{dict(sorted(non_r.items()))}")
    bycls = {}
    for i, (A, B) in enumerate(pairs):
        k = (min(len(A), len(B)), max(len(A), len(B)))
        d = bycls.setdefault(k, {"S": Counter(), "N": Counter()})
        d["S" if is_sig[i] else "N"][R[i]] += 1
    log("按 (|小|,|大|)：签名 r 分布 ‖ 非签名 r 分布")
    for k in sorted(bycls):
        log(f"  {k}: {dict(sorted(bycls[k]['S'].items()))} ‖ {dict(sorted(bycls[k]['N'].items()))}")
    # 1b：两侧分拆。MV 给 H_1(T) ≅ H_1(W1) ⊕ H_1(W2) ⟹ 一侧死的方向在另一侧活。
    # 两顶点 O1∈W1 锥 A、O2∈W2 锥 B 的组合前提：rA ≤ 1、rB ≤ 1，且（两者都为 1 时）A、B 的像不同线。
    # 这里只算前提，不判几何可行。
    def img(S):
        vs = sorted(S)
        es = [e for e in E if e[0] in S and e[1] in S]
        return cycle_basis_bits(vs, es, eidx)
    split = Counter()
    for i, (A, B) in enumerate(pairs):
        if not is_sig[i]:
            continue
        ca, cb = img(A), img(B)
        ra, rb = rank_bits(ca + B1) - rB, rank_bits(cb + B1) - rB
        lo, hi = sorted((ra, rb))
        split[(lo, hi)] += 1
    log(f"1b · 签名 168 按 (较小侧秩, 较大侧秩)：{dict(sorted(split.items()))}")
    log("     (1,1) ⟹ 两侧各带一个方向且合起来为 2 ⟹ 必为不同方向 ⟹ 两顶点分居两侧的组合前提成立；"
        "含 2 ⟹ 单侧已满秩，任何顶点分法都不成")
    t_part1 = time.time() - T0
    log(f"第一部分用时 {t_part1:.1f}s")

    # 第二部分：掩码对账
    txt = io.open(SWEEP_RES, encoding="utf-8").read()
    coords = []
    for line in txt.splitlines():
        m = re.match(r"\s*类(\d+)：(.*?)\s*(?:‖|$)", line)   # 类 24 无第二代表，行尾无 ‖
        if m:
            pts = dict((int(v), (int(x), int(y), int(z)))
                       for v, x, y, z in re.findall(r"(\d):\((-?\d+),(-?\d+),(-?\d+)\)", m.group(2)))
            coords.append((int(m.group(1)), pts))
    coords = coords[:N_COORDS]
    viol_total = 0
    teeth_total = 0
    rows = []
    for cls, P in coords:
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            res = SW.run_eval(f"类{cls}", P, log=lambda m="": None)
        uw, uf = res["masks"]
        fit = [(uw >> i) & 1 for i in range(len(pairs))]
        v2 = sum(1 for i in range(len(pairs)) if R[i] == 2 and fit[i])
        teeth = sum(1 for i in range(len(pairs)) if (not is_sig[i]) and R[i] <= 1 and fit[i])
        fit_by_r = Counter(R[i] for i in range(len(pairs)) if fit[i])
        n_by_r = Counter(R)
        viol_total += v2
        teeth_total += teeth
        rows.append((cls, res["gate0"], res["sigw"], res["nonw"], v2, teeth, dict(sorted(fit_by_r.items())),
                     dict(sorted(n_by_r.items()))))
        log(f"类{cls}：闸0 {res['gate0']} · 签名 {res['sigw']} · 非签名 {res['nonw']} · r=2 且可放 {v2} · "
            f"非签名 r≤1 可放 {teeth} · 可放按 r {dict(sorted(fit_by_r.items()))} · 用时 {time.time()-t:.0f}s")

    head = [
        "=" * 78,
        "结论表 · does_torus_homology_rank_forbid_the_W2_168.py",
        "=" * 78,
        "| 读数 | 值 |",
        "|---|---|",
        f"| 闸 H1：rank H_1(T;F2) | {h1}（{'PASS' if ok_h1 else 'FAIL'}） |",
        f"| 两臂逐对不一致 | {mism}/{len(pairs)} |",
        f"| r 分布 · 签名 168 | {dict(sorted(sig_r.items()))} |",
        f"| r 分布 · 非签名 798 | {dict(sorted(non_r.items()))} |",
        f"| 定理对账：r=2 且「存在 O」为真（{len(coords)} 组真嵌入坐标合计） | {viol_total} |",
        f"| 对账有牙：非签名 r≤1 且可放（合计） | {teeth_total} |",
        "",
        "按 (|小|,|大|)：签名 r 分布 ‖ 非签名 r 分布",
    ] + [f"  {k}: {dict(sorted(bycls[k]['S'].items()))} ‖ {dict(sorted(bycls[k]['N'].items()))}" for k in sorted(bycls)] + [
        "",
        "辖域：K1 = W^2 单份；r 纯组合，与嵌入无关；定理对账只用 does_W2_168_stay_out_under_every_torus_embedding_results.txt",
        f"  第 2 节前 {len(coords)} 类的主代表坐标（类 1 = Császár），弱口径。定理只对闸 0 PASS 的嵌入成立。",
        "公式：r = rank(Z1(X)+B1(T)) − rank B1(T)，F2；X = K1[A] ∪ K1[B]。",
        "",
    ]
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(head + ["=" * 78, "运行日志", "=" * 78] + _LOG) + "\n")
    log(f"总用时 {time.time()-T0:.0f}s · 写入 {OUT}")


if __name__ == "__main__":
    main()
