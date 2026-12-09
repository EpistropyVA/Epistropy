"""互洽（终）推导链两格的验证（v593）：
  #21「3D 强制：C_3 杀 H₁」—— 杀 Fano H₁ 的 2-胞从哪来，是否必须是 3-胞的边界；
  #19「PG(1,F₂) 自闭 · PG(2,F₂) 不自闭」—— 两种面约定下各自闭不闭；多份握手下谁能闭；
  投影：从点 c 投影 PG(2,F₂) → PG(1,F₂)（a+b+c=0 ⟹ ā+b̄=0），Fano 面落到哪里。

对象（全部精确，F₂）：点 = F₂³ 非零向量 1..7（位编码）· 边 = 21 个点对（K₇）·
  Fano 面 = 7 个 XOR 为零的三元组 · 仿射平面 = 不过原点的 4 点 2-flat，作 3-胞（四面体），面为其 4 个三元组。
  Betti：b₀=1（K₇ 连通），b₁ = 21 − rank∂₁ − rank∂₂，b₂ = |F| − rank∂₂ − rank∂₃，b₃ = |T| − rank∂₃。
  秩两臂：手写位掩码 XOR 基 ＋ galois.GF(2) 矩阵秩，逐个比对（F₂ 秩读数取两种实现）。

预注册（跑前写定；FAIL 照报）：
  G1  Fano 复形 Betti = (1,8,0)。
  G2  28 个非 Fano 三元组各恰属 1 个仿射平面，第 4 点 = a⊕b⊕c（a+b+c≠0 ⟹ 张出 3-胞）。
  G3  Fano ∪ 若干仿射四面体（连面）：b₁=0 所需四面体数下界 3（每个四面体加 4 面、秩至多 +3，需 +8）；报实际最小值与分布。
  G4  只加非 Fano 面：b₁=0 至少要 8 张（秩论证），且存在恰 8 张的解（贪心找一个）。
  G5  握手：每个仿射平面取一张面（4⁷ 种），与 Fano 合成闭曲面（每边恰 2 面）的恰 8 种，Betti 皆 (1,2,1)。
  G6  投影：对每个中心 c，过 c 的 3 条线退化（两端点同像），不过 c 的 4 条线各双射到 PG(1) 的 3 点；
      Fano 基本 2-链的像 = 4·[PG(1) 三角形] ≡ 0 (mod 2)。
  U1  统一约定下 PG(1) 与 PG(2) 的「自闭」判定相同：图约定（只取边）∂₁(全部边之和)=0 两者皆是；
      面约定（线取作 2-面）∂₂(全部面之和)≠0 两者皆是。⟹「PG(1) 自闭 · PG(2) 不自闭」须混用两约定。
  U1c 阳性对照：混用约定（PG(1) 用图约定、PG(2) 用面约定）必须复现原文那对判定（自闭 / 不自闭）。
  U2  多份：3 点上的三角形只有 1 个 ⟹ PG(1) 没有「不同面集」的握手伙伴，作单纯复形单靠自己 3 点闭不了；
      PG(2) 的不同面集伙伴（与 Fano 不交、合成闭曲面）恰 8 个（= G5）。
⚠ b₁ 只依赖 ∂₁、∂₂：同一面集「连 3-胞」与「只加面」的 b₁ 按定义相同，不设闸（恒等式，0 bit）。
"""
import itertools

import galois
import numpy as np

GF2 = galois.GF(2)
PTS = list(range(1, 8))
EDGES = list(itertools.combinations(PTS, 2))
EIDX = {e: i for i, e in enumerate(EDGES)}
TRIPLES = list(itertools.combinations(PTS, 3))
FANO = [t for t in TRIPLES if t[0] ^ t[1] ^ t[2] == 0]
NONFANO = [t for t in TRIPLES if t[0] ^ t[1] ^ t[2] != 0]
AFF = sorted({tuple(sorted(set(PTS) - set(l))) for l in FANO})  # 不过原点的 2-flat = 某 Fano 线在非零点中的补


def face_mask(t):
    a, b, c = t
    return (1 << EIDX[(a, b)]) | (1 << EIDX[(a, c)]) | (1 << EIDX[(b, c)])


def rank_bits(vecs):
    basis = []
    for v in vecs:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    return len(basis)


def rank_galois(vecs, n):
    if not vecs:
        return 0
    M = GF2(np.array([[(v >> i) & 1 for i in range(n)] for v in vecs], dtype=int))
    return int(np.linalg.matrix_rank(M))


def rank2(vecs, n):
    r1, r2 = rank_bits(vecs), rank_galois(vecs, n)
    assert r1 == r2, ("两臂秩不一致", r1, r2)
    return r1


def betti(faces, tets=()):
    faces = list(dict.fromkeys(faces))
    fidx = {f: i for i, f in enumerate(faces)}
    r1 = 6
    r2 = rank2([face_mask(f) for f in faces], 21)
    tv = []
    for t in tets:
        m = 0
        for f in itertools.combinations(t, 3):
            m |= 1 << fidx[f]
        tv.append(m)
    r3 = rank2(tv, len(faces)) if tv else 0
    return (1, 21 - r1 - r2, len(faces) - r2 - r3, len(tets) - r3)


def gate(name, ok, msg):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    return ok


def main():
    ok = True
    print(f"点 7 · 边 {len(EDGES)} · Fano 面 {len(FANO)} · 非 Fano 三元组 {len(NONFANO)} · 仿射平面 {len(AFF)}")

    b = betti(FANO)
    ok &= gate("G1", b == (1, 8, 0, 0), f"Fano Betti = {b[:3]}")

    mult = {t: [A for A in AFF if set(t) <= set(A)] for t in NONFANO}
    g2 = all(len(v) == 1 and (set(v[0]) - set(t)) == {t[0] ^ t[1] ^ t[2]} for t, v in mult.items())
    ok &= gate("G2", g2, f"28 个非 Fano 三元组各属仿射平面数 = {sorted({len(v) for v in mult.values()})}，第 4 点 = a⊕b⊕c")

    dist = {}
    for k in range(8):
        for S in itertools.combinations(AFF, k):
            faces = FANO + [f for A in S for f in itertools.combinations(A, 3)]
            bb = betti(faces, S)
            dist.setdefault(k, []).append(bb)
    kill = {k: sum(1 for bb in v if bb[1] == 0) for k, v in dist.items()}
    kmin = min(k for k, c in kill.items() if c)
    print("   四面体数 k → b₁=0 的子集数 / 总数：", {k: f"{kill[k]}/{len(dist[k])}" for k in dist})
    print("   各 k 的 Betti 取值：", {k: sorted(set(v)) for k, v in dist.items()})
    ok &= gate("G3", kmin >= 3, f"b₁=0 所需最少四面体数 = {kmin}（下界 3）")
    # 事后闸（跑完 G3 后看到 3 个四面体时 7/35 不杀 H₁，非预注册）：失败组 ⟺ 三个仿射平面的补线共点（一束）
    fail3 = [S for S in itertools.combinations(AFF, 3) if betti(FANO + [f for A in S for f in itertools.combinations(A, 3)], S)[1] != 0]
    pencil = [S for S in itertools.combinations(AFF, 3)
              if set.intersection(*[set(PTS) - set(A) for A in S])]
    ok &= gate("G3b（事后）", sorted(fail3) == sorted(pencil) and len(fail3) == 7,
               f"3 四面体不杀 H₁ 的 {len(fail3)} 组 ＝ 补线共点的 {len(pencil)} 组")

    cur, chosen = [face_mask(f) for f in FANO], []
    for t in NONFANO:
        if rank_bits(cur + [face_mask(t)]) > rank_bits(cur):
            cur.append(face_mask(t))
            chosen.append(t)
        if rank_bits(cur) == 15:
            break
    bb = betti(FANO + chosen)
    ok &= gate("G4", len(chosen) == 8 and bb[1] == 0, f"贪心取非 Fano 面 {len(chosen)} 张后 Betti = {bb[:3]}（秩下界 8）")
    tet_of = [mult[t][0] for t in chosen]
    print(f"   这 8 张面分属的仿射平面个数：{len(set(tet_of))}（每张面都是某个 3-胞的面：G2）")

    edge_count_fano = [0] * 21
    for f in FANO:
        for i in range(21):
            edge_count_fano[i] += (face_mask(f) >> i) & 1
    hs = []
    for pick in itertools.product(range(4), repeat=7):
        faces = [list(itertools.combinations(A, 3))[j] for A, j in zip(AFF, pick)]
        cnt = edge_count_fano[:]
        for f in faces:
            for i in range(21):
                cnt[i] += (face_mask(f) >> i) & 1
        if all(c == 2 for c in cnt):
            hs.append(faces)
    hb = sorted({betti(FANO + h)[:3] for h in hs})
    ok &= gate("G5", len(hs) == 8 and hb == [(1, 2, 1)], f"握手闭曲面 {len(hs)} 个，Betti {hb}")

    g6 = True
    for c in PTS:
        proj = {p: frozenset({p, p ^ c}) for p in PTS if p != c}  # F₂³/⟨c⟩ 的点 = 陪集 {p, p⊕c}
        img_pts = set(proj.values())
        degen = [l for l in FANO if c in l]
        full = [l for l in FANO if c not in l]
        g6 &= len(img_pts) == 3 and len(degen) == 3 and len(full) == 4
        g6 &= all(len({proj[p] for p in l}) == 3 for l in full)
        g6 &= all(len({proj[p] for p in l if p != c}) == 1 for l in degen)  # 过 c 的线：另两点同像（a⊕b=c ≡ 0）
        img_chain = len(full) % 2  # 每条不过 c 的线像都是同一个 PG(1) 三角形
        g6 &= img_chain == 0
    ok &= gate("G6", g6, "7 个中心皆：过 c 的 3 线退化为一点，不过 c 的 4 线各双射到 PG(1)，Fano 2-链之像 ≡ 0 (mod 2)")

    def graph_closed(lines, pts):
        deg = {p: 0 for p in pts}
        for e in itertools.combinations(pts, 2):
            deg[e[0]] += 1
            deg[e[1]] += 1
        return all(d % 2 == 0 for d in deg.values())  # ∂₁(全部边之和) = 0

    def face_closed(lines, pts):
        cnt = {e: 0 for e in itertools.combinations(pts, 2)}
        for l in lines:
            for e in itertools.combinations(l, 2):
                cnt[e] += 1
        return all(v % 2 == 0 for v in cnt.values())  # ∂₂(全部面之和) = 0

    pg1_pts, pg1_lines = [1, 2, 3], [(1, 2, 3)]
    pg2_pts, pg2_lines = PTS, FANO
    gc = (graph_closed(pg1_lines, pg1_pts), graph_closed(pg2_lines, pg2_pts))
    fc = (face_closed(pg1_lines, pg1_pts), face_closed(pg2_lines, pg2_pts))
    ok &= gate("U1", gc == (True, True) and fc == (False, False),
               f"图约定 (PG1, PG2) 自闭 = {gc} · 面约定 = {fc} ⟹ 同一约定下两者判定相同")
    mixed = (graph_closed(pg1_lines, pg1_pts), face_closed(pg2_lines, pg2_pts))
    ok &= gate("U1c", mixed == (True, False), f"阳性对照：PG1 图约定 × PG2 面约定 = {mixed}，复现原文「自闭 / 不自闭」")

    tri3 = len(list(itertools.combinations(pg1_pts, 3)))
    ok &= gate("U2", tri3 == 1 and len(hs) == 8,
               f"PG(1) 3 点上的三角形 {tri3} 个 ⟹ 无不同面集伙伴；PG(2) 不同面集伙伴 {len(hs)} 个")

    print("\n合计：", "全部 PASS" if ok else "有 FAIL，照报")


if __name__ == "__main__":
    main()
