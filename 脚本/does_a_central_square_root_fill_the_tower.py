"""does_a_central_square_root_fill_the_tower — 细塔与满塔的分界是不是「中心平方根」。

对象：扇区 x（共轭类）上 HH 的 Connes B: HH_c → HH_{c+1} 的秩（列过滤 E¹ 上的 d¹）。
      上游：`which_differential_trims_the_diagonal_tower.py`（D₈ 对角 rank B ＝ (0,1,2,2)，E² 退化）。

机制候选（手推，未核文献）：x 在 C ＝ C(x) 中心 ⟹ μ: ⟨x⟩×C → C 是同态，B(α) ＝ μ_*(e₁⊗α)。
  · HH₀：B(1) ＝ [x] ∈ H₁(C;F₂) ⟹ 开塔判据（上游 d₂ 层）。
  · 若 x ＝ y²，y ∈ Z(C) ⟹ ⟨x⟩ ↪ ⟨y⟩ ≅ ℤ/2^{a+1}，e₁ ↦ 0 ∈ H₁(B⟨y⟩;F₂) ⟹ 由 Künneth B ≡ 0（满塔的 d¹ 层）。
  · 非交换 C 无 Pontryagin 环 ⟹ [x] ＝ 0 不传到高度 ⟹ 「中间档」可细。

三档：无塔 x ∉ C²[C,C] · 中间 x ∈ C²[C,C]、x ∉ Z(C)² · 满 x ∈ Z(C)²（奇阶部分恒为中心平方，见 Z/6）。

预注册（跑前写定）：
  主臂（充分性）：满档各类 rank B_c ＝ 0（c < N）。FAIL 格 ⟺ 满档某类某 c 上 rank B_c ＞ 0。
  逆向读数（EDA）：中间档各类是否 rank B 某格 ＞ 0（细）。全 0 ⟹ 报「逆命题在辖域内无支持」，不判死主臂。
  证伪臂（判据换成「x ∈ C²，任意平方」）：会把 D₈{11}、Q₈{−1}、D₈×ℤ/4 (11,2)、四轴 1111 判满；
        预期这几格实测 rank B ＞ 0 ⟹ 证伪臂恰在它们上失配，即「中心」二字承重。
  无塔档对照：rank B₀ ＝ 1（[x] ≠ 0）。
  辖域：rank B_c 只到 c < N（各群 N 见表）；rank B ≡ 0 只是 d¹ 层，不证更高阶微分为 0。
"""

import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402
import does_the_four_axis_lift_make_the_trace_an_origin as L  # noqa: E402


class Grp:
    """有限群：elems[0] 为单位元，mul 为 Python 函数。"""

    def __init__(self, elems, mul, lab):
        self.elems = elems
        self.idx = {g: i for i, g in enumerate(elems)}
        self.d = len(elems)
        self.mul = [[self.idx[mul(x, y)] for y in elems] for x in elems]
        self.inv = [next(j for j in range(self.d) if self.mul[i][j] == 0) for i in range(self.d)]
        assert all(self.mul[0][i] == i for i in range(self.d))
        self._lab = lab

    def label(self, i):
        return self._lab(self.elems[i])


def Q8():
    # 单位 0..3 ＝ 1,i,j,k；符号 s
    tab = {(0, u): (0, u) for u in range(4)}
    for u in range(4):
        tab[(u, 0)] = (0, u)
    for u in (1, 2, 3):
        tab[(u, u)] = (1, 0)
    for a, b, c in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
        tab[(a, b)] = (0, c)
        tab[(b, a)] = (1, c)

    def mul(x, y):
        s, u = tab[(x[1], y[1])]
        return ((x[0] + y[0] + s) % 2, u)
    elems = [(s, u) for s in (0, 1) for u in range(4)]
    return Grp(elems, mul, lambda g: ("-" if g[0] else "+") + "1ijk"[g[1]])


def D8xZ4():
    D = T.D8()

    def mul(x, y):
        return (D.mul[x[0]][y[0]], (x[1] + y[1]) % 4)
    elems = [(a, k) for k in range(4) for a in range(8)]
    return Grp(elems, mul, lambda g: f"({D.label(g[0])},{g[1]})")


def Z6():
    return Grp(list(range(6)), lambda x, y: (x + y) % 6, str)


def conj_class(G, x):
    return sorted({G.mul[G.mul[g][x]][G.inv[g]] for g in range(G.d)})


def centralizer(G, x):
    return [g for g in range(G.d) if G.mul[g][x] == G.mul[x][g]]


def tier(G, x):
    C = centralizer(G, x)
    Z = [z for z in C if all(G.mul[z][c] == G.mul[c][z] for c in C)]
    sqZ = {G.mul[z][z] for z in Z}
    sqC = {G.mul[c][c] for c in C}
    # C²[C,C]：由平方与换位子生成的子群
    gens = sqC | {G.mul[G.mul[a][b]][G.inv[G.mul[b][a]]] for a in C for b in C}
    H = {0}
    frontier = set(gens)
    while frontier:
        H |= frontier
        frontier = {G.mul[h][g] for h in H for g in gens} - H
    if x in sqZ:
        t = "满"
    elif x in H:
        t = "中间"
    else:
        t = "无塔"
    return t, x in sqC, len(C), len(Z)


def rank_B(S, N):
    """HH 代表元与 Connes B 秩，c < N。（同上游 hh_data，N 参数化。）"""
    G = S.G
    bmat = {}
    for c in range(1, N + 2):
        out = []
        for t in S.bases[c]:
            acc = defaultdict(int)
            for s in T.b_terms(G, t):
                acc[s] ^= 1
            r = 0
            for s, v in acc.items():
                if v:
                    r |= 1 << S.cidx[c - 1][s]
            out.append(r)
        bmat[c] = out
    bnd, reps = {}, {}
    for c in range(N + 1):
        piv = {}
        for r in bmat[c + 1]:
            M.echelon_add(piv, r)
        bnd[c] = piv
        Z = M.kernel(bmat[c], S.cdim[c]) if c >= 1 else [1 << i for i in range(S.cdim[0])]
        p2 = dict(piv)
        reps[c] = [z for z in Z if M.echelon_add(p2, z)]

    def B_apply(c, vec):
        out = 0
        while vec:
            low = vec & -vec
            t = S.bases[c][low.bit_length() - 1]
            for s in M.B_terms(t):
                out ^= 1 << S.cidx[c + 1][s]
            vec ^= low
        return out
    hh = [len(reps[c]) for c in range(N + 1)]
    rk = []
    for c in range(N):
        piv = dict(bnd[c + 1])
        rk.append(sum(1 for z in reps[c] if M.echelon_add(piv, B_apply(c, z))))
    return hh, rk


def main():
    lift = L.Lift4()
    cases = [
        ("D₈", T.D8(), ["00", "11", "01"], 3),
        ("Q₈", Q8(), ["+1", "-1", "+i"], 4),
        ("ℤ/6（T_h C₃ 替身：C(ρ) ≅ ℤ/6）", Z6(), ["0", "2", "3"], 4),
        ("D₈×ℤ/4", D8xZ4(), ["(00,0)", "(00,2)", "(11,0)", "(11,2)", "(01,0)"], 2),
        ("四轴 F₂⁴⋊⟨Q⟩", lift, ["0000", "1111"], 2),
    ]
    main_fail, arm_hits, converse = [], [], []
    for gname, G, labs, N in cases:
        print(f"\n{gname}  |G|={G.d}  N={N}")
        for lab in labs:
            x = next(i for i in range(G.d) if G.label(i) == lab)
            K = conj_class(G, x)
            t, is_sq, nC, nZ = tier(G, x)
            t0 = time.time()
            S = T.Sector(G, K, N)
            hh, rk = rank_B(S, N)
            thin = any(rk)
            print(f"  {lab:8s} |K|={len(K)} |C|={nC} |Z(C)|={nZ}  档={t:4s} 任意平方={'是' if is_sq else '否'}"
                  f"   HH {hh}  rank B {rk}   ({time.time() - t0:.0f}s)", flush=True)
            if t == "满" and thin:
                main_fail.append((gname, lab, rk))
            if t == "中间":
                converse.append((gname, lab, thin))
            if is_sq and t != "满" and thin:
                arm_hits.append((gname, lab))
            if t == "无塔":
                assert rk[0] >= 1, f"无塔档对照失配 {gname} {lab}"

    print("\n判定")
    print(f"  主臂（中心平方 ⟹ rank B ≡ 0）：{'PASS' if not main_fail else 'FAIL ' + str(main_fail)}")
    print(f"  证伪臂（任意平方 ⟹ 满）失配格：{arm_hits}")
    print(f"  逆向读数（中间档 ⟹ 细）：{[(g, l, '细' if th else 'rank B ≡ 0') for g, l, th in converse]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
