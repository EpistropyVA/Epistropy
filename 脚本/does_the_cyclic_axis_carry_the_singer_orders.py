"""does_the_cyclic_axis_carry_the_singer_orders — GL(3,2) 在 HC(F_2[(ℤ/2)³]) 各扇区上的模结构，对照 Singer 循环序模。

对象：A₃ = F_2[(ℤ/2)³]（框架 8 点），G = GL(3,2) 经群自同构作用于 A₃ ⟹ 逐槽作用于 (b,B) 链，与 b、B 交换，
      在 HC_n 上作用并置换扇区 w。G-模三份：原点扇区 HC_n^{(0)} · 点扇区和 ⊕_{w≠0} HC_n^{(w)} · 总和。
      上游：`do_pairs_interfere_on_the_cyclic_axis.py`（扇区分解、两区互斥）。
对照：Singer 循环序集 G/C₇（24 个，`S⁰串联` 表「七点的一个循环序（7 阶元素）」行；⚠ 不是 `同名登记` 对径 8 点的 24）。
      F_2[G/C₇]：C₇ 阶奇 ⟹ 投射。Brauer 特征标 (24, 0, 3, 3) 于 (1, 3A, 7A, 7B) ⟹ 合成因子 2·1 + 3 + 3* + 2·8（手算）。

读法：char 2 不能用普通特征标。对奇阶元 g，在 F_2 上按 x^m − 1 的不可约因子取核维数 ＝ 特征值重数：
      g₇（友阵 x³+x+1）：a ＝ dim ker(g+1)，c ＝ dim ker(g³+g+1)/3，d ＝ dim ker(g³+g²+1)/3；
      g₃：a₃ ＝ dim ker(g+1)，b₃ ＝ dim ker(g²+g+1)/2。
      单模 (a,c,d | a₃,b₃)：1 → (1,0,0|1,0) · 3 ＝ V 自然模 → (0,1,0|1,1) · 3* → (0,0,1|1,1) · 8 Steinberg → (2,1,1|2,3)。
      ⟹ w ＝ (c+d−a₃+a)/2，x ＝ a−2w，y ＝ c−w，z ＝ d−w；b₃ 与 dim 为超定校验。

预注册（跑前写定）：
  闸① 作用良定：g₇⁷ ＝ g₃³ ＝ I 于每个 HC_n；每个代表元的像在「代表元 ＋ 边界」张成内（余项 0）。
  闸② 超定校验：解出的 (x,y,z,w) 为非负整数，且 b₃、dim 两式成立。不成立 ⟹ 单模读数表或实现错。
  闸③ 对照臂：同一套读法施于 V 自然模本身（HC 外，直接拿 3×3 矩阵）须读出 (0,1,0,0)；施于置换模 F_2[G/C₇] 须读出 (2,1,1,2)。
  FAIL 格（循环轴在合成因子层接不上 Singer 循环序）⟺ n ≤ 4 内三份 G-模中没有一份的合成因子 ≥ (2,1,1,2) 逐项。
  ⚠ 该判据只是必要条件：合成因子装得下 ≠ 直和项。St(8) 投射且内射 ⟹ 其合成因子重数 ＝ 直和项重数；P(1) 是否为直和项本脚本不测。
  辖域：n ≤ 4（实际域，「有限上成立即可」）。
  ⚠ 跑后注：上述 FAIL 格过弱 —— n≥3 起维数即可装下，读数近乎由维数决定。改测直和项（下条）。

  追加预注册（直和项，跑前写定）：F_2[G/C₇] 投射 ⟹ 内射 ⟹ 任何单射皆裂。
  ⟹ 它是 M 的直和项 ⟺ ∃ m ∈ M^{C₇} 使 φ_m: gC₇ ↦ g·m 秩 ＝ 24。穷举 M^{C₇}（≤ 2^13）。
  FAIL 格 ⟺ n ≤ 4 内三份模的最大秩皆 < 24。另报最大秩（< 24 时缺多少即缺哪部分的线索）。
  追加预注册（局部握手、整体自动满足）：转移 Tr_{C₇}^G(m) ＝ Σ_{24 陪集} g·m，m ∈ M^{C₇}。
  「局部闭合 ⟹ 整体闭合」⟺ Tr ≡ 0 于全部 m（在 HC 里，即 24 个局部拷贝之和恒为边界）。
  FAIL 格 ⟺ 某 n ≤ 4、某份模上存在 m 使 Tr(m) ≠ 0。对照：F_2[G/C₇] 自身上 Tr(陪集) ＝ 全体之和 ≠ 0（必 FAIL，证闸非空）。
  G 由 G7、G3、横切 T ＝ I＋E₁₂ 生成（G7、G3 可能只生成 7:3，加 T 保证 168；闸：BFS 恰得 168 元）。
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402

N = 4


# ── F_2 矩阵：列表示，cols[i] ＝ 第 i 个基向量的像（位图） ──
def mat_apply(cols, v):
    r = 0
    while v:
        low = v & -v
        r ^= cols[low.bit_length() - 1]
        v ^= low
    return r


def mat_mul(A, B):
    return [mat_apply(A, b) for b in B]


def mat_add(A, B):
    return [a ^ b for a, b in zip(A, B)]


def mat_id(D):
    return [1 << i for i in range(D)]


def mat_pow(A, k):
    R = mat_id(len(A))
    for _ in range(k):
        R = mat_mul(A, R)
    return R


def mat_poly(A, coeffs):
    """coeffs[i] ＝ x^i 的系数（0/1）。"""
    D = len(A)
    R = [0] * D
    P = mat_id(D)
    for c in coeffs:
        if c:
            R = mat_add(R, P)
        P = mat_mul(A, P)
    return R


def rank_cols(cols):
    piv = {}
    for r in cols:
        while r:
            h = r.bit_length() - 1
            if h not in piv:
                piv[h] = r
                break
            r ^= piv[h]
    return len(piv)


def _trace(reps_m, b):
    t = 0
    for R in reps_m:
        t ^= mat_apply(R, b)
    return t


def _span(vs):
    out = {0}
    for v in vs:
        out |= {x ^ v for x in out}
    return out


def kerdim(A, coeffs):
    return len(A) - rank_cols(mat_poly(A, coeffs))


P1 = [1, 1, 0, 1]      # 1 + x + x³
P2 = [1, 0, 1, 1]      # 1 + x² + x³
L1 = [1, 1]            # 1 + x
Q3 = [1, 1, 1]         # 1 + x + x²


def decompose(g7, g3):
    D = len(g7)
    a, c3, d3 = kerdim(g7, L1), kerdim(g7, P1), kerdim(g7, P2)
    a3, b6 = kerdim(g3, L1), kerdim(g3, Q3)
    assert c3 % 3 == 0 and d3 % 3 == 0 and b6 % 2 == 0, (c3, d3, b6)
    c, d, b3 = c3 // 3, d3 // 3, b6 // 2
    assert a + 3 * c + 3 * d == D and a3 + 2 * b3 == D
    w2 = c + d - a3 + a
    assert w2 % 2 == 0, "w 非整"
    w = w2 // 2
    x, y, z = a - 2 * w, c - w, d - w
    ok = min(x, y, z, w) >= 0 and (y + z + 3 * w == b3) and (x + 3 * y + 3 * z + 8 * w == D)
    assert ok, f"闸② FAIL: a={a} c={c} d={d} a3={a3} b3={b3} → {(x, y, z, w)}"
    return (x, y, z, w), {"C7不动": a}


# ── GL(3,2) 两个元素：作用在 F_2³ 列向量上 ──
G7 = [[0, 0, 1], [1, 0, 1], [0, 1, 0]]   # x³+x+1 的友阵：e1→e2, e2→e3, e3→e1+e2
G3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]   # 坐标三循环


def apply_lin(Mx, v):
    return tuple(sum(Mx[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


def check_control():
    """闸③：V 自然模 → (0,1,0,0)；F_2[G/C₇] → (2,1,1,2)。"""
    def to_cols(Mx):
        return [sum(Mx[i][j] << i for i in range(3)) for j in range(3)]
    rV, _ = decompose(to_cols(G7), to_cols(G3))
    # GL(3,2) 全体 → C₇ ＝ ⟨G7⟩ 的左陪集
    mats = [m for m in itertools.product([0, 1], repeat=9)]
    G = []
    for m in mats:
        A = [list(m[0:3]), list(m[3:6]), list(m[6:9])]
        det = (A[0][0] * (A[1][1] * A[2][2] + A[1][2] * A[2][1])
               + A[0][1] * (A[1][0] * A[2][2] + A[1][2] * A[2][0])
               + A[0][2] * (A[1][0] * A[2][1] + A[1][1] * A[2][0])) % 2
        if det:
            G.append(tuple(map(tuple, A)))
    assert len(G) == 168

    def mm(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3)) for i in range(3))
    g7 = tuple(map(tuple, G7))
    C7 = [tuple(tuple(int(i == j) for j in range(3)) for i in range(3))]
    for _ in range(6):
        C7.append(mm(C7[-1], g7))
    cosets, seen = [], {}
    for g in G:
        key = frozenset(mm(g, h) for h in C7)
        if key not in seen:
            seen[key] = len(cosets)
            cosets.append(key)
    assert len(cosets) == 24

    def perm_cols(A):
        A = tuple(map(tuple, A))
        cols = []
        for cs in cosets:
            rep = next(iter(cs))
            img = frozenset(mm(A, h) for h in [mm(rep, c) for c in C7])
            cols.append(1 << seen[img])
        return cols
    rP, _ = decompose(perm_cols(G7), perm_cols(G3))
    # 对照：Tr_{C₇}^G 作用于基陪集 e_{C₇}（C₇ 不动）⟹ 全体之和
    base = 1 << seen[frozenset(C7)]
    tr = 0
    for cs in cosets:
        rep = next(iter(cs))
        tr ^= mat_apply(perm_cols(rep), base)
    assert tr == (1 << 24) - 1, '对照臂 Tr 非全体之和'
    print('  对照：F_2[G/C₇] 上 Tr(e_C₇) ＝ 全体之和 ≠ 0 ✓（Tr 闸非空）')
    return rV, rP


def build():
    Gp = M.Group((1, 1, 1))
    secs = {w: M.Sector(Gp, w, N) for w in range(8)}
    # 每扇区：边界阶梯（带标签）、代表元
    data = {}
    for w, S in secs.items():
        bnd = {}
        for n in range(N + 1):
            piv = {}
            for r in S.d_rows(n + 1):
                M.echelon_add(piv, r)
            bnd[n] = piv
        reps = {}
        for n in range(N + 1):
            Z = M.kernel(S.d_rows(n), S.tot_dim[n]) if n >= 1 else [1 << i for i in range(S.tot_dim[0])]
            piv = dict(bnd[n])
            reps[n] = [z for z in Z if M.echelon_add(piv, z)]
        data[w] = (bnd, reps)
    return Gp, secs, data


def coord_reducer(bnd_piv, reps):
    """返回 f(v) → 代表元坐标位图；v 须在 span(reps) + 边界内。"""
    piv = {h: (r, 0) for h, r in bnd_piv.items()}
    for i, z in enumerate(reps):
        r, tag = z, 1 << i
        while r:
            h = r.bit_length() - 1
            if h not in piv:
                piv[h] = (r, tag)
                break
            pr, pt = piv[h]
            r ^= pr
            tag ^= pt
        assert r, "代表元相关"

    def f(v):
        tag = 0
        while v:
            h = v.bit_length() - 1
            assert h in piv, "闸① FAIL：像不在代表元＋边界张成内"
            pr, pt = piv[h]
            v ^= pr
            tag ^= pt
        return tag
    return f


def main():
    rV, rP = check_control()
    print(f"闸③ 对照臂：V 自然模读 {rV}（应 (0,1,0,0)）· F_2[G/C₇] 读 {rP}（应 (2,1,1,2)）"
          f" ⟹ {'PASS' if rV == (0, 1, 0, 0) and rP == (2, 1, 1, 2) else 'FAIL'}")

    Gp, secs, data = build()
    elem_vec = [Gp.elems[i] for i in range(8)]

    def act_index(Mx, i):
        return Gp.idx[apply_lin(Mx, elem_vec[i])]

    print(f"\n{'n':>2} {'模':10s} {'dim':>4}  (1, 3, 3*, 8)     C₇ 不动   ≥(2,1,1,2)?")
    target = (2, 1, 1, 2)
    hits = []
    for n in range(N + 1):
        # 模基：按扇区串接代表元
        order = list(range(8))
        offs, D = {}, 0
        for w in order:
            offs[w] = D
            D += len(data[w][1][n])
        reducers = {w: coord_reducer(data[w][0][n], data[w][1][n]) for w in order}

        def act_mat(Mx):
            cols = [0] * D
            for w in order:
                S = secs[w]
                w2 = act_index(Mx, w)
                S2 = secs[w2]
                # Tot_n 位 → (列 c, 基元)
                flat = []
                for c in range(n, -1, -2):
                    flat.extend((c, t) for t in S.bases[c])
                for i, z in enumerate(data[w][1][n]):
                    img, v = 0, z
                    while v:
                        low = v & -v
                        c, t = flat[low.bit_length() - 1]
                        t2 = tuple(act_index(Mx, a) for a in t)
                        img |= 1 << (S2.tot_off[n][c] + S2.cidx[c][t2])
                        v ^= low
                    cols[offs[w] + i] = reducers[w2](img) << offs[w2]
            return cols
        g7, g3 = act_mat(G7), act_mat(G3)
        assert mat_pow(g7, 7) == mat_id(D) and mat_pow(g3, 3) == mat_id(D), "闸① FAIL：阶不对"
        # 全群：BFS
        TT = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
        gens = [(tuple(map(tuple, X)), act_mat(X)) for X in (G7, G3, TT)]
        I3 = tuple(tuple(int(i == j) for j in range(3)) for i in range(3))

        def mm3(A, B):
            return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3)) for i in range(3))
        full = {I3: mat_id(D)}
        frontier = [I3]
        while frontier:
            nxt = []
            for g in frontier:
                for X, Xm in gens:
                    h = mm3(X, g)
                    if h not in full:
                        full[h] = mat_mul(Xm, full[g])
                        nxt.append(h)
            frontier = nxt
        assert len(full) == 168, f"BFS 得 {len(full)} 元"
        C7 = [I3]
        for _ in range(6):
            C7.append(mm3(tuple(map(tuple, G7)), C7[-1]))
        cos_reps, seen_c = [], set()
        for g in full:
            key = frozenset(mm3(g, h) for h in C7)
            if key not in seen_c:
                seen_c.add(key)
                cos_reps.append(g)
        assert len(cos_reps) == 24
        summand_report = {}

        def restrict(A, ws):
            idx = [offs[w] + i for w in ws for i in range(len(data[w][1][n]))]
            pos = {j: k for k, j in enumerate(idx)}
            out = []
            for j in idx:
                col, r = A[j], 0
                while col:
                    low = col & -col
                    b = low.bit_length() - 1
                    assert b in pos, "子模不闭"
                    r |= 1 << pos[b]
                    col ^= low
                out.append(r)
            return out
        for name, ws in (("原点", [0]), ("点扇区和", list(range(1, 8))), ("总", order)):
            a7, a3 = restrict(g7, ws), restrict(g3, ws)
            if not a7:
                print(f"{n:>2} {name:10s} {0:>4}  —")
                continue
            dec, info = decompose(a7, a3)
            ge = all(dec[i] >= target[i] for i in range(4))
            if ge:
                hits.append((n, name))
            # 直和项：穷举 C₇ 不动空间
            Dm = len(a7)
            fix_basis = []
            K = mat_poly(a7, L1)        # g7 + 1
            # 解 K v = 0：列消元带标签
            piv = {}
            for i in range(Dm):
                r, tag = K[i], 1 << i
                while r:
                    h = r.bit_length() - 1
                    if h not in piv:
                        piv[h] = (r, tag)
                        break
                    pr, pt = piv[h]
                    r ^= pr
                    tag ^= pt
                if not r:
                    fix_basis.append(tag)
            assert len(fix_basis) == info["C7不动"]
            reps_m = [restrict(full[g], ws) for g in cos_reps]
            best, best_m = 0, 0
            for coeffs in range(1, 1 << len(fix_basis)):
                m = 0
                for j, fb in enumerate(fix_basis):
                    if coeffs >> j & 1:
                        m ^= fb
                rk = rank_cols([mat_apply(R, m) for R in reps_m])
                if rk > best:
                    best, best_m = rk, m
                    if best == 24:
                        break
            summand_report[name] = best
            tr_nonzero = sum(1 for b in fix_basis if _trace(reps_m, b))
            tr_rank = rank_cols([_trace(reps_m, b) for b in fix_basis])
            # 核：24 列间的线性关系（最佳 m）
            kp, kern = {}, []
            for i, R in enumerate(reps_m):
                v, tag = mat_apply(R, best_m), 1 << i
                while v:
                    h = v.bit_length() - 1
                    if h not in kp:
                        kp[h] = (v, tag)
                        break
                    pv, pt = kp[h]
                    v ^= pv
                    tag ^= pt
                if not v:
                    kern.append(tag)
            allones = (1 << 24) - 1
            kdesc = ('核 ＝ ⟨全体之和⟩' if kern and len(kern) == 1 and kern[0] == allones
                     else f'核维 {len(kern)}，含全体之和：{allones in _span(kern)}' if kern else '')
            print(f"{n:>2} {name:10s} {len(a7):>4}  {str(dec):16s}  {info['C7不动']:>4}     {'是' if ge else '否'}"
                  f"     φ_m 最大秩 {best:>2}{'  ⟸ 直和项' if best == 24 else ''}  {kdesc if best >= 20 else ''}  Tr 秩 {tr_rank}")
    print("\n闸① 作用良定：PASS（全部断言通过）· 闸② 超定校验：PASS")
    print(f"判定：{'装得下 —— ' + str(hits) if hits else 'FAIL 格：n≤4 内无一份装得下 (2,1,1,2)'}")
    print("⚠ 装得下只是合成因子层的必要条件；St 重数 ＝ 直和项重数，P(1) 直和项未测。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
