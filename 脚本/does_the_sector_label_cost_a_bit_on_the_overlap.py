"""
does_the_sector_label_cost_a_bit_on_the_overlap.py

算什么：`谱序列·链复形·n体耦合 ⟦锚:原点六位怎么花⟧` 末句「ℤ/4 可见扇区标签 ε 而 𝔽₂ 不可见，ε 由 G 作用给定
        故不另计位」的可数化。扇区与缺口定义同 `W³ ⟦锚:π缺口即四面奇偶⟧`：g ＝ π 转动（带号置换），
        r ＝ 限制到 12 张穿原点面，B_ε :＝ r(Z)^ε ＝ {x ∈ r(Z) : g x ＝ ε x}，S_ε :＝ r(Z^ε)，
        缺口读数 γ_ε(x) :＝ [x ∉ S_ε]（B_ε → B_ε/S_ε ≅ ℤ/2 的类）。
        对象：
          I  :＝ B₊ ∩ B₋                     —— ε 不由类本身决定的类（g x ＝ x 与 g x ＝ −x 同时成立）
          A  :＝ {x ∈ I : γ₊(x) ≠ γ₋(x)}      —— 标签不定且改变缺口读数的类（「另计位」的承重部分）
          H  :＝ {h ∈ Hom(I, 𝔽₂) : ∀x∈I, h(x) ∈ {γ₊(x), γ₋(x)}} —— 在重叠上为读数定标签、且读数仍是类泛函的办法数
        位价：逐类 log₂(每类可选读数个数)；线性约定 log₂|H|。
        另报：Aut(R) ＝ {±1} 是否逐元固定 A（§8.5 原论证的判据），以此显示该判据测不到 A。
辖域：π #0；R ∈ {ℤ/4, 𝔽₂}（𝔽₂ 为对照）。其他 π、ℤ/8 未测。
      标号/定向同上游 `does_the_pi_turn_gap_survive_integer_coefficients.py`（典范标号、面按顶点排序定向）。
预注册（运行前写）：
  K  手算例校准（单坐标 R＝ℤ/4、g＝−1）：ker(1−g)＝{0,2}，ker(1+g)＝{0,1,2,3}，交＝{0,2}；
     𝔽₂ 上 ker(1−g)＝ker(1+g)＝{0,1}，交＝{0,1}。FAIL 格：任一集合不符 ⟹ 实现走样，以下作废。
  L  存活：|B₊|＝4096、|B₋|＝65536（ℤ/4，上游表值）；𝔽₂ 上 B₊＝B₋（两扇区重合）。FAIL ⟹ 枚举错，作废。
  H0 （§8.5 论证的可数形，预期 FAIL）：ℤ/4 上 |A| ＝ 0。
     预测：I 内存在 4 张固定面上取 2 的个数为奇的元，φ₊＝1、φ₋＝0（全偶），故 |A| > 0 ⟹ H0 FAIL。
  H1 ℤ/4 上 γ₋|_I ≡ 0（I ⊂ 2-挠 ⟹ 四面和为偶）。FAIL 格：I 中有 γ₋＝1 的元。
  H2 ℤ/4 上 |H| ＝ 2（H ＝ {0, γ₊|_I}，线性约定恰 1 位）。FAIL 格：|H| ≠ 2。
  H3 𝔽₂ 对照：A ＝ ∅（S₊ ＝ S₋，标签不可见亦不改读数）。FAIL 格：|A| > 0。
  C  鉴别力对照（预期 FAIL）：把 γ₊ 换成用 π#1 的 4 张固定面算的 φ₊ ⟹ 与真 γ₊ 在 B₊ 上必不一致。
     若一致 ⟹ γ 的读数器无鉴别力，作废。
不设的闸（字面 True）：「Aut(ℤ/4) 逐元固定 A」—— A ⊂ I ⊂ 2-挠，−x ＝ x 由定义直接给出；只报，不当证据。
"""
import io
import builtins
import runpy
import contextlib
import itertools
import time

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_sector_label_cost_a_bit_on_the_overlap_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def load_upstream():
    real_open, real_bopen = io.open, builtins.open

    def guard_open(path, mode="r", *a, **k):
        if "w" in mode and str(path).startswith(BASE):
            return io.StringIO()
        return real_open(path, mode, *a, **k)

    io.open = builtins.open = guard_open
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(BASE + "/does_the_pi_turn_gap_survive_integer_coefficients.py")
    finally:
        io.open, builtins.open = real_open, real_bopen


def span(gens, n, m):
    S = {tuple([0] * n)}
    for g in gens:
        g = tuple(x % m for x in g)
        if not any(g):
            continue
        new, frontier = set(S), set(S)
        while frontier:
            nxt = set()
            for s in frontier:
                t = tuple((a + b) % m for a, b in zip(s, g))
                if t not in new:
                    new.add(t)
                    nxt.add(t)
            frontier = nxt
        S = new
    return S


def sector_kernel_brute(gmat, m):
    """穷举：(ker(1−g), ker(1+g)) ⊂ (ℤ/m)^n，gmat 为 n×n 整数矩阵。独立于上游的校准实现。"""
    n = len(gmat)
    plus, minus = set(), set()
    for x in itertools.product(range(m), repeat=n):
        gx = tuple(sum(gmat[i][j] * x[j] for j in range(n)) % m for i in range(n))
        if gx == x:
            plus.add(x)
        if gx == tuple((-v) % m for v in x):
            minus.add(x)
    return plus, minus


def sectors(U, gp, eps, m):
    BD, NF, HS, kernel_mod = U["BD"], U["NF"], U["HS"], U["kernel_mod"]
    img, sg = gp
    G1 = [[0] * NF for _ in range(NF)]
    for j in range(NF):
        G1[img[j]][j] += eps * sg[j]
        G1[j][j] -= 1
    sub = [[z[j] for j in HS] for z in kernel_mod(BD + G1, NF, m)]
    big = [[z[j] for j in HS] for z in kernel_mod(BD + [G1[j] for j in HS], NF, m)]
    return span(big, 12, m), span(sub, 12, m)


def f2_basis(I, m):
    """I ⊂ 2-挠 ⟹ 𝔽₂ 向量空间；贪心取基（以 x // (m//2) 的 bit 向量消元）。"""
    h = m // 2
    piv = {}
    basis = []
    for x in sorted(I):
        v = 0
        for i, c in enumerate(x):
            if c:
                assert c == h
                v |= 1 << i
        w = v
        while w:
            p = w.bit_length() - 1
            if p in piv:
                w ^= piv[p]
            else:
                piv[p] = w
                basis.append(x)
                break
    return basis


def count_H(I, gp_, gm_, m):
    """枚举 Hom(I, 𝔽₂)，数满足 h(x) ∈ {γ₊(x), γ₋(x)} 者。"""
    h2 = m // 2
    tobits = lambda x: sum(1 << i for i, c in enumerate(x) if c == h2)
    basis = f2_basis(I, m)
    d = len(basis)
    bb = [tobits(b) for b in basis]
    # 每个 x 在基下的坐标：解 bits(x) ＝ ⊕ bb[k]
    # 建行最简：用高斯消元记录组合
    rows = []  # (pivot, vec, comb)
    for k, v in enumerate(bb):
        comb = 1 << k
        for p, rv, rc in rows:
            if v >> p & 1:
                v ^= rv
                comb ^= rc
        p = v.bit_length() - 1
        rows.append((p, v, comb))
    def coord(x):
        v, comb = tobits(x), 0
        for p, rv, rc in sorted(rows, key=lambda t: -t[0]):
            if v >> p & 1:
                v ^= rv
                comb ^= rc
        assert v == 0
        return comb
    xs = [(coord(x), gp_[x], gm_[x]) for x in I]
    good = []
    for hv in range(1 << d):
        if all((bin(c & hv).count("1") & 1) in (a, b) for c, a, b in xs):
            good.append(hv)
    return d, good, xs


def main():
    t0 = time.time()
    ok_cal = True
    # K 手算例
    for m, want_p, want_m in ((4, {(0,), (2,)}, {(0,), (1,), (2,), (3,)}), (2, {(0,), (1,)}, {(0,), (1,)})):
        p, q = sector_kernel_brute([[-1]], m)
        inter = p & q
        want_i = want_p & want_m
        k = p == want_p and q == want_m and inter == want_i
        ok_cal &= k
        log(f"K 手算例 R＝{'ℤ/4' if m == 4 else '𝔽₂'} g＝−1：ker(1−g) {sorted(x[0] for x in p)} · ker(1+g) {sorted(x[0] for x in q)} · 交 {sorted(x[0] for x in inter)} —— {'PASS' if k else 'FAIL'}")
    # 同一校准走上游管线的两扇区构造：单坐标在 12 维里嵌入不了，改为以 sectors() 同式（G1 ＝ εg − 1）在 1×1 上重算
    for m in (4, 2):
        for eps in (1, -1):
            G1 = [[eps * -1 - 1]]
            sol = {x for x in range(m) if (G1[0][0] * x) % m == 0}
            log(f"  K' 同式 (εg−1)x≡0，R＝ℤ/{m} ε＝{'+' if eps > 0 else '−'}：{sorted(sol)}")
    if not ok_cal:
        log("K FAIL ⟹ 作废")
    U = load_upstream()
    HS, PI = U["HS"], U["PI"]
    log(f"\n上游载入 {time.time() - t0:.1f}s")
    fixed = []
    for img, sg in PI:
        fx = [j for j in HS if img[j] == j]
        fixed.append([HS.index(j) for j in fx])
    gp = PI[0]
    res = {}
    for m in (4, 2):
        Bp, Sp = sectors(U, gp, 1, m)
        Bm, Sm = sectors(U, gp, -1, m)
        I = Bp & Bm
        gam_p = {x: int(x not in Sp) for x in I}
        gam_m = {x: int(x not in Sm) for x in I}
        A = [x for x in I if gam_p[x] != gam_m[x]]
        tors = all(all((2 * c) % m == 0 for c in x) for x in I)
        autfix = all(tuple((-c) % m for c in x) == x for x in A)
        d, H, xs = count_H(I, gam_p, gam_m, m)
        res[m] = dict(Bp=len(Bp), Bm=len(Bm), Sp=len(Sp), Sm=len(Sm), I=len(I), A=len(A), d=d, H=len(H),
                      same=(Bp == Bm), Ssame=(Sp == Sm),
                      gm_on_I=sum(gam_m.values()), gp_on_I=sum(gam_p.values()), tors=tors, autfix=autfix)
        R = "ℤ/4" if m == 4 else "𝔽₂"
        r = res[m]
        log(f"\nR＝{R} π#0：|B₊| {r['Bp']} · |B₋| {r['Bm']} · |S₊| {r['Sp']} · |S₋| {r['Sm']} · B₊＝B₋ {r['same']} · S₊＝S₋ {r['Ssame']}")
        log(f"  |I ＝ B₊∩B₋| {r['I']}（非零 {r['I'] - 1}，dim_𝔽₂ {d}）· I ⊂ 2-挠 {tors}")
        log(f"  I 上 γ₊＝1 {r['gp_on_I']} · γ₋＝1 {r['gm_on_I']} · |A| {r['A']}（占 I 非零 {r['A']}/{r['I'] - 1}）")
        log(f"  Aut(R) 逐元固定 A：{autfix}（字面 True，不当证据）")
        log(f"  |H|（线性约定数）{len(H)} ⟹ log₂ {len(H).bit_length() - 1} 位；逐类：A 上每类 2 选 1，I∖A 上 1 选 1")
        if m == 4:
            # A 的固定面轮廓
            prof = {}
            for x in A:
                key = tuple(x[p] for p in fixed[0])
                prof[key] = prof.get(key, 0) + 1
            log(f"  A 在 π#0 四张固定面上的取值分布：{dict(sorted(prof.items()))}")
            # C 对照：用 π#1 的固定面算 φ₊，与真 γ₊ 在 B₊ 上比
            mism = sum(1 for x in Bp if (sum(1 for p in fixed[1] if x[p] == 2) % 2) != int(x not in Sp))
            res["C"] = mism
            log(f"  C 对照：φ₊ 取 π#1 四面 vs 真 γ₊，在 B₊ 上不一致 {mism}/{len(Bp)} —— {'FAIL（预期）' if mism else 'PASS（无鉴别力！）'}")
            # 公共延拓：B₊+B₋ 上是否有一个类泛函同时延拓 γ₊、γ₋（⟺ A＝∅）
            Ssum = span([list(x) for x in f2_basis(I, m)], 12, m)
            log(f"  （核对）I 的基张成大小 {len(Ssum)} ＝ |I| {len(Ssum) == len(I)}")
    # 事后核对（非预注册）：I 是否 ＝ ι(B_𝔽₂)（ι: 𝔽₂ → ℤ/4, 1 ↦ 2），γ₊∘ι 是否 ＝ 𝔽₂ 缺口读数
    B2, S2 = sectors(U, gp, 1, 2)
    B4p, S4p = sectors(U, gp, 1, 4)
    B4m, _ = sectors(U, gp, -1, 4)
    iota = {x: tuple(2 * c for c in x) for x in B2}
    I4 = B4p & B4m
    same_set = set(iota.values()) == I4
    same_read = all(int(iota[x] not in S4p) == int(x not in S2) for x in B2)
    log(f"\n事后核对（非预注册）：ι(B_𝔽₂) ＝ I(ℤ/4) {same_set} · γ₊(ι x) ＝ γ_𝔽₂(x) 对全部 {len(B2)} 元 {same_read}")
    log("\n—— 预注册判定 ——")
    r4, r2 = res[4], res[2]
    L = r4["Bp"] == 4096 and r4["Bm"] == 65536 and r2["same"]
    verdicts = [
        ("K 手算例校准", ok_cal),
        ("L 存活（4096/65536，𝔽₂ 两扇区重合）", L),
        ("H0 ℤ/4 上 |A|＝0（§8.5 论证可数形，预期 FAIL）", r4["A"] == 0),
        ("H1 ℤ/4 上 γ₋|_I ≡ 0", r4["gm_on_I"] == 0),
        ("H2 ℤ/4 上 |H|＝2", r4["H"] == 2),
        ("H3 𝔽₂ 对照 |A|＝0", r2["A"] == 0),
        ("C 鉴别力对照（预期 FAIL）", res["C"] == 0),
    ]
    for name, v in verdicts:
        log(f"{name} : {'PASS' if v else 'FAIL'}")
    log(f"\n用时 {time.time() - t0:.1f}s")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
