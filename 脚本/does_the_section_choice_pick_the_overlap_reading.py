"""
does_the_section_choice_pick_the_overlap_reading.py

算什么：`谱序列·链复形·n体耦合 ⟦锚:原点六位怎么花⟧` 末段「读回是借入那一位的典范复用，净增 0」的可数化。
        两个 1 位：
          (S) 借入的截面：0 → 𝔽₂ →ι ℤ/4 →π 𝔽₂ → 0，规范化集合论截面 s（π∘s ＝ id，s(0) ＝ 0），
              `互洽（终） ⟦锚:有限截断天花板⟧`「借一个原点」＝ 给 π 选截面：规范化截面恰 2 种。
          (H) 重叠 I ＝ B₊ ∩ B₋ 上的线性读数约定 H ＝ {0, γ₊|_I}（上游 does_the_sector_label_cost_a_bit_on_the_overlap.py）。
        量 Φ：{s} → H 的候选定义各给什么：
          Φ_r   回缩读回：s 决定回缩 r_s(x) :＝ ι⁻¹(x − s(π x))（x ＝ s(πx) ＋ ι r_s(x) 的唯一分解）；
                h_s(x) :＝ Σ_{π#0 四张固定面 f} r_s(c_f) mod 2（ε＝＋ 缺口类「同一组 4 面上的全 1」读 socle 坐标，
                `W³ ⟦锚:读回即借来的socle⟧`）。
          Φ_lift 提升落扇区：x ∈ B_𝔽₂ 逐坐标 s(x) ∈ (ℤ/4)¹²，看它落 B₊／B₋；h_s(ι x) :＝ γ_ε(ι x)，ε ＝ 落入的扇区。
          Φ_lab 标签认同：s(1) ∈ (ℤ/4)^× ＝ {±1} 直接当本征值 ε，h_s :＝ γ_{s(1)}|_I（按构造为双射；测它是否 Aut-等变）。
        另报：Aut(ℤ/4) ＝ {±1} 在 {s}、I、H 上的作用；{s}→H 全部 4 个映射中等变者个数；
              差群层：δ ∈ Hom(𝔽₂, socle) ↦ δ∘γ₊|_I 是否为群同构 Hom(𝔽₂,𝔽₂) ≅ H。
辖域：π #0；R ＝ ℤ/4。其他 π、ℤ/8 未测。标号/定向同上游。
预注册（运行前写）：
  K  手算例：规范化截面恰 2 个，s(1) ∈ {1,3}，差 3−1 ＝ 2 ＝ ι(1) ∈ socle {0,2}。FAIL ⟹ 作废。
  L  上游复现：|I| ＝ 256、|A| ＝ 128、γ₋|_I ≡ 0、|H| ＝ 2。FAIL ⟹ 作废。
  P1 Φ_r 常值且 ＝ γ₊|_I（I 的坐标全在 socle，π 读 0，s 只在 0 处被求值，规范化定死）。FAIL 格：两截面给出不同 h。
  P2 Φ_lift 常值（s₃ ＝ −s₁，扇区为子群 ⟹ 落入同一扇区）。FAIL 格：某 x 的两个提升落不同扇区。
  P3 （§8.5「同一位、净增 0」的可数形，预期 FAIL）：某个 Aut-等变的 Φ 是双射。
     预测：Aut 在 {s} 上自由传递、在 H 上平凡 ⟹ 等变映射只有常值 ⟹ 等变双射 0 个 ⟹ P3 FAIL。
  P4 Φ_lab 非等变（α ＝ −1 换截面不换 h）。FAIL 格：Φ_lab 等变。
  P5 差群层：δ ↦ δ∘γ₊|_I 为群同构 ℤ/2 ≅ H。FAIL 格：非单或像 ≠ H。
  C  证伪臂（预期 FAIL）：同一个 Φ_r 读数器搬到 B₋（坐标可取奇数，s 在 1 处被求值）上，「常值」断言必破。
     若仍常值 ⟹ Φ_r 对 s 无鉴别力，P1 作废。
  U  未规范化截面（s(0) ＝ 2 也允许，共 4 个）：预测 Φ_r 在 I 上仍常值 ＝ γ₊|_I（4 张面为偶数，整体翻转不改奇偶）。
     FAIL 格：出现第二个读数。
"""
import io
import runpy
import time
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_section_choice_pick_the_overlap_reading_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


M = 4
IOTA = {0: 0, 1: 2}
IOTA_INV = {0: 0, 2: 1}
PI_ = lambda x: x % 2


def all_sections(normalized=True):
    out = []
    for s0 in range(M):
        for s1 in range(M):
            s = {0: s0, 1: s1}
            if all(PI_(s[b]) == b for b in (0, 1)) and (not normalized or s0 == 0):
                out.append(s)
    return out


def retract(s):
    # x ＝ s(π x) ＋ ι(r(x))
    r = {}
    for x in range(M):
        d = (x - s[PI_(x)]) % M
        r[x] = IOTA_INV[d]
    return r


def main():
    t0 = time.time()
    # K
    S = all_sections(True)
    vals = sorted(s[1] for s in S)
    diff = (S[1][1] - S[0][1]) % M if len(S) == 2 else None
    K = len(S) == 2 and vals == [1, 3] and diff in (2,) and diff == IOTA[1]
    log(f"K 手算例：规范化截面 {len(S)} 个，s(1) ∈ {vals}，差 {diff} ＝ ι(1) ＝ {IOTA[1]} ∈ socle {{0,2}} —— {'PASS' if K else 'FAIL'}")
    for s in S:
        log(f"  s(1)＝{s[1]}：回缩 r_s ＝ {retract(s)}")

    up = runpy.run_path(BASE + "/does_the_sector_label_cost_a_bit_on_the_overlap.py", run_name="up")
    U = up["load_upstream"]()
    HS, PI = U["HS"], U["PI"]
    img, sg = PI[0]
    fixed = [HS.index(j) for j in HS if img[j] == j]
    Bp, Sp = up["sectors"](U, PI[0], 1, M)
    Bm, Sm = up["sectors"](U, PI[0], -1, M)
    B2, S2 = up["sectors"](U, PI[0], 1, 2)
    I = Bp & Bm
    gp = {x: int(x not in Sp) for x in I}
    gm = {x: int(x not in Sm) for x in I}
    A = [x for x in I if gp[x] != gm[x]]
    d, Hgood, _ = up["count_H"](I, gp, gm, M)
    Lok = len(I) == 256 and len(A) == 128 and sum(gm.values()) == 0 and len(Hgood) == 2
    log(f"\n上游载入 {time.time()-t0:.1f}s；π#0 固定面（12 面中位置）{fixed}")
    log(f"L 上游复现：|I| {len(I)} · |A| {len(A)} · γ₋|_I 非零 {sum(gm.values())} · |H| {len(Hgood)} —— {'PASS' if Lok else 'FAIL'}")
    Isorted = sorted(I)
    zero = tuple(0 for _ in Isorted)
    gplus = tuple(gp[x] for x in Isorted)
    H = {"0(＝γ₋|_I)": zero, "γ₊|_I": gplus}
    name_of = {v: k for k, v in H.items()}

    def nm(vec):
        return name_of.get(vec, "∉H")

    # Φ_r
    def phi_r(s, dom):
        r = retract(s)
        return tuple(sum(r[x[f]] for f in fixed) % 2 for x in dom)

    PR = {s[1]: phi_r(s, Isorted) for s in S}
    P1 = len(set(PR.values())) == 1 and list(PR.values())[0] == gplus
    log(f"\nΦ_r：" + " · ".join(f"s(1)＝{k} ↦ {nm(v)}" for k, v in PR.items()) + f" —— P1 {'PASS' if P1 else 'FAIL'}")

    # Φ_lift
    memb = {}
    for s in S:
        row = []
        for x in sorted(B2):
            lx = tuple(s[c] for c in x)
            row.append((lx in Bp, lx in Bm))
        memb[s[1]] = row
    P2 = memb[1] == memb[3]
    from collections import Counter
    for k, row in memb.items():
        log(f"Φ_lift s(1)＝{k}：B_𝔽₂ 256 元提升的落点 (∈B₊, ∈B₋) 分布 {dict(Counter(row))}")
    # 诱导约定：落入唯一扇区 ε 时取 γ_ε；落两扇区或都不落 ⟹ 未定义
    def phi_lift(s):
        out = {}
        for x, (ip, im) in zip(sorted(B2), memb[s[1]]):
            ix = tuple(IOTA[c] for c in x)
            if ip and not im:
                out[ix] = gp[ix]
            elif im and not ip:
                out[ix] = gm[ix]
            else:
                out[ix] = None
        return tuple(out[x] for x in Isorted)
    PL = {s[1]: phi_lift(s) for s in S}
    undefined = {k: sum(1 for v in vec if v is None) for k, vec in PL.items()}
    log(f"Φ_lift 两截面落点逐元相同 {P2}；诱导约定未定义（落两扇区或都不落）的元数 {undefined}；"
        + " · ".join(f"s(1)＝{k} ↦ {nm(v) if None not in v else '部分定义'}" for k, v in PL.items())
        + f" —— P2 {'PASS' if P2 else 'FAIL'}")

    # Aut 作用
    auts = [1, 3]
    act_s = {a: {s[1]: (a * s[1]) % M for s in S} for a in auts}
    free_trans = act_s[3] == {1: 3, 3: 1}
    act_I = all(tuple((3 * c) % M for c in x) == x for x in I)
    Bp_stable = all(tuple((3 * c) % M for c in x) in Bp for x in Bp) and all(tuple((3 * c) % M for c in x) in Sp for x in Sp)
    Bm_stable = all(tuple((3 * c) % M for c in x) in Bm for x in Bm) and all(tuple((3 * c) % M for c in x) in Sm for x in Sm)
    log(f"\nAut(ℤ/4)：α＝−1 在 {{s}} 上 {act_s[3]}（自由传递 {free_trans}）· 在 I 上逐元平凡 {act_I} · B₊,S₊ 稳定 {Bp_stable} · B₋,S₋ 稳定 {Bm_stable} ⟹ H 两元皆被固定")
    # 全部映射 {s}→H
    keys = list(H)
    maps = list(itertools.product(keys, repeat=2))  # (Φ(s1), Φ(s3))
    eq = [mp for mp in maps if mp[0] == mp[1]]  # H 上作用平凡、α 交换 s1↔s3 ⟹ 等变 ⟺ Φ(s1)＝Φ(s3)
    eq_bij = [mp for mp in eq if mp[0] != mp[1]]
    P3 = len(eq_bij) > 0
    log(f"{{s}}→H 映射 {len(maps)} 个：等变 {len(eq)}（{eq}）· 等变双射 {len(eq_bij)} —— P3（预期 FAIL）{'PASS' if P3 else 'FAIL'}")

    # Φ_lab
    lab = {1: "γ₊|_I", 3: "0(＝γ₋|_I)"}
    lab_eq = all(lab[act_s[3][k]] == lab[k] for k in lab)
    P4 = not lab_eq
    log(f"Φ_lab：s(1)＝1 ↦ γ₊|_I · s(1)＝3 ↦ γ₋|_I＝0；双射；等变 {lab_eq} —— P4 {'PASS' if P4 else 'FAIL'}")

    # P5 差群层
    delta_maps = [0, 1]  # Hom(𝔽₂,𝔽₂)：δ(1)
    img5 = {dl: tuple((dl * v) % 2 for v in gplus) for dl in delta_maps}
    hom_ok = all(tuple((a + b) % 2 for a, b in zip(img5[x], img5[y])) == img5[(x + y) % 2] for x in delta_maps for y in delta_maps)
    P5 = hom_ok and set(img5.values()) == set(H.values()) and len(set(img5.values())) == 2
    log(f"差群：S 的差 s′−s ∈ ι(Hom(𝔽₂,𝔽₂)) ＝ {{0, ι}}；δ ↦ δ∘γ₊|_I：" + " · ".join(f"δ(1)＝{k} ↦ {nm(v)}" for k, v in img5.items())
        + f"；同态 {hom_ok} —— P5 {'PASS' if P5 else 'FAIL'}")

    # C 证伪臂
    Bms = sorted(Bm)
    PRm = {s[1]: phi_r(s, Bms) for s in S}
    ndiff = sum(1 for a, b in zip(PRm[1], PRm[3]) if a != b)
    C = ndiff == 0
    log(f"\nC 证伪臂：Φ_r 读数器在 B₋（65536 元）上两截面不一致 {ndiff} 元 —— 「常值」{'PASS（无鉴别力！）' if C else 'FAIL（预期）'}")

    # U 未规范化
    SU = all_sections(False)
    PU = {(s[0], s[1]): nm(phi_r(s, Isorted)) for s in SU}
    Uok = len(set(PU.values())) == 1 and list(PU.values())[0] == "γ₊|_I"
    log(f"U 未规范化截面 {len(SU)} 个：{PU} —— {'PASS' if Uok else 'FAIL'}")

    log("\n—— 预注册判定 ——")
    for n, v in [("K 手算例", K), ("L 上游复现", Lok), ("P1 Φ_r 常值＝γ₊|_I", P1), ("P2 Φ_lift 常值", P2),
                 ("P3 存在 Aut-等变双射（预期 FAIL）", P3), ("P4 Φ_lab 非等变", P4), ("P5 差群同构 ℤ/2≅H", P5),
                 ("C 证伪臂 B₋ 上常值（预期 FAIL）", C), ("U 未规范化仍常值", Uok)]:
        log(f"{n} : {'PASS' if v else 'FAIL'}")
    log(f"\n用时 {time.time()-t0:.1f}s")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
