"""
does_the_hand_bit_split_off_where_one_equals_its_square.py

算什么：`W³ ⟦锚:洞心C3即两手反向的Frobenius⟧` 的手征号 χ（a∘m ＝ Frob^χ 于 𝔽₈∖𝔽₂）是否即 Gal(𝔽₄/𝔽₂) 那一位。
        以洞心 ω, ω² 为两极取坐标 y(x) ＝ (x＋ω)/(x＋ω²)，a∘m（x ↦ 1/x ＋ 1）在 y 下为 y ↦ λy（Möbius 两不动点，文献值）；
        Frobenius 在 y 下为 y ↦ 1/y²（对调两极）。手推：a∘m(x) ＝ Frob^e(x) ⟺ λy ＝ y^((−2)^e) ⟹ e＝2 ⟺ y³＝λ，e＝1 ⟺ y³＝λ⁻¹。
        重合点 x ∈ {0,1,∞}（x ＝ x²）上 y ∈ {ω², ω, 1}，y³ ＝ 1。
        𝔽₆₄ ＝ 𝔽₂[z]/(z⁶＋z＋1)，ω ＝ z²¹，θ 取 𝔽₆₄ 中 t³＋t²＋1 的一个根（同 `is_the_hole_centre_c3_the_body_diagonal_turn.py` 的正规元）。
辖域：P¹(𝔽₆₄) 全部 65 点（Q0）；k ＝ 3 的 9 点（Q1–Q4）。
预注册（运行前写）：
  Q0 y(a∘m(x)) ＝ λ·y(x) 对 65 点同一 λ ∈ {ω, ω²}。FAIL 格：λ 不恒定或不是三次单位根。
  Q1 x ∈ {0,1,∞}：y³ ＝ 1（3/3）。
  Q2 x ∈ 𝔽₈∖𝔽₂：y³ ∈ {ω, ω²}（6/6），同一 Frobenius 轨道上恒定，两轨道不同。
  Q3 a∘m ＝ Frob² 的轨道 ⟺ y³ ＝ λ（a∘m ＝ Frob 的轨道 ⟺ y³ ＝ λ⁻¹）。
  Q4 ω ↔ ω² 对调重定义 y 与 λ 后 Q0–Q3 照式成立，且新 y³ ＝ 旧 y³ 之逆。
  C 对照（预期 FAIL）：不取立方，y 本身在 {0,1,∞} 上全为 1。若它 PASS ⟹ 立方不承重，Q1 无鉴别力。
"""
BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_hand_bit_split_off_where_one_equals_its_square_results.txt"
MOD = (1 << 6) | 0b11  # z⁶ + z + 1
INF = "inf"


def mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & (1 << 6):
            a ^= MOD
    return r


def pw(a, n):
    r = 1
    for _ in range(n):
        r = mul(r, a)
    return r


def inv(a):
    return pw(a, 62)


def div(a, b):
    return mul(a, inv(b))


def am(x):
    if x == INF:
        return 1
    if x == 0:
        return INF
    return inv(x) ^ 1


def frob(x):
    return x if x == INF else mul(x, x)


def ycoord(x, w, w2):
    if x == INF:
        return 1
    num, den = x ^ w, x ^ w2
    if den == 0:
        return INF
    return div(num, den)


def run():
    log = []
    z = 0b10
    assert pw(z, 63) == 1 and all(pw(z, 63 // p) != 1 for p in (3, 7))
    w = pw(z, 21)
    w2 = mul(w, w)
    assert w != 1 and mul(w, w2) == 1 and w2 ^ w ^ 1 == 0
    roots = [x for x in range(64) if pw(x, 3) ^ pw(x, 2) ^ 1 == 0]
    assert len(roots) == 3
    th = roots[0]
    hand1 = [th, frob(th), frob(frob(th))]
    hand2 = [x ^ 1 for x in hand1]
    pts = list(range(64)) + [INF]

    def orbit_exp(x):
        y, e = x, 0
        while y != am(x):
            y, e = frob(y), e + 1
            assert e < 3
        return e

    def check(wa, wb, tag):
        ok = True
        lams = set()
        for x in pts:
            yx, ya = ycoord(x, wa, wb), ycoord(am(x), wa, wb)
            if yx in (0, INF) or ya in (0, INF):
                if not ((yx == 0 and ya == 0) or (yx == INF and ya == INF)):
                    lams.add("bad")
                continue
            lams.add(div(ya, yx))
        lam = next(iter(lams)) if len(lams) == 1 else None
        q0 = lam in (wa, wb)
        log.append(f"[{tag}] Q0 λ 恒定且为三次单位根：λ ∈ {sorted(map(str, lams))} —— {'PASS' if q0 else 'FAIL'}")
        cube = lambda x: pw(ycoord(x, wa, wb), 3) if ycoord(x, wa, wb) != INF else INF
        c1 = [cube(x) for x in (0, 1, INF)]
        q1 = all(c == 1 for c in c1)
        log.append(f"[{tag}] Q1 重合点 0,1,∞ 上 y³ ＝ {c1} —— {'PASS' if q1 else 'FAIL'}")
        h1 = {cube(x) for x in hand1}
        h2 = {cube(x) for x in hand2}
        q2 = len(h1) == 1 and len(h2) == 1 and h1 | h2 == {wa, wb}
        e1, e2 = {orbit_exp(x) for x in hand1}, {orbit_exp(x) for x in hand2}
        log.append(f"[{tag}] Q2 手一（a∘m＝Frob^{sorted(e1)}）y³ {h1} · 手二（Frob^{sorted(e2)}）y³ {h2} —— {'PASS' if q2 else 'FAIL'}")
        q3 = q0 and q2
        if q3:
            for hs, es in ((h1, e1), (h2, e2)):
                (c,), (e,) = hs, es
                q3 &= (e == 2) == (c == lam) and (e == 1) == (c == inv(lam))
        log.append(f"[{tag}] Q3 Frob² 那手 ⟺ y³ ＝ λ（λ ＝ {'ω' if lam == w else 'ω²' if lam == w2 else lam}）—— {'PASS' if q3 else 'FAIL'}")
        raw = [ycoord(x, wa, wb) for x in (0, 1, INF)]
        c_fail = not all(r == 1 for r in raw)
        log.append(f"[{tag}] C 不取立方：重合点上 y ＝ {raw} —— {'FAIL（预期）' if c_fail else 'PASS（立方不承重！）'}")
        ok = q0 and q1 and q2 and q3 and c_fail
        return ok, lam, (next(iter(h1)), next(iter(h2)))

    log.append(f"𝔽₆₄：ω ＝ {w}，ω² ＝ {w2}；θ ＝ {th}；手一 {hand1}（重量 1）· 手二 {hand2}（重量 2）")
    okA, lamA, cA = check(w, w2, "ω 为零极")
    okB, lamB, cB = check(w2, w, "ω² 为零极")
    q4 = okA and okB and cB == (inv(cA[0]), inv(cA[1])) and lamB == inv(lamA)
    log.append(f"Q4 ω↔ω² 对调：两组 y³ 互逆 {cA} → {cB} · λ 互逆 —— {'PASS' if q4 else 'FAIL'}")
    log.append(f"总判 : {'PASS' if okA and okB and q4 else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    run()
