"""
is_the_hole_centre_c3_the_body_diagonal_turn.py

算什么：`互洽（二） ⟦锚:洞只在k奇⟧` 的 a∘m（a: x↦x+1, m: x↦1/x，作用于 P¹(𝔽₈)）在 6 个 SC 邻居
        （𝔽₂³ 中重量 1、2 的向量）上是否即 `W³ ⟦锚:π转动障碍机制⟧` 的绕体对角 C₃（坐标循环 x→y→z）。
        𝔽₈ ＝ 𝔽₂[t]/(t³+t²+1)，正规基 {θ, θ², θ⁴}（θ ＝ t），坐标即 W³ 标号（典范标号、正规基）。
辖域：k ＝ 3；6 个 SC 邻居 ＋ 0、1（＝111）、∞ 全部 9 点。
预注册（运行前写）：
  H1 正规基下 a∘m 在 6 个 SC 邻居上 ＝ 坐标循环的某一个非平凡幂（Frob 或 Frob⁻¹）。FAIL 格：不是坐标置换，或是平凡置换。
  H2 a∘m 与 Frobenius 在 P¹(𝔽₈) 全部 9 点上交换。FAIL 格：任一点不交换。
  H3 a∘m 的不动点不在 P¹(𝔽₈) 内（洞心住 𝔽₄∖𝔽₂）。FAIL 格：有不动点。
  C 对照（预期 FAIL）：多项式基 {1, t, t²} 下 a∘m 在重量 1、2 向量上不是坐标置换。若它也是 ⟹ 「正规基」不承重，H1 只是巧合读法。
"""
BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_the_hole_centre_c3_the_body_diagonal_turn_results.txt"
MOD = 0b1101  # t³ + t² + 1
INF = "inf"


def mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0b1000:
            a ^= MOD
    return r


def inv(a):
    for b in range(1, 8):
        if mul(a, b) == 1:
            return b
    raise ValueError


def am(x):  # a∘m : x ↦ 1/x + 1
    if x == INF:
        return 1
    if x == 0:
        return INF
    return inv(x) ^ 1


def frob(x):
    return x if x == INF else mul(x, x)


def coords(x, basis):
    """x 在 basis 下的 𝔽₂ 坐标（穷举 8 个组合）。"""
    for c in range(8):
        s = 0
        for i in range(3):
            if (c >> i) & 1:
                s ^= basis[i]
        if s == x:
            return tuple((c >> i) & 1 for i in range(3))
    raise ValueError


def run():
    log = []
    th = 0b010
    normal = [th, mul(th, th), mul(mul(th, th), mul(th, th))]
    poly = [1, 0b010, 0b100]
    pts = list(range(8)) + [INF]
    h2 = all(am(frob(x)) == frob(am(x)) for x in pts)
    h3 = all(am(x) != x for x in pts)
    shifts = {"Frob(x→y→z)": lambda v: (v[2], v[0], v[1]), "Frob⁻¹(x→z→y)": lambda v: (v[1], v[2], v[0])}

    def as_perm(basis):
        sc = [x for x in range(1, 8) if sum(coords(x, basis)) in (1, 2)]
        out = {}
        for x in sc:
            y = am(x)
            if y == INF or sum(coords(y, basis)) not in (1, 2):
                return sc, None
            out[coords(x, basis)] = coords(y, basis)
        return sc, out

    sc, P = as_perm(normal)
    hit = [n for n, f in shifts.items() if P and all(P[v] == f(v) for v in P)]
    h1 = len(hit) == 1
    log.append(f"正规基 {normal}（1 ＝ {coords(1, normal)}）")
    log.append(f"a∘m 在 6 个 SC 邻居上：{P}")
    log.append(f"H1 坐标循环：{hit} —— {'PASS' if h1 else 'FAIL'}")
    log.append(f"H2 与 Frobenius 交换 9/9：{'PASS' if h2 else 'FAIL'}")
    # 探索读数（H1 FAIL 后补，非预注册）：每条 Frobenius 轨道上 a∘m ＝ Frob^e，e 逐轨道读
    for w in (1, 2):
        orb = [x for x in sc if sum(coords(x, normal)) == w]
        es = set()
        for x in orb:
            y, e = x, 0
            while y != am(x):
                y, e = frob(y), e + 1
                assert e < 3
            es.add(e)
        hand = "T_odd 去 111" if w == 1 else "T_even 去 000"
        log.append(f"  探索：重量 {w}（{hand}）上 a∘m ＝ Frob^{sorted(es)}")
    log.append(f"H3 P¹(𝔽₈) 内无不动点：{'PASS' if h3 else 'FAIL'}")
    _, Q = as_perm(poly)
    qhit = [n for n, f in shifts.items() if Q and all(Q[v] == f(v) for v in Q)]
    is_coord_perm = False
    if Q:
        for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            if all(Q[v] == tuple(v[p[i]] for i in range(3)) for v in Q):
                is_coord_perm = True
    c_ok = not is_coord_perm and not qhit
    log.append(f"C 多项式基下 a∘m：{Q} · 坐标置换 {is_coord_perm} —— {'FAIL（预期）' if c_ok else 'PASS（正规基不承重！）'}")
    ok = h1 and h2 and h3 and c_ok
    log.append(f"总判 : {'PASS' if ok else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    run()
