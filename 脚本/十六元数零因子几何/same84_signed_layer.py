"""same84_signed_layer.py — SAME-84 的规范两位回到带符号层（ℤ）后黏不黏。

问：指标层（𝔽₂，符号已忘）上零因子 84-集的 G-集规范是 V₄ ＝ (ℤ/2)²（`same84_beyond_transitivity.py` P2、P7：
    加倍位 · 配对位，两位不黏）。带符号层：对象换成带号零因子对 {[x],[y]}（x ＝ e_a ± e_b 取到差一个整体号），
    群换成覆盖块嵌入 GL(3,2) 的带号自同构 G̃（e_i ↦ ±e_{φ(i)}，保十六元数乘法表）。
    规范 Aut_{G̃}(X̃) 是什么型？
预注册（判据先于运行）：
  S1 G̃ 的阶 ＝ 16 × #{A ∈ GL(3,2)：号方程相容}（16 ＝ 𝔽₂⁴ 上的特征标，即纯号自同构）。
  S2 X̃ 的大小与「忘号」纤维（每个指标构形上几种带号对）。
  S3 G̃ 在 X̃ 上传递否、稳定子阶。
  S4 规范 Aut_{G̃}(X̃) 的阶、是否交换、元素阶谱。判读：
     含 4 阶元且其平方是纯号翻转 ⟹ 进位把两位黏成一根轴（ℤ/4 型，「n 个洞经 n−1 个 S⁰ 排成一轴」在此成立）；
     初等交换 (ℤ/2)^k ⟹ 带号层不加进位，该规律在此不成立；
     其他 ⟹ 照报。
  S5 规范与指标层 V₄ 的关系：每个 Aut_{G̃}(X̃) 元素是否下降为指标层的某个 Aut（忘号相容），下降映射的像与核。
  S6（看过 S4、S5 后加，探索读数）：下降像里的非恒等元是指标层哪一位；另一位的三种朴素带号提升是否与 G̃ 对易。
     ⚠「另一位在带号层不是规范」由 S4＋S5 推出（规范只有 4 元，全部下降到 {恒等, 该位}），不依赖 S6 只试了三种提升。
辖域：G̃ 只取覆盖块嵌入 GL(3,2) 的那些（第 4 位不动）；对象只取 e_a ± e_b 型二项零因子；整数精确。
对照：S1 在八元数（n=3）上须给 1344（文献与 `同名登记 §3` 一致）；S2 忘号后须回到 84 个构形。
调用方：一次性实验，产出 `same84_signed_layer_results.txt`，由 `互洽（二）` SAME-84 条引用。
"""
from itertools import combinations
from collections import Counter
import same84_beyond_transitivity as m


def solve_f2(rows, rhs, n):
    """rows: list of bitmask over n unknowns; return particular solution bitmask or None."""
    piv = {}
    for r, b in zip(rows, rhs):
        for c in range(n):
            if not (r >> c) & 1:
                continue
            if c in piv:
                pr, pb = piv[c]
                r ^= pr; b ^= pb
            else:
                piv[c] = (r, b); break
        else:
            if b:
                return None
    # back-substitute: set free vars 0
    sol = 0
    for c in sorted(piv, reverse=True):
        r, b = piv[c]
        val = b
        for c2 in range(c + 1, n):
            if (r >> c2) & 1 and (sol >> c2) & 1:
                val ^= 1
        if val:
            sol |= 1 << c
    return sol


def signed_group(tab, nbits, G3):
    """返回 [(phi, eps)]：phi 指标置换（tuple），eps 号位（bitmask，第 i 位 ＝ e_i 的号）。"""
    N = 1 << nbits
    sb = {k: (v[1] < 0) for k, v in tab.items()}
    chars = []
    for w in range(1 << nbits):
        chars.append(sum(1 << i for i in range(N) if bin(i & w).count("1") % 2))
    out = []
    for g in G3:
        phi = tuple(((i >> 3) << 3) | g[i & 7] if nbits == 4 else g[i] for i in range(N))
        rows, rhs = [], []
        for i in range(1, N):
            for j in range(1, N):
                k = i ^ j
                r = (1 << i) ^ (1 << j) ^ ((1 << k) if k else 0)
                rows.append(r); rhs.append(int(sb[(i, j)] ^ sb[(phi[i], phi[j])]))
        rows.append(1); rhs.append(0)            # e_0 ↦ +e_0
        p = solve_f2(rows, rhs, N)
        if p is None:
            continue
        for c in chars:
            out.append((phi, p ^ c))
    return out


def main():
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    def check(tag, cond, msg):
        out(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
        return cond

    G3 = m.gl32_perms()
    # 对照：八元数
    tab3 = m.cd_basis_table(3)
    Go = signed_group(tab3, 3, G3)
    check("S1ctl", len(Go) == 1344, f"八元数带号自同构（覆盖 GL(3,2)）阶 {len(Go)}（须 1344）")

    tab = m.cd_basis_table(4)
    Gt = signed_group(tab, 4, G3)
    out(f"S1 十六元数 G̃ 阶 {len(Gt)} ＝ 16 × {len(Gt)//16}")

    # 带号零因子：x ＝ (a,b,s) 表 e_a + s e_b（a<b，整体号已归一）
    def mul(x, y):
        r = Counter()
        for (i, ci) in ((x[0], 1), (x[1], x[2])):
            for (j, cj) in ((y[0], 1), (y[1], y[2])):
                k, sg = tab[(i, j)]
                r[k] += ci * cj * sg
        return {k: v for k, v in r.items() if v}
    elems = [(a, b, s) for a, b in combinations(range(1, 16), 2) for s in (1, -1)]
    Xt = set()
    asym = 0
    for x in elems:
        for y in elems:
            if not mul(x, y):
                Xt.add(frozenset([x, y]))
                if mul(y, x):
                    asym += 1
    Xt = sorted(Xt, key=lambda p: sorted(p))
    Xti = {p: k for k, p in enumerate(Xt)}
    forget = [frozenset(frozenset(t[:2]) for t in p) for p in Xt]
    fib = Counter(forget)
    out(f"S2 带号对 |X̃| ＝ {len(Xt)} · xy=0 而 yx≠0 的有序对 {asym} · 忘号像 {len(fib)} 个构形 · 纤维 {sorted(set(fib.values()))}")
    check("S2ctl", len(fib) == 84, "忘号后回到 84 个指标构形")

    def act(gx, x):
        phi, eps = gx
        a, b, s = x
        s2 = s * (-1) ** (((eps >> a) & 1) ^ ((eps >> b) & 1))
        pa, pb = phi[a], phi[b]
        return (min(pa, pb), max(pa, pb), s2)
    actT = [tuple(Xti[frozenset(act(gx, x) for x in p)] for p in Xt) for gx in Gt]
    orb = {t[0] for t in actT}
    stab = [k for k, t in enumerate(actT) if t[0] == 0]
    out(f"S3 G̃ 在 X̃ 上轨道（含基点）{len(orb)}/{len(Xt)} · 稳定子阶 {len(stab)}")
    if len(orb) != len(Xt):
        out("   非传递：各轨道大小 " + str(sorted(Counter(min(t[x] for t in actT) for x in range(len(Xt))).values())))

    # S4 · 规范（在基点轨道上，一般 G-集：φ_y(g·x0)=g·y，y ∈ Fix(Stab) 且 Stab(y)=Stab(x0)）
    n = len(Xt)
    rep = {}
    for k, t in enumerate(actT):
        rep.setdefault(t[0], k)
    fix = [y for y in range(n) if all(actT[k][y] == y for k in stab)]
    stab_set = set(stab)
    auts = []
    for y in fix:
        if y not in orb:
            continue
        if {k for k, t in enumerate(actT) if t[y] == y} != stab_set:
            continue
        auts.append({x: actT[rep[x]][y] for x in orb})
    def comp(p, q):
        return {x: p[q[x]] for x in q}
    ident = {x: x for x in orb}
    def ordr(p):
        k, r = 1, p
        while r != ident:
            r = comp(p, r); k += 1
        return k
    orders = Counter(ordr(p) for p in auts)
    abel = all(comp(p, q) == comp(q, p) for p in auts for q in auts)
    out(f"S4 规范阶 {len(auts)} · 交换 {abel} · 元素阶谱 {dict(sorted(orders.items()))}")
    # 纯号翻转：整体把每个带号对的两个号都翻（若是规范的一员）
    def flipall(p):
        return frozenset((t[0], t[1], -t[2]) for t in p)
    fl = {x: Xti[flipall(Xt[x])] for x in orb} if all(flipall(Xt[x]) in Xti for x in orb) else None
    fl_in = fl is not None and fl in auts
    sq_is_flip = [comp(p, p) == fl for p in auts if ordr(p) == 4] if fl_in else []
    out(f"   双号翻转（两个因子同翻号）在规范内 {fl_in} · 4 阶元的平方 ＝ 双号翻转：{sq_is_flip}")
    carry = bool(sq_is_flip) and all(sq_is_flip)
    elem_ab = abel and set(orders) <= {1, 2}
    out(f"S4 判读：{'进位黏合（ℤ/4 型）' if carry else ('初等交换，不黏' if elem_ab else '其他，照报')}")

    # S5 · 下降到指标层
    Xidx = m.zero_divisor_configs(tab)
    Xii = {c: k for k, c in enumerate(Xidx)}
    down = []
    for p in auts:
        img = {}
        ok = True
        for x in p:
            a, b = Xii[forget[x]], Xii[forget[p[x]]]
            if img.setdefault(a, b) != b:
                ok = False; break
        down.append(tuple(img[i] for i in range(84)) if ok and len(img) == 84 else None)
    out(f"S5 规范元素忘号相容者 {sum(d is not None for d in down)}/{len(auts)} · 像中互异 {len({d for d in down if d})}"
          f" · 核（忘号后为恒等）{sum(d == tuple(range(84)) for d in down)}")

    # S6 · 下降像里那个非恒等元是指标层的哪一位（换配对 ρ ／ 异或 8）；另一位为何在带号层不再是规范
    def split(c):
        p, q = [sorted(t) for t in c]
        return p[0], p[1], q[0], q[1]
    rho = tuple(Xii[(lambda a, b, c, d: frozenset([frozenset([a, d]), frozenset([c, b])]))(*split(c))] for c in Xidx)
    x8 = tuple(Xii[frozenset(frozenset(i ^ 8 for i in p) for p in c)] for c in Xidx)
    nontriv = [d for d in down if d and d != tuple(range(84))]
    survive = sorted({("换配对" if d == rho else "异或e8" if d == x8 else "其他") for d in nontriv})
    out(f"S6 带号层规范下降到指标层的非恒等元：{survive}")
    # 失去的那一位：把它提到带号层（两种提升：保号 / 翻一个因子的号）是否与 G̃ 对易
    def lift_candidates(f_idx):
        cands = []
        for mode in ("keep", "flip_x", "flip_both"):
            mp = {}
            for k, p in enumerate(Xt):
                x, y = sorted(p)
                if f_idx == "x8":
                    nx, ny = [(min(t[0] ^ 8, t[1] ^ 8), max(t[0] ^ 8, t[1] ^ 8), t[2]) for t in (x, y)]
                else:
                    (a, b, s), (c, d, t) = (x, y) if x[0] < 8 and y[0] < 8 else (x, y)
                    nx, ny = (a, d, s), (c, b, t)
                if mode in ("flip_x", "flip_both"):
                    nx = (nx[0], nx[1], -nx[2])
                if mode == "flip_both":
                    ny = (ny[0], ny[1], -ny[2])
                key = frozenset([nx, ny])
                if key not in Xti:
                    mp = None; break
                mp[k] = Xti[key]
            cands.append((mode, mp))
        return cands
    for name, f in (("异或e8", "x8"), ("换配对", "rho")):
        res = []
        for mode, mp in lift_candidates(f):
            if mp is None:
                res.append(f"{mode}:出 X̃"); continue
            comm = all(mp[actT[k][x]] == actT[k][mp[x]] for k in range(0, len(Gt), 7) for x in range(n))
            res.append(f"{mode}:{'与 G̃ 对易' if comm else '不对易'}")
        out(f"   指标层「{name}」的带号提升：" + " · ".join(res))

    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
