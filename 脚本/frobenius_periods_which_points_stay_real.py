"""P²(𝔽_{2^k}) 的外 Frobenius 闭点分解 ＋ GL(3,2) 的 3 阶元作内 Frobenius（v615）

问句（11-08）：沿多个周期看 L∞ 与 Fano 的元素，哪些被转为实在，哪些保留为可能性。
☠ 原读法「在第 k 周期实在 ＝ 坐标落在 𝔽_{2^k} 的点」已撤（7 个 Fano 点皆实在，实在／可能住在关系上，不在点上）。
本脚本只给闭点度表与内 Frobenius 钉点；外 Frobenius（系数扩张，逐坐标 x↦x²）与内 Frobenius
（取定 𝔽₂³≅𝔽₈ 后的 x↦x²）是两物，见 `同名登记 ⟦锚:Frobenius两物⟧`。
一个点的度 d ＝ 它的 Frobenius 轨道长 ＝ 它最小定义域 𝔽_{2^d} 的次数。
该点坐标落在 𝔽_{2^k} ⟺ d | k（𝔽_{2^d} ⊂ 𝔽_{2^k} ⟺ d | k，文献值）。

两条臂：
  [A] Möbius 反演：闭点数 a_d = (1/d) Σ_{e|d} μ(d/e) N_e，N_e ＝ 4^e+2^e+1（P²）／2^e+1（P¹）
  [B] 穷举：在 𝔽_{2^k}（k≤6）里枚举 P² 全部点，平方各坐标求 Frobenius 轨道
  两臂共享的只有点数公式之外的东西：B 不用 N_e，只用域乘法。
证伪臂 [F]：若把周期读成子域链（每一周期包含上一周期，即 N_k − N_{k−1} 为「第 k 周期新生」），
  k=3 处 FAIL：N_3 − N_2 = 52，而真正在 𝔽₈ 里不属 𝔽₂ 的点 = 66（𝔽₄ ⊄ 𝔽₈）。

标记无关性：GL(3,2) 在线上、反旗上皆可迁 ⟹ 「在 L∞ 上」「反旗稳定子轨道」的计数与标号约定无关。
本脚本取 e_i ↔ i 的二进制位 (b0,b1,b2)，L∞={e₂,e₄,e₆} ＝ {b0=0}，e₇=(1,1,1)。
"""
from itertools import product
from math import gcd

POLY = {1: 0b11, 2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101, 6: 0b1000011}
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def mobius(n):
    r, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            r = -r
        p += 1
    return -r if m > 1 else r


def closed_points(N, d):
    return sum(mobius(d // e) * N(e) for e in range(1, d + 1) if d % e == 0) // d


NP2 = lambda e: 4 ** e + 2 ** e + 1
NP1 = lambda e: 2 ** e + 1


class GF:
    def __init__(self, k):
        self.k, self.q, self.poly = k, 2 ** k, POLY[k]
        self.inv = {}
        for a in range(1, self.q):
            for b in range(1, self.q):
                if self.mul(a, b) == 1:
                    self.inv[a] = b
                    break

    def mul(self, a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a & self.q:
                a ^= self.poly
        return r


def normalize(F, v):
    for c in v:
        if c:
            i = F.inv[c]
            return tuple(F.mul(i, x) for x in v)
    raise ValueError


def points(F):
    return [v for v in product(range(F.q), repeat=3) if any(v) and v[[i for i in range(3) if v[i]][0]] == 1]


def frob_orbits(F):
    seen, orbs = set(), []
    for p in points(F):
        if p in seen:
            continue
        orb, x = [], p
        while x not in orb:
            orb.append(x)
            x = normalize(F, tuple(F.mul(c, c) for c in x))
        seen.update(orb)
        orbs.append(frozenset(orb))
    return orbs


LINES = [a for a in product((0, 1), repeat=3) if any(a)]  # F₂-线 {x : a·x = 0}
LINF = (1, 0, 0)
E7 = (1, 1, 1)


def on_line(a, x):
    s = 0
    for ai, xi in zip(a, x):
        if ai:
            s ^= xi
    return s == 0


def gl32():
    out = []
    for m in product((0, 1), repeat=9):
        M = (m[0:3], m[3:6], m[6:9])
        cols = {tuple(M[r][c] for r in range(3)) for c in range(3)}
        imgs = {tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3)) for v in product((0, 1), repeat=3)}
        if len(imgs) == 8:
            out.append(M)
    return out


def act(F, M, x):
    y = []
    for r in range(3):
        s = 0
        for c in range(3):
            if M[r][c]:
                s ^= x[c]
        y.append(s)
    return normalize(F, tuple(y))


def act_f2(M, v):
    return tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))


G = gl32()
check("|GL(3,2)| = 168", len(G) == 168)
LINF_PTS = {v for v in product((0, 1), repeat=3) if any(v) and on_line(LINF, v)}
STAB_L = [M for M in G if {act_f2(M, v) for v in LINF_PTS} == LINF_PTS]
STAB_P = [M for M in G if act_f2(M, E7) == E7]
STAB_AF = [M for M in STAB_L if M in STAB_P]
FLAG_P = (0, 1, 0)  # e₂ ∈ L∞
STAB_FL = [M for M in STAB_L if act_f2(M, FLAG_P) == FLAG_P]
check("|Stab(L∞)| = |Stab(e₇)| = 24 · |反旗| = 6 · |旗| = 8",
      (len(STAB_L), len(STAB_P), len(STAB_AF), len(STAB_FL)) == (24, 24, 6, 8))
GROUPS = [("GL(3,2)", G), ("Stab(L∞)", STAB_L), ("Stab(e₇)", STAB_P), ("旗", STAB_FL), ("反旗(e₇,L∞)", STAB_AF)]


def orbit_count(F, grp, cps):
    idx = {c: i for i, c in enumerate(cps)}
    seen, sizes = set(), []
    for c in cps:
        if c in seen:
            continue
        stack, orb = [c], set()
        while stack:
            z = stack.pop()
            if z in orb:
                continue
            orb.add(z)
            p = next(iter(z))
            for M in grp:
                w = act(F, M, p)
                img = next(cc for cc in cps if w in cc) if w not in lookup else lookup[w]
                stack.append(img)
        seen |= orb
        sizes.append(len(orb))
    return sorted(sizes)


print("\n[A×B] P² 闭点按度 d：Möbius vs Frobenius 穷举（k ≤ 6）")
print(" d | P² 闭点 | 在 L∞ 上 | 在其余 6 线上 | 不在任何 𝔽₂-线（自由）| 周期内实在频率 1/d")
table = {}
for k in range(1, 7):
    F = GF(k)
    orbs = frob_orbits(F)
    byd = {}
    for o in orbs:
        byd.setdefault(len(o), []).append(o)
    cps = byd.get(k, [])
    for d in byd:
        check(f"k={k} d={d}: 穷举 {len(byd[d])} = Möbius {closed_points(NP2, d)}", len(byd[d]) == closed_points(NP2, d))
    onL = sum(1 for o in cps if on_line(LINF, next(iter(o))))
    onAny = sum(1 for o in cps if any(on_line(a, next(iter(o))) for a in LINES))
    nlines = [sum(1 for o in cps if on_line(a, next(iter(o)))) for a in LINES]
    if k >= 2:
        check(f"d={k}: 每点至多在一条 𝔽₂-线上（两线交于 𝔽₂-点）", sum(nlines) == onAny)
    check(f"d={k}: L∞ 上闭点 = P¹ 闭点 {closed_points(NP1, k)}", onL == closed_points(NP1, k) or k == 1)
    table[k] = (len(cps), onL, onAny - onL, len(cps) - onAny)
    print(f" {k} | {len(cps):6d} | {onL:7d} | {onAny - onL:10d} | {len(cps) - onAny:10d} | 1/{k}")

    if k <= 4:
        lookup = {p: c for c in cps for p in c}
        for name, grp in GROUPS:
            sizes = orbit_count(F, grp, cps)
            print(f"     {name:12s} 在度 {k} 闭点上的轨道长 {sizes}")
            if k == 3 and name == "GL(3,2)":
                check("度 3：GL(3,2) 轨道 = 线上 14 ＋ 自由 8（自由 8 ↔ 8 个 Sylow-7）", sizes == [8, 14])

print("\n[持续] 相邻周期 k → k+1 共同实在的点 ＝ 度 d | gcd(k,k+1)=1 ⟹ 只剩 7 个 Fano 点")
for k in range(1, 8):
    both = sum(closed_points(NP2, d) * d for d in range(1, k + 2) if k % d == 0 and (k + 1) % d == 0)
    recyc = NP2(k) - both
    born = NP2(k + 1) - both
    print(f" k={k}→{k+1}: 实在 {NP2(k)} → {NP2(k+1)} · 留存 {both} · 回收 {recyc} · 新生 {born}")
    check(f"k={k}: 留存 = 7", both == 7)
L1 = [(k, NP1(k) - sum(closed_points(NP1, d) * d for d in range(1, k + 2) if k % d == 0 and (k + 1) % d == 0)) for k in range(1, 8)]
print(" L∞ 单独：每步留存 3（P¹(𝔽₂)），回收", [r for _, r in L1])

print("\n[F] 证伪臂：把周期读成子域链（N_k − N_{k−1} = 第 k 周期新生）")
naive = NP2(3) - NP2(2)
true = NP2(3) - 7
print(f" k=3：链读法新生 {naive} · 实际 𝔽₈ 中非 𝔽₂ 点 {true}")
check("[F] 链读法在 k=3 不等于实算（证伪臂应 FAIL 在此格 ⟹ 此处 PASS 表示两读法确实分开）", naive != true)
print(" 子域链 𝔽₂⊂𝔽₄⊂𝔽₁₆⊂…（k=2^n）上留存 = 上一周期全部：", [NP2(2 ** n) for n in range(4)], "单调累积，无回收")

print("\n[内] 内部 Frobenius：把 Fano 的 8 个地址读成 𝔽₈，x ↦ x²（⚠ 与上文「系数扩张的 Frobenius」不是同一个对象：")
print("    上文那个固定全部 7 个 Fano 点；这个是 GL(3,2) 里的 3 阶元）")
VV = [v for v in product((0, 1), repeat=3) if any(v)]
I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
mm = lambda A, B: tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3)) for i in range(3))
O3 = [M for M in G if M != I3 and mm(mm(M, M), M) == I3]
AF = set()
for M in O3:
    fp = [v for v in VV if act_f2(M, v) == v]
    fl = [a for a in VV if {act_f2(M, v) for v in VV if on_line(a, v)} == {v for v in VV if on_line(a, v)}]
    check("3 阶元恰钉 1 点 1 线且点不在线上", len(fp) == 1 and len(fl) == 1 and not on_line(fl[0], fp[0]))
    AF.add((fp[0], fl[0]))
inv = lambda g: next(h for h in G if mm(g, h) == I3)
check("3 阶元 56 个、单一共轭类", len(O3) == 56 and {mm(mm(g, O3[0]), inv(g)) for g in G} == set(O3))
check("3 阶元 ↔ 反旗：28 个反旗全被取到（每个反旗 g, g² 两个）", len(AF) == 28)
SHIFT = ((0, 0, 1), (1, 0, 0), (0, 1, 0))  # 正规基下平方 ＝ 坐标循环移位
fixed = [v for v in VV if act_f2(SHIFT, v) == v]
line = [a for a in VV if {act_f2(SHIFT, v) for v in VV if on_line(a, v)} == {v for v in VV if on_line(a, v)}]
print(f" 正规基 Frobenius：不动点 {fixed}（＝e₇，连同 000 即 x²=x 的 {{0,1}}）· 不变线法向 {line} ＝ circle {{e₃,e₅,e₆}}")
check("正规基 Frobenius 的反旗 ＝ (e₇, circle)，不是 (e₇, L∞)", fixed == [E7] and line == [(1, 1, 1)])
check("(e₇, L∞) 也是某个 3 阶元（某种 𝔽₈ 认同）的反旗", (E7, LINF) in AF)

print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
