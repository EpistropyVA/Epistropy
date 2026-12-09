"""
what_does_each_key_cost_on_the_diagonal_sixteen.py

算什么：O⊕O ＝ ℝ¹⁶，γ_x(a,b) ＝ (x·b, −x̄·a)（`边界层析 §3.1`）。带号对称群 N ＝ γ 生成元集的单项正规化子
        （P 带号置换，P γ_x Pᵀ ＝ ±γ_y）。上游：置换像阶 21504，原点不定伙伴
        （`does_the_origin_fix_its_partner_on_the_diagonal_sixteen.py`），两方读反向定向、绝对定向由伙伴定
        （`do_the_two_sides_read_opposite_fano_orientations.py`）。
        本脚本逐级记账（观察者／新原点是解压的钥匙；「定下了接口位置，S⁰ 的入射角是被限制的」）：
          带号原点 +e_o 的轨道 → 其稳定子下带号伙伴的轨道 → 末级稳定子在 16 个带号入射 {±γ_x} 上的轨道；
          对照：只定槽不定号时同一读数。
辖域：Cayley–Dickson 基；N 全量构造（21504 置换 × 号解空间）；精确。
预注册（运行前写）：
  T1 号的齐次解空间 ＝ {±1, ±ω}（ω ＝ diag(I₈, −I₈)，手征），|N| ＝ 21504·4 ＝ 86016。FAIL 格：核 ≠ 4。
  T2 +e_o 的 N-轨道 ＝ 全部 32 个带号槽。FAIL 格：≠ 32。
  T3 Stab(+e_o) 在 B 方带号槽上的轨道 ＝ 16（剪切移槽、ω 翻 B 号）。FAIL 格：≠ 16。
  T4 末级 S ＝ Stab(+e_o, +e_p)，|S| ＝ 86016／32／16 ＝ 168；S 在 {±γ_x} 上轨道 1＋1＋7＋7（实单位入射与其号皆定死）。
     FAIL 格：轨道不符。
  T5 对照（只定槽）：Stab(槽 o, 槽 p) 阶 672，在 {±γ_x} 上轨道 2＋14（±γ 并轨，入射号不定）。FAIL 格：不符。
  T6 证伪臂：S 内无非平凡元固定全部 16 个带号槽 ⟹ S 忠实；若 S 含 −1 或 ω ⟹ T4 的「号定死」判据空转。FAIL 格：S 含 −1 或 ω。
尾注（运行后，预注册 T1／T4／T5／T6 FAIL，照留）：号核 32 ＝ {±1}×{1,ω}×𝔽₂³ 特征 χ_u(b) ＝ (−1)^{u·b}（两方同乘，
     γ_x ↦ χ_u(x)γ_x；`scratch/diag_kernel.py` 逐元核等，一次性）——预注册漏了特征。|N| ＝ 688128 ＝ 2¹⁵·21。
     读数：带号原点 32 · 带号伙伴 16 · S（阶 1344）＝ 特征 8 被 GL(3,2) 扩张、不分裂（阶分布与八元数带号自同构群逐项同；原写「×」直积已撤）· S 在 {±γ_x} 上 1＋1＋14（实单位入射及其号定死，
     其余 7 条入射号被特征翻，不定）。T6 的「忠实」按置换计，特征置换平凡而翻其余槽号 ⟹ 判据本身错设。
     特征翻每条 Fano 线 0 或 2 点 ⟹ 不改定向（7/7 u）。
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/what_does_each_key_cost_on_the_diagonal_sixteen_results.txt"


def conj(x):
    return [x[0]] + [-t for t in x[1:]]


def cd_mul(x, y):
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    ac, dbb = cd_mul(a, c), cd_mul(conj(d), b)
    da, bcc = cd_mul(d, a), cd_mul(b, conj(c))
    return [p - q for p, q in zip(ac, dbb)] + [p + q for p, q in zip(da, bcc)]


def e8(i):
    v = [0] * 8
    v[i] = 1
    return v


def gamma_sp(x):
    X, Xb = e8(x), conj(e8(x))
    out = []
    for j in range(16):
        col = ([0] * 8 + [-t for t in cd_mul(Xb, e8(j))]) if j < 8 else (cd_mul(X, e8(j - 8)) + [0] * 8)
        nz = [(i, v) for i, v in enumerate(col) if v]
        out.append((nz[0][0], 0 if nz[0][1] > 0 else 1))
    return out


GAM = [gamma_sp(x) for x in range(8)]


def gl32():
    return [(a, b, c) for a, b, c in itertools.product(range(1, 8), repeat=3)
            if len({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}) == 8]


def ap(L, b):
    return (L[0] if b & 1 else 0) ^ (L[1] if b & 2 else 0) ^ (L[2] if b & 4 else 0)


def perm_of(L, v, t, w):
    """(s,b) ↦ 线性 (s, Lb ⊕ s·v)，再平移 (s⊕t, b⊕w)。"""
    p = []
    for j in range(16):
        s, b = divmod(j, 8)
        b1 = ap(L, b) ^ (v if s else 0)
        p.append(((s ^ t) * 8) + (b1 ^ w))
    return tuple(p)


def sign_system(perm):
    rows, ys = [], []
    for x in range(8):
        img = {perm[j]: perm[GAM[x][j][0]] for j in range(16)}
        y = [y for y in range(8) if all(GAM[y][k][0] == img[k] for k in range(16))]
        if len(y) != 1:
            return None, None
        ys.append(y[0])
        for j in range(16):
            r, c = GAM[x][j]
            a, b = perm[j], perm[r]
            rows.append(((1 << a) ^ (1 << b) ^ (1 << (16 + x)), c ^ GAM[y[0]][a][1]))
    return rows, ys


def solve_all(rows):
    """返回全部解（d 的 16 位号），𝔽₂ 仿射空间枚举。"""
    piv = {}
    for m, r in rows:
        while m:
            h = m.bit_length() - 1
            if h in piv:
                m ^= piv[h][0]
                r ^= piv[h][1]
            else:
                piv[h] = (m, r)
                break
        else:
            if r:
                return []
    free = [i for i in range(24) if i not in piv]
    sols = set()
    for bits in itertools.product((0, 1), repeat=len(free)):
        val = dict(zip(free, bits))
        for h in sorted(piv):
            m, r = piv[h]
            acc = r
            for k in range(h):
                if m >> k & 1:
                    acc ^= val[k]
            val[h] = acc
        sols.add(tuple(val[i] for i in range(16)))
    return sorted(sols)


lines = []
log = lines.append
ok = {}

# 构造 N：元 ＝ (perm, d)，作用于带号槽 (j, σ) ↦ (perm[j], σ ⊕ d[perm[j]])；作用于 ±γ_x ↦ ±γ_{y}，号 ＝ ε_x
N = []
kernel_sizes = set()
for L in gl32():
    for v in range(8):
        for t in (0, 1):
            for w in range(8):
                perm = perm_of(L, v, t, w)
                rows, ys = sign_system(perm)
                sols = solve_all(rows)
                kernel_sizes.add(len(sols))
                for d in sols:
                    # ε_x：由第一条边读出
                    eps = []
                    for x in range(8):
                        j = 0
                        r, c = GAM[x][j]
                        a, b = perm[j], perm[r]
                        eps.append(c ^ GAM[ys[x]][a][1] ^ d[a] ^ d[b])
                    N.append((perm, d, tuple(ys), tuple(eps)))
ok["T1"] = kernel_sizes == {4} and len(N) == 86016
log(f"T1 每置换号解数 {sorted(kernel_sizes)} · |N| ＝ {len(N)}: {'PASS' if ok['T1'] else 'FAIL'}")


def act_slot(g, js):
    perm, d, _, _ = g
    j, s = js
    return (perm[j], s ^ d[perm[j]])


def act_inc(g, xs):
    _, _, ys, eps = g
    x, s = xs
    return (ys[x], s ^ eps[x])


o, p = (0, 0), (8, 0)
orb_o = {act_slot(g, o) for g in N}
ok["T2"] = len(orb_o) == 32
log(f"T2 +e_o 轨道 {len(orb_o)}: {'PASS' if ok['T2'] else 'FAIL'}")

St_o = [g for g in N if act_slot(g, o) == o]
orb_p = {act_slot(g, p) for g in St_o}
ok["T3"] = len(orb_p) == 16 and all(j >= 8 for j, _ in orb_p)
log(f"T3 |Stab(+e_o)| ＝ {len(St_o)} · 带号伙伴轨道 {len(orb_p)}: {'PASS' if ok['T3'] else 'FAIL'}")

S = [g for g in St_o if act_slot(g, p) == p]
INC = [(x, s) for x in range(8) for s in (0, 1)]


def orbit_sizes(G, items, act):
    seen, out = set(), []
    for it in items:
        if it in seen:
            continue
        orb = {act(g, it) for g in G}
        seen |= orb
        out.append(sorted(orb))
    return out


oS = orbit_sizes(S, INC, act_inc)
ok["T4"] = len(S) == 168 and sorted(len(q) for q in oS) == [1, 1, 7, 7]
log(f"T4 |S| ＝ {len(S)} · {{±γ_x}} 轨道 {sorted(len(q) for q in oS)} · 单点轨道 {[q for q in oS if len(q) == 1]}: {'PASS' if ok['T4'] else 'FAIL'}")

Sslot = [g for g in N if g[0][o[0]] == o[0] and g[0][p[0]] == p[0]]
oSs = orbit_sizes(Sslot, INC, act_inc)
ok["T5"] = len(Sslot) == 672 and sorted(len(q) for q in oSs) == [2, 14]
log(f"T5 对照 只定槽 |Stab| ＝ {len(Sslot)} · {{±γ_x}} 轨道 {sorted(len(q) for q in oSs)}: {'PASS' if ok['T5'] else 'FAIL'}")

ident = tuple(range(16))
minus1 = (ident, (1,) * 16)
omega = (ident, (0,) * 8 + (1,) * 8)
S_pd = {(g[0], g[1]) for g in S}
faithful = sum(1 for g in S if g[0] == ident) == 1
ok["T6"] = faithful and minus1 not in S_pd and omega not in S_pd
log(f"T6 证伪臂 S 忠实 {faithful} · 含 −1 {minus1 in S_pd} · 含 ω {omega in S_pd}: {'PASS' if ok['T6'] else 'FAIL'}")
log("")
log(f"账：带号原点 log₂{len(orb_o)} · 带号伙伴 log₂{len(orb_p)} · 合 log₂{len(orb_o) * len(orb_p)} ＝ log₂(|N|／|S|) ＝ log₂{len(N) // max(len(S), 1)}")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
