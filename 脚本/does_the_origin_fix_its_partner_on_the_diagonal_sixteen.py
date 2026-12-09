"""
does_the_origin_fix_its_partner_on_the_diagonal_sixteen.py

算什么：上游 `is_the_diagonal_sixteen_a_two_layer_torsor.py` 给出 O⊕O 对角 16 槽 ＝ 𝔽₂⁴ 平移 torsor（槽 (s,b)，s ＝ 手征方，b ∈ 𝔽₂³）。
        问：O⊕O 结构的对称（16 槽上的带号置换 P，P γ_x P⁻¹ ＝ ±γ_y，即 γ 生成元集的单项正规化子）在对角上的像是哪个群；
        选定一个原点（锥点接入的那一槽）后，稳定子在 16 槽上的轨道是
          1＋7＋1＋7（另一方的伙伴被结构自动定死）还是 1＋7＋8（伙伴须另选，log₂8）。
        读法：锥化再配上一个自己配对伙伴，锥化是在读取 2D fano 的读数，从 16 个对角上进行。
推理闸：像必正规化 ⟨γ⟩ 的像 𝔽₂⁴ 且保奇陪集 {(1,x)}（生成元集）⟹ 像 ⊂ U ＝ 𝔽₂⁴ ⋊ {(s,b) ↦ (s, Ab ⊕ s·v)}，|U| ＝ 16·8·168 ＝ 21504。
        平移部分由 ⟨γ⟩ 自身实现，只需逐个判 1344 个线性部分 (A, v) 能否配上符号；符号条件是 𝔽₂ 上线性方程组（d_i ＋ d_j ＋ ε_x ＝ 号位）。
辖域：Cayley–Dickson 基；全量 1344；精确。
预注册（运行前写）：
  Q1 正对照：v ＝ 0 时可解者含八元数单项自同构的像——数目 ＝ 168（GL(3,2) 全体）。FAIL 格：≠ 168 ⟹ 解算器或推理闸错。
  Q2 负对照：一个非 U 内的置换（对换两槽 (0,1)↔(0,2)）不可解。FAIL 格：可解。
  Q3 主读数：v ≠ 0 的可解数 N_shear。N_shear ＝ 0 ⟹ 像 ＝ G1（阶 2688），选原点后轨道 1＋7＋1＋7（伙伴自动）；
     N_shear ＝ 1176（全部）⟹ 像 ＝ U，轨道 1＋7＋8（伙伴另付 log₂8）。介于之间照实报。FAIL 格：无（这是要测的量）。
  Q4 读出稳定子轨道：对可解群（含平移）取原点 (0,0) 的稳定子，报其在 16 槽上的轨道尺寸。FAIL 格：与 Q3 推出的不符。
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/does_the_origin_fix_its_partner_on_the_diagonal_sixteen_results.txt"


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


def e(i, n=8):
    v = [0] * n
    v[i] = 1
    return v


def gamma_sp(x):
    """γ_x 的带号置换：列 j ↦ (行 r, 号 c∈{0,1}，1 表负)。"""
    X = e(x)
    Xb = conj(X)
    out = {}
    for j in range(16):
        if j < 8:
            col = [0] * 8 + [-t for t in cd_mul(Xb, e(j))]
        else:
            col = cd_mul(X, e(j - 8)) + [0] * 8
        nz = [(i, v) for i, v in enumerate(col) if v]
        assert len(nz) == 1 and abs(nz[0][1]) == 1
        out[j] = (nz[0][0], 1 if nz[0][1] < 0 else 0)
    return out


GAM = [gamma_sp(x) for x in range(8)]
# 去号像：γ_x ＝ (s,b) ↦ (s⊕1, b⊕x)（上游 P2 已核）
for x in range(8):
    for j in range(16):
        s, b = divmod(j, 8)
        assert GAM[x][j][0] == (1 - s) * 8 + (b ^ x)


def solve_f2(rows, nvar):
    """rows: (mask, rhs)。返回是否相容。"""
    piv = {}
    for m, r in rows:
        while m:
            h = m.bit_length() - 1
            if h in piv:
                pm, pr = piv[h]
                m ^= pm
                r ^= pr
            else:
                piv[h] = (m, r)
                break
        else:
            if r:
                return False
    return True


def solvable(perm):
    """perm: 16 槽置换。判是否存在号 d∈𝔽₂¹⁶ 使 P γ_x P⁻¹ ＝ ±γ_{y(x)} 对全部 x。
    变量：d_0..d_15（位 0..15），ε_x（位 16..23）。"""
    inv = [None] * 16
    for i, p in enumerate(perm):
        inv[p] = i
    rows = []
    for x in range(8):
        # 共轭后：列 perm[j] ↦ 行 perm[r]，号 c ⊕ d_{perm[j]} ⊕ d_{perm[r]}（P 列 j 号 d 落在 perm[j]）
        img = {perm[j]: perm[GAM[x][j][0]] for j in range(16)}
        ys = [y for y in range(8) if all(GAM[y][k][0] == img[k] for k in range(16))]
        if len(ys) != 1:
            return False
        y = ys[0]
        for j in range(16):
            r, c = GAM[x][j]
            a, b = perm[j], perm[r]
            mask = (1 << a) ^ (1 << b) ^ (1 << (16 + x))
            rows.append((mask, c ^ GAM[y][a][1]))
    return solve_f2(rows, 24)


def gl32():
    out = []
    for cols in itertools.product(range(1, 8), repeat=3):
        a, b, c = cols
        span = {0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}
        if len(span) == 8:
            out.append(cols)
    return out


def apply(A, b):
    return (A[0] if b & 1 else 0) ^ (A[1] if b & 2 else 0) ^ (A[2] if b & 4 else 0)


def lin_perm(A, v):
    p = []
    for j in range(16):
        s, b = divmod(j, 8)
        p.append(s * 8 + (apply(A, b) ^ (v if s else 0)))
    return tuple(p)


GL = gl32()
assert len(GL) == 168
lines = []
log = lines.append
ok = {}

sol = [(A, v) for A in GL for v in range(8) if solvable(lin_perm(A, v))]
n0 = sum(1 for A, v in sol if v == 0)
ns = sum(1 for A, v in sol if v != 0)
ok["Q1"] = n0 == 168
log(f"Q1 正对照 v＝0 可解 {n0}/168: {'PASS' if ok['Q1'] else 'FAIL'}")

bad = list(range(16))
bad[1], bad[2] = 2, 1
ok["Q2"] = not solvable(tuple(bad))
log(f"Q2 负对照 对换 (0,1)↔(0,2) 不可解: {'PASS' if ok['Q2'] else 'FAIL'}")

log(f"Q3 剪切 v≠0 可解 N_shear ＝ {ns}/1176 · 线性部分可解共 {len(sol)}/1344 ⟹ 对角像阶 {16 * len(sol)}")

# Q4 稳定子轨道
trans = [tuple(((j // 8) ^ t) * 8 + ((j % 8) ^ w) for j in range(16)) for t in (0, 1) for w in range(8)]
group = {tuple(L[T[j]] for j in range(16)) for (A, v) in sol for L in [lin_perm(A, v)] for T in trans}
stab = [g for g in group if g[0] == 0]
seen, orbs = set(), []
for i in range(16):
    if i in seen:
        continue
    o = {g[i] for g in stab}
    seen |= o
    orbs.append(sorted(o))
sizes = sorted(len(o) for o in orbs)
expect = [1, 1, 7, 7] if ns == 0 else ([1, 7, 8] if ns == 1176 else None)
ok["Q4"] = expect is None or sizes == expect
log(f"Q4 |像| ＝ {len(group)} · 原点 (0,0) 稳定子阶 {len(stab)} · 轨道尺寸 {sizes} · 轨道 {orbs}: {'PASS' if ok['Q4'] else 'FAIL'}")
partner = [o for o in orbs if len(o) == 1 and o != [0]]
log(f"伙伴（另一方被自动定死的单槽）: {partner if partner else '无 ⟹ 须另选'}")
# Q5 符号臂实证：解出 d，构造 P，矩阵乘回核 P γ_x Pᵀ ＝ ±γ_y（Q2 在找 y 处即被拦，未经符号解算器）
def solve_assign(perm):
    rows = []
    for x in range(8):
        img = {perm[j]: perm[GAM[x][j][0]] for j in range(16)}
        y = [y for y in range(8) if all(GAM[y][k][0] == img[k] for k in range(16))][0]
        for j in range(16):
            r, c = GAM[x][j]
            a, b = perm[j], perm[r]
            rows.append(((1 << a) ^ (1 << b) ^ (1 << (16 + x)), c ^ GAM[y][a][1]))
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
    val = {}
    for h in sorted(piv):
        m, r = piv[h]
        acc = r
        for k in range(h):
            if m >> k & 1:
                acc ^= val.get(k, 0)
        val[h] = acc
    return [val.get(i, 0) for i in range(16)]


def mat_of(sp_or_perm, signs=None):
    M = [[0] * 16 for _ in range(16)]
    for j in range(16):
        if signs is None:
            r, c = sp_or_perm[j]
            M[r][j] = -1 if c else 1
        else:
            M[sp_or_perm[j]][j] = -1 if signs[sp_or_perm[j]] else 1
    return M


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(16)) for j in range(16)] for i in range(16)]


def tr(A):
    return [list(r) for r in zip(*A)]


GM = [mat_of(GAM[x]) for x in range(8)]
GMset = {}
for y in range(8):
    GMset[str(GM[y])] = y
    GMset[str([[-t for t in r] for r in GM[y]])] = y
fail5 = 0
for (A, v) in sol:
    perm = lin_perm(A, v)
    d = solve_assign(perm)
    P = mat_of(perm, d)
    for x in range(8):
        C = mm(mm(P, GM[x]), tr(P))
        if str(C) not in GMset:
            fail5 += 1
            break
# 证伪：随手翻一个号（d 第 9 位取反）后应有 x 失配——至少对一个剪切
A0, v0 = next((A, v) for A, v in sol if v)
perm0 = lin_perm(A0, v0)
d0 = solve_assign(perm0)
d0[9] ^= 1
P0 = mat_of(perm0, d0)
broke = any(str(mm(mm(P0, GM[x]), tr(P0))) not in GMset for x in range(8))
ok["Q5"] = fail5 == 0 and broke
log(f"Q5 符号实证：1344 个线性部分构造 P 乘回失配 {fail5} · 证伪（翻一位号）失配 {broke}: {'PASS' if ok['Q5'] else 'FAIL'}")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
