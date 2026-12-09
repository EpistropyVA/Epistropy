"""
is_the_diagonal_sixteen_a_two_layer_torsor.py

算什么：`边界层析 §3.1` 观察者代数 O⊕O ＝ ℝ¹⁶，γ_x(a,b) ＝ (x·b, −x̄·a)（Cl(0,8)）。
        判决空间 256 ＝ 16⊗16 的对角 16 槽，每方私有对角 8 ＝ 1（e₀）＋ 7（Fano 点）——私有视角带点。
        问：经 Clifford 作用（γ_x 共轭，保生成元集至多差号）对角 16 槽是何结构——
        私有的 1＋7 带点保留，还是在接口处抹成 2 × 8 无点（𝔽₂ × 𝔽₂³ 的平移 torsor）？
        读法：锥化再配上一个自己配对伙伴，锥化是在读取 2D fano 的读数，从 16 个对角上进行。问：是否给了接口位置？
辖域：八元数取 Cayley–Dickson 基（e_a e_b ＝ ±e_{a⊕b}，a ∈ 𝔽₂³）；整数精确；全量。
预注册（运行前写）：
  P1 γ_x（x 取 8 个基）满足 Cl(0,8)：γ_x² ＝ −1、γ_xγ_y ＋ γ_yγ_x ＝ 0。FAIL 格：任一不符。
  P2 每个 γ_x 为带号置换矩阵；⟨γ⟩ 在 16 槽上的置换像（去号）为 𝔽₂⁴ 正则作用：阶 16、单轨道 16、点稳定子平凡。
     FAIL 格：轨道 ≠ {16} 或阶 ≠ 16。
  P3 偶子群 ⟨γ_xγ_y⟩ 置换像：轨道 8＋8（不换方），每方上为 𝔽₂³ 平移。FAIL 格：轨道 ≠ {8,8} 或非平移。
  P4 共轭保对称／反对称劈分（136 ⊕ 120），且把对角槽 e_i⊗e_i 映到对角槽 ⟹ 对角 16 在 ⟨γ⟩ 下单轨道。FAIL 格：不保或多轨道。
  P5 证伪臂（私有带点）：私有乘法下 e₀ 是唯一平方为 ＋e₀ 的基元 ⟹ 任何保乘表（至多差号）的基置换必固定 e₀，
     私有轨道 ⊂ 1＋7。若 P5 的「唯一正平方」FAIL ⟹ 1＋7 带点不是私有结构，本判定无对照。
  P6 证伪臂（拆 Clifford）：只取左乘 L_x 在单方 8 上（不带换方的 γ），置换像轨道 8、阶 8——证明「换方」那一位由 γ 的离块结构给，
     不是 L_x 自带；若 L_x 已给出 16 槽单轨道 ⟹ P2 判据空转。FAIL 格：L_x 像轨道 ≠ {8}。
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/is_the_diagonal_sixteen_a_two_layer_torsor_results.txt"


def cd_mul(x, y):
    """Cayley–Dickson：(a,b)(c,d) ＝ (ac − d̄b, da + bc̄)，整数向量。"""
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    ac = cd_mul(a, c)
    dbb = cd_mul(conj(d), b)
    da = cd_mul(d, a)
    bcc = cd_mul(b, conj(c))
    return [p - q for p, q in zip(ac, dbb)] + [p + q for p, q in zip(da, bcc)]


def conj(x):
    return [x[0]] + [-t for t in x[1:]]


def e(i, n=8):
    v = [0] * n
    v[i] = 1
    return v


def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def gamma(x):
    """γ_x(a,b) ＝ (x·b, −x̄·a)，16×16 整数矩阵，列 ＝ 像。"""
    G = [[0] * 16 for _ in range(16)]
    xb = conj(x)
    for j in range(16):
        a = e(j) if j < 8 else [0] * 8
        b = e(j - 8) if j >= 8 else [0] * 8
        top = cd_mul(x, b)
        bot = [-t for t in cd_mul(xb, a)]
        col = top + bot
        for i in range(16):
            G[i][j] = col[i]
    return G


def as_signed_perm(M):
    n = len(M)
    p = [None] * n
    for j in range(n):
        nz = [(i, M[i][j]) for i in range(n) if M[i][j]]
        if len(nz) != 1 or abs(nz[0][1]) != 1:
            return None
        p[j] = nz[0][0]
    return tuple(p)


def compose(p, q):
    return tuple(p[q[j]] for j in range(len(q)))


def closure(gens):
    n = len(gens[0])
    idp = tuple(range(n))
    G = {idp}
    frontier = [idp]
    while frontier:
        new = []
        for g in frontier:
            for s in gens:
                h = compose(s, g)
                if h not in G:
                    G.add(h)
                    new.append(h)
        frontier = new
    return G


def orbits(G, n):
    seen, out = set(), []
    for i in range(n):
        if i in seen:
            continue
        orb = {g[i] for g in G}
        seen |= orb
        out.append(sorted(orb))
    return out


lines = []
log = lines.append
ok = {}

I16 = [[int(i == j) for j in range(16)] for i in range(16)]
Gs = [gamma(e(x)) for x in range(8)]

# P1
p1 = True
for x in range(8):
    if matmul(Gs[x], Gs[x]) != [[-v for v in r] for r in I16]:
        p1 = False
for x, y in itertools.combinations(range(8), 2):
    A, B = matmul(Gs[x], Gs[y]), matmul(Gs[y], Gs[x])
    if any(A[i][j] + B[i][j] for i in range(16) for j in range(16)):
        p1 = False
ok["P1"] = p1
log(f"P1 Cl(0,8) 关系: {'PASS' if p1 else 'FAIL'}")

# P2
perms = [as_signed_perm(G) for G in Gs]
p2a = all(p is not None for p in perms)
G = closure(perms)
orb = orbits(G, 16)
stab = [g for g in G if g[0] == 0]
p2 = p2a and len(G) == 16 and [len(o) for o in orb] == [16] and len(stab) == 1
# 𝔽₂⁴ 坐标：槽 (s,b)，s ＝ 方（0＝A,1＝B），b ∈ 𝔽₂³；检 γ_x 去号像 ＝ (s,b) ↦ (s⊕1, b⊕x)
form = all(perms[x][s * 8 + b] == (1 - s) * 8 + (b ^ x) for x in range(8) for s in (0, 1) for b in range(8))
abelian = all(compose(g, h) == compose(h, g) for g in G for h in G)
invol = all(compose(g, g) == tuple(range(16)) for g in G)
ok["P2"] = p2 and form and abelian and invol
log(f"P2 带号置换 {p2a} · |⟨γ⟩| 去号像 ＝ {len(G)} · 轨道 {[len(o) for o in orb]} · 点稳定子 {len(stab)} · "
    f"γ_x ＝ (s,b)↦(s⊕1,b⊕x) {form} · 交换 {abelian} · 全对合 {invol} ⟹ 𝔽₂⁴ 正则: {'PASS' if ok['P2'] else 'FAIL'}")

# P3
even = [compose(perms[x], perms[y]) for x in range(8) for y in range(8)]
Ge = closure(even)
orbe = orbits(Ge, 16)
trans = all(g[s * 8 + b] == s * 8 + (b ^ (g[0] % 8)) for g in Ge for s in (0, 1) for b in range(8))
ok["P3"] = sorted(len(o) for o in orbe) == [8, 8] and trans and len(Ge) == 8
log(f"P3 偶子群像 阶 {len(Ge)} · 轨道 {[len(o) for o in orbe]} · 每方为 𝔽₂³ 平移 {trans}: {'PASS' if ok['P3'] else 'FAIL'}")

# P4 共轭作用于 16×16 矩阵：M ↦ P M Pᵀ（P 带号置换，正交）
def conj_slot(p, i, j):
    return p[i], p[j]

diag = [(i, i) for i in range(16)]
diag_img_ok = all(conj_slot(g, i, i)[0] == conj_slot(g, i, i)[1] for g in G for i in range(16))
# 保对称／反对称：正交共轭 P M Pᵀ 保转置（(PMPᵀ)ᵀ ＝ P Mᵀ Pᵀ）——对带号置换逐个核正交
def is_orth(M):
    return matmul(M, [list(r) for r in zip(*M)]) == I16
orth = all(is_orth(Gm) for Gm in Gs)
diag_orb = {g[0] for g in G}
ok["P4"] = diag_img_ok and orth and len(diag_orb) == 16
log(f"P4 γ 正交 {orth} · 对角槽 ↦ 对角槽 {diag_img_ok} · 对角 16 在 ⟨γ⟩ 下轨道大小 {len(diag_orb)}: {'PASS' if ok['P4'] else 'FAIL'}")

# P5 私有带点
sq = [cd_mul(e(i), e(i))[0] for i in range(8)]
pos = [i for i in range(8) if sq[i] == 1]
ok["P5"] = pos == [0]
log(f"P5 私有：基元平方 e₀ 分量 {sq} · 正平方者 {pos} ⟹ 保乘表的基置换必固定 e₀，私有轨道 ⊂ 1＋7: {'PASS' if ok['P5'] else 'FAIL'}")

# P6 只取单方左乘
def lmul_perm(x):
    p = []
    for b in range(8):
        v = cd_mul(e(x), e(b))
        nz = [i for i in range(8) if v[i]]
        p.append(nz[0])
    return tuple(p)

GL = closure([lmul_perm(x) for x in range(8)])
orbL = orbits(GL, 8)
ok["P6"] = [len(o) for o in orbL] == [8] and len(GL) == 8
log(f"P6 证伪臂：单方左乘像 阶 {len(GL)} · 轨道 {[len(o) for o in orbL]}（换方那一位不由 L_x 自带）: {'PASS' if ok['P6'] else 'FAIL'}")

# 读数：一个单方 L_x 已经抹掉 e₀ 的点（e₀ ↦ e_x）——带点只在「私有乘法表」层，不在「被左乘作用」层
log("")
log("读数：私有乘表带点 1＋7（P5）；一旦被作用（L_x 或 γ_x），基槽是 𝔽₂³／𝔽₂⁴ 的正则 torsor，无点（P3、P6）。")
log("γ 额外给出换方位 s ⟹ 对角 16 ＝ 𝔽₂（方 ＝ 旋量手征 S⁺／S⁻）× 𝔽₂³（地址）的平移 torsor（P2、P4）。")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
