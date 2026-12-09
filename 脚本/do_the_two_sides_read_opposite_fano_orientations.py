"""
do_the_two_sides_read_opposite_fano_orientations.py

算什么：O⊕O ＝ ℝ¹⁶，γ_x(a,b) ＝ (x·b, −x̄·a)（`边界层析 §3.1`）。对角 16 槽 ＝ 𝔽₂⁴ torsor（s ＝ 手征方），
        原点不定伙伴（`does_the_origin_fix_its_partner_on_the_diagonal_sixteen.py` Q3）。
        V 预测 2「两极各读一色（FANO／孪生）」：O⊕O 两方用同一 XOR 线系 {a,b,a⊕b}，孪生 STS 不可能由平移长出 ⟹
        可判的形式改为「两方读出的有向 Fano（7 线循环序）同向还是反向，内禀还是依选择」。
读法（只用 γ）：选 A 方原点槽 o 与参照生成元 x₀（伙伴 ＝ γ_{x₀} e_o，落 B 方）。
        对 d ∈ 𝔽₂³ 令 U_d ＝ γ_{x₀⊕d} γ_{x₀}（偶元；A→A、B→B 皆为平移 d，带号）。
        A 方：f_d ＝ U_d e_o，积 f_a ⋆ f_b ＝ U_a f_b ＝ σ_A(a,b) f_{a⊕b}。B 方：同式，起点换为伙伴 γ_{x₀} e_o。
        有向 Fano：对线 {a,b,c}（a⊕b⊕c ＝ 0，非零）σ(a,b) 的号给 a→b→c 的循环序；7 线号向量即定向。
辖域：Cayley–Dickson 基；o 取 A 方全部 8 槽 × x₀ 全部 8 个 ＝ 64 种选择；全量；精确整数。
预注册（运行前写）：
  S1 每个读出的 ⋆ 为八元数型：σ(0,b) ＝ σ(b,0) ＝ ＋1 · σ(a,a) ＝ −1（a≠0）· σ(a,b) ＝ −σ(b,a)（a≠b 皆非零）·
     基元交错 (a⋆a)⋆b ＝ a⋆(a⋆b)。FAIL 格：任一不符 ⟹ 读法不是在读八元数，S2–S3 无意义。
  S2 两方定向逐线相反（B ＝ A 的反代数）——64/64。FAIL 格：有同向或部分相反。
  S3 A 方定向在 64 种选择下的不同取值数 n_A（报数，无 FAIL 格）；若 n_A ＞ 1 再报「A、B 相反」是否仍 64/64（相对位）。
  S4 证伪臂：把 U_d 换成 γ_{x₀} γ_{x₀⊕d}（换序，A 方上差一个号模式），S2 的逐线比较须仍可算且结论报实——
     并核「换序后 A 方定向 ＝ 原 A 方定向取反」7/7 线 64/64；若换序不改变任何号 ⟹ 读法对号盲，S2 空转。FAIL 格：换序后定向不变。
尾注（运行后）：首跑 S1 FAIL，诊断为闸的归一化错而非读法错——σ(0,·) 全 −1、非零 σ(a,a) 全 ＋1（即 f₀ ＝ −1）、
     结合子违例 168/512（＝ `边界层析 §3.1`「512 基元三元组中168非结合」）。补 read_side 末的换基后重跑；S1 条件本身未改。
     ⚠ S1 原条件（只核 (aa)b ＝ a(ab)）为空闸，128/128 号模式全过，已换结合子交错（16/128）。
     ⚠ 「A 方定向只依赖 o⊕x₀」只在 ω|_A ＝ −1 的规范（CD 属此）成立；ω|_A ＝ ＋1 的规范下只依赖 o（独立复算，16 个 XOR 标号表全扫）。
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/do_the_two_sides_read_opposite_fano_orientations_results.txt"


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


def gam(x, vec):
    """γ_x 作用于 16 维整数向量。"""
    X = e8(x)
    a, b = vec[:8], vec[8:]
    return cd_mul(X, b) + [-t for t in cd_mul(conj(X), a)]


def unit(i):
    v = [0] * 16
    v[i] = 1
    return v


def as_signed(v):
    nz = [(i, t) for i, t in enumerate(v) if t]
    assert len(nz) == 1 and abs(nz[0][1]) == 1, v
    return nz[0]


LINES = sorted({tuple(sorted((a, b, a ^ b))) for a in range(1, 8) for b in range(1, 8) if a != b})
assert len(LINES) == 7


def read_side(start, U):
    """start: 16 维起点向量；U(d, vec)。返回 σ 表 sig[a][b] 与基 f。"""
    f = {d: U(d, start) for d in range(8)}
    slot = {d: as_signed(f[d])[0] for d in range(8)}
    assert len(set(slot.values())) == 8
    sig = {}
    for a in range(8):
        for b in range(8):
            v = U(a, f[b])
            i, t = as_signed(v)
            target = f[a ^ b]
            j, u = as_signed(target)
            assert i == j
            sig[(a, b)] = t * u
    # 归一化（运行后补，见文件尾注）：U₀ ＝ γ_{x₀}² ＝ −1 ⟹ f₀ ＝ −e_o，单位元是 s₀f₀（s₀ ＝ σ(0,0)）。
    # 换基 g₀ ＝ s₀f₀：σ′(a,b) ＝ σ(a,b) · s₀^{[a＝0]＋[b＝0]＋[a⊕b＝0]}。非零三元（线上定向）不受影响。
    s0 = sig[(0, 0)]
    return {(a, b): v * s0 ** ((a == 0) + (b == 0) + ((a ^ b) == 0)) for (a, b), v in sig.items()}


def octo_ok(sig):
    if any(sig[(0, b)] != 1 or sig[(b, 0)] != 1 for b in range(8)):
        return False
    if any(sig[(a, a)] != -1 for a in range(1, 8)):
        return False
    if any(sig[(a, b)] != -sig[(b, a)] for a in range(1, 8) for b in range(1, 8) if a != b):
        return False
    # 结合子在基元三元组上交错（⟺ 交错代数）。⚠ 只核 (a⋆a)⋆b ＝ a⋆(a⋆b) 是空闸：固定 XOR 线系上 128/128 号模式全过；
    # 本条 16/128（`scratch/count_orient.py` 实数，一次性）。
    def assoc(a, b, c):
        return sig[(a, b)] * sig[(a ^ b, c)] - sig[(b, c)] * sig[(a, b ^ c)]
    for a, b, c in itertools.product(range(8), repeat=3):
        t = assoc(a, b, c)
        if t != -assoc(b, a, c) or t != -assoc(a, c, b):
            return False
    return True


def orient(sig):
    return tuple(sig[(l[0], l[1])] for l in LINES)


lines = []
log = lines.append
ok = {}

s1 = True
opp = 0
orientsA = set()
swapflip = 0
rows = []
for o in range(8):
    for x0 in range(8):
        U = lambda d, v, x0=x0: gam(x0 ^ d, gam(x0, v))
        Usw = lambda d, v, x0=x0: gam(x0, gam(x0 ^ d, v))
        sA = read_side(unit(o), U)
        partner = gam(x0, unit(o))
        sB = read_side(partner, U)
        sA2 = read_side(unit(o), Usw)
        if not (octo_ok(sA) and octo_ok(sB)):
            s1 = False
        oA, oB, oA2 = orient(sA), orient(sB), orient(sA2)
        orientsA.add(oA)
        if all(p == -q for p, q in zip(oA, oB)):
            opp += 1
        if all(p == -q for p, q in zip(oA, oA2)):
            swapflip += 1
        rows.append((o, x0, oA, oB))

ok["S1"] = s1
log(f"S1 64 种选择两方 ⋆ 皆八元数型: {'PASS' if s1 else 'FAIL'}")
ok["S2"] = opp == 64
log(f"S2 两方定向逐线相反: {opp}/64: {'PASS' if ok['S2'] else 'FAIL'}")
log(f"S3 A 方定向不同取值数 n_A ＝ {len(orientsA)}（64 种选择）· 取值: {sorted(orientsA)}")
ok["S4"] = swapflip == 64
log(f"S4 证伪臂 换序后 A 方定向逐线取反: {swapflip}/64: {'PASS' if ok['S4'] else 'FAIL'}")
log("")
log("逐选择（o, x₀）→ A 方定向 · B 方定向（线序 " + str(LINES) + "）:")
for o, x0, oA, oB in rows[:16]:
    log(f"  o={o} x₀={x0}  A {''.join('+' if t > 0 else '-' for t in oA)}  B {''.join('+' if t > 0 else '-' for t in oB)}")
log("  …（共 64 行，余略）")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
