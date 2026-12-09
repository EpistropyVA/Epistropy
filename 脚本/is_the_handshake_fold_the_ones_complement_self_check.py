# -*- coding: utf-8 -*-
"""
算什么：φ(a,b,c) ＝ a＋2b＋4c mod 7（反码读法：模 2³−1，全一字 111 ≡ 0）与框架自检／握手／码各件逐项对账。
接 `⟦锚:自检码值全一字⟧`（码值 1ⁿ · Nₙ ＝ 1＋Ψₙ · 「全一字 ≡ −1 (mod 2ᵏ)」为补码读法）· `⟦锚:自检三物⟧` ②
· `⟦锚:两个e7握手⟧`（Ψ ＝ +111）· `⟦锚:K7环面即双Fano握手⟧`（T₇）· 同名登记 §78「线是码字」。
辖域：{0,1}³ 八顶点 · ℤ/7 · ℤ/8 · 𝔽₂[x]/(x⁷−1) 全量；全整数精确。

预注册（写于运行之前）：
  W1 取补即取负：φ(x ⊕ 111) ≡ −φ(x) (mod 7)，8/8
  W2 范数元三读：x 与 Ψx 之和 —— 𝔽₂（⊕）恒 111；ℤ/8 恒 7 ≡ −1（差一个进位）；ℤ/7 恒 0（反码，闭合）
  W3 乘 2 即三轴轮换：φ(c,a,b) ≡ 2·φ(a,b,c) (mod 7)，8/8 ⟹ C₃（绕体对角）＝ ×2
  W4 Aut(T₇) ＝ AGL(1,7) ＝ {x ↦ ax＋b : a ∈ 𝔽₇^×}，42/42；a ∈ {1,2,4} 各自保 A、B，a ∈ {3,5,6} 互换 A ↔ B
  W5 循环码 C_A ＝ ⟨1＋x＋x³⟩、C_B ＝ ⟨1＋x²＋x³⟩（长 7）：各 16 码字、最小重 3、重 3 码字支撑恰为 A、B；全一字 1⁷ 属两码
  W6 + 三轴 {φ(e₁),φ(e₂),φ(e₃)} ＝ {1,2,4} ＝ 2 在 ℤ/7 的乘法轨道（分圆陪集 C₁）；− 三轴 ＝ {6,5,3} ＝ C₃
证伪臂（预期 FAIL）：
  C1 模 8（补码）：W1「取补即取负」—— 预期 FAIL（得 −1 − φ）
  C2 模 8：W3「乘 2 即轮换」—— 预期 FAIL
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/is_the_handshake_fold_the_ones_complement_self_check_results.txt"
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))

CUBE = list(itertools.product((0, 1), repeat=3))
def val(v, m): return (v[0] + 2 * v[1] + 4 * v[2]) % m
def comp(v): return tuple(1 - t for t in v)
def rot(v): return (v[2], v[0], v[1])

w1 = sum(val(comp(v), 7) == (-val(v, 7)) % 7 for v in CUBE)
log(f"W1 取补即取负 (mod 7) {w1}/8  {'PASS' if w1 == 8 else 'FAIL'}")
xor = {tuple(a ^ b for a, b in zip(v, comp(v))) for v in CUBE}
s8 = {(val(v, 8) + val(comp(v), 8)) % 8 for v in CUBE}
s7 = {(val(v, 7) + val(comp(v), 7)) % 7 for v in CUBE}
ok2 = xor == {(1, 1, 1)} and s8 == {7} and s7 == {0}
log(f"W2 x 与 Ψx 之和 · 𝔽₂ {xor} · ℤ/8 {s8} · ℤ/7 {s7}  {'PASS' if ok2 else 'FAIL'}")
w3 = sum(val(rot(v), 7) == (2 * val(v, 7)) % 7 for v in CUBE)
log(f"W3 乘 2 即轮换 (mod 7) {w3}/8  {'PASS' if w3 == 8 else 'FAIL'}")

A = {frozenset({s % 7, (s + 1) % 7, (s + 3) % 7}) for s in range(7)}
B = {frozenset({s % 7, (s + 2) % 7, (s + 3) % 7}) for s in range(7)}
FACES = A | B
def img(f, blocks): return {frozenset(f(x) for x in b) for b in blocks}
AUT = [p for p in itertools.permutations(range(7)) if img(lambda x, p=p: p[x], FACES) == FACES]
AGL = {tuple((a * x + b) % 7 for x in range(7)) for a in range(1, 7) for b in range(7)}
keep = sorted({a for a in range(1, 7) if img(lambda x, a=a: a * x % 7, A) == A and img(lambda x, a=a: a * x % 7, B) == B})
swap = sorted({a for a in range(1, 7) if img(lambda x, a=a: a * x % 7, A) == B})
ok4 = set(AUT) == AGL and len(AGL) == 42 and keep == [1, 2, 4] and swap == [3, 5, 6]
log(f"W4 |Aut(T₇)| {len(AUT)} · = AGL(1,7) {set(AUT) == AGL} · 保 A、B 的 a {keep} · 换 A↔B 的 a {swap}  {'PASS' if ok4 else 'FAIL'}")

def polymul(p, q):
    r = [0] * 7
    for i, pi in enumerate(p):
        if pi:
            for j, qj in enumerate(q):
                if qj: r[(i + j) % 7] ^= 1
    return tuple(r)
def code(g):
    return {polymul(m, g) for m in itertools.product((0, 1), repeat=7)}
gA = (1, 1, 0, 1, 0, 0, 0); gB = (1, 0, 1, 1, 0, 0, 0)
CA, CB = code(gA), code(gB)
def w3supp(C): return {frozenset(i for i, c in enumerate(w) if c) for w in C if sum(w) == 3}
ones = tuple([1] * 7)
ok5 = (len(CA), len(CB)) == (16, 16) and min(sum(w) for w in CA if any(w)) == 3 \
      and w3supp(CA) == A and w3supp(CB) == B and ones in CA and ones in CB
log(f"W5 |C_A| {len(CA)} |C_B| {len(CB)} · 重 3 支撑 = A {w3supp(CA) == A} · = B {w3supp(CB) == B} · 1⁷ ∈ 两码 {ones in CA and ones in CB}  {'PASS' if ok5 else 'FAIL'}")

E = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
plus = sorted(val(e, 7) for e in E)
minus = sorted((-val(e, 7)) % 7 for e in E)
orb2 = sorted({pow(2, k, 7) for k in range(3)}); orb3 = sorted({3 * pow(2, k, 7) % 7 for k in range(3)})
ok6 = plus == orb2 == [1, 2, 4] and minus == orb3 == [3, 5, 6]
log(f"W6 + 三轴 {plus} = ⟨2⟩·1 {orb2} · − 三轴 {minus} = ⟨2⟩·3 {orb3}  {'PASS' if ok6 else 'FAIL'}")

c1 = sum(val(comp(v), 8) == (-val(v, 8)) % 8 for v in CUBE)
log(f"C1 模 8 取补即取负 {c1}/8  {'PASS' if c1 == 8 else 'FAIL（预期）'}")
c2 = sum(val(rot(v), 8) == (2 * val(v, 8)) % 8 for v in CUBE)
log(f"C2 模 8 乘 2 即轮换 {c2}/8  {'PASS' if c2 == 8 else 'FAIL（预期）'}")

open(OUT, "w", encoding="utf-8").write("\n".join(LOG) + "\n")
