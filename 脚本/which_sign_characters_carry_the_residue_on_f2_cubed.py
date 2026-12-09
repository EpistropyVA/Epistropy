"""
which_sign_characters_carry_the_residue_on_f2_cubed.py

算什么：W³ 刚性摆法 T 的 2-闭链 Z（ℤ 系数，面按顶点排序定向）上，坐标变号群 E ＝ {±1}³ ≅ 𝔽₂³（G 的 Sylow-2：
        3 镜面 · 3 π 转动 · −I）的 8 个特征 χ_u(x) ＝ (−1)^{u·x}（u ∈ 𝔽₂³，x ＝ 变号坐标集）下，
        商 Z/Q 的扇区缺口 ＝ L_big ／ (Z^χ ＋ Q)，L_big ＝ {z ∈ Z : (s − χ(s)) z ∈ Q，s 取生成元}。
        Q ＝ P（不含 12 张穿原点面的闭链，`W³ ⟦锚:π转动障碍机制⟧` P 半）或 B（C₊、C₋ 两类拷贝闭链之和，B 半）。
        子群 H ⊂ E 同法（生成元只取 H 的）。
辖域：典范标号；系数 ℤ 与 ℤ/2；E 只含坐标变号（不含 C₃ 与置换）。
对照（复现前两刀，任一不符 ⟹ 本脚本作废）：
  C1 H ＝ ⟨π#0⟩，Q ＝ P：ℤ 上 χ＝＋ 缺口 1、χ＝− 缺口 2（`does_the_pi_turn_gap_survive_integer_coefficients`）。
  C2 H ＝ V₄（三个 π），Q ＝ B：ℤ 上平凡 1、非平凡各 2（`which_twist_carries_the_klein_four_obstruction`）。
  C3 m ＝ 2：E 的 8 个特征读数彼此相同（𝔽₂ 上 −1 ＝ ＋1）。
不预注册（探索）：E 上 ℤ 的 8 格读数，以及携带残余的 u 集在 Fano（𝔽₂³∖0）中的形状。
"""
import io
import builtins
import runpy
import contextlib
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/which_sign_characters_carry_the_residue_on_f2_cubed_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


_real_open, _real_bopen = io.open, builtins.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        S = runpy.run_path(BASE + "/which_twist_carries_the_klein_four_obstruction.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

BD, NF, kernel_mod, group_size, apply, signed_perm = S["BD"], S["NF"], S["kernel_mod"], S["group_size"], S["apply"], S["signed_perm"]
cycles_on, face_set_cols, plus, minus = S["cycles_on"], S["face_set_cols"], S["plus"], S["minus"]
HSMASK, gi, ALL = S["up"]["HSMASK"], S["gi"], S["ALL"]
HS = [i for i in range(NF) if (HSMASK >> i) & 1]
NONHS = [i for i in range(NF) if not (HSMASK >> i) & 1]


def flip(x):
    """x ∈ 𝔽₂³（位 i ＝ 第 i 坐标变号）→ 带号面作用。"""
    return signed_perm((0, 1, 2), tuple(-1 if (x >> i) & 1 else 1 for i in range(3)))


def chi(u, x):
    return -1 if bin(u & x).count("1") % 2 else 1


def gap(gens, chis, Q, m):
    Zg = kernel_mod(BD, NF, m)
    nZ, nQ, ng = len(Zg), len(Q), len(gens)
    cols = []
    for z in Zg:
        col = []
        for gp, c in zip(gens, chis):
            col += [x - c * y for x, y in zip(apply(gp, z), z)]
        cols.append(col)
    for t in range(ng):
        for q in Q:
            cols.append([0] * (NF * t) + [-x for x in q] + [0] * (NF * (ng - 1 - t)))
    A = [[c[r] for c in cols] for r in range(NF * ng)]
    big = []
    for k in kernel_mod(A, len(cols), m):
        z = [0] * NF
        for i in range(nZ):
            if k[i]:
                for j in range(NF):
                    z[j] += k[i] * Zg[i][j]
        big.append([x % m for x in z] if m else z)
    big += Q
    G1 = []
    for gp, c in zip(gens, chis):
        img, sg = gp
        blk = [[0] * NF for _ in range(NF)]
        for j in range(NF):
            blk[img[j]][j] += sg[j]
            blk[j][j] -= c
        G1 += blk
    small = kernel_mod(BD + G1, NF, m) + Q
    sb, ss = group_size(big, NF, m), group_size(small, NF, m)
    if m:
        return sb // ss
    return ss[1] // sb[1] if sb[0] == ss[0] and ss[1] % sb[1] == 0 else ("秩不等", sb, ss)


QS = {}
for m in (0, 2):
    QS[("P", m)] = cycles_on(NONHS, m)
    QS[("B", m)] = cycles_on(face_set_cols(plus), m) + cycles_on(face_set_cols(minus), m)

PI0, PI1 = flip(0b110), flip(0b101)   # 绕 x 轴 π ＝ 变号 y,z
ok = True
c1 = (gap([PI0], [1], QS[("P", 0)], 0), gap([PI0], [-1], QS[("P", 0)], 0))
log(f"C1 ⟨π#0⟩ Q＝P ℤ：(＋,−) ＝ {c1} —— {'PASS' if c1 == (1, 2) else 'FAIL'}")
ok &= c1 == (1, 2)
c2 = [gap([PI0, PI1], list(ch), QS[("B", 0)], 0) for ch in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
log(f"C2 V₄ Q＝B ℤ：{c2} —— {'PASS' if c2 == [1, 2, 2, 2] else 'FAIL'}")
ok &= c2 == [1, 2, 2, 2]

GENS_X = [1, 2, 4]   # 三个镜面生成 E
GENS = [flip(x) for x in GENS_X]
fano = lambda u: format(u, "03b")[::-1]
for Qn in ("P", "B"):
    row2 = [gap(GENS, [chi(u, x) for x in GENS_X], QS[(Qn, 2)], 2) for u in range(8)]
    c3 = len(set(row2)) == 1
    ok &= c3
    log(f"\nQ＝{Qn}  m＝2 八个 u：{row2} —— C3 {'PASS' if c3 else 'FAIL'}")
    row0 = {u: gap(GENS, [chi(u, x) for x in GENS_X], QS[(Qn, 0)], 0) for u in range(8)}
    log(f"Q＝{Qn}  ℤ：")
    for u in range(8):
        log(f"   u＝{fano(u)}（权 {bin(u).count('1')}）缺口 {row0[u]}")
    carry = [fano(u) for u in range(8) if row0[u] != 1]
    log(f"   携带残余的 u：{carry}")
log(f"\n对照总判 : {'PASS' if ok else 'FAIL ⟹ E 读数作废'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


# ── 子群梯（𝔽₂¹ 七个循环子群 · 𝔽₂² 七个二维子群；ℤ 系数，探索）
_LOG.pop()   # 去掉上面已写的结尾行，梯子读数并入同一结果文件
log("\n== 子群梯（ℤ）==")
for Qn in ("P", "B"):
    log(f"Q＝{Qn}")
    for x in range(1, 8):
        log(f"   ⟨{fano(x)}⟩ (＋,−)：{(gap([flip(x)], [1], QS[(Qn, 0)], 0), gap([flip(x)], [-1], QS[(Qn, 0)], 0))}")
    seen_sub = set()
    for a, b in itertools.combinations(range(1, 8), 2):
        H = frozenset({a, b, a ^ b})
        if H in seen_sub:
            continue
        seen_sub.add(H)
        row = {(ca, cb): gap([flip(a), flip(b)], [ca, cb], QS[(Qn, 0)], 0) for ca in (1, -1) for cb in (1, -1)}
        log(f"   {{{', '.join(fano(e) for e in sorted(H))}}}：{row}")
log(f"\n对照总判 : {'PASS' if ok else 'FAIL ⟹ E 读数作废'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
