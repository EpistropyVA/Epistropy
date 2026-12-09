"""
is_the_pi_turn_gap_a_parity_of_the_four_shared_faces.py

算什么：`W³ ⟦锚:π转动障碍机制⟧` P 半的缺口（Z^g → (Z/P)^g 像 7／商不动 8，缺 1）是 Ĥ⁰(Z/P) 的何种像。
        g ＝ 绕坐标轴的 π 转动（C₂）；𝔽₂ 上 C₂ 的 Tate 群各次同构，Ĥ(M) ＝ ker(1+g)/im(1+g)。
        Z/P ≅ 12 张穿原点面上的置换模（上游 `how_do_the_two_splittings_of_29_cross.py` 分法甲，限制满射）
        ⟹ Ĥ⁰(Z/P) ＝ 𝔽₂^{g 固定的穿原点面}；缺口 ＝ coker(Ĥ⁰(Z) → Ĥ⁰(Z/P))（长正合列，文献值）。
辖域：典范标号、正规基；𝔽₂；g 只取三个 π 转动。
预注册（运行前写）：
  Q1 复现：每个 π，商不动维 8、像维 7、固定穿原点面 4。FAIL 格：任一不符 ⟹ 读数器或对象错，以下作废。
  Q2 h(Z/P) ＝ 4，Ĥ⁰(Z) → Ĥ⁰(Z/P) 的像 3 维（缺口 1 ＝ 4 − 3）。FAIL 格：像 ≠ 3。
  Q3 计数轴读法：像的零化子是全 1 泛函，即「Z^g 的元在 4 张固定面上的奇偶恒为偶」，缺口 ＝ 这 4 张面的计数奇偶。
     FAIL 格：零化子是别的泛函（照报支集）。
证伪臂（Q3 的对照）：把 g 换成不对应的面集（另一个 π 转动固定的 4 面）做同一个奇偶读数——
     若全 Z 在任意 4 张穿原点面上奇偶都恒偶，Q3 只是 Z 的普遍性质而非 π 转动的缺口 ⟹ Q3 读法作废。
     判法：全 Z（不取不动）在本 π 的 4 面上的奇偶是否有奇元。有奇元 ⟹ 偶性是 Z^g 才有的。
"""
import io
import runpy
import builtins
import contextlib
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_the_pi_turn_gap_a_parity_of_the_four_shared_faces_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


# 上游脚本无 __main__ 守卫且末尾覆写自己的结果文件 ⟹ 运行时把它的写入改道丢弃
_real_open = io.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = _guard_open
builtins_open = builtins.open
builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(BASE + "/how_do_the_two_splittings_of_29_cross.py")
finally:
    io.open = _real_open
    builtins.open = builtins_open

ALL, gi, zall, HSMASK, rank_bitmask, plane_basis = g["ALL"], g["gi"], g["zall"], g["HSMASK"], g["rank_bitmask"], g["plane_basis"]
NF = len(ALL)
faceset = set(ALL)


def indep(vs):
    basis, out = {}, []
    for v in vs:
        w = v
        while w:
            h = w.bit_length() - 1
            if h in basis:
                w ^= basis[h]
            else:
                basis[h] = w
                out.append(v)
                break
    return out


def rank(vs):
    return len(indep(vs))


def null_space(vs, n):
    """vs ＝ n 维 𝔽₂ 向量（位掩码）；返回 {x ∈ 𝔽₂^len(vs) : Σ x_i vs_i ＝ 0} 的基（位掩码按 vs 的下标）。"""
    piv, out = {}, []
    for i, v in enumerate(vs):
        w, t = v, 1 << i
        while w:
            h = w.bit_length() - 1
            if h in piv:
                w ^= piv[h][0]
                t ^= piv[h][1]
            else:
                piv[h] = (w, t)
                break
        if not w:
            out.append(t)
    return out


Zb = indep(zall)
Pb = indep(plane_basis(zall))
assert len(Zb) == 29 and len(Pb) == 17

PI = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        mv = lambda p, perm=perm, signs=signs: tuple(signs[i] * p[perm[i]] for i in range(3))
        img = [frozenset(mv(p) for p in f) for f in ALL]
        if set(img) != faceset:
            continue
        if perm == (0, 1, 2) and signs.count(-1) == 2:
            PI.append((signs, [gi[f] for f in img]))
assert len(PI) == 3


def act_of(fp):
    def act(v):
        out, i = 0, 0
        while v:
            if v & 1:
                out |= 1 << fp[i]
            v >>= 1
            i += 1
        return out
    return act


def fixed_space(basis, act):
    """span(basis) 中 g-不动向量的基。"""
    ns = null_space([act(v) ^ v for v in basis], NF)
    out = []
    for t in ns:
        v = 0
        for i in range(len(basis)):
            if (t >> i) & 1:
                v ^= basis[i]
        out.append(v)
    return out


HS = [i for i in range(NF) if (HSMASK >> i) & 1]
assert len(HS) == 12
allok = True
fixed_sets = []
for signs, fp in PI:
    act = act_of(fp)
    fixed_hs = [i for i in HS if fp[i] == i]
    fixed_sets.append(fixed_hs)
    orbits = {frozenset((i, fp[i])) for i in HS}
    # (Z/P)^g：12 面置换模的不动 ＝ 每个轨道一维
    quot_inv = len(orbits)
    Zg = fixed_space(Zb, act)
    Pg = fixed_space(Pb, act)
    img = rank([v & HSMASK for v in Zg])
    # Ĥ(Z/P)：不动模 im(1+g)；im(1+g) ＝ 自由轨道对的和，在固定面上为 0 ⟹ Ĥ⁰ 坐标 ＝ 固定面上的分量
    h_quot = len(fixed_hs)
    # Ĥ⁰(Z) → Ĥ⁰(Z/P) 的像：Z^g 限制到固定面
    restr = [sum(((v >> f) & 1) << k for k, f in enumerate(fixed_hs)) for v in Zg]
    im_h = rank(restr)
    # 零化子：4 维泛函中在全部 restr 上为 0 者
    ann = [phi for phi in range(1, 16) if all(bin(phi & r).count("1") % 2 == 0 for r in restr)]
    # 对照：全 Z（不取不动）在这 4 面上的奇偶是否有奇元
    allZ_par = {bin(v & sum(1 << f for f in fixed_hs)).count("1") % 2 for v in Zb}
    # 顺带：Ĥ(Z)、Ĥ(P) 维数（ker(1+g)/im(1+g)）
    hZ = len(Zg) - rank([act(v) ^ v for v in Zb])
    hP = len(Pg) - rank([act(v) ^ v for v in Pb])
    q1 = (quot_inv, img, len(fixed_hs)) == (8, 7, 4)
    q2 = h_quot == 4 and im_h == 3
    q3 = ann == [15]
    arm = 1 in allZ_par
    allok &= q1 and q2 and q3 and arm
    log(f"π 转动 signs={signs}")
    log(f"  Q1 商不动 {quot_inv} · 像 {img} · 固定穿原点面 {len(fixed_hs)} —— {'PASS' if q1 else 'FAIL'}")
    log(f"  Q2 Ĥ⁰(Z/P) {h_quot} 维 · Ĥ⁰(Z) 的像 {im_h} 维 · 缺口 {h_quot - im_h} —— {'PASS' if q2 else 'FAIL'}")
    log(f"  Q3 零化子（4 位，第 k 位 ＝ 第 k 张固定面）{[format(a, '04b')[::-1] for a in ann]} —— 预注册全 1 {'PASS' if q3 else 'FAIL'}")
    log(f"  证伪臂 全 Z 在这 4 面上的奇偶取值 {sorted(allZ_par)} —— {'有奇元，偶性是 Z^g 才有的 PASS' if arm else '恒偶 ⟹ Q3 只是 Z 的普遍性质 FAIL'}")
    log(f"  顺带 Ĥ(Z) {hZ} 维 · Ĥ(P) {hP} 维 · dim Z^g {len(Zg)} · dim P^g {len(Pg)}")
    log(f"  固定面支集：{[sorted(ALL[f]) for f in fixed_hs]}")
log(f"\n三个 π 转动的固定面集两两交 {[len(set(a) & set(b)) for a, b in itertools.combinations(fixed_sets, 2)]}")
log(f"总判 : {'PASS' if allok else 'FAIL（见上）'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
