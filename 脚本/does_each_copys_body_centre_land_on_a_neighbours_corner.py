"""does_each_copys_body_centre_land_on_a_neighbours_corner.py

算什么：W³ 刚性摆法的 8 份拷贝上，逐份核
  (i)  拷贝 b 的 W² 单位立方体体心 (½,½,½) 经黏合（拷贝 000 用 f : x ↦ 1 − 2x；拷贝 b 用 σ_b ⊙ f）落在哪；
  (ii) 拷贝 b 的「角」是不是拷贝 b′ 的体心；
  (iii) 同一问句搬到格 D₃* ＝ ℤ³ ∪ (ℤ³＋½𝟙)（两套 SC 错半格 ＝ BCC）上：平移 ½𝟙、f 在格上的作用、𝔽₂³ 标号约化。
  只算、只枚举；不判「3D 封顶之后去哪」的各答案是否同一构型（归主线程）。

构造来源（复用，不重造）：
  摆法 loc 照抄 `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 `loc_B`（该处注明它即 `W² §4.5a` 经 `W³ §1.6` 摆放），
  唯一改动：标号直接取 𝔽₂³ 向量（lab ＝ 恒等），不经 𝔽₈ 正规基；几何读数只依赖 𝔽₂³ 向量，集合层读数不变（复现闸 G1–G5 核）。
  loc_B 的中点规则「v[k] ＝ sgn(lab b)[k]」在本脚本写成「两基像的弦中点」（`W³ ⟦锚:一减二x逐项核⟧`「三个中点（映射给出立方体角，实际取弦中点）」），
  G6 核两写法 64/64 相同。体心问句与 D₃* 一侧未见现成脚本（Grep 本目录「体心」×「1 − 2x」只两件，皆非此问）。

约定（S1，逐字出处见报告）：
  约定 b（主）：W³ 坐标 x′；拷贝 b 的 W² 单位立方体坐标 y ∈ [0,1]³ ↦ σ_b ⊙ f(y)，σ_b ＝ sgn(b)（0 ↦ ＋1，1 ↦ −1）；
     标号 v（wt ≠ 2）的位 ＝ σ_b ⊙ f(v)；中点（wt 2）取弦中点 ＝ σ_b ⊙ e_k（k ＝ v 的零位）。观察原点 𝟘 ＝ 0。
  约定 a（对照）：同一摆法，坐标 x ＝ (1 − x′)/2（`开放问题 ⟦锚:原点逐周期转实⟧` 辖域行）；观察原点取 Fano 顶点 (000)。
  「角」四种读法（一名多物，各自分行报，不合账）：
     C1 立方体角 ＝ σ_b ⊙ f({0,1}³)（8 个／份，含中点标号的 f-像，虽然中点实际不放在那里）
     C2 标号占用的角位 ＝ loc(b, v)，wt v ≠ 2（5 个／份：(000)、三基、e₇）
     C3 Fano 点占用的角位 ＝ loc(b, v)，v ∈ {e₁,e₂,e₄,e₇}（4 个／份）
     C2′ 标号占用的全部位（含轴位，8 个／份）
     C4 卦限胞角 ＝ σ_b ⊙ {0,1}³（W³ 自身 SC 单位胞，棱长 1 ＝ `W³ §0`「单位 ＝ SC 棱长 ＝ 1」；本臂构造，正文只说「卦限」）
  「体心」：BC(b) ＝ σ_b ⊙ f(½,½,½)（W² 体心之像）；C4 另有卦限胞自身体心 σ_b ⊙ (½,½,½)。

辖域：刚性摆法（`W³ ⟦锚:八卦限拼装⟧`）· 精确有理（fractions.Fraction）· 格窗口 D₃* ∩ [−2,2]³（P4 的格陈述是平移不变的，窗口只为有限核）·
  标号规则取 `互洽（二） ⟦锚:两实现即格夹层⟧`「标号层 : … BCC 原胞里 v ↦ Σvᵢbᵢ」，bᵢ 由卡内「e₃ ↦ b₁ + b₂ = (0,0,2)」行反求（全量枚举满足该行的体对角基）。
  界外：拓扑（面、闭链）、下一周期迭代 fⁿ、4D。

预注册（运行前写。「主线程预期」为派遣方的猜测；「本臂手推」为本脚本作者运行前的推演；不中照报）：
  校准闸 K0（不过即停）：f(0)＝1 · f(½)＝0 · f(1)＝−1；{0,1}³ 的 8 角 ↦ {±1}³ 的 8 点（双射）；(½,½,½) ↦ (0,0,0)。
  复现闸 G1–G6（不过即停）：G1 拷贝 000 坐标表 ＝ `W³ ⟦锚:三种几何命运⟧` 首表 · G2 loc(b,v) ＝ σ_b ⊙ loc(0,v) 64/64 ·
     G3 互异位 14 ＝ 8 角 ＋ 6 轴，56 个 (拷贝, Fano 点) 每位 4 层 · G4 每角位 5 项 ＝ 某 b 的 e₇ ＋ 3 份的基 ＋ b⊕111 的 (000)（8/8）·
     G5 loc(b,000) ＝ loc(b⊕111,111) 8/8，非对径有序对 0/48 · G6 中点两写法 64/64。
  P1 8 份体心黏合后同一点。主线程预期：是（＝ 𝟘）。本臂手推：PASS（σ_b ⊙ 0 ＝ 0）；⚠ 半同源：σ_b 线性是摆法定义的一部分。
  P2 存在 (b, b′)，b 的某个角 ＝ b′ 的体心。主线程预期：存在，b′ ＝ b⊕111。
     本臂手推：C1–C3、C2′ 全 0/64 ⟹ FAIL（体心全落 0，角全落 {±1}³ 或轴位，0 ∉ 二者）。
     FAIL 格 ＝ C1、C2、C3、C2′ 四读法的有序对计数全为 0。对径对的真实关系手推为「角＝角」：b 的 (000) ＝ b⊕111 的 e₇。
  P3 每个被占角位是几份拷贝的角；𝟘 是几份拷贝的角。主线程预期：𝟘 为 0 份。
     本臂手推：角位 C1 8 份 · C2 5 份 · C3 4 份；𝟘 在 C1/C2/C3/C2′ 下 0 份（PASS），在 C4 下 8 份（读法依赖，照报）。
  P4 (a) D₃* 中平移 ½𝟙 映格回自身并互换 ℤ³ 与 ℤ³＋½𝟙。主线程预期：是。本臂手推：PASS（½𝟙 ∈ D₃*，格平移）。
        ⚠ `谱序列 ⟦锚:空间币即核给定代表点⟧` 已写「D_v* 中 ½v 为格平移 ⟹ 体心与角点等价」⟹ 本格是独立复算，非新结果。
     (b) 错半那一套约化到 𝔽₂³ 标号时体心的标号。主线程预期：000。
        本臂手推：取卡内规则 v ↦ Σvᵢbᵢ（线性，0 ↦ 000）：体心若作格原点（＝ 经 f 嵌入，½𝟙 ↦ 0）⟹ 000；
        若角 (000) 作格原点（×2 嵌入，½𝟙 ↦ 𝟙）⟹ 标号随基而变（bᵢ ＝ 𝟙 − 2eᵢ 时 111）。FAIL 格 ＝ f-嵌入下体心标号 ≠ 000。
        ⚠ 卡内「原点 : … BCC 原胞中是体心」「BCC 模 2 回到 A , 体心落回那个角」已有读数 ⟹ 独立复算，非新结果。
  P5 对照（证伪格）：f 换 g : x ↦ 2x − 1。主线程预期：P1–P3 至少一格变。
     本臂手推：g ＝ −f，−I ＝ σ_{111} 在拷贝群内 ⟹ g-构型 ＝ f-构型的拷贝重编号 b ↦ b⊕111 ⟹ P1–P3 全不变 ⟹ P5 FAIL（P1–P3 不测 f 的负号）。
     为证 P1–P3 的读数器不是死闸，另设活性对照（须有反应，否则读数器作废）：
       K1 h : x ↦ 2x（½ ↦ 1，不送体心到 0）：P1 须 FAIL（8 个体心互异）。
       K2 八卦限黏合（拷贝 b：y ↦ σ_b ⊙ y，共用 (000)）：P1 须 FAIL；P3 的 𝟘 须为 8 份。
       K3 D₃* 两胞（[0,1]³ 与 [−½,½]³）：P2 读数器须报 2 个有序对。
       K4 逐份读数（不经 8 份并集）：f、g 下 64 个 (b,v) 的位须全变（负号逐份可见）。
"""
import io
import itertools
import sys
from collections import Counter, defaultdict
from fractions import Fraction as Fr

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/does_each_copys_body_centre_land_on_a_neighbours_corner_results.txt"
LOG, SUMMARY, GATES = [], [], []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def gate(name, ok, detail=""):
    GATES.append((name, bool(ok)))
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def stop_if_failed(tag):
    bad = [n for n, ok in GATES if not ok]
    if bad:
        log(f"\n!! {tag} 未过：{bad} ⟹ 停")
        io.open(OUT, "w", encoding="utf-8").write("\n".join(LOG) + "\n")
        sys.exit(1)


# ---------------------------------------------------------------- 基本件
H = Fr(1, 2)
ZERO = (Fr(0),) * 3
ONE = (Fr(1),) * 3
HALF = (H,) * 3
F2 = list(itertools.product((0, 1), repeat=3))   # 标号 ＝ 拷贝名 ＝ 𝔽₂³ 向量
SIGNS = list(itertools.product((1, -1), repeat=3))


def V(*a):
    return tuple(Fr(x) for x in a)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def smul(k, a):
    return tuple(Fr(k) * x for x in a)


def had(s, a):
    return tuple(Fr(si) * x for si, x in zip(s, a))


def xor(a, b):
    return tuple(x ^ y for x, y in zip(a, b))


wt = lambda v: sum(v)
sgn = lambda c: tuple(1 - 2 * ci for ci in c)
E = [tuple(1 if i == j else 0 for i in range(3)) for j in range(3)]
NAME = {(0, 0, 0): "(000)", (1, 0, 0): "e₁", (0, 1, 0): "e₂", (0, 0, 1): "e₄", (1, 1, 0): "e₃",
        (1, 0, 1): "e₅", (0, 1, 1): "e₆", (1, 1, 1): "e₇"}
s3 = lambda b: "".join(map(str, b))


def P(p):
    return "(" + ",".join(str(x) for x in p) + ")"


f = lambda x: 1 - 2 * Fr(x)
g = lambda x: 2 * Fr(x) - 1
h = lambda x: 2 * Fr(x)


def app(phi, p):
    return tuple(Fr(phi(c)) for c in p)


# ---------------------------------------------------------------- K0 校准
log("=" * 78)
log("does_each_copys_body_centre_land_on_a_neighbours_corner.py")
log("=" * 78)
log("\n[K0] 校准")
gate("f(0) = 1", f(0) == 1)
gate("f(1/2) = 0", f(H) == 0)
gate("f(1) = -1", f(1) == -1)
imgs = [app(f, v) for v in F2]
gate("{0,1}³ 的 8 角 ↦ {±1}³ 的 8 点（双射）", len(set(imgs)) == 8 and set(imgs) == {V(*s) for s in SIGNS})
gate("(½,½,½) ↦ (0,0,0)", app(f, HALF) == ZERO)
stop_if_failed("校准闸")


# ---------------------------------------------------------------- 摆法
def make_loc(phi):
    """loc_B 照抄（lab ＝ 恒等）；中点取两基像的弦中点。"""
    def loc(b, v):
        sb = sgn(b)
        if wt(v) != 2:
            return had(sb, app(phi, v))
        u, w = [E[j] for j in range(3) if v[j] == 1]
        return had(sb, smul(H, add(app(phi, u), app(phi, w))))
    return loc


def loc_B_verbatim(b, x):
    """`why_the_rigid_shell_cannot_close_orbit_reading.py` 的 loc_B，lab ＝ 恒等，去掉 'd'/'a' 标签。"""
    if wt(x) != 2:
        return tuple(Fr(s * t) for s, t in zip(sgn(x), sgn(b)))
    k = x.index(0)
    sigma = tuple(-s for s in sgn(b))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return tuple(Fr(c) for c in v)


def cube(phi, b, y):
    return had(sgn(b), app(phi, y))


class Config:
    def __init__(self, phi, name):
        self.name, self.phi = name, phi
        self.loc = make_loc(phi)
        self.C1 = {b: {cube(phi, b, v) for v in F2} for b in F2}
        self.C2 = {b: {self.loc(b, v) for v in F2 if wt(v) != 2} for b in F2}
        self.C3 = {b: {self.loc(b, v) for v in F2 if wt(v) in (1, 3)} for b in F2}
        self.C2p = {b: {self.loc(b, v) for v in F2} for b in F2}
        self.BC = {b: cube(phi, b, HALF) for b in F2}


F_ = Config(f, "f")

log("\n[G] 复现闸（构造来源 loc_B；正文表）")
L0 = {v: F_.loc((0, 0, 0), v) for v in F2}
ok1 = (L0[(0, 0, 0)] == V(1, 1, 1) and L0[(1, 1, 1)] == V(-1, -1, -1)
       and {L0[e] for e in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]} == {V(1, 1, -1), V(1, -1, 1), V(-1, 1, 1)}
       and {L0[m] for m in [(1, 1, 0), (1, 0, 1), (0, 1, 1)]} == {V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)})
gate("G1 拷贝 000 坐标表 ＝ W³ 三种几何命运首表（(000)→(1,1,1) · 三基 · e₇→(−1,−1,−1) · 三中点在正半轴）", ok1,
     " · ".join(f"{NAME[v]}{P(L0[v])}" for v in F2))
ok2 = all(F_.loc(b, v) == had(sgn(b), F_.loc((0, 0, 0), v)) for b in F2 for v in F2)
gate("G2 loc(b,v) ＝ σ_b ⊙ loc(0,v)", ok2, "64/64" if ok2 else "")
POS = {F_.loc(b, v) for b in F2 for v in F2}
corners = sorted(p for p in POS if all(abs(c) == 1 for c in p))
axes = sorted(p for p in POS if sum(abs(c) for c in p) == 1)
layers = Counter(F_.loc(b, v) for b in F2 for v in F2 if v != (0, 0, 0))
gate("G3 互异位 14 ＝ 8 角 ＋ 6 轴；56 个 (拷贝, Fano 点) 每位 4 层",
     len(POS) == 14 and len(corners) == 8 and len(axes) == 6 and set(layers.values()) == {4} and sum(layers.values()) == 56,
     f"|位|={len(POS)} 角={len(corners)} 轴={len(axes)} 层={sorted(set(layers.values()))}")
ok4 = True
CORNER_OCC = {}
for c in corners:
    occ = sorted((b, v) for b in F2 for v in F2 if wt(v) != 2 and F_.loc(b, v) == c)
    CORNER_OCC[c] = occ
    e7h = [b for b, v in occ if v == (1, 1, 1)]
    bases = [b for b, v in occ if wt(v) == 1]
    z = [b for b, v in occ if v == (0, 0, 0)]
    ok4 &= len(occ) == 5 and len(e7h) == 1 and len(bases) == 3 and z == [xor(e7h[0], (1, 1, 1))]
gate("G4 每角位 5 项 ＝ 某 b 的 e₇ ＋ 3 份的基 ＋ b⊕111 的 (000)", ok4, "8/8" if ok4 else "")
hs = [(b, bp) for b in F2 for bp in F2 if F_.loc(b, (0, 0, 0)) == F_.loc(bp, (1, 1, 1))]
gate("G5 loc(b,000) ＝ loc(b′,111) 恰当 b′ ＝ b⊕111", sorted(hs) == sorted((b, xor(b, (1, 1, 1))) for b in F2),
     f"{len(hs)}/8 对；非对径有序对 {sum(1 for b, bp in hs if bp != xor(b, (1, 1, 1)))}/48")
ok6 = all(F_.loc(b, v) == loc_B_verbatim(b, v) for b in F2 for v in F2)
gate("G6 中点弦中点写法 ＝ loc_B 原写法", ok6, "64/64" if ok6 else "")
stop_if_failed("复现闸")


# ---------------------------------------------------------------- 读数器
def p1_reading(cfg):
    bcs = {b: cfg.BC[b] for b in F2}
    return len(set(bcs.values())), set(bcs.values())


def p2_pairs(corner_sets, centres, keys):
    """有序对 (b, b′)：b 的某个角 ＝ b′ 的体心。返回 (异份对列表, 自身对列表)。"""
    other, self_ = [], []
    for b in keys:
        for bp in keys:
            if centres[bp] in corner_sets[b]:
                (self_ if b == bp else other).append((b, bp))
    return other, self_


def p3_counts(corner_sets, point):
    return sum(1 for b in corner_sets if point in corner_sets[b])


def readings(cfg):
    r = {}
    n, pts = p1_reading(cfg)
    r["P1 互异体心数"] = n
    r["P1 体心集"] = " ".join(P(p) for p in sorted(pts))
    for tag in ("C1", "C2", "C3", "C2p"):
        o, s = p2_pairs(getattr(cfg, tag), cfg.BC, F2)
        r[f"P2 {tag} 异份对"] = len(o)
        r[f"P2 {tag} 自身"] = len(s)
    for tag in ("C1", "C2", "C3", "C2p"):
        r[f"P3 {tag} 𝟘 份数"] = p3_counts(getattr(cfg, tag), ZERO)
        r[f"P3 {tag} 角位份数分布"] = tuple(sorted(Counter(p3_counts(getattr(cfg, tag), c) for c in corners).items()))
    hs_ = sorted((b, bp) for b in F2 for bp in F2 if cfg.loc(b, (0, 0, 0)) == cfg.loc(bp, (1, 1, 1)))
    r["握手 (000)_b ＝ e₇_b′ 对"] = tuple(hs_)
    return r


# ---------------------------------------------------------------- P1
log("\n[P1] 8 份拷贝的体心经黏合落在哪（约定 b）")
for b in F2:
    log(f"  拷贝 {s3(b)}  σ_b={sgn(b)}  体心 (½,½,½) ↦ {P(F_.BC[b])}")
n1, pts1 = p1_reading(F_)
cube_imgs = {frozenset(F_.C1[b]) for b in F2}
log(f"  互异体心 {n1} 个：{[P(p) for p in pts1]} · 8 份 W² 立方体之像互异 {len(cube_imgs)} 个（{'全同一个 [−1,1]³' if len(cube_imgs) == 1 else ''}）")
fib = [(a, xor(a, (1, 1, 1))) for a in F2 if a < xor(a, (1, 1, 1))]
mids = {smul(H, add(V(*a), V(*ap))) for a, ap in fib}
log(f"  附：4 条甲板纤维 {{a, a⊕111}} 在 W² 坐标的中点 {[P(m) for m in mids]}（{len(mids)} 个）↦ f ↦ {[P(app(f, m)) for m in mids]}")
P1_ok = n1 == 1 and pts1 == {ZERO}
SUMMARY.append(("P1", "8 份体心同一点 ＝ 𝟘", f"互异体心 {n1} 个 ＝ {{{', '.join(P(p) for p in pts1)}}}；8 份立方体像互异 {len(cube_imgs)} 个",
                "PASS" if P1_ok else "FAIL"))

# ---------------------------------------------------------------- P2
log("\n[P2] b 的某个角 ＝ b′ 的体心？（约定 b，四种「角」读法）")
p2_any = 0
for tag, lab in (("C1", "立方体角 σ_b⊙f({0,1}³)"), ("C2", "标号占用角位（wt≠2）"),
                 ("C3", "Fano 点角位"), ("C2p", "标号占用全部位（含轴）")):
    o, s = p2_pairs(getattr(F_, tag), F_.BC, F2)
    p2_any += len(o)
    log(f"  {tag} {lab}: 异份有序对 {len(o)}/56 · 自身 {len(s)}/8")
log("  测量（非 P2 判据）：")
C4 = {b: {had(sgn(b), V(*v)) for v in F2} for b in F2}
C4c = {b: had(sgn(b), HALF) for b in F2}
o, s = p2_pairs(C4, F_.BC, F2)
log(f"    M2a 卦限胞角 ∋ 别份的 W² 体心像：异份 {len(o)}/56 · 自身 {len(s)}/8（混合读法：角取 C4，体心取 W² 体心像）")
o2, s2 = p2_pairs(C4, C4c, F2)
log(f"    M2b 卦限胞角 ＝ 别份卦限胞体心：异份 {len(o2)}/56 · 自身 {len(s2)}/8")
log(f"    M2c 对径关系的实际形状：(000)_b ＝ e₇_b′ 的有序对 {len(hs)} 个，全为 b′ ＝ b⊕111（角＝角，非角＝体心）")
for c in corners:
    log(f"    角位 {P(c)}: " + " · ".join(f"拷贝{s3(b)}的{NAME[v]}" for b, v in CORNER_OCC[c]))
SUMMARY.append(("P2", "存在 (b,b′)：b 的角 ＝ b′ 的体心；b′ ＝ b⊕111",
                f"C1/C2/C3/C2′ 四读法异份有序对 0/0/0/0（共 {p2_any}）；对径对的实际关系是角＝角：(000)_b ＝ e₇_(b⊕111) 8/8",
                "FAIL" if p2_any == 0 else "PASS"))

# ---------------------------------------------------------------- P3
log("\n[P3] 每个被占角位是几份拷贝的角；𝟘 是几份拷贝的角")
for c in corners:
    log(f"  角位 {P(c)}: C1 {p3_counts(F_.C1, c)} 份 · C2 {p3_counts(F_.C2, c)} 份 · C3 {p3_counts(F_.C3, c)} 份")
for a in axes:
    log(f"  轴位 {P(a)}: C2′ {p3_counts(F_.C2p, a)} 份（中点）")
z = {t: p3_counts(getattr(F_, t), ZERO) for t in ("C1", "C2", "C3", "C2p")}
z4 = p3_counts(C4, ZERO)
log(f"  𝟘: C1 {z['C1']} · C2 {z['C2']} · C3 {z['C3']} · C2′ {z['C2p']} · C4（卦限胞角）{z4}")
orig_a = {b: F_.loc(b, (0, 0, 0)) for b in F2}
log(f"  测量：约定 a 的观察原点（每份的 (000)）在 W³ 的位置互异 {len(set(orig_a.values()))} 个 ⟹ 约定 a 在刚性摆法下无共享原点（正文 §0.2 该格写「—」）")
P3_ok = all(v == 0 for v in z.values())
SUMMARY.append(("P3", "𝟘 为 0 份拷贝的角",
                f"角位：C1 8 份 · C2 5 份 · C3 4 份（8/8 角位同）；𝟘：C1/C2/C3/C2′ 0 份；卦限胞读法 C4 下 𝟘 为 {z4} 份",
                "PASS" if P3_ok else "FAIL"))

# ---------------------------------------------------------------- 约定 a 坐标
log("\n[A] 约定 a 坐标 x ＝ (1 − x′)/2 下重算（同一摆法换坐标）")
T = lambda p: tuple((1 - c) / 2 for c in p)
okT = all(T(cube(f, b, V(*y))) == tuple(Fr(yi if bi == 0 else 1 - yi) for yi, bi in zip(y, b))
          for b in F2 for y in itertools.product((0, H, 1), repeat=3))
log(f"  拷贝 b 在约定 a 坐标里 ＝ y ↦ y ⊕ b（逐坐标 b_i＝1 处取 1 − y_i）：{'27×8 网格全符' if okT else '不符'} ⟹ 8 份仍是同一个单位立方体 [0,1]³")
Fa = type("Cfg", (), {})()
Fa.C1 = {b: {T(p) for p in F_.C1[b]} for b in F2}
Fa.C2 = {b: {T(p) for p in F_.C2[b]} for b in F2}
Fa.C3 = {b: {T(p) for p in F_.C3[b]} for b in F2}
Fa.C2p = {b: {T(p) for p in F_.C2p[b]} for b in F2}
Fa.BC = {b: T(F_.BC[b]) for b in F2}
same = (len(set(Fa.BC.values())) == 1
        and all(len(p2_pairs(getattr(Fa, t), Fa.BC, F2)[0]) == len(p2_pairs(getattr(F_, t), F_.BC, F2)[0]) for t in ("C1", "C2", "C3", "C2p"))
        and all(p3_counts(getattr(Fa, t), T(ZERO)) == z[t] for t in ("C1", "C2", "C3", "C2p")))
log(f"  P1–P3 计数与约定 b 逐格相同：{same}；𝟘 ↦ {P(T(ZERO))}")
halfcnt = lambda p: sum(1 for c in p if c.denominator == 2)
occ_half = Counter(halfcnt(T(p)) for p in POS)
log(f"  半整数坐标个数：占用位 {dict(sorted(occ_half.items()))}（个数:位数）· 𝟘 为 {halfcnt(T(ZERO))}"
    f" —— 独立复算 `开放问题 ⟦锚:原点逐周期转实⟧`「𝟘 与占用位」行（0 或 2 ／ 3），非新结果")
gate("A1 约定 a 坐标下 P1–P3 不变（仿射双射保重合）", same and okT)

# ---------------------------------------------------------------- P4 格侧
log("\n[P4] 格 D₃* ＝ ℤ³ ∪ (ℤ³＋½𝟙)")
R = [Fr(k, 2) for k in range(-4, 5)]
D = [p for p in itertools.product(R, repeat=3)
     if all(c.denominator == 1 for c in p) or all(c.denominator == 2 for c in p)]
cls = lambda p: 0 if all(c.denominator == 1 for c in p) else (1 if all(c.denominator == 2 for c in p) else None)
inD = lambda p: cls(p) is not None
tau = lambda p: add(p, HALF)
small = [p for p in D if max(abs(c) for c in p) <= 1]
lat_ok = all(inD(add(p, q)) and inD(smul(-1, p)) for p in small for q in small) and inD(HALF)
sw = Counter((cls(p), cls(tau(p))) for p in D)
log(f"  窗口 [−2,2]³：|D₃*∩窗| ＝ {len(D)}（ℤ³ {sum(1 for p in D if cls(p) == 0)} · ℤ³＋½𝟙 {sum(1 for p in D if cls(p) == 1)}）")
log(f"  格闭合（[−1,1]³ 内两两加、取负）且 ½𝟙 ∈ D₃*：{lat_ok}")
log(f"  τ ＝ 平移 ½𝟙 的类转移（源类, 像类）: {dict(sw)}")
P4a_ok = lat_ok and set(sw) == {(0, 1), (1, 0)}
deck = all(tuple(int(c) % 2 for c in tau(tau(V(*v)))) == xor(v, (1, 1, 1)) for v in F2)
log(f"  τ² ＝ 平移 𝟙；在 {{0,1}}³ 上模 2 ＝ 甲板 v ↦ v⊕111：{deck}（8/8）—— 独立复算 `⟦锚:空间币即核给定代表点⟧`「平移 ½v 两次为平移 v」，非新结果")

log("\n  f 在 D₃* 上：")
inL = lambda w: all(c.denominator == 1 for c in w) and len({int(c) % 2 for c in w}) == 1
par = lambda w: int(w[0]) % 2  # L 中：0 ＝ 偶类 2ℤ³，1 ＝ 奇类 2ℤ³＋𝟙
fD = [(p, app(f, p)) for p in D]
okL = all(inL(w) for _, w in fD)
clsmap = Counter((cls(p), par(w)) for p, w in fD)
finv = lambda w: tuple((1 - c) / 2 for c in w)
Lwin = [w for w in itertools.product(range(-3, 4), repeat=3) if len({c % 2 for c in w}) == 1]
okinv = all(inD(finv(V(*w))) and app(f, finv(V(*w))) == V(*w) for w in Lwin)
ident = all(smul(H, app(f, p)) == tau(smul(-1, p)) for p in D)
log(f"    f(D₃*) ⊂ L ＝ 2ℤ³ ∪ (2ℤ³＋𝟙)：{okL} · 类映射（D 类, L 奇偶）: {dict(clsmap)}（ℤ³→奇类、ℤ³＋½𝟙→偶类）· L 窗口回拉到 D₃*：{okinv}")
log(f"    恒等式 ½·f(p) ＝ τ(−p)（即 f ＝ 2 · 平移½𝟙 ∘ (−I)）：{ident}（{len(D)}/{len(D)}）")
log("    读：f 在格上 ＝ 错半平移 ½𝟙 ∘ 中心反演 ∘ 放大 2；W² 的「角」类（ℤ³）↦ W³ 奇类（含 8 角位），「体心」类（ℤ³＋½𝟙）↦ 偶类（含 𝟘）")
W3_in_L = {"𝟘": inL(ZERO), "8 角位": all(inL(c) for c in corners), "6 轴位": [inL(a) for a in axes]}
log(f"    W³ 占用位与 𝟘 是否在 L：𝟘 {W3_in_L['𝟘']}（偶类）· 8 角位 {W3_in_L['8 角位']}（奇类）· 6 轴位 {set(W3_in_L['6 轴位'])}（∉ L）")

log("\n  标号（`⟦锚:两实现即格夹层⟧` 标号层：BCC 原胞里 v ↦ Σvᵢbᵢ；bᵢ 体对角；卡内「e₃ ↦ b₁ + b₂ = (0,0,2)」）")
diag = [V(*s) for s in SIGNS]


def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]))


def solve(Bcols, w):
    a, b, c = Bcols
    d = det3(a, b, c)
    return (det3(w, b, c) / d, det3(a, w, c) / d, det3(a, b, w) / d)


def label(Bcols, w):
    u = solve(Bcols, w)
    assert all(x.denominator == 1 for x in u), (Bcols, w, u)
    return tuple(int(x) % 2 for x in u)


bases_all = [(a, b, c) for a in diag for b in diag for c in diag if abs(det3(a, b, c)) == 4]
bases_card = [B for B in bases_all if add(B[0], B[1]) == V(0, 0, 2)]
bases_sym = [B for B in bases_all if add(B[0], B[1]) == V(0, 0, 2) and add(B[0], B[2]) == V(0, 2, 0) and add(B[1], B[2]) == V(2, 0, 0)]
log(f"    体对角有序基（|det|＝4，生成 L）{len(bases_all)} 个 · 满足卡内一行 b₁＋b₂＝(0,0,2) 的 {len(bases_card)} 个 · "
    f"三条中点行都满足（110↦(0,0,2)·101↦(0,2,0)·011↦(2,0,0)）的 {len(bases_sym)} 个：{[tuple(P(x) for x in B) for B in bases_sym]}")
Bs = bases_sym[0]
okfe = Bs == tuple(app(f, e) for e in E)
log(f"    该唯一基 ＝ (f(e₁), f(e₂), f(e₄))（＝ 拷贝 000 三基的 W³ 位）：{okfe}")
lab0_card = Counter(label(B, ZERO) for B in bases_card)
lab1_card = Counter(label(B, ONE) for B in bases_card)
log(f"    体心作格原点（经 f 嵌入：W² 体心 ↦ 0）：标号分布（{len(bases_card)} 基）{ {s3(k): v for k, v in lab0_card.items()} }")
log(f"    角 (000) 作格原点（×2 嵌入：W² 体心 ↦ 𝟙）：体心标号分布（{len(bases_card)} 基）{ {s3(k): v for k, v in lab1_card.items()} } · 对称基下 {s3(label(Bs, ONE))}")
P4b_val = set(lab0_card)
ev = Counter(label(Bs, V(*w)) for w in Lwin if w[0] % 2 == 0)
od = Counter(label(Bs, V(*w)) for w in Lwin if w[0] % 2 == 1)
log(f"    L/2L（对称基）：偶类 ↦ {sorted(s3(k) for k in ev)} · 奇类 ↦ {sorted(s3(k) for k in od)}")
log(f"    W³ 9 点的标号：𝟘 ↦ {s3(label(Bs, ZERO))} · 8 角位 ↦ {dict(Counter(s3(label(Bs, c)) for c in corners))}（2 对 1，±c 同类）")
fl = {v: label(Bs, app(f, V(*v))) for v in F2}
rule = all(fl[v] == (v if wt(v) % 2 == 1 else xor(v, (1, 1, 1))) for v in F2)
log(f"    f 诱导的标号映射 v ↦ label(f(v))：{ {s3(v): s3(fl[v]) for v in F2} } ；"
    f"＝「奇重不动、偶重取补」：{rule}")
mid2 = all(label(Bs, smul(2, F_.loc((0, 0, 0), m))) == m for m in F2 if wt(m) == 2)
log(f"    中点：刚性位 e_k 不在 L；2·e_k 的标号 ＝ 该中点标号：{mid2}（刚性中点 ＝ 卡内 Σvᵢbᵢ 的一半）")
cmp = {s3(v): (P(F_.loc((0, 0, 0), v)), P(tuple(sum(Fr(v[i]) * Bs[i][k] for i in range(3)) for k in range(3)))) for v in F2}
agree = [k for k, (a, b) in cmp.items() if a == b]
log(f"    拷贝 000 的刚性位 vs 卡内 Σvᵢbᵢ 逐标号：{cmp} ⟹ 重合 {agree}（{len(agree)}/8）")
mod2 = lambda p: tuple(int(c) % 2 for c in p)
log(f"    另一约化（逐坐标模 2ℤ³，`开放问题 ⟦锚:周期结算两e7互为原点⟧`「𝔽₂：f ≡ 1」口径）：𝟘 ↦ {s3(mod2(ZERO))} · 8 角位 ↦ {set(s3(mod2(c)) for c in corners)} · 6 轴位 ↦ {sorted(s3(mod2(a)) for a in axes)}")
log("    卡内「BCC 模 2 回到 A , 体心落回那个角」：label(0) ＝ 000，A 中 000 的位 ＝ (0,0,0) 是 W² 立方体的角 —— 独立复算，非新结果")

log("\n  另一族胞（L 中以 8 角位为体心的偶角立方体 E_c ＝ c ＋ {±1}³）：")
okE = True
for c in corners:
    Ec = {add(c, V(*s)) for s in SIGNS}
    okE &= ZERO in Ec and all(inL(w) and par(w) == 0 for w in Ec)
    is_copy = any(F_.C1[b] == Ec for b in F2)
    log(f"    E_{P(c)}：含 𝟘 {ZERO in Ec} · 角全在偶类 {all(par(w) == 0 for w in Ec)} · 是某份拷贝的立方体像 {is_copy}")
log(f"    8/8 含 𝟘 且角在偶类：{okE} ⟹ 「角位 c 是一个以 𝟘 为角的胞的体心」成立，但这 8 个胞不是 W³ 的拷贝")
P4a_status = "PASS" if P4a_ok else "FAIL"
P4b_status = "PASS" if P4b_val == {(0, 0, 0)} else "FAIL"
SUMMARY.append(("P4a", "平移 ½𝟙 映 D₃* 回自身并互换角／体心两类",
                f"格闭合 ＋ ½𝟙∈D₃*；类转移 {dict(sw)}（{len(D)} 点全换类）；附 ½f(p)＝τ(−p) {len(D)}/{len(D)}（独立复算，非新结果）",
                P4a_status))
SUMMARY.append(("P4b", "错半那一套约化到 𝔽₂³，体心标号 000",
                f"体心作格原点（f-嵌入）：000（{len(bases_card)}/{len(bases_card)} 个合卡基）；角作格原点（×2 嵌入）：{ {s3(k): v for k, v in lab1_card.items()} }，对称基 111",
                P4b_status + "（辖域：体心作格原点）"))

# ---------------------------------------------------------------- P5 对照
log("\n[P5] 对照：f 换 g : x ↦ 2x − 1")
G_ = Config(g, "g")
rf, rg = readings(F_), readings(G_)
changed = [k for k in rf if k != "握手 (000)_b ＝ e₇_b′ 对" and rf[k] != rg[k]]
hs_same = rf["握手 (000)_b ＝ e₇_b′ 对"] == rg["握手 (000)_b ＝ e₇_b′ 对"]
for k in rf:
    if k == "握手 (000)_b ＝ e₇_b′ 对":
        continue
    log(f"  {k}: f {rf[k]} · g {rg[k]} · {'变' if rf[k] != rg[k] else '同'}")
log(f"  握手对集合 f／g 相同：{hs_same}")
relabel = all(G_.loc(b, v) == F_.loc(xor(b, (1, 1, 1)), v) for b in F2 for v in F2) and \
    all(cube(g, b, V(*y)) == cube(f, xor(b, (1, 1, 1)), V(*y)) for b in F2 for y in itertools.product((0, H, 1), repeat=3))
log(f"  g-构型 ＝ f-构型 ∘ 拷贝重编号 b ↦ b⊕111（64 个标号位 ＋ 8×27 立方体网格）：{relabel}")
lab_g = label(Bs, app(g, HALF))
log(f"  P4b 在 g 下：g(½𝟙) ＝ {P(app(g, HALF))} ↦ 标号 {s3(lab_g)}（同 f）")
SUMMARY.append(("P5", "f→g 后 P1–P3 至少一格变",
                f"P1–P3 全 {len([k for k in rf if k != '握手 (000)_b ＝ e₇_b′ 对'])} 项读数 {len(changed)} 项变；g-构型 ＝ f-构型的拷贝重编号 b↦b⊕111（{relabel}）",
                "FAIL" if not changed else "PASS"))

log("\n[K] 活性对照（读数器须有反应）")
H_ = Config(h, "h")
k1 = p1_reading(H_)[0]
gate("K1 h : x ↦ 2x 下 P1 读数器报互异体心 > 1", k1 > 1, f"互异体心 {k1}")
K2 = type("Cfg", (), {})()
K2.C1 = {b: {had(sgn(b), V(*v)) for v in F2} for b in F2}
K2.BC = {b: had(sgn(b), HALF) for b in F2}
k2a = len(set(K2.BC.values()))
k2b = p3_counts(K2.C1, ZERO)
gate("K2 八卦限黏合（y ↦ σ_b⊙y）下 P1 互异体心 > 1 且 𝟘 为 8 份的角", k2a > 1 and k2b == 8, f"互异体心 {k2a} · 𝟘 份数 {k2b}")
cubes3 = {"A": {V(*v) for v in F2}, "B": {sub(V(*v), HALF) for v in F2}}
cent3 = {"A": HALF, "B": ZERO}
o3, _ = p2_pairs(cubes3, cent3, ["A", "B"])
gate("K3 D₃* 两胞 [0,1]³ 与 [−½,½]³：P2 读数器报 2 个有序对", len(o3) == 2, f"{o3}")
k4 = sum(1 for b in F2 for v in F2 if G_.loc(b, v) != F_.loc(b, v))
gate("K4 逐份读数（不经并集）：f、g 下 (b,v) 的位全变", k4 == 64, f"{k4}/64")

# ---------------------------------------------------------------- S3 清点
log("\n[S] 构型清单（供报告 S3 对照，不判）")
todd = sorted(F_.loc((0, 0, 0), v) for v in F2 if wt(v) in (1, 3))
d2 = {sum((x - y) ** 2 for x, y in zip(p, q)) for p, q in itertools.combinations(todd, 2)}
log(f"  拷贝 000 的 T_odd 位 {[P(p) for p in todd]}：两两距离² {sorted(str(x) for x in d2)}（正四面体）")
log(f"  体对角轴（过 𝟘 的 ±c 对）{len({frozenset((c, smul(-1, c))) for c in corners})} 条；每条两端 ＝ 对径两份的握手点")
log(f"  𝟘 ∪ 8 角位 ＝ L 的一个常规 BCC 胞（体心 𝟘，角在奇类）；W³ 无平移：拷贝群 ＝ {{σ_b}} 全部固定 𝟘（{all(had(sgn(b), ZERO) == ZERO for b in F2)}）")
log(f"  W² 1+1 平移 t＝111 经 f：f(y＋𝟙) − f(y) ＝ {P(sub(app(f, add(HALF, ONE)), app(f, HALF)))}（L 中平移 −2𝟙；W³ 构型内不出现）")

# ---------------------------------------------------------------- 写出
n_pass = sum(1 for _, ok in GATES if ok)
head = ["# does_each_copys_body_centre_land_on_a_neighbours_corner_results.txt",
        "",
        "## §1 预注册格读数（首节）",
        "",
        "| 格 | 预期（主线程） | 读数 | PASS／FAIL／判不了 |",
        "|---|---|---|---|"]
for row in SUMMARY:
    head.append("| " + " | ".join(row) + " |")
head += ["",
         f"闸：校准 K0 ＋ 复现 G1–G6 ＋ 约定 a A1 ＋ 活性 K1–K4 —— {n_pass}/{len(GATES)} PASS",
         "辖域：W³ 刚性摆法（loc_B，lab＝恒等）· 精确有理 · 格窗口 D₃*∩[−2,2]³ · 标号规则取 两实现即格夹层 卡（v ↦ Σvᵢbᵢ）",
         "",
         "## §2 全部输出",
         ""]
io.open(OUT, "w", encoding="utf-8").write("\n".join(head + LOG) + "\n")
log(f"\n写出 {OUT}")
