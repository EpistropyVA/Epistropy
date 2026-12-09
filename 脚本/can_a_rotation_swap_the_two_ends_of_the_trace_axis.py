"""迹轴（体对角 000–111）的两端，转动能不能对换？（v632；W³ §1.5.1 表「迹轴」行原出处为 v430，无脚本，本脚本补）

原论断（W³ §1.5.1 表）：「迹轴（体对角）：两端不可对换，选端 ＝ 超选择，费一位 · 域: 转动下（§1.5.1 swap 行：换端 ＝ 反射）」。
所据 swap 行：Q₃ 上 000→111 的 6 条哈密顿路，「反向 ＋ 平移 111」6/6 全部交换手征类。
疑点（主线程，运行前）：平移 111 在 ℝ³ 立方体上是中心反演（det −1）。绕垂直于体对角的 C₂ 轴（过对棱中点）转 180° 是正常转动，
  也把 000 送到 111；它 ＝ 坐标对换（奇置换）∘ 中心反演 ⟹ 若手征按坐标置换奇偶计，C₂ ＋ 反向应**保**手征类。

手征（照 W³ §1.5.1 表「手征」行）：000→111 的 6 条路在 S₃（坐标置换）下自由传递；取字典序首条为基，类 ＝ sgn(σ)，σ 把基路送到该路。

预注册（运行前手推；每条带 FAIL 格）：
  T1 立方体绕中心的转动群 O（24）中把 000 ↔ 111 对换的元素：3（三根过对棱中点、垂直于 111 的 C₂）。FAIL：≠ 3。
  T2 O_h（48）中对换者：6（3 C₂ ＋ 中心反演 ＋ 2 个 S₆）。FAIL：≠ 6。
  T3 000→111 哈密顿路 6 条，S₃ 自由传递。FAIL：≠ 6 或不自由。（复现 W³）
  T4 「反向 ＋ 平移 111」：6/6 换手征类。FAIL：< 6。（复现 W³ swap 行）
  T5 「反向 ＋ C₂」：对每个对换端点的正常转动，6/6 **保**手征类。FAIL（对「原论断『转动下不可对换』被推翻」这一读法）：任一 C₂ 出现换类。
  T6 那 3 个 C₂ 都是 𝔽₂³ 上的仿射映射（x ↦ Px ⊕ 111，P 为置换阵）。FAIL：否。
  T7 GL(3,2)（固定 000）中对换者：0（线性映射固定 0）。FAIL：≠ 0。
辖域：{0,1}³ ⊂ ℝ³ 的立方体，对称取绕中心 (½,½,½) 的 O_h；手征只取上述 sgn 定义（非 §1.4 组合手征）。
"""
import itertools

PTS = list(itertools.product((0, 1), repeat=3))
O, I = (0, 0, 0), (1, 1, 1)


def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


# O_h：带号置换阵，绕中心作用 x ↦ c + M(x − c)，c = (½,½,½)；用 2x 整数化
OH = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = [[0] * 3 for _ in range(3)]
        for i in range(3):
            M[i][perm[i]] = signs[i]
        OH.append(M)
assert len(OH) == 48


def act(M, v):
    w = [2 * x - 1 for x in v]                      # 中心化到 ±1
    u = [sum(M[i][j] * w[j] for j in range(3)) for i in range(3)]
    return tuple((x + 1) // 2 for x in u)


ROT = [M for M in OH if det3(M) == 1]
swap_oh = [M for M in OH if act(M, O) == I]
swap_rot = [M for M in ROT if act(M, O) == I]

# 哈密顿路 000 → 111
def nbrs(v):
    for i in range(3):
        w = list(v)
        w[i] ^= 1
        yield tuple(w)


paths = []


def dfs(p):
    if len(p) == 8:
        if p[-1] == I:
            paths.append(tuple(p))
        return
    for w in nbrs(p[-1]):
        if w not in p:
            dfs(p + [w])


dfs([O])
paths.sort()
base = paths[0]
PERMS = list(itertools.permutations(range(3)))


def permute(sig, v):
    return tuple(v[sig.index(i)] for i in range(3))


def sgn(sig):
    s = 1
    for a in range(3):
        for b in range(a + 1, 3):
            if sig[a] > sig[b]:
                s = -s
    return s


cls = {}
for sig in PERMS:
    q = tuple(permute(sig, v) for v in base)
    cls.setdefault(q, []).append(sgn(sig))
free = len(cls) == 6 and all(len(v) == 1 for v in cls.values()) and set(cls) == set(paths)
chir = {p: cls[p][0] for p in paths}


def rev_then(f, p):
    q = tuple(f(v) for v in p)[::-1]
    return q


trans = lambda v: tuple(x ^ 1 for x in v)
t4 = sum(1 for p in paths if chir[rev_then(trans, p)] != chir[p])
t5 = []
for M in swap_rot:
    keep = sum(1 for p in paths if chir[rev_then(lambda v, M=M: act(M, v), p)] == chir[p])
    t5.append(keep)


def is_affine_perm_plus_111(M):
    # 检查 act(M, v) == P v ⊕ 111 对某个置换 P
    for sig in PERMS:
        if all(act(M, v) == trans(permute(sig, v)) for v in PTS):
            return True
    return False


t6 = [is_affine_perm_plus_111(M) for M in swap_rot]
# T7：GL(3,2) 中对换 000↔111 的元素（线性 ⟹ 固定 0）
mats = [m for m in itertools.product(PTS, repeat=3)]
def lin(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) % 2 for i in range(3))
gl = [m for m in mats if len({lin(m, v) for v in PTS}) == 8]
t7 = sum(1 for m in gl if lin(m, O) == I)

rows = [
    ("T1 O 中对换 000↔111", len(swap_rot), 3),
    ("T2 O_h 中对换 000↔111", len(swap_oh), 6),
    ("T3 000→111 哈密顿路数 · S₃ 自由", (len(paths), free), (6, True)),
    ("T4 反向＋平移111 换手征类", t4, 6),
    ("T5 反向＋每个 C₂ 保手征类（每个 C₂ 一格）", t5, [6, 6, 6]),
    ("T6 C₂ 皆为 x ↦ Px ⊕ 111", t6, [True, True, True]),
    ("T7 GL(3,2) 中对换者（|GL| 现算 %d）" % len(gl), t7, 0),
]
ok = True
for name, got, want in rows:
    f = "PASS" if got == want else "FAIL"
    ok &= got == want
    print(f"{f}  {name}: {got}  (预注册 {want})")
print()
print("C₂ 矩阵（绕中心）：", [M for M in swap_rot])
print("读法：T5 全 PASS ⟹ 换端可由正常转动实现且保手征类；「反向＋平移111」换手征类，是因为平移 111 在 ℝ³ 上是中心反演（det −1），不是因为换端本身。")
print("全部 PASS" if ok else "有 FAIL")
