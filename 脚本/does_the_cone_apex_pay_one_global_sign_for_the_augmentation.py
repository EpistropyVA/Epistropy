"""增广 = 锥顶：链层同构 C̃_k(X) ≅ C_{k+1}(CX, X) 的号由锥顶排在顶点序的哪一端决定吗？

源卡：谱序列 §5.3.1 `⟦锚:定向由闭合给出⟧` 读法段「起点 = 增广 = 下一周期的锥顶」·「起点作锥顶如何付号未测」。
X = 握手环面 T（ℤ/7 模型 A = {i,i+1,i+3}，B = {i,i+2,i+3}），ℤ 系数，有序单形（顶点按标号升序）。
锥 CX = X * {v}；v 标号取 −1（排首 = 起端）或 7（排末 = 末端）。
cone(σ) := v*σ（作为有序单形按升序排列，v 自动落首或末）；增广 (−1)-胞 ∅ 的 cone ＝ [v]。

预注册（先写预期再算）：
P1 v 排首：∂_rel ∘ cone = −cone ∘ ∂̃，逐 k（k = −1, 0, 1, 2）全成立 —— 统一一个 −1
P2 v 排末：∂_rel ∘ cone = (−1)^(k+1)·cone ∘ ∂̃ ？—— 不预设；预期见 P2′
P2′ v 排末：∂_rel ∘ cone = +cone ∘ ∂̃ … 手推：∂(σ*v) = (∂σ)*v + (−1)^(k+1) σ，mod X 得 (∂̃σ)*v，无号
P3 [T] 为 ℤ 闭链（±1 系数，14 面）；∂(v*[T]) = +[T]（v 排首）· ∂([T]*v) = −[T]（v 排末）
P4 秩：H̃_n(T;ℚ) = (0,2,1)（n = 0,1,2）＝ H_{n+1}(CT,T;ℚ)
P5 连接映射侧：v 排首 ∂(v*z) = +z 逐次数（k = 0,1,2 各取一个约化闭链）· v 排末 ∂(z*v) = (−1)^(k+1) z 交替
证伪格（预期 FAIL）：Q1「v 排末时链同构也统一带 −1」· Q2「v 排末时 ∂(z*v) 也逐次数无号」—— 皆应不成立

读法（结果后补）：号只有一位，付在两处之一——排首（起端作锥顶）⟹ 连接映射逐次数无号、链复形的平移同构统一付 −1；
排末 ⟹ 平移同构无号、连接映射按次数交替付号。辖域：单纯锥、有序单形约定、X ＝ 握手环面 T；ℤ 系数。
"""
import itertools
from fractions import Fraction

A = [tuple(sorted({i % 7, (i + 1) % 7, (i + 3) % 7})) for i in range(7)]
B = [tuple(sorted({i % 7, (i + 2) % 7, (i + 3) % 7})) for i in range(7)]
FACES = sorted(set(A + B))
assert len(FACES) == 14
EDGES = sorted({e for f in FACES for e in itertools.combinations(f, 2)})
VERTS = [(i,) for i in range(7)]
assert len(EDGES) == 21

def bd(s):
    """有序单形 s（升序元组）的边界：dict 单形 -> 系数；0-单形的边界 = 增广 ∅。"""
    if len(s) == 1:
        return {(): 1}
    out = {}
    for i in range(len(s)):
        f = s[:i] + s[i + 1:]
        out[f] = out.get(f, 0) + (-1) ** i
    return out

def cone(s, v):
    return tuple(sorted(s + (v,)))

def chain_bd(c):
    out = {}
    for s, a in c.items():
        for f, b in bd(s).items():
            out[f] = out.get(f, 0) + a * b
    return {k: x for k, x in out.items() if x}

def rel(c, v):
    """mod X：只留含 v 的单形。"""
    return {s: a for s, a in c.items() if v in s and a}

def check_sign(v, expect_sign_fn):
    ok = True
    layers = {-1: [()], 0: VERTS, 1: EDGES, 2: FACES}
    for k, cells in layers.items():
        for s in cells:
            lhs = rel(chain_bd({cone(s, v): 1}), v)
            rhs_tilde = chain_bd({s: 1}) if k >= 0 else {}
            rhs = {}
            for f, a in rhs_tilde.items():
                cf = cone(f, v)
                rhs[cf] = rhs.get(cf, 0) + a
            sgn = expect_sign_fn(k)
            rhs = {x: sgn * a for x, a in rhs.items() if a}
            if lhs != rhs:
                ok = False
    return ok

# P3：求 T 的 ±1 定向
def orientation():
    # 以面 0 为 +1 的 BFS 传播：共边两面在该边上诱导号相反
    sign = {FACES[0]: 1}
    changed = True
    while changed:
        changed = False
        for f in FACES:
            if f in sign:
                continue
            for g, sg in list(sign.items()):
                common = set(f) & set(g)
                if len(common) == 2:
                    e = tuple(sorted(common))
                    sf = bd(f)[e]
                    sgg = bd(g)[e]
                    sign[f] = -sg * sgg * sf  # 使 e 处两贡献相消
                    changed = True
                    break
    return sign

def rank_q(rows):
    M = [[Fraction(x) for x in r] for r in rows]
    r = 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                fct = M[i][c] / M[r][c]
                M[i] = [a - fct * b for a, b in zip(M[i], M[r])]
        r += 1
    return r

def bmatrix(src, dst):
    idx = {s: j for j, s in enumerate(dst)}
    rows = []
    for s in src:
        row = [0] * len(dst)
        for f, a in bd(s).items():
            if f in idx:
                row[idx[f]] += a
        rows.append(row)
    return rows

lines = []
p1 = check_sign(-1, lambda k: -1)
lines.append(f"P1 · 预期: v 排首统一 −1 · 读数: {p1} · {'PASS' if p1 else 'FAIL'}")
p2 = check_sign(7, lambda k: +1)
lines.append(f"P2′ · 预期: v 排末无号 · 读数: {p2} · {'PASS' if p2 else 'FAIL'}")

o = orientation()
T = {f: o[f] for f in FACES}
closed = chain_bd(T) == {}
first = rel(chain_bd({cone(f, -1): a for f, a in T.items()}), -1)
last = rel(chain_bd({cone(f, 7): a for f, a in T.items()}), 7)
# ∂(v*[T]) 去掉含 v 的项后应只剩 [T] 本身：直接算全边界
full_first = chain_bd({cone(f, -1): a for f, a in T.items()})
full_last = chain_bd({cone(f, 7): a for f, a in T.items()})
p3 = closed and full_first == T and full_last == {f: -a for f, a in T.items()}
lines.append(f"P3 · 预期: [T] 闭；∂(v*[T]) = +[T]（排首）· −[T]（排末） · 读数: 闭={closed} 排首={'+[T]' if full_first == T else full_first} 排末={'−[T]' if full_last == {f: -a for f, a in T.items()} else full_last} · {'PASS' if p3 else 'FAIL'}")

# P4 秩
r1 = rank_q(bmatrix(EDGES, VERTS)); r2 = rank_q(bmatrix(FACES, EDGES))
aug = 1
Ht = (7 - r1 - aug, 21 - r1 - r2, 14 - r2)
# 相对复形 C_{k+1}(CT,T)：含 v 的单形，维数 k+1 ↔ X 的 k-单形（含 ∅）
def relcells(v, k):
    base = {-1: [()], 0: VERTS, 1: EDGES, 2: FACES}[k]
    return [cone(s, v) for s in base]
def relmatrix(v, k):
    src = relcells(v, k); dst = relcells(v, k - 1)
    idx = {s: j for j, s in enumerate(dst)}
    rows = []
    for s in src:
        row = [0] * len(dst)
        for f, a in bd(s).items():
            if f in idx:
                row[idx[f]] += a
        rows.append(row)
    return rows
q = {k: rank_q(relmatrix(-1, k)) for k in (0, 1, 2)}
Hrel = (7 - q[0] - q[1], 21 - q[1] - q[2], 14 - q[2])
p4 = Ht == (0, 2, 1) and Hrel == (0, 2, 1)
lines.append(f"P4 · 预期: H̃(T)=(0,2,1)=H_(n+1)(CT,T) · 读数: H̃={Ht} rel={Hrel} · {'PASS' if p4 else 'FAIL'}")

# P5：连接映射一侧 —— 对每个次数 k 取一个约化闭链 z，∂(v*z) 与 ∂(z*v)
def directed_cycle(step):
    z = {}
    for i in range(7):
        a, b = i, (i + step) % 7
        e = tuple(sorted((a, b)))
        z[e] = z.get(e, 0) + (1 if a < b else -1)
    return {k: x for k, x in z.items() if x}
cycles = {0: {(0,): 1, (1,): -1}, 1: directed_cycle(1), 2: T}
for k, z in cycles.items():
    assert chain_bd(z) == {} or (k == 0 and chain_bd(z) == {}), k
p5_first = all(chain_bd({cone(s, -1): a for s, a in z.items()}) == z for z in cycles.values())
p5_last = all(chain_bd({cone(s, 7): a for s, a in z.items()}) == {s: (-1) ** (k + 1) * a for s, a in z.items()}
              for k, z in cycles.items())
p5 = p5_first and p5_last
lines.append(f"P5 · 预期: 排首 ∂(v*z)=+z 逐次数（k=0,1,2）· 排末 ∂(z*v)=(−1)^(k+1)z 交替 · 读数: 排首={p5_first} 排末={p5_last} · {'PASS' if p5 else 'FAIL'}")
q2 = all(chain_bd({cone(s, 7): a for s, a in z.items()}) == z for z in cycles.values())
lines.append(f"Q2 · 预期: 命题「排末时 ∂(z*v) 也逐次数无号」不成立 · 读数: 成立={q2} · {'PASS（证伪格按预期 FAIL）' if not q2 else 'FAIL（证伪格没破）'}")

q1 = check_sign(7, lambda k: -1)
lines.append(f"Q1 · 预期: 命题「v 排末也统一 −1」不成立 · 读数: 成立={q1} · {'PASS（证伪格按预期 FAIL）' if not q1 else 'FAIL（证伪格没破）'}")

print("\n".join(lines))
