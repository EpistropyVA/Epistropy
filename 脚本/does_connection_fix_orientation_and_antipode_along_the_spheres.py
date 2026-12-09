"""
does_connection_fix_orientation_and_antipode_along_the_spheres.py

算什么：主张「连通有两个元素且连通的对象也参与；连通确定对径与定向（定向 ＝ 连通 × 对径）」
        在 Sⁿ 一族（S^{m−1} ＝ m 个 S⁰ 的联结 ＝ 正轴形边界 ∂β^m，m ＝ 1..5）与 W³ 的对称群上的读数。
  A 段（一族，整数精确）：∂β^m 的 2^m 个面（符号向量 s）。
     A1 两个面不相交 ⟺ 互为对径（对径 ＝ 连通的补）。
     A2 变号 σ_J（|J| ＝ w）之下，面 F 与 σ_J F 的公共面 ＝ F 上被 σ_J 固定的那个面，维数 m−1−w；
        w ＝ m（对径）时公共面为空 —— 即「两个元素 ＋ 连通的对象」三者齐全 ⟺ w < m。
     A3 基本类 [S^{m−1}] ＝ Σ_s (Π s_i)·[s₁e₁,…,s_m e_m]（先核 ∂ ＝ 0），变号 σ_J 作用其上的符号。
        「连通」＝ 偶重变号（保定向者），「对径」＝ −I，「定向」＝ 反转基本类者。
  B 段（W³，O_h 48 元）：每个元素在四条体对角 t_i 上诱导带符号置换 (π, ε)，ε ＝ 核轴（Σe_i）的翻转。
     det₃ 对 ε·sgn π（`W³ §1.6` 引 `边界层析 §3.4.1` 的公式）；保 T 面集的 24 元上 sgn π 的取值。
辖域：A 段为组合单纯复形上的整数链；B 段为带符号坐标置换。
预注册（运行前写）：
  A1 对 m ＝ 1..5 全成立（由联结的定义可推，作确认闸）。
  A2 公共面 ＝ 不动面，维数 m−1−w，全部 (m, J) 成立；w ＝ m 为空。
  A3 −I 在基本类上的符号 ＝ (−1)^m；「定向 ＝ 连通 × 对径」（每个反转定向的变号都是 偶重变号 × (−I)）⟺ m 奇。
     FAIL 格：某个偶数 m 成立，或某个奇数 m 不成立。
  B1 det₃ ＝ ε·sgn π，48/48（复现闸）。
  B2 保 T 面集的 24 元上 sgn π 恒为 ＋ ⟹ det₃ ＝ ε（定向 ＝ 换类）。FAIL 格：出现 sgn π ＝ −。
"""
import io
import itertools
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_connection_fix_orientation_and_antipode_along_the_spheres_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


log("== A 段：Sⁿ 一族 ==")
a3_ok = True
for m in range(1, 6):
    S = list(itertools.product((1, -1), repeat=m))
    # A1
    disjoint = [(s, t) for s, t in itertools.combinations(S, 2) if not any(a == b for a, b in zip(s, t))]
    a1 = all(tuple(-x for x in s) == t for s, t in disjoint) and len(disjoint) == 2 ** (m - 1)
    # A2
    a2 = True
    for w in range(1, m + 1):
        for J in itertools.combinations(range(m), w):
            for s in S:
                t = tuple(-x if i in J else x for i, x in enumerate(s))
                common = {(i, s[i]) for i in range(m) if s[i] == t[i]}
                fixed = {(i, s[i]) for i in range(m) if i not in J}
                a2 &= common == fixed and len(common) - 1 == m - 1 - w
    # A3：基本类与边界
    chain = {s: (1 if sum(1 for x in s if x < 0) % 2 == 0 else -1) for s in S}
    bd = Counter()
    for s, c in chain.items():
        for k in range(m):
            face = tuple((i, s[i]) for i in range(m) if i != k)
            bd[face] += c * (-1) ** k
    closed = all(v == 0 for v in bd.values())

    def act_sign(J):
        img = {tuple(-x if i in J else x for i, x in enumerate(s)): c for s, c in chain.items()}
        ratios = {img[s] * chain[s] for s in S}
        assert len(ratios) == 1
        return ratios.pop()

    minus_I = act_sign(set(range(m)))
    rev = [J for w in range(1, m + 1) for J in itertools.combinations(range(m), w) if act_sign(set(J)) == -1]
    even = {J for w in range(0, m + 1, 2) for J in itertools.combinations(range(m), w)}
    allJ = tuple(range(m))
    gen = all(tuple(sorted(set(allJ) ^ set(J))) in even for J in rev)      # J ＝ (偶重) △ (全体)
    holds = gen and minus_I == -1
    a3_ok &= (minus_I == (-1) ** m) and (holds == (m % 2 == 1))
    log(f"  m={m}（S^{m - 1}，{2 ** m} 个面）：A1 对径＝连通的补 {a1} · A2 公共面＝不动面 {a2} · ∂[S]＝0 {closed}"
        f" · −I 在基本类上 {minus_I:+d} · −I 属偶重变号 {m % 2 == 0} · 定向＝连通×对径 {holds}")
log(f"A3 「定向 ＝ 连通 × 对径」⟺ m 奇，且 −I 的符号 ＝ (−1)^m : {'PASS' if a3_ok else 'FAIL'}")

log("\n== B 段：W³ ==")
AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def perm_sign(p):
    s, seen = 1, set()
    for i in range(len(p)):
        if i in seen:
            continue
        n, j = 0, i
        while j not in seen:
            seen.add(j)
            j = p[j]
            n += 1
        s *= (-1) ** (n - 1)
    return s


src = io.open(BASE + "/does_the_handshake_live_in_no_single_copy.py", encoding="utf-8").read()
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("for k in range(2, 9):")], "src", "exec"), g)
ALL = set(g["ALL"])
rows = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = [[signs[i] if perm[i] == j else 0 for j in range(3)] for i in range(3)]
        mv = lambda p: tuple(signs[i] * p[perm[i]] for i in range(3))
        pi, eps = [], set()
        for t in AX:
            im = mv(t)
            if im in AX:
                pi.append(AX.index(im)); eps.add(1)
            else:
                pi.append(AX.index(tuple(-x for x in im))); eps.add(-1)
        assert len(eps) == 1
        e = eps.pop()
        inG = {frozenset(mv(p) for p in f) for f in ALL} == ALL
        wt = sum(1 for s in signs if s < 0)
        rows.append((det3(M), e, perm_sign(pi), inG, perm == (0, 1, 2), wt, tuple(pi)))
b1 = all(d == e * sp for d, e, sp, *_ in rows)
inG = [r for r in rows if r[3]]
b2 = all(r[2] == 1 for r in inG)
log(f"B1 det₃ ＝ ε·sgn π : {sum(d == e * sp for d, e, sp, *_ in rows)}/48 {'PASS' if b1 else 'FAIL'}")
log(f"B2 保 T 面集的 {len(inG)} 元上 sgn π 分布 {dict(Counter(r[2] for r in inG))} ⟹ det₃ ＝ ε {sum(r[0] == r[1] for r in inG)}/{len(inG)} : {'PASS' if b2 else 'FAIL'}")
log(f"   其余 {48 - len(inG)} 元的 sgn π 分布 {dict(Counter(r[2] for r in rows if not r[3]))}")
log("   纯变号元（不换坐标）在四轴上：(变号重量, det₃, ε, 四轴置换的轮型)")
for w in range(1, 4):
    sub = [r for r in rows if r[4] and r[5] == w]
    cyc = Counter(tuple(sorted(Counter(len(c) for c in [[i, r[6][i]] if r[6][i] != i else [i] for i in range(4)]).items())) for r in sub)
    fixed = Counter(sum(1 for i in range(4) if r[6][i] == i) for r in sub)
    log(f"     重量 {w}: det₃ {set(r[0] for r in sub)} · ε {set(r[1] for r in sub)} · 四轴中不动的条数 {dict(fixed)} ×{len(sub)}")
log(f"   det₄ ＝ ε⁴·sgn π ＝ sgn π：保 T 面集的 24 元在四维读法下 det₄ 全为 +1 : {all(r[2] == 1 for r in inG)}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
