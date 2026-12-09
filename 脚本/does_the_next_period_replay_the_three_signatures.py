"""
does_the_next_period_replay_the_three_signatures.py

算什么：V 起弦「复演」——K（W³ 8 份之并，88 面）上测得的三个签名在「下一周期复形」上是否再出现一次。
        S1 转动就地消化、定向全局一位：G 的非平凡循环子群中唯 ⟨−I⟩ 自由；顶点稳定子皆含转动、皆不含 −I；
           商 H₁ ＝ ℤ/2（`does_the_quotient_record_one_digit_of_the_group.py` · `does_pinning_the_rotations_free_the_orientation.py`）。
        S2 奇偶分工：只用 FANO 面的独立闭链 1 维（缺陷八面体 O，只经轴位）· 只用孪生面的 3 维（T±，只经角位，＋全孪生和）
           （`does_the_twin_carry_independent_bits.py`）。
        S3 打包升一级：新点 Ω 锥过两个奇闭合 ⟹ proj₂ ＝ 2、new₁ ＝ 1；连接两分支必经轴位；新圈 ε ＝ −1，ε 商 2-挠一位
           （`where_does_the_c_cone_keep_the_b_signature.py` · `what_does_the_sign_blind_quotient_record.py`）。

「下一周期复形」取自 `W³ ⟦锚:新点锥两集合⟧` ⑦′ 原句：
        「L_ε ≃ ΣI ＝ {O₊,O₋} ∗ I …… 两侧各打包为一点，二点成新 S⁰，下一周期读到的恰为跨类 7（升一维）」
        N1 ＝ L_ε ＝ K ∪ O₊∗C₊ ∪ O₋∗C₋（字面复形，含 K）；
        N2 ＝ ΣI ＝ {O₊,O₋} ∗ I，I ＝ C₊ ∩ C₋ ＝ 八面体 1-骨架 K₂,₂,₂（不含 K 的载体；8 顶点 24 棱 24 面）。
        另报：② B 档 L_B、C 档 L_C 作对照行；§1 八份黏合配方作用于 K（探索臂 E1）；⑦′ 作用于 ΣI 自身（探索臂 E2，自造）。

对应物定义（本脚本所取）：
  群：T_h（保 K 面集的 24 个带号坐标置换）；O± 上的作用由「g 把 C₊ 的面送到 C₊ 还是 C₋」读出（脚本内闸）。
      ΣI 另用全自同构群 Aut(ΣI)（8! 穷举）。−I 在 ΣI 上 ＝ (±eᵢ ↦ ∓eᵢ, O₊ ↔ O₋)。
  S2「偶／奇」：本简报把轴位（r²＝1）称偶、角位（r²＝3）称奇——本脚本按此「位类」读；O± 是 ε 两侧的打包点，
      位类未定义 ⟹ 两种指派都报（O± 入奇类 ／ O± 单列为新类）。颜色版：旧面保留颜色，锥面无色。
  S3「两个奇闭合」：K 中 ＝ 角位诱导子复形的两个分支 T₊、T₋；ΣI 中 ＝ 奇类诱导子复形的分支 ＝ {O₊}、{O₋}；
      L_ε 中两种都测（锥过 T₊⊔T₋ ／ 锥过 {O₊,O₋}）。proj_k ＝ rank(H̃_k(Y) → H_k(X))，new_{k+1} ＝ dim H̃_k(Y) − proj_k
      （Y ＝ 被锥集，切除 H_{k+1}(L,X) ≅ H̃_k(Y)），𝔽₂；Betti 差另算核对。

辖域：组合单纯复形，𝔽₂ 两臂（位掩码 ＋ galois）、ℤ（sympy SNF）只算 H₁ 与商；全量。
      商链复形只在「被整体保持的单形皆逐点不动」时作商空间同调（脚本内闸 Q）。

预注册（运行前写）：
  C  校准（K）：S1 读数器唯一自由循环子群阶 2、商 H₁ 2-挠 1；S2 孪生独立位 3、FANO 1。FAIL ⟹ 先修读数器。
  S1-ΣI-a  T_h 在 ΣI 上：唯 ⟨−I⟩ 自由；H₁(ΣI/−I;ℤ) ＝ ℤ/2。FAIL 格：另有自由者，或商非 ℤ/2。
  S1-ΣI-b  Aut(ΣI)（预言阶 96 ＝ 48 × 2）：自由循环子群恰 1 个，即 ⟨−I⟩。FAIL 格：≠ 1 个（把握中等）。
  S1-ΣI-c  顶点稳定子（T_h）：O± 为 A₄（阶 12，全为转动）· 轴位阶 4；全部含非单位转动、全部不含 −I。
  S1-Lε    T_h 在 L_ε 上：唯 ⟨−I⟩ 自由，商 H₁ ＝ ℤ/2；O± 稳定子 A₄。
  F（证伪臂）  去掉打包点：T_h 在 I（八面体 1-骨架）上 ⟹ 预言自由循环子群 9 个（−I · 4×C₃ · 4×S₆）⟹「唯 ⟨−I⟩」FAIL。
           即「转动就地消化」在 ΣI 中由打包点 O±（Stab ⊇ C₃）承担；此格若 PASS（只 −I 自由）⟹ 「打包点承担转动消化」的读法错。
  S2-Lε-推  K 的纯色闭链推入 H₂(L_ε)：FANO 像 1 · 孪生像 1 · 两像交 1（同一类 [O]，因 T± ∈ B、全孪生和 ≡ O mod B）。
           FAIL 格：孪生像 ≠ 1 或交 ≠ 1。
  S2-Lε-位  诱导子复形 H₂ 之像：轴位 1（O）· 奇类（角位 ∪ O±）0 · 角位 0。FAIL 格：任一不符。
  S2-ΣI    轴位诱导 0 · 奇类 {O±} 诱导 0 · H₂(ΣI) ＝ 7 全为混合类；联接 Künneth：7 ＝ dim H̃₀(S⁰) × dim H₁(I) ＝ 1 × 7。
  S3-K     （校准）锥过 T₊⊔T₋：proj₂ ＝ 2、new₁ ＝ 1；最短 T₊–T₋ 路径长 2 且中点皆轴位；ℤ 上 ε ＝ −1；商 H₁ 2-挠 1。
  S3-ΣI    锥过 {O₊}⊔{O₋}：proj 全 0、new₁ ＝ 1；O₊–O₋ 最短路长 2，中点为轴位 6/6；ε ＝ −1；商 H₁ ＝ ℤ/2。
           「断」预言：proj₂ 2 → 0（奇闭合已是点，不载类）。
  S3-Lε-T  锥过 T₊⊔T₋：proj₂ ＝ 0（S± 已在 B 内被锥死）、new₁ ＝ 1、new₃ ＝ 2；ε ＝ −1；商 H₁ 2-挠 1。
  S3-Lε-O  锥过 {O₊}⊔{O₋}：proj 全 0、new₁ ＝ 1。
  探索（不入判）：E1 §1 配方 ∪_b σ_b(K) ＝ K（σ_b ∈ T_h ⟹ 不动点）· E2 ⑦′ 再作用于 ΣI（两侧 ＝ O± 闭星，交 ＝ I）
       ⟹ 预期 ≃ ΣI、H₂ 仍 7、不升维 · L_B / L_C 对照行的 S1 读数。
读数注：13 格全按预注册（F 臂按预期打出「唯 −I 自由」在 I 上不成立：自由循环子群 9 个，商 H₁ 无挠）。
  多数格由 MV／联接 Künneth／锥的推导预先钉死，有风险的格只有 S1-ΣI-b（Aut 96）与 S2-Lε-推（孪生像 1）。
  追加探索：E3 H₂(L_ε;𝔽₂) 的 T_h 不动子空间 1 维，即两色共同像 [O]；E4 S3 商相对 X/ε 只多一棵树（ΣI）／一个 3-球（K）
  ⟹ S3 的 ℤ/2 与 S1 的 ℤ/2 是同一位（两周期皆然），非独立复演。E1、E2：两种「再走一步」皆为不动点。
"""
import io
import itertools
from collections import Counter, deque

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "does_the_next_period_replay_the_three_signatures_results.txt"
_LOG = []
VERD = {}


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def verdict(name, ok, detail=""):
    VERD[name] = ok
    log(f"{name} —— {'PASS' if ok else 'FAIL'}  {detail}")


# ---------------- 顶点排序与复形 ----------------
def vkey(v):
    return (0, v) if isinstance(v, str) else (1,) + tuple(v)


def ssort(s):
    return tuple(sorted(s, key=vkey))


def closure(tops):
    S = set()
    for s in tops:
        s = ssort(s)
        for k in range(1, len(s) + 1):
            S.update(itertools.combinations(s, k))
    return S


class Cx:
    def __init__(self, S):
        self.S = set(S)
        self.cells = {d: sorted((c for c in self.S if len(c) == d + 1), key=lambda c: [vkey(v) for v in c])
                      for d in range(5)}
        self.idx = {d: {c: i for i, c in enumerate(self.cells[d])} for d in range(5)}

    def bd2(self, c):
        d = len(c) - 1
        return sum(1 << self.idx[d - 1][f] for f in itertools.combinations(c, d))

    def B(self, d):  # boundaries of (d+1)-cells as d-chains (bitmask)
        return [self.bd2(c) for c in self.cells.get(d + 1, [])]

    def chain(self, d, cells):
        v = 0
        for c in cells:
            v ^= 1 << self.idx[d][ssort(c)]
        return v

    def betti2(self):
        r = {d: rank2(self.B(d - 1)) if d >= 1 else 0 for d in range(6)}
        return tuple(len(self.cells[d]) - r[d] - r.get(d + 1, 0) for d in range(4))

    def betti_galois(self):
        import numpy as np
        import galois
        GF = galois.GF(2)
        out = []
        rk = {}
        for d in range(1, 5):
            rows, cols = len(self.cells[d - 1]), len(self.cells[d])
            if rows == 0 or cols == 0:
                rk[d] = 0
                continue
            M = np.zeros((rows, cols), dtype=int)
            for j, c in enumerate(self.cells[d]):
                for f in itertools.combinations(c, d):
                    M[self.idx[d - 1][f], j] = 1
            rk[d] = int(np.linalg.matrix_rank(GF(M)))
        for d in range(4):
            out.append(len(self.cells[d]) - rk.get(d, 0) * (d >= 1) - rk.get(d + 1, 0))
        return tuple(out)


def rank2(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return len(piv)


def null2(cols):
    piv, rel = {}, []
    for j, v0 in enumerate(cols):
        v, tag = v0, 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pt = piv[h]
                v ^= pv
                tag ^= pt
            else:
                piv[h] = (v, tag)
                break
        if not v:
            rel.append(tag)
    return rel


def cycles2(cx, d, cellset=None):
    """d-闭链空间基（𝔽₂），可限制在 cellset ⊂ cells[d]；返回 cx 的 d-链位掩码。"""
    cells = [c for c in cx.cells[d] if cellset is None or c in cellset]
    cols = [cx.bd2(c) for c in cells]
    out = []
    for tag in null2(cols):
        v = 0
        for j, c in enumerate(cells):
            if (tag >> j) & 1:
                v ^= 1 << cx.idx[d][c]
        out.append(v)
    return out


def img_dim(cx, d, vecs):
    Bd = cx.B(d)
    return rank2(Bd + list(vecs)) - rank2(Bd)


# ---------------- ℤ / ℚ ----------------
def oriented(s, f):
    im = [f[v] for v in s]
    srt = ssort(im)
    perm = [srt.index(x) for x in im]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return srt, (-1) ** inv


def quotient_H1_Z(S, grp):
    """grp：顶点置换 dict 的列表（含单位）。返回 (闸 Q 通过, 自由?, H₁ 自由秩, 挠列表)。"""
    from sympy import Matrix, ZZ
    from sympy.matrices.normalforms import smith_normal_form
    ok_Q, free = True, True
    rep_of, reps = {}, {}
    for s in sorted(S, key=lambda c: [vkey(v) for v in c]):
        if s in rep_of:
            continue
        for g in grp:
            t, sg = oriented(s, g)
            if t == s and any(g[v] != v for v in s):
                free = False
                if sg == -1 or any(g[v] != v for v in s):
                    ok_Q &= all(g[v] == v for v in s)
            if t not in rep_of:
                rep_of[t] = (s, sg)
        reps.setdefault(len(s) - 1, []).append(s)
    # 逐点不动的单形（如 Ω）不破坏商；非自由但逐点不动的仍可算
    idx = {n: {s: i for i, s in enumerate(reps.get(n, []))} for n in range(4)}

    def mat(n):
        R, C = len(reps.get(n - 1, [])), len(reps.get(n, []))
        M = Matrix.zeros(R, C)
        for j, s in enumerate(reps.get(n, [])):
            for i in range(len(s)):
                r, sg = rep_of[s[:i] + s[i + 1:]]
                M[idx[n - 1][r], j] += (-1) ** i * sg
        return M
    M1, M2 = mat(1), mat(2)
    r1 = M1.rank() if M1.shape[0] and M1.shape[1] else 0
    if M2.shape[1]:
        D = smith_normal_form(M2, domain=ZZ)
        diag = [abs(D[i, i]) for i in range(min(D.shape)) if D[i, i] != 0]
    else:
        diag = []
    z1 = len(reps.get(1, [])) - r1
    free_rank = z1 - len(diag)
    tors = [x for x in diag if x > 1]
    return ok_Q, free, free_rank, tors


def zchain1(path):
    """顶点路径 → 定向 1-链 dict{边: ±1}。"""
    ch = Counter()
    for a, b in zip(path, path[1:]):
        e = ssort((a, b))
        ch[e] += 1 if e == (a, b) else -1
    return ch


def eps_on_loop(cx, gamma, g):
    """ℚ（模大素数）上判 g·γ ＝ ±γ 于 H₁。返回 '+1' / '-1' / '?' 与 γ 是否非零。"""
    p = 1000003
    E = cx.cells[1]
    ei = cx.idx[1]
    rows = []
    for t in cx.cells[2]:
        a, b, c = t
        rows.append({ei[(b, c)]: 1, ei[(a, c)]: p - 1, ei[(a, b)]: 1})

    def vec(ch):
        return {ei[e]: v % p for e, v in ch.items() if v % p}

    def img(ch):
        out = Counter()
        for e, v in ch.items():
            t, sg = oriented(e, g)
            out[t] += sg * v
        return out
    gg = img(gamma)
    base = rank_mod(rows, p)
    nz = rank_mod(rows + [vec(gamma)], p) > base
    plus = Counter(gg)
    plus.subtract(gamma)
    minus = Counter(gg)
    minus.update(gamma)
    if rank_mod(rows + [vec(minus)], p) == base:
        return "-1", nz
    if rank_mod(rows + [vec(plus)], p) == base:
        return "+1", nz
    return "?", nz


def rank_mod(rows, p):
    piv, rank = {}, 0
    for r in rows:
        r = {c: v % p for c, v in r.items() if v % p}
        while r:
            c = max(r)
            if c in piv:
                pr = piv[c]
                f = r[c] * pow(pr[c], p - 2, p) % p
                for cc, vv in pr.items():
                    r[cc] = (r.get(cc, 0) - f * vv) % p
                    if r[cc] == 0:
                        del r[cc]
            else:
                piv[c] = r
                rank += 1
                break
    return rank


# ---------------- 群 ----------------
def cyclic_subgroups(G, compose, E):
    subs = {}
    for g in G:
        H, x = [E], g
        while x != E:
            H.append(x)
            x = compose(g, x)
        subs.setdefault(frozenset(H), g)
    return subs


def perm_compose(g, h):  # (g∘h)(v) = g(h(v))；置换以有序元组表示
    return tuple(g[h[i]] for i in range(len(h)))


def S1_reader(tag, S, Vlist, G, names=None, neg=None):
    """G：顶点置换元组列表（在 Vlist 下标上）。报自由循环子群与商 H₁。"""
    n = len(Vlist)
    E = tuple(range(n))
    subs = cyclic_subgroups(G, perm_compose, E)
    rows = Counter()
    free_orders, free_tors, free_is_neg = [], [], []
    for H, g in sorted(subs.items(), key=lambda kv: (len(kv[0]), kv[1])):
        if len(H) == 1:
            continue
        dicts = [{Vlist[i]: Vlist[h[i]] for i in range(n)} for h in H]
        fixed = sum(1 for s in S for d in dicts if any(d[v] != v for v in s) and ssort([d[v] for v in s]) == s)
        fixed += sum(1 for s in S for d in dicts if all(d[v] == v for v in s) and d != dicts[0] and len(s) >= 1
                     and any(d[v] != v for v in Vlist)) if False else 0
        # 自由 ⟺ 无非单位元整体保持任何单形（含逐点不动的顶点）
        fixed = sum(1 for s in S for d in dicts if any(d[v] != v for v in Vlist)
                    and ssort([d[v] for v in s]) == s)
        free = fixed == 0
        isneg = neg is not None and g == neg
        tors = ""
        if free:
            okQ, fr, frk, tl = quotient_H1_Z(S, dicts)
            tors = f"H₁ 自由秩 {frk} 挠 {tl}"
            free_orders.append(len(H))
            free_tors.append(tl)
            free_is_neg.append(isneg)
        rows[(len(H), "自由" if free else f"不动单形 {fixed}", tors, "−I" if isneg else "")] += 1
    log(f"[{tag}] |G| {len(G)} · 非平凡循环子群 {len(subs) - 1}")
    for k, c in sorted(rows.items(), key=str):
        log(f"   ×{c} 阶 {k[0]} · " + " · ".join(x for x in k[1:] if x))
    return free_orders, free_tors, free_is_neg


def stabilizers(tag, Vlist, G, is_rot, neg):
    n = len(Vlist)
    E = tuple(range(n))
    out = Counter()
    for i, v in enumerate(Vlist):
        st = [g for g in G if g[i] == i]
        out[(str(v) if isinstance(v, str) else f"r²={sum(x * x for x in v)}", len(st),
             sum(1 for g in st if g != E and is_rot(g)), neg in st)] += 1
    log(f"[{tag}] 顶点稳定子 (位类, |Stab|, 非单位转动数, ∋−I) → {dict(out)}")
    return out


# ---------------- S3 读数器 ----------------
def S3_reader(tag, X_S, A, B, epsdict):
    """X_S：复形单形集；A、B：被锥顶点集；epsdict：ε 顶点置换（Ω 不动）。"""
    X = Cx(X_S)
    Om = "Ω"
    YA = [s for s in X_S if set(s) <= A]
    YB = [s for s in X_S if set(s) <= B]
    Y = Cx(set(YA) | set(YB))
    L_S = set(X_S) | closure([ssort(s + (Om,)) for s in set(YA) | set(YB)])
    L = Cx(L_S)
    bX, bY, bL = X.betti2(), Y.betti2(), L.betti2()
    bLg = L.betti_galois()
    proj, new = {}, {}
    for k in range(3):
        hY = bY[k] - (1 if k == 0 else 0)
        if k == 0:
            pr = 0  # H̃₀(Y) → H̃₀(X)，X 连通 ⟹ 0
        else:
            ZY = cycles2(Y, k)
            vecs = [X.chain(k, [Y.cells[k][j] for j in range(len(Y.cells[k])) if (z >> j) & 1]) for z in ZY]
            pr = img_dim(X, k, vecs)
        proj[k] = pr
        new[k + 1] = hY - pr
    # 最短 A–B 路径
    adj = {}
    for e in X.cells[1]:
        adj.setdefault(e[0], set()).add(e[1])
        adj.setdefault(e[1], set()).add(e[0])
    direct = sum(1 for e in X.cells[1] if (e[0] in A and e[1] in B) or (e[0] in B and e[1] in A))
    mids = set()
    best = None
    for a in A:
        for b in B:
            for m in adj.get(a, ()):
                if b in adj.get(m, ()):
                    mids.add(m)
    best = 2 if mids else None
    # ℤ 上新圈与 ε
    a0 = sorted(A, key=vkey)[0]
    pathAB = None
    dq = deque([(a0, [a0])])
    seen = {a0}
    while dq:
        u, pth = dq.popleft()
        if u in B:
            pathAB = pth
            break
        for w in sorted(adj.get(u, ()), key=vkey):
            if w not in seen:
                seen.add(w)
                dq.append((w, pth + [w]))
    gamma = zchain1([Om] + pathAB + [Om])
    eps_full = dict(epsdict)
    eps_full[Om] = Om
    ev, nz = eps_on_loop(L, gamma, eps_full)
    # 商
    Vs = sorted({v for s in L_S for v in s}, key=vkey)
    grp = [{v: v for v in Vs}, eps_full]
    okQ, fr, frk, tl = quotient_H1_Z(L_S, grp)
    log(f"[{tag}] X Betti {bX} · Y Betti {bY} · L Betti {bL}（galois {bLg}）")
    log(f"   proj₀,₁,₂ {[proj[k] for k in range(3)]} · new₁,₂,₃ {[new[k] for k in (1, 2, 3)]} · "
        f"A–B 直连棱 {direct} · 长 2 中转点 {len(mids)} 个，位类 {sorted(Counter(cls_of(m) for m in mids).items())}")
    log(f"   新圈 γ 非零 {nz} · ε·γ ＝ {ev}γ · 商 L/ε：闸Q {okQ} · H₁ 自由秩 {frk} 挠 {tl}")
    return dict(proj=proj, new=new, direct=direct, mids=mids, eps=ev, nz=nz, frk=frk, tors=tl,
                galois_ok=bL == bLg)


def cls_of(v):
    if isinstance(v, str):
        return v
    r = sum(x * x for x in v)
    return "轴" if r == 1 else ("角" if r == 3 else f"r²{r}")


# ---------------- 主程序 ----------------
def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    loc_B, f8inv, FANO, lab = ns["loc_B"], ns["f8inv"], ns["FANO"], ns["lab"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    color, faces_of, side = {}, {}, {}
    for b in range(8):
        fs = set()
        for L, c in [(L, "F") for L in FANO] + [(L, "T") for L in TWIN]:
            f = ssort({loc_B(b, x)[1:] for x in L})
            if len(f) == 3:
                fs.add(f)
                color.setdefault(f, set()).add(c)
        faces_of[b] = fs
        d = loc_B(b, Z0)[1:]
        side[b] = 1 if d in AX else -1
    FK = set(color)
    assert len(FK) == 88 and all(len(c) == 1 for c in color.values())
    color = {f: next(iter(c)) for f, c in color.items()}
    Fp = set().union(*(faces_of[b] for b in range(8) if side[b] > 0))
    Fm = set().union(*(faces_of[b] for b in range(8) if side[b] < 0))
    SK = closure(FK)
    K = Cx(SK)
    VK = sorted({v for s in SK for v in s}, key=vkey)
    log(f"K：顶点 {len(VK)} · 面 {len(FK)} · Betti 𝔽₂ {K.betti2()} · galois {K.betti_galois()} · C₊/C₋ 面 {len(Fp)}/{len(Fm)}")

    # T_h：保 K 面集的带号坐标置换
    def act(g, v):
        perm, s = g
        return tuple(s[i] * v[perm[i]] for i in range(3))
    Th = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)
          if {ssort([act((p, s), v) for v in f]) for f in FK} == FK]
    assert len(Th) == 24
    NEG = ((0, 1, 2), (-1, -1, -1))

    def det(g):
        perm, s = g
        sgn = 1
        for i in range(3):
            for j in range(i + 1, 3):
                if perm[i] > perm[j]:
                    sgn = -sgn
        return sgn * s[0] * s[1] * s[2]

    # O± 作用：读 g 把 C₊ 送到哪
    swapO = {}
    for g in Th:
        im = {ssort([act(g, v) for v in f]) for f in Fp}
        if im == Fp:
            swapO[g] = False
        elif im == Fm:
            swapO[g] = True
        else:
            raise SystemExit("闸：g 不保 ε 劈分")
    log(f"闸 O±：T_h 中互换 C± 者 {sum(swapO.values())} · 与 det＝−1 一致 {all(swapO[g] == (det(g) < 0) for g in Th)}")

    def vperm(Vlist, g):
        pos = {v: i for i, v in enumerate(Vlist)}
        out = []
        for v in Vlist:
            if isinstance(v, str):
                if v in ("O+", "O-"):
                    w = {"O+": "O-", "O-": "O+"}[v] if swapO[g] else v
                else:
                    w = v
            else:
                w = act(g, v)
            out.append(pos[w])
        return tuple(out)

    def is_rot_factory(Vlist, Glist_pairs):
        m = {vperm(Vlist, g): det(g) for g in Th}
        return lambda p: m.get(p, 0) == 1

    # ======== 校准 C ========
    log("\n== 校准（K）==")
    GK = [vperm(VK, g) for g in Th]
    fo, ft, fn = S1_reader("S1·K", SK, VK, GK, neg=vperm(VK, NEG))
    t2 = [sum(1 for x in t if x % 2 == 0) for t in ft]
    stK = stabilizers("S1·K", VK, GK, is_rot_factory(VK, Th), vperm(VK, NEG))
    # S2 color
    def s2_color(cx, faceset_by_color, tag):
        Z = cycles2(cx, 2)
        res = {}
        for c in ("F", "T"):
            other = [f for f in cx.cells[2] if f in faceset_by_color and faceset_by_color[f] != c]
            mask = sum(1 << cx.idx[2][f] for f in other)
            res[c] = len(Z) - rank2([z & mask for z in Z])
        log(f"[{tag}] dim Z₂ {len(Z)} · 只孪生独立位 {res['T']} · 只 FANO 独立位 {res['F']}")
        return res
    cK = s2_color(K, color, "S2·K 颜色")
    verdict("C 校准", fo == [2] and t2 == [1] and cK["T"] == 3 and cK["F"] == 1,
            f"自由阶 {fo} · 2-挠 {t2} · 孪生 {cK['T']} · FANO {cK['F']}")

    def vertex_induced(cx, Vset):
        return Cx({s for s in cx.S if set(s) <= Vset})

    def induced_img(cx, Vset, d=2):
        sub = vertex_induced(cx, Vset)
        Z = cycles2(sub, d)
        vecs = [cx.chain(d, [sub.cells[d][j] for j in range(len(sub.cells[d])) if (z >> j) & 1]) for z in Z]
        return len(Z), img_dim(cx, d, vecs) if d < 3 else len(Z)

    AXV = {v for v in VK if cls_of(v) == "轴"}
    CRV = {v for v in VK if cls_of(v) == "角"}
    log(f"[S2·K 位类] 轴位诱导 (dim Z₂, H₂ 像) {induced_img(K, AXV)} · 角位诱导 {induced_img(K, CRV)}")

    # ======== N1 L_ε ========
    log("\n== N1：L_ε ＝ K ∪ O₊∗C₊ ∪ O₋∗C₋ ==")
    SLe = SK | closure([f + ("O+",) for f in Fp]) | closure([f + ("O-",) for f in Fm])
    Le = Cx(SLe)
    VLe = sorted({v for s in SLe for v in s}, key=vkey)
    log(f"L_ε：顶点 {len(VLe)} · Betti 𝔽₂ {Le.betti2()} · galois {Le.betti_galois()}")
    GLe = [vperm(VLe, g) for g in Th]
    assert all({ssort([VLe[p[VLe.index(v)]] for v in s]) for s in Le.cells[2]} == set(Le.cells[2]) for p in GLe)
    fo, ft, fn = S1_reader("S1·L_ε", SLe, VLe, GLe, neg=vperm(VLe, NEG))
    t2 = [sum(1 for x in t if x % 2 == 0) for t in ft]
    stLe = stabilizers("S1·L_ε", VLe, GLe, is_rot_factory(VLe, Th), vperm(VLe, NEG))
    o_ok = all(k[1] == 12 and not k[3] for k in stLe if k[0] in ("O+", "O-"))
    allrot = all(k[2] >= 1 and not k[3] for k in stLe)
    verdict("S1-Lε", fo == [2] and fn == [True] and t2 == [1] and o_ok and allrot,
            f"自由阶 {fo} · 2-挠 {t2} · O± Stab 12 且无 −I {o_ok} · 全顶点含转动无 −I {allrot}")

    # S2 推入
    def push(cx_from, cx_to, vecs, d=2):
        out = []
        for z in vecs:
            cells = [cx_from.cells[d][j] for j in range(len(cx_from.cells[d])) if (z >> j) & 1]
            out.append(cx_to.chain(d, cells))
        return out
    FsetF = {f for f in FK if color[f] == "F"}
    FsetT = {f for f in FK if color[f] == "T"}
    ZF = push(K, Le, cycles2(K, 2, FsetF))
    ZT = push(K, Le, cycles2(K, 2, FsetT))
    iF, iT, iFT = img_dim(Le, 2, ZF), img_dim(Le, 2, ZT), img_dim(Le, 2, ZF + ZT)
    verdict("S2-Lε-推", iF == 1 and iT == 1 and iF + iT - iFT == 1,
            f"FANO 纯闭链 {len(ZF)} → 像 {iF} · 孪生纯闭链 {len(ZT)} → 像 {iT} · 交 {iF + iT - iFT} · 和 {iFT} / H₂ 7")
    # 宽容版：旧面纯色 ＋ 任意锥面
    cone = {f for f in Le.cells[2] if "O+" in f or "O-" in f}
    for c, Fs in (("FANO", FsetF), ("孪生", FsetT)):
        Zc = cycles2(Le, 2, Fs | cone)
        log(f"   探索·宽容版 {c}（旧面纯色＋锥面）：闭链 {len(Zc)} 维 → H₂(L_ε) 像 {img_dim(Le, 2, Zc)}")
    Zcone = cycles2(Le, 2, cone)
    log(f"   探索·只锥面：闭链 {len(Zcone)} 维 → 像 {img_dim(Le, 2, Zcone)}")
    # 位类
    AXL = {v for v in VLe if cls_of(v) == "轴"}
    CRL = {v for v in VLe if cls_of(v) == "角"}
    a1 = induced_img(Le, AXL)
    a2 = induced_img(Le, CRL | {"O+", "O-"})
    a3 = induced_img(Le, CRL)
    a4 = induced_img(Le, AXL | {"O+", "O-"})
    verdict("S2-Lε-位", a1[1] == 1 and a2[1] == 0 and a3[1] == 0,
            f"(dim Z₂, H₂ 像)：轴 {a1} · 角∪O± {a2} · 角 {a3} · 探索 轴∪O± {a4}")

    # ======== N2 ΣI ========
    log("\n== N2：ΣI ＝ {O₊,O₋} ∗ I ==")
    Ie = sorted({e for e in K.cells[1] if all(cls_of(v) == "轴" for v in e)
                 and e in {ssort(x) for f in Fp for x in itertools.combinations(f, 2)}
                 and e in {ssort(x) for f in Fm for x in itertools.combinations(f, 2)}}, key=str)
    # 独立核：I ＝ C₊ ∩ C₋ 的单形
    Sp, Sm = closure(Fp), closure(Fm)
    SI = Sp & Sm
    log(f"I ＝ C₊ ∩ C₋：顶点 {sum(1 for s in SI if len(s) == 1)} · 棱 {sum(1 for s in SI if len(s) == 2)} · "
        f"面 {sum(1 for s in SI if len(s) == 3)} · 棱皆异轴 {all(sum(1 for x, y in zip(*e) if x * y != 0) == 0 for e in SI if len(e) == 2)}")
    SSig = SI | closure([s + (o,) for s in SI for o in ("O+", "O-")])
    Sig = Cx(SSig)
    VSig = sorted({v for s in SSig for v in s}, key=vkey)
    ISx = Cx(SI)
    log(f"ΣI：顶点 {len(VSig)} 棱 {len(Sig.cells[1])} 面 {len(Sig.cells[2])} · Betti {Sig.betti2()} · galois {Sig.betti_galois()} · I Betti {ISx.betti2()}")
    GSig = [vperm(VSig, g) for g in Th]
    fo, ft, fn = S1_reader("S1·ΣI（T_h）", SSig, VSig, GSig, neg=vperm(VSig, NEG))
    t2 = [sum(1 for x in t if x % 2 == 0) for t in ft]
    verdict("S1-ΣI-a", fo == [2] and fn == [True] and ft == [[2]],
            f"自由阶 {fo} · 挠 {ft}")
    stS = stabilizers("S1·ΣI", VSig, GSig, is_rot_factory(VSig, Th), vperm(VSig, NEG))
    okc = all(k[2] >= 1 and not k[3] for k in stS) and all(k[1] == 12 for k in stS if k[0] in ("O+", "O-")) \
        and all(k[1] == 4 for k in stS if k[0] == "r²=1")
    verdict("S1-ΣI-c", okc, str(dict(stS)))
    # Aut(ΣI)
    n = len(VSig)
    F2set = set(Sig.cells[2])
    Aut = [p for p in itertools.permutations(range(n))
           if {ssort([VSig[p[VSig.index(v)]] for v in f]) for f in F2set} == F2set]
    negS = vperm(VSig, NEG)
    fo2, ft2, fn2 = S1_reader("S1·ΣI（Aut）", SSig, VSig, Aut, neg=negS)
    verdict("S1-ΣI-b", len(Aut) == 96 and fo2 == [2] and fn2 == [True],
            f"|Aut| {len(Aut)} · 自由阶 {fo2} · 是 −I {fn2} · 挠 {ft2}")
    # 证伪臂 F：去掉打包点
    VI = sorted({v for s in SI for v in s}, key=vkey)
    GI = [vperm(VI, g) for g in Th]
    foI, ftI, fnI = S1_reader("F·I（去打包点，T_h）", SI, VI, GI, neg=vperm(VI, NEG))
    verdict("F 证伪臂（预期本格『唯 −I 自由』FAIL ⟹ 记 PASS 若自由子群 9 个）", len(foI) == 9,
            f"自由阶 {sorted(foI)} · 挠 {ftI}")

    # S2 ΣI
    AXS = {v for v in VSig if not isinstance(v, str)}
    b1 = induced_img(Sig, AXS)
    b2 = induced_img(Sig, {"O+", "O-"})
    H2S = Sig.betti2()[2]
    k_ok = H2S == (len({"O+", "O-"}) - 1) * ISx.betti2()[1]
    verdict("S2-ΣI", b1[1] == 0 and b2[1] == 0 and H2S == 7 and k_ok,
            f"轴诱导 {b1} · O± 诱导 {b2} · H₂ {H2S} ＝ H̃₀(S⁰)·H₁(I) ＝ 1·{ISx.betti2()[1]} {k_ok}")
    # ΣI 的面色：O±∗e，e 在 K 中被何色面含
    ecol = Counter()
    for e in [s for s in SI if len(s) == 2]:
        cs = frozenset(color[f] for f in FK if set(e) <= set(f))
        ecol[tuple(sorted(cs))] += 1
    log(f"   探索：I 的 12 棱在 K 中所属面色 → {dict(ecol)}")

    # ======== S3 ========
    log("\n== S3 ==")
    def epsd(Vs):
        return {v: (v if isinstance(v, str) and v not in ("O+", "O-") else
                    ({"O+": "O-", "O-": "O+"}[v] if isinstance(v, str) else tuple(-x for x in v))) for v in Vs}
    Tp = {v for v in CRV if v in AX}
    Tm = CRV - Tp
    r = S3_reader("S3·K（校准，锥过 T₊⊔T₋）", SK, Tp, Tm, epsd(VK))
    t2 = sum(1 for x in r["tors"] if x % 2 == 0)
    verdict("S3-K 校准", r["proj"][2] == 2 and r["new"][1] == 1 and r["direct"] == 0
            and {cls_of(m) for m in r["mids"]} == {"轴"} and r["eps"] == "-1" and t2 == 1 and r["galois_ok"],
            f"proj {r['proj']} new {r['new']} ε {r['eps']} 挠 {r['tors']}")
    r = S3_reader("S3·ΣI（锥过 {O₊}⊔{O₋}）", SSig, {"O+"}, {"O-"}, epsd(VSig))
    t2 = sum(1 for x in r["tors"] if x % 2 == 0)
    verdict("S3-ΣI", all(v == 0 for v in r["proj"].values()) and r["new"][1] == 1 and r["direct"] == 0
            and len(r["mids"]) == 6 and {cls_of(m) for m in r["mids"]} == {"轴"} and r["eps"] == "-1"
            and r["tors"] == [2] and r["frk"] == 0,
            f"proj {r['proj']} new {r['new']} ε {r['eps']} 商 H₁ 秩 {r['frk']} 挠 {r['tors']}")
    r = S3_reader("S3·L_ε（锥过 T₊⊔T₋）", SLe, Tp, Tm, epsd(VLe))
    t2 = sum(1 for x in r["tors"] if x % 2 == 0)
    verdict("S3-Lε-T", r["proj"][2] == 0 and r["new"][1] == 1 and r["new"][3] == 2 and r["eps"] == "-1" and t2 == 1,
            f"proj {r['proj']} new {r['new']} ε {r['eps']} 挠 {r['tors']}")
    r = S3_reader("S3·L_ε（锥过 {O₊}⊔{O₋}）", SLe, {"O+"}, {"O-"}, epsd(VLe))
    verdict("S3-Lε-O", all(v == 0 for v in r["proj"].values()) and r["new"][1] == 1,
            f"proj {r['proj']} new {r['new']} ε {r['eps']} 挠 {r['tors']}")

    # ======== 探索 ========
    log("\n== 探索（不入判）==")
    sig = [g for g in Th if g[0] == (0, 1, 2)]
    U = {ssort([act(g, v) for v in f]) for g in sig for f in FK}
    log(f"E1 §1 配方：σ_b（8 个坐标变号）⊂ T_h {len(sig) == 8} · ∪_b σ_b(K) ＝ K {U == FK}（面 {len(U)}）⟹ 配方在 K 上为不动点")
    # E2：⑦′ 作用于 ΣI：两侧 ＝ O± 闭星
    stp = {s for s in SSig if "O-" not in s and any(set(s) | {"O+"} == set(t) or set(s) <= set(t)
                                                    for t in SSig if "O+" in t)}
    stm = {s for s in SSig if "O+" not in s and any(set(s) <= set(t) for t in SSig if "O-" in t)}
    stp = {s for s in SSig if any(set(s) <= set(t) for t in SSig if "O+" in t)}
    inter = stp & stm
    S2nd = SSig | closure([s + ("P+",) for s in stp]) | closure([s + ("P-",) for s in stm])
    C2 = Cx(S2nd)
    log(f"E2 ⑦′ 于 ΣI：两侧闭星 ∩ ＝ {'I' if inter == SI else '非 I'} · 新复形 Betti {C2.betti2()}（ΣI {Sig.betti2()}）")
    # E3：H₂(L_ε;𝔽₂) 的 T_h 不动子空间，与 [O]（FANO／孪生两色共同之像）比
    BLe = Le.B(2)
    rB = rank2(BLe)
    basis = []
    for z in cycles2(Le, 2):
        if rank2(BLe + basis + [z]) > rB + len(basis):
            basis.append(z)
    assert len(basis) == 7

    def gimg(g, v):
        out = 0
        for j, c in enumerate(Le.cells[2]):
            if (v >> j) & 1:
                out ^= 1 << Le.idx[2][ssort([VLe[g[VLe.index(x)]] for x in c])]
        return out
    fixed = []
    for m in range(1, 1 << 7):
        x = 0
        for i in range(7):
            if (m >> i) & 1:
                x ^= basis[i]
        if all(rank2(BLe + [gimg(g, x) ^ x]) == rB for g in GLe):
            fixed.append(x)
    dfix = rank2(BLe + fixed) - rB
    O_in = rank2(BLe + fixed + ZF) - rB == dfix
    log(f"E3 H₂(L_ε;𝔽₂) 的 T_h 不动子空间维 {dfix} · 两色共同像 [O] 落在其中 {O_in}")
    # E4：S3 商的 ℤ/2 是否新位——L/ε 比 X/ε 多出的胞轨道
    for nm, XS, A_, B_ in (("K（L_B）", SK, Tp, Tm), ("ΣI", SSig, {"O+"}, {"O-"})):
        YS = {s for s in XS if set(s) <= A_ or set(s) <= B_}
        new = closure([ssort(s + ("Ω",)) for s in YS]) - set(XS)
        Vn = sorted({v for s in set(XS) | new for v in s}, key=vkey)
        ep = epsd(Vn)
        ep["Ω"] = "Ω"
        orb = {frozenset({s, ssort([ep[v] for v in s])}) for s in new}
        cnt = Counter(len(next(iter(o))) - 1 for o in orb)
        log(f"E4 {nm}：L/ε 相对 X/ε 新增胞轨道（按维）{dict(sorted(cnt.items()))} · χ 增量 "
            f"{sum((-1) ** d * c for d, c in cnt.items())}")
    # L_B / L_C 对照
    P = CRV
    SLB = SK | closure([f + ("O",) for f in FK if set(f) <= P])
    SLC = SK | closure([f + ("O",) for f in FK])
    for nm, SS in (("L_B", SLB), ("L_C", SLC)):
        Vs = sorted({v for s in SS for v in s}, key=vkey)
        Gs = [tuple(Vs.index(v if isinstance(v, str) else act(g, v)) for v in Vs) for g in Th]
        fo, ft, fn = S1_reader(f"对照 S1·{nm}（O 为全群不动点）", SS, Vs, Gs, neg=Gs[Th.index(NEG)])
        log(f"   {nm} Betti {Cx(SS).betti2()} · 自由循环子群阶 {fo}")

    tot = all(VERD.values())
    log(f"\n判定汇总：{ {k: ('PASS' if v else 'FAIL') for k, v in VERD.items()} }")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
