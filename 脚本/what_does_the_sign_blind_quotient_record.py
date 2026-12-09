"""
what_does_the_sign_blind_quotient_record.py

算什么：V 论点「奇闭合本周期写不下，须打包（加原点，+1）、下一周期读出」的可数版本。ε : x ↦ −x 作用于
        K（W³ 8 份之并）、L_B ＝ K ∪ O∗K[P]（O ＝ 原点为 ε 不动点，P ＝ 8 个体对角位）、L_C ＝ K ∪ O∗K。
        「本周期的记录」取 ε 商（± 认同 ＝ 符号盲观察者所见）。对 X ∈ {K, L_B, L_C}：
          (i) H_n(X; ℚ) 的 ε 本征分解 (d⁺, d⁻)（ε 在闭链上的迹，sympy 精确）；
          (ii) X/ε 的 ℚ、𝔽₂、𝔽₃ Betti（商链复形：胞的 ε 轨道，定向号由顶点置换给出）⟹ 2-挠、3-挠计数；
          (iii) ℤ/2（2-挠）住哪一度、由谁给出。

辖域：ε 在 K、L_B、L_C 上除 O 外无不动单形（脚本内闸：任何单形被 ε 整体保持即报，此时商链复形不算商空间同调）；
      ℚ 秩以模大素数 p ＝ 1000003 代（两素数 1000003 / 998244353 一致才采信）。全量。

预注册（运行前写）：
  G1 闸：除 O 外 ε 不整体保持任何单形。
  G2 转移闸：b_n(X/ε; ℚ) ＝ d⁺_n(X)，三个 X、各度全等。FAIL ⟹ 商链复形写错。
  G3 复现闸：L_B/ε 的 H₁ ＝ ℤ/2、H₂ 自由秩 13（`W³` 新点锥表 ⑤，原为 Sd(L_B)/ε；此处不细分，G1 过即应同）。
  E 探索（猜测，把握低，照报）：K/ε 的 H₁ 含 ℤ/2（Cartan–Leray：K 连通、H₁(K) ＝ 0、ε 自由 ⟹ H₁(K/ε) ≅ ℤ/2，文献机制）
     ——此 ℤ/2 由 v → −v 的路径给出，即体对角虚关系在商里为受挫圈；L_B 中 O 为不动点，该 ℤ/2 与新圈（ε ＝ −1）的像
     是否同一位，照报。
追加（K、L_B、L_C 读数出来后写，A、ε 两档运行前）：
  U 「一位律」：符号盲记录每档恰存一位 2-挠——X/ε 全部度的 2-挠个数之和 ＝ 1，对 X ∈ {L_A, L_ε}
     （L_A ＝ K ∪ O∗P 的 8 条半桥，O 不动；L_ε ＝ K ∪ O₊∗C₊ ∪ O₋∗C₋，ε 互换 O±，自由作用；C± 为核线号 ε 劈分）。
     FAIL 格：任一 ≠ 1。已见：K 1 · L_B 1 · L_C 0（锥全体为例外，非本格对象）。
读数注：G1–G3 PASS · U PASS（L_A、L_ε 各 1）。⚠ 五个对象全含 K，「恰一位」可能只是 K/ε 那一位（v → −v 受挫圈，
  Cartan–Leray）的延续 ⟹ 来源数 1，「每周期一位」未独立验证；须换不含 K 的载体（如 W² 单份配对合）。
  「一位」非定理白给：S¹ 半圈转动自由作用之商 H₁ ＝ ℤ，零挠。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "what_does_the_sign_blind_quotient_record_results.txt"
_LOG = []
O = ("O",)
PRIMES = (1000003, 998244353)


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def neg(v):
    return v if v == O else tuple(-c for c in v)


def key(v):
    return (0,) if v == O else (1,) + v


def closure(tops):
    S = set()
    for s in tops:
        for k in range(1, len(s) + 1):
            for f in itertools.combinations(sorted(s, key=key), k):
                S.add(f)
    return S


def rank_mod(rows, ncols, p):
    """rows: list of dict{col: int}. 高斯消元 mod p。"""
    rows = [{c: v % p for c, v in r.items() if v % p} for r in rows]
    rank = 0
    piv = {}
    for r in rows:
        r = dict(r)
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


def oriented_image(s, f):
    """单形 s（按 key 排序元组）在顶点映射 f 下：返回（排序后元组, 置换号）。"""
    im = [f(v) for v in s]
    srt = sorted(im, key=key)
    perm = [srt.index(x) for x in im]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return tuple(srt), (-1) ** inv


def quotient_betti(S, top=3):
    """ε 商链复形的 Betti（ℚ 两素数 · 𝔽₂ · 𝔽₃）。"""
    reps, rep_of = {}, {}
    for s in sorted(S, key=lambda t: [key(v) for v in t]):
        if s in rep_of:
            continue
        e, sg = oriented_image(s, neg)
        rep_of[s] = (s, 1)
        rep_of[e] = (s, sg)
        reps.setdefault(len(s) - 1, []).append(s)
    idx = {n: {s: i for i, s in enumerate(reps.get(n, []))} for n in range(top + 2)}
    mats = {}
    for n in range(1, top + 2):
        rows = []
        for s in reps.get(n, []):
            row = Counter()
            for i in range(len(s)):
                face = s[:i] + s[i + 1:]
                r, sg = rep_of[face]
                row[idx[n - 1][r]] += (-1) ** i * sg
            rows.append(dict(row))
        mats[n] = rows
    out = {}
    for name, p in (("Q", PRIMES[0]), ("Q'", PRIMES[1]), ("F2", 2), ("F3", 3)):
        rk = {n: rank_mod(mats[n], len(idx[n - 1]), p) for n in mats}
        out[name] = [len(idx[n]) - rk.get(n, 0) - rk.get(n + 1, 0) for n in range(top + 1)]
    return out


def eps_split(S, top=3):
    """H_n(X;ℚ) 的 ε 本征维数 (d⁺, d⁻)，经 ε 在 H_n 上的迹。"""
    from sympy import zeros, Matrix
    cells = {n: sorted([s for s in S if len(s) == n + 1], key=lambda t: [key(v) for v in t])
             for n in range(top + 2)}
    idx = {n: {s: i for i, s in enumerate(cells[n])} for n in cells}

    def D(n):
        M = zeros(len(cells[n - 1]), len(cells[n]))
        for j, s in enumerate(cells[n]):
            for i in range(len(s)):
                M[idx[n - 1][s[:i] + s[i + 1:]], j] += (-1) ** i
        return M

    def E(n):
        M = zeros(len(cells[n]), len(cells[n]))
        for j, s in enumerate(cells[n]):
            t, sg = oriented_image(s, neg)
            M[idx[n][t], j] = sg
        return M
    res = []
    for n in range(top + 1):
        if not cells[n]:
            res.append((0, 0))
            continue
        Z = D(n).nullspace() if n > 0 else [Matrix([1 if i == j else 0 for i in range(len(cells[0]))])
                                            for j in range(len(cells[0]))]
        Bc = D(n + 1).columnspace() if cells[n + 1] else []
        if not Z:
            res.append((0, 0))
            continue
        Zm = Matrix.hstack(*Z)
        reps, cur = [], (Matrix.hstack(*Bc) if Bc else zeros(len(cells[n]), 0))
        for z in Z:
            t = Matrix.hstack(cur, z)
            if t.rank() > cur.rank():
                reps.append(z)
                cur = t
        h = len(reps)
        if h == 0:
            res.append((0, 0))
            continue
        R = Matrix.hstack(*reps)
        Q = Matrix.hstack(R, *Bc) if Bc else R
        L = ((Q.T * Q).inv() * Q.T)[:h, :]
        tr = (L * E(n) * R).trace()
        res.append(((h + tr) // 2, (h - tr) // 2))
    return res


def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    loc_B, f8inv, FANO = ns["loc_B"], ns["f8inv"], ns["FANO"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    faces = set()
    for b in range(8):
        for L in FANO | TWIN:
            f = frozenset(loc_B(b, x)[1:] for x in L)
            if len(f) == 3:
                faces.add(f)
    K = closure(faces)
    V = {s[0] for s in K if len(s) == 1}
    P = {v for v in V if sum(c * c for c in v) == 3}
    KP = {s for s in K if set(s) <= P}
    LB = K | closure({tuple(s) + (O,) for s in KP})
    LC = K | closure({tuple(s) + (O,) for s in K})

    fixed = Counter()
    for name, X in (("K", K), ("L_B", LB), ("L_C", LC)):
        for s in X:
            if s != (O,) and oriented_image(s, neg)[0] == s:
                fixed[name] += 1
    G1 = not fixed
    log(f"G1 除 O 外 ε 不保持任何单形 —— {'PASS' if G1 else 'FAIL'} {dict(fixed)}")

    G2 = True
    rows = {}
    for name, X in (("K", K), ("L_B", LB), ("L_C", LC)):
        qb = quotient_betti(X)
        sp = eps_split(X)
        rows[name] = (qb, sp)
        same_p = qb["Q"] == qb["Q'"]
        tr_ok = [d[0] for d in sp] == qb["Q"]
        G2 &= same_p and tr_ok
        t2 = [qb["F2"][n] - qb["Q"][n] for n in range(4)]
        t3 = [qb["F3"][n] - qb["Q"][n] for n in range(4)]
        log(f"[{name}] H(X;ℚ) ε-分解 (d⁺,d⁻) {sp} · X/ε Betti ℚ {qb['Q']} · 𝔽₂ {qb['F2']} · 𝔽₃ {qb['F3']}"
            f" · 𝔽₂−ℚ {t2} · 𝔽₃−ℚ {t3}")
    log(f"G2 转移闸 b(X/ε;ℚ) ＝ d⁺（且两素数一致）—— {'PASS' if G2 else 'FAIL'}")
    qb = rows["L_B"][0]
    # 𝔽₂−ℚ 差 ＝ t_n ＋ t_{n−1}；H₀ 无挠
    t = [0] * 4
    for n in range(4):
        t[n] = (qb["F2"][n] - qb["Q"][n]) - (t[n - 1] if n else 0)
    G3 = qb["Q"][1] == 0 and t[1] == 1 and qb["Q"][2] == 13
    log(f"G3 复现 L_B/ε：H₁ 自由秩 {qb['Q'][1]}、2-挠个数 {t[1]}、H₂ 自由秩 {qb['Q'][2]} —— {'PASS' if G3 else 'FAIL'}")
    for name in ("K", "L_C"):
        q = rows[name][0]
        tt = [0] * 4
        for n in range(4):
            tt[n] = (q["F2"][n] - q["Q"][n]) - (tt[n - 1] if n else 0)
        log(f"探索 {name}/ε：各度 2-挠个数 {tt}")
    # ── U：A 档与 ε 档 ──
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    lab = ns["lab"]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    sgn = {}
    for b in range(8):
        d = loc_B(b, Z0)[1:]
        sgn[b] = 1 if d in AX else -1
    Cp = closure({frozenset(loc_B(b, x)[1:] for x in L) for b in range(8) if sgn[b] > 0
                  for L in FANO | TWIN if len({loc_B(b, x)[1:] for x in L}) == 3})
    Cm = closure({frozenset(loc_B(b, x)[1:] for x in L) for b in range(8) if sgn[b] < 0
                  for L in FANO | TWIN if len({loc_B(b, x)[1:] for x in L}) == 3})
    Op, Om = ("O+",), ("O-",)
    base_neg = neg

    def neg2(v):
        if v == Op:
            return Om
        if v == Om:
            return Op
        return base_neg(v)
    LA = K | {(O,)} | {tuple(sorted((p, O), key=key)) for p in P}

    def key2(v):
        return (0, v[0]) if isinstance(v[0], str) else (1,) + v
    U = True
    for name, X, f in (("L_A", LA, base_neg), ("L_ε", None, neg2)):
        if X is None:
            globals()["key"] = key2
            X = K | closure({tuple(s) + (Op,) for s in Cp}) | closure({tuple(s) + (Om,) for s in Cm})
            X = {tuple(sorted(s, key=key2)) for s in X}
        globals()["neg"] = f
        fx = sum(1 for s in X if len(s) > 1 and oriented_image(s, f)[0] == s)
        q = quotient_betti(X)
        sp = eps_split(X)
        tt = [0] * 4
        for n in range(4):
            tt[n] = (q["F2"][n] - q["Q"][n]) - (tt[n - 1] if n else 0)
        ok = sum(tt) == 1 and fx == 0 and [d[0] for d in sp] == q["Q"]
        U &= ok
        log(f"[{name}] 保持单形 {fx} · H(X;ℚ) (d⁺,d⁻) {sp} · X/ε ℚ {q['Q']} · 𝔽₂ {q['F2']} · 2-挠各度 {tt}"
            f" —— {'✓' if ok else '✗'}")
    globals()["neg"] = base_neg
    log(f"U 一位律（L_A、L_ε 的商各恰一位 2-挠）—— {'PASS' if U else 'FAIL'}")
    log(f"总判（闸）: {'PASS' if (G1 and G2 and G3) else 'FAIL'} · U : {'PASS' if U else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
