# -*- coding: utf-8 -*-
"""体缺陷（H₃ 类）在级联里跨不跨周期？——按步过滤的持续同调。

对象：三套级联构造，各开两种模式（3D 封顶：锥到四面体为止 · 4D 开放：锥连 4-单形）。
  cap  ：dim3_vs_dim4_capacity 的构造（Step 0 cube+center；1–3 锥到除 v₈ 外全部；4 K-close；5–7 同 1–3；8 K-close）
  sym  ：task2_3_calc 的对称化 25V（锥集照抄；Step 4 末加 12 张 cube 面；Step 8 v₁₆/v₂₆ K-close）
  task1：task1_cycles 的非对称化（锥集照抄，无 cube 面；Step 8 v₁₆ K-close）
过滤：单形按「加入时的步号」分层（0..8），层内按维数、再按加入次序。
读数：每个维数的 bar [birth, death)，长度 ＝ death − birth（步）；周期 P0 ＝ 步 0 · P1 ＝ 1–4 · P2 ＝ 5–8。
  按 Edelsbrunner–Harer（文献值）：过滤复形谱序列的 d_r 与长度 r 的 bar 一一对应（层为步时 r 计步）。
预注册（读法「体缺陷本周期不可见、跨周期才被运算」）：
  支持 ⟺ 4D 开放模式下存在 H₃ bar 的死亡周期晚于出生周期；
  证伪 ⟺ 4D 开放模式下全部 H₃ bar 在出生周期内死亡（或根本不出生）。
  3D 封顶模式无 ∂₄，H₃ 只生不死，按构造如此，不作证据。
校准：由 bar 复原的每步 Betti ＝ 独立按秩算的每步 Betti（两臂）；cap 模型须复现 dim3_vs_dim4_capacity_results 的 β₃（3D 12/44/105/205/355/579 · 4D 全 0）。
证伪臂：空心四面体边界在步 0、补体心锥在步 2 ⟹ 必须出现一条 H₂ bar [0,2)。
一次性测量件。
"""
import os
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s)
    out.append(s)


class Filt:
    def __init__(self, pent):
        self.pent = pent
        self.simp = {}       # frozenset -> (step, order)
        self.step = 0

    def add(self, *vs):
        k = frozenset(vs)
        if k not in self.simp:
            self.simp[k] = (self.step, len(self.simp))

    def has(self, *vs):
        return frozenset(vs) in self.simp

    def verts(self):
        return sorted(next(iter(s)) for s in self.simp if len(s) == 1)

    def cone(self, v, S):
        S = sorted(S)
        self.add(v)
        for s in S:
            self.add(v, s)
        for a, b in combinations(S, 2):
            if self.has(a, b):
                self.add(v, a, b)
        for a, b, c in combinations(S, 3):
            if self.has(a, b, c):
                self.add(v, a, b, c)
        if self.pent:
            for q in combinations(S, 4):
                if self.has(*q):
                    self.add(v, *q)

    def face(self, *vs):
        for k in range(1, len(vs) + 1):
            for c in combinations(vs, k):
                self.add(*c)


def base9(F):
    for i in range(9):
        F.add(i)
    ce = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    for a, b in ce:
        F.add(a, b)
    for i in range(8):
        F.add(8, i)
    for a, b in ce:
        F.add(a, b, 8)


CUBE_FACES = [(0, 1, 3), (0, 2, 3), (4, 5, 7), (4, 6, 7), (0, 2, 6), (0, 4, 6),
              (1, 3, 7), (1, 5, 7), (2, 3, 7), (2, 6, 7), (0, 1, 5), (0, 4, 5)]


def model_cap(pent):
    F = Filt(pent)
    base9(F)
    for st, v in ((1, 9), (2, 10), (3, 11)):
        F.step = st
        F.cone(v, [x for x in F.verts() if x != 8])
    F.step = 4
    F.cone(12, F.verts())
    for st, v in ((5, 13), (6, 14), (7, 15)):
        F.step = st
        F.cone(v, [x for x in F.verts() if x != 8])
    F.step = 8
    F.cone(16, F.verts())
    return F


SYM = [(1, [(9, {3, 5, 6}), (19, {4, 2, 1})]),
       (2, [(10, {1, 2, 4, 9}), (20, {6, 5, 3, 19})]),
       (3, [(11, {0, 3, 5, 6}), (21, {7, 4, 2, 1})]),
       (4, [(12, {0, 1, 2, 3, 4, 5, 6, 9, 10, 11}), (22, {7, 6, 5, 4, 3, 2, 1, 19, 20, 21})]),
       (5, [(13, {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11}), (23, {0, 1, 2, 3, 4, 5, 6, 7, 19, 20, 21})]),
       (6, [(14, {0, 1, 2, 4, 5, 6, 9, 10, 11}), (24, {1, 2, 3, 5, 6, 7, 19, 20, 21})]),
       (7, [(15, {0, 1, 2, 3, 4, 5, 6, 7, 9, 11}), (25, {0, 1, 2, 3, 4, 5, 6, 7, 19, 21})])]


def model_sym(pent):
    F = Filt(pent)
    base9(F)
    for st, cones in SYM:
        F.step = st
        for v, S in cones:
            F.cone(v, S)
        if st == 4:
            for f in CUBE_FACES:
                F.face(*f)
    F.step = 8
    ex = F.verts()
    F.cone(16, ex)
    F.cone(26, ex)
    return F


def model_task1(pent):
    F = Filt(pent)
    base9(F)
    for st, cones in SYM:
        F.step = st
        for v, S in cones[:1]:
            F.cone(v, S)
    F.step = 8
    F.cone(16, F.verts())
    return F


def ordered(F):
    return sorted(F.simp, key=lambda s: (F.simp[s][0], len(s), F.simp[s][1]))


def persistence(F, p):
    """标准列约化，系数 𝔽_p。返回 [(dim, birth_step, death_step or None)]。"""
    order = ordered(F)
    idx = {s: i for i, s in enumerate(order)}
    stepof = [F.simp[s][0] for s in order]
    cols = []
    for s in order:
        vs = sorted(s)
        c = {}
        if len(vs) > 1:
            for i in range(len(vs)):
                fc = frozenset(vs[:i] + vs[i + 1:])
                c[idx[fc]] = (-1) ** i % p
        cols.append(c)
    low_of = {}
    pairs = {}
    for j, c in enumerate(cols):
        while c:
            l = max(c)
            if l not in low_of:
                break
            k = low_of[l]
            ck = cols[k]
            f = c[l] * pow(ck[l], p - 2, p) % p
            for r, v in ck.items():
                nv = (c.get(r, 0) - f * v) % p
                if nv:
                    c[r] = nv
                else:
                    c.pop(r, None)
        cols[j] = c
        if c:
            l = max(c)
            low_of[l] = j
            pairs[l] = j
    bars = []
    killers = set(pairs.values())
    for i, s in enumerate(order):
        if i in killers:
            continue
        d = pairs.get(i)
        bars.append((len(s) - 1, stepof[i], stepof[d] if d is not None else None))
    return bars


def rank_mod(rows, p):
    rows = [dict(r) for r in rows if r]
    rank = 0
    piv = {}
    for r in rows:
        while r:
            l = max(r)
            if l not in piv:
                piv[l] = r
                rank += 1
                break
            q = piv[l]
            f = r[l] * pow(q[l], p - 2, p) % p
            for k, v in q.items():
                nv = (r.get(k, 0) - f * v) % p
                if nv:
                    r[k] = nv
                else:
                    r.pop(k, None)
    return rank


def betti_by_rank(F, step, p):
    S = [s for s in F.simp if F.simp[s][0] <= step]
    by = {}
    for s in S:
        by.setdefault(len(s) - 1, []).append(s)
    idx = {d: {s: i for i, s in enumerate(L)} for d, L in by.items()}
    rk = {}
    for d in by:
        if d == 0:
            rk[0] = 0
            continue
        rows = []
        for s in by[d]:
            vs = sorted(s)
            rows.append({idx[d - 1][frozenset(vs[:i] + vs[i + 1:])]: (-1) ** i % p for i in range(len(vs))})
        rk[d] = rank_mod(rows, p)
    top = max(by)
    return tuple(len(by.get(d, [])) - rk.get(d, 0) - rk.get(d + 1, 0) for d in range(0, 4))


def betti_from_bars(bars, step):
    b = [0, 0, 0, 0]
    for d, s, t in bars:
        if d <= 3 and s <= step and (t is None or t > step):
            b[d] += 1
    return tuple(b)


def period(st):
    return 0 if st == 0 else (1 if st <= 4 else 2)


def main():
    # 证伪臂：空心四面体边界（步 0）＋ 体心锥（步 2）⟹ H₂ bar [0,2)
    T = Filt(False)
    T.face(0, 1, 2)
    T.face(0, 1, 3)
    T.face(0, 2, 3)
    T.face(1, 2, 3)
    T.step = 2
    T.cone(4, [0, 1, 2, 3])
    tb = [b for b in persistence(T, 2) if b[0] == 2]
    ok = (2, 0, 2) in tb
    say(f"证伪臂 空心四面体＋步2补锥: H₂ bars {tb} ⟹ {'含 [0,2) ✓' if ok else '缺 ✗'}")
    assert ok

    for name, mk in (("cap", model_cap), ("sym", model_sym), ("task1", model_task1)):
        for pent in (False, True):
            F = mk(pent)
            mode = "4D 开放" if pent else "3D 封顶"
            say(f"\n==== {name} · {mode} · 单形 {len(F.simp)} ====")
            for p in (2, 3):
                bars = persistence(F, p)
                calib = all(betti_from_bars(bars, st) == betti_by_rank(F, st, p) for st in range(9))
                seq = [betti_from_bars(bars, st) for st in range(9)]
                say(f"  𝔽{p}: 每步 β（bar 复原，与秩法逐步{'一致' if calib else '不一致 ✗'}）: " + " ".join(str(x) for x in seq))
                assert calib
                for d in (1, 2, 3):
                    fin = [(s, t) for dd, s, t in bars if dd == d and t is not None and t > s]
                    zero = sum(1 for dd, s, t in bars if dd == d and t is not None and t == s)
                    inf = [s for dd, s, t in bars if dd == d and t is None]
                    cross = [(s, t) for s, t in fin if period(t) > period(s)]
                    hist = {}
                    for s, t in fin:
                        hist[(s, t)] = hist.get((s, t), 0) + 1
                    say(f"    H{d}: 零长 {zero} · 有限正长 {len(fin)} {dict(sorted(hist.items()))} · 跨周期 {len(cross)} · 不死 {len(inf)}"
                        + (f" {dict(sorted({s: inf.count(s) for s in set(inf)}.items()))}" if inf else ""))

    # sym 两种模式 · 每步 C⁺/C⁻ 分解（𝔽₃，π± ＝ (1 ± g)/2，g ＝ task2_3_calc.g_map）
    def g(v):
        return v ^ 7 if v < 8 else (8 if v == 8 else (v + 10 if v <= 16 else v - 10))

    def sgn(seq):
        s = 1
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[i] > seq[j]:
                    s = -s
        return s

    def split(F, step, d):
        """β_d(C⁺), β_d(C⁻) ＝ rank P±_d − rank(∂_d P±_d) − rank(∂_{d+1} P±_{d+1})，𝔽₃。"""
        p = 3
        S = {k: sorted(tuple(sorted(s)) for s in F.simp if F.simp[s][0] <= step and len(s) == k + 1) for k in (d - 1, d, d + 1)}
        I = {k: {s: i for i, s in enumerate(S[k])} for k in S}

        def proj_rows(k, sign):
            rows = []
            for s in S[k]:
                img = tuple(g(v) for v in s)
                t = tuple(sorted(img))
                r = {I[k][s]: 2 % p}
                r[I[k][t]] = (r.get(I[k][t], 0) + sign * sgn(img) * 2) % p
                rows.append({a: b for a, b in r.items() if b})
            return rows  # 第 i 行 ＝ P± 作用于第 i 个基单形的像（½ ＝ 2）

        def bd(chain, k):
            out_ = {}
            for i, c in chain.items():
                s = S[k][i]
                for j in range(len(s)):
                    fc = I[k - 1][s[:j] + s[j + 1:]]
                    out_[fc] = (out_.get(fc, 0) + c * (-1) ** j) % p
            return {a: b for a, b in out_.items() if b}

        res = []
        for sign in (1, -1):
            Pd = proj_rows(d, sign)
            Pu = proj_rows(d + 1, sign) if S[d + 1] else []
            r = rank_mod(Pd, p) - rank_mod([bd(x, d) for x in Pd], p) - (rank_mod([bd(x, d + 1) for x in Pu], p) if Pu else 0)
            res.append(r)
        return tuple(res)

    for pent in (False, True):
        F = model_sym(pent)
        mode = "4D 开放" if pent else "3D 封顶"
        say(f"\n==== sym · {mode} · C⁺/C⁻（𝔽₃）====")
        for st in (4, 7, 8):
            say(f"  Step {st}: β₂ {split(F, st, 2)} · β₃ {split(F, st, 3)}")

    with open(os.path.join(HERE, "do_volume_defects_cross_periods_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
