"""does_the_twist_move_the_origin_class — 加一个扭转 S⁰（交换 σ）后，开塔的扇区移到哪。

对象：G ＝ (ℤ/2)² ⋊ ⟨σ⟩，σ(a,b) ＝ (b,a)（≅ D₈）。H×H 加交换 ＝「本周期 A 做原点、下周期 B」（v570）的最小载体；
      含 σ 的元 ＝ 绕一圈施 σ 的扭转扇区（A ⋊ ℤ/2 的 σ-扇区即 σ-扭转 Hochschild，文献机制）。
      F_2[G] 的 (b,B) 双复形，非交换 ⟹ 扇区按「全部槽乘积」的共轭类分（b、B 只把乘积变为共轭）。
      上游：`do_pairs_interfere_on_the_cyclic_axis.py`（交换情形：塔恰在 2G）。

预注册（跑前写定）：
  机制推广（参数记忆）：类 [x] 开塔 ⟺ x 在 H_1(C(x); F_2) ＝ C(x)^{ab}/2 中为 0。
  预测：开塔（S 满射、B＝0）恰为 {e}、{(1,1)}（对角 ＝ im(1+σ)）；{(1,0),(0,1)} 与两个含 σ 的类 S ≡ 0。
     含 σ 的类无塔的理由：C(x) → ⟨σ⟩ 把 x 送到生成元 ⟹ [x] ≠ 0。
  对照：无 σ 时 (ℤ/2)² 的塔只在 {00}（上游实测）⟹ 加 σ 把原点类从 {00} 扩到 {00, 11}。
  闸① d² ＝ 0、代表元为闭链、S 代表元为闭链（同上游）。
  闸② HH 每类 ＝ dim H_n(C(x); F_2)：C(e)＝C(11)＝D₈ → n+1；C(10)＝(ℤ/2)² → n+1；C(σ)≅(ℤ/2)² → n+1；C(10σ)≅ℤ/4 → 1（文献：H_*(D₈;F_2) 每度 n+1）。
  FAIL 格 ⟺ 开塔的类不恰为 {e, (1,1)}，或含 σ 的类出现 S ≠ 0。
  辖域：n ≤ 4。
"""

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402

N = 4


class D8:
    def __init__(self):
        self.elems = [(a, b, s) for s in (0, 1) for a in (0, 1) for b in (0, 1)]
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = 8

        def mul(x, y):
            a, b, s = x
            c, e, t = y
            if s:
                c, e = e, c
            return ((a + c) % 2, (b + e) % 2, (s + t) % 2)
        self.mul = [[self.idx[mul(x, y)] for y in self.elems] for x in self.elems]
        self.inv = [next(j for j in range(8) if self.mul[i][j] == 0) for i in range(8)]
        assert self.elems[0] == (0, 0, 0)

    def label(self, i):
        a, b, s = self.elems[i]
        return f"{a}{b}" + ("σ" if s else "")

    def classes(self):
        seen, out = set(), []
        for x in range(8):
            if x in seen:
                continue
            K = sorted({self.mul[self.mul[g][x]][self.inv[g]] for g in range(8)})
            seen |= set(K)
            out.append(K)
        return out


def basis_C(G, n, K):
    import itertools
    out = []
    for k in K:
        for tail in itertools.product(range(1, G.d), repeat=n):
            p = 0
            for a in tail:
                p = G.mul[p][a]
            out.append((G.mul[k][G.inv[p]],) + tail)
    return out


def b_terms(G, t):
    n = len(t) - 1
    out = []
    for i in range(n):
        m = G.mul[t[i]][t[i + 1]]
        if i >= 1 and m == 0:
            continue
        out.append(t[:i] + (m,) + t[i + 2:])
    if n >= 1:
        out.append((G.mul[t[n]][t[0]],) + t[1:n])
    return out


class Sector(M.Sector):
    """复用上游 Sector 的 Tot 结构，只换基与 b（非交换）。"""

    def __init__(self, G, K, N):
        self.G, self.w, self.N = G, K, N
        self.bases = {c: basis_C(G, c, K) for c in range(N + 2)}
        self.cidx = {c: {t: i for i, t in enumerate(self.bases[c])} for c in self.bases}
        self.cdim = {c: len(self.bases[c]) for c in self.bases}
        self.tot_off, self.tot_dim = {}, {}
        for n in range(N + 2):
            off, o = {}, 0
            for c in range(n, -1, -2):
                off[c] = o
                o += self.cdim[c]
            self.tot_off[n], self.tot_dim[n] = off, o
        self._dimg = {}

    def d_image(self, n, c, t):
        acc = defaultdict(int)
        if c >= 1:
            for s in b_terms(self.G, t):
                acc[(c - 1, s)] ^= 1
        if c + 1 <= n - 1:
            for s in M.B_terms(t):
                acc[(c + 1, s)] ^= 1
        r = 0
        off = self.tot_off[n - 1]
        for (cc, s), v in acc.items():
            if v:
                r |= 1 << (off[cc] + self.cidx[cc][s])
        return r


def hh(S):
    G, N = S.G, S.N
    rank = {0: 0}
    for n in range(1, N + 2):
        piv = {}
        for t in S.bases[n]:
            acc = defaultdict(int)
            for s in b_terms(G, t):
                acc[s] ^= 1
            r = 0
            for s, v in acc.items():
                if v:
                    r |= 1 << S.cidx[n - 1][s]
            M.echelon_add(piv, r)
        rank[n] = len(piv)
    return [S.cdim[n] - rank[n] - rank[n + 1] for n in range(N + 1)]


def main():
    G = D8()
    cls = G.classes()
    want_hh = {"00": lambda n: 1, "11": lambda n: n + 1}
    pred_tower = {"00", "11"}
    print(f"D₈ ＝ (ℤ/2)²⋊σ   共轭类 {[[G.label(x) for x in K] for K in cls]}   N = {N}")
    towers, g2, twisted_ok = set(), True, True
    for K in cls:
        S = Sector(G, K, N)
        reps, rk = M.hc_sector(S)
        M.gate1(S, reps)
        h = hh(S)
        hc = [rk[n][0] for n in range(N + 1)]
        sr = [rk[n].get(1) for n in range(N + 1)]
        lab = G.label(K[0])
        x = G.elems[K[0]]
        if x[2] == 1:
            exp_h = [1] * (N + 1) if G.mul[K[0]][K[0]] != 0 else [n + 1 for n in range(N + 1)]
        else:
            exp_h = [n + 1 for n in range(N + 1)]
        ok_h = h == exp_h
        g2 &= ok_h
        live = any((s or 0) > 0 for s in sr[2:])
        surj = all(sr[n] == hc[n - 2] for n in range(2, N + 1))
        if live:
            towers.add(lab)
        if x[2] == 1 and live:
            twisted_ok = False
        print(f"  类 {{{', '.join(G.label(y) for y in K)}}}  {'扭转' if x[2] else '未扭'}")
        print(f"     HH {h}  预期 {exp_h} {'✓' if ok_h else '✗'}")
        print(f"     HC {hc}   rank S {['—' if v is None else v for v in sr]}   "
              f"{'开塔（S 满射）' if live and surj else ('S≠0 但不满射' if live else 'S≡0')}")
    print(f"\n闸① PASS（断言）· 闸② HH ＝ H_*(C(x))：{'PASS' if g2 else 'FAIL'}")
    hit = towers == pred_tower and twisted_ok
    print(f"开塔的类：{sorted(towers)}   预测 {sorted(pred_tower)}   扭转类无塔：{twisted_ok}")
    print(f"判定：{'PASS —— σ 把原点类从 {00} 扩到对角 {00,11}' if hit else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
