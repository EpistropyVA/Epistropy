"""do_pairs_interfere_on_the_cyclic_axis — 循环轴成对读数：对号之间有没有干涉 · 进位进不进循环轴 · 原点扇区。

对象：k[G]，k = F_2，G 有限交换 2-群（ℤ/2^a 的积）。(b,B) 双复形，全复形 Tot_n = ⊕_{i≥0} C_{n-2i}。
      C_n = A ⊗ Abar^{⊗n}（规范化），群元编号 0 = 单位元。char 2 ⟹ 无符号。
      上游：`cyclic_axis_in_char2_bB_bicomplex.py`（同一复形，未按权重分块，无 S 映射）。

三件事（相互信息独立，但整体有干涉）：
  Q1 对号间干涉 —— S: HC_n → HC_{n-2}（丢掉 Tot 最高列，降 2 度）的秩与条形码。
     「第几对」＝ S 的幂次位置，「对内」＝ 奇偶。S 不跨奇偶；跨奇偶的 I∘B 在长正合列里
     相邻两箭头相接恒 0 ⟹ **HC 上奇偶两半结构性独立，只经 HH 通信**（推理，非读数，不设闸）。
     干涉 ＝ 串长 ≥2（ℤ/4 型：上层被乘到下层）；无干涉 ＝ 串长全 1（𝔽₂⊕𝔽₂ 型）。
  Q2 进位 —— 编号侧 vs 地址侧：ℤ/4 vs (ℤ/2)²；ℤ/8 vs ℤ/4×ℤ/2 vs (ℤ/2)³
     （`谱序列 ⟦锚:地址是编号的相伴分次⟧`：地址 ＝ 编号的相伴分次，扩张类 ＝ 进位）。
  Q3 原点扇区 —— b、B 保持全部槽的乘积 w ∈ G ⟹ 复形按 w 裂成 |G| 块；w = 0（单位元）＝ 原点扇区。

预注册（写在跑之前，读数不得改动本段）：
  闸① d² = 0 在 Tot 基上直验（n ≤ 4）；每个 HC 代表元 z：d z = 0 且 d(S z) = 0。
  闸② HH 每扇区 ＝ dim H_n(G; F_2) ＝ C(n+r-1, r-1)（r ＝ 循环因子数；G 交换 ⟹ HH(kG)_w ≅ H_*(G;k)，
      文献机制，非本脚本产出）。不符即报，不调参。
  闸③ 回归：ℤ/2 总 HC_n ＝ ⌈n/2⌉ + 2[n 偶]；(ℤ/2)² 总 HC_{2m-1} ＝ m(m+4)、HC_{2m} ＝ (m+1)(m+4)
      （v569 两臂已算，`谱序列 ⟦锚:循环轴读对数⟧`）。不符 ⟹ 分块或 Tot 实现错。
  FAIL 格：
  Q1 FAIL（无对号干涉）⟺ 某群上 n ≥ 2 的全部 rank S ＝ 0。
  Q2 FAIL（进位不进循环轴，超出 HH 已知差别之外）⟺ 同阶的编号侧与地址侧
      「每扇区 HC 减 HH 后的 S 条形码」逐项相同。⚠ HH 本身必不同（ℤ/4 每度 1、(ℤ/2)² 每度 n+1，文献）。
      ⚠ 注（跑后）：此判据设计错 —— 同阶的编号侧与地址侧秩 r 必不同，「不同」由秩带出，测不到进位。
        改测 Q2′：同秩 r 的各群（ℤ/2·ℤ/4·ℤ/8；ℤ/2²·ℤ/4×ℤ/2），原点类读数与非原点类读数各自逐度相同
        ⟹ 进位只经「原点类扇区数 |2G| ＝ |G|/2^r」进循环轴。原 Q2 读数照留在结果文件里不删。
  Q3 FAIL（原点扇区不特殊）⟺ w = 0 扇区的 (HC, rank S) 序列与某个 w ≠ 0 扇区逐度相同。

  P4（追加预注册，生成于阶 2、4 的读数，验于阶 8 —— 阶 2、4 不算它的证据）：
      S ≠ 0 的扇区恰为 w ∈ 2G（倍元），且这些扇区与原点扇区逐度同读；其余扇区 S ≡ 0。
      预测：ℤ/8 → {0,2,4,6} · ℤ/4×ℤ/2 → {00,20} · (ℤ/2)³ → {000}。FAIL ⟺ 集合不等或 2G 内读数不一。

读数是全量精确算术（F_2 位图消元），度数受规模限制：dim C_n^w ＝ (d-1)^n。
"""

import argparse
import itertools
import math
import sys
import time
from collections import defaultdict

GROUPS = {
    "Z2": (1,), "Z4": (2,), "Z2xZ2": (1, 1),
    "Z8": (3,), "Z4xZ2": (2, 1), "Z2^3": (1, 1, 1),
}
DEFAULT_MAXDEG = {2: 30, 4: 7, 8: 4}


class Group:
    def __init__(self, exps):
        self.exps = exps
        self.mods = [2 ** e for e in exps]
        self.elems = list(itertools.product(*[range(m) for m in self.mods]))
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = len(self.elems)
        self.r = len(exps)
        self.mul = [[self.idx[tuple((a + b) % m for a, b, m in zip(x, y, self.mods))]
                     for y in self.elems] for x in self.elems]
        self.inv = [self.idx[tuple((-a) % m for a, m in zip(x, self.mods))]
                    for x in self.elems]

    def label(self, i):
        return "".join(str(c) for c in self.elems[i])


def basis_C(G, n, w):
    """C_n^w：(a_0, a_1..a_n)，a_i ≠ 0（i ≥ 1），全部乘积 ＝ w ⟹ a_0 由其余定死。"""
    out = []
    for tail in itertools.product(range(1, G.d), repeat=n):
        p = 0
        for a in tail:
            p = G.mul[p][a]
        out.append((G.mul[w][G.inv[p]],) + tail)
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


def B_terms(t):
    n = len(t) - 1
    out = []
    for i in range(n + 1):
        rot = t[i:] + t[:i]
        if any(x == 0 for x in rot):
            continue
        out.append((0,) + rot)
    return out


class Sector:
    """固定 G 与权重 w，建 Tot_0..Tot_{N+1}。位序：Tot_n 的最高列 C_n 在低位 ⟹ S ＝ 右移 dim C_n。"""

    def __init__(self, G, w, N):
        self.G, self.w, self.N = G, w, N
        self.bases = {c: basis_C(G, c, w) for c in range(N + 2)}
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
        """Tot_n 中列 c 的基元 t 在 Tot_{n-1} 里的像（位图）。"""
        acc = defaultdict(int)
        if c >= 1:
            for s in b_terms(self.G, t):
                acc[(c - 1, s)] ^= 1
        if c + 1 <= n - 1:
            for s in B_terms(t):
                acc[(c + 1, s)] ^= 1
        r = 0
        off = self.tot_off[n - 1]
        for (cc, s), v in acc.items():
            if v:
                r |= 1 << (off[cc] + self.cidx[cc][s])
        return r

    def d_rows(self, n):
        if n not in self._dimg:
            rows = [0] * self.tot_dim[n]
            if n >= 1:
                for c in range(n, -1, -2):
                    o = self.tot_off[n][c]
                    for j, t in enumerate(self.bases[c]):
                        rows[o + j] = self.d_image(n, c, t)
            self._dimg[n] = rows
        return self._dimg[n]

    def apply_d(self, n, vec):
        rows = self.d_rows(n)
        r = 0
        while vec:
            low = vec & -vec
            r ^= rows[low.bit_length() - 1]
            vec ^= low
        return r

    def s_shift(self, n, j):
        return sum(self.cdim[n - 2 * i] for i in range(j))


def echelon_add(piv, r):
    while r:
        hi = r.bit_length() - 1
        p = piv.get(hi)
        if p is None:
            piv[hi] = r
            return True
        r ^= p
    return False


def kernel(rows, D):
    piv, ker = {}, []
    for i, img in enumerate(rows):
        r = (img << D) | (1 << i)
        while r >> D:
            hi = r.bit_length() - 1
            p = piv.get(hi)
            if p is None:
                piv[hi] = r
                break
            r ^= p
        else:
            ker.append(r)
    return ker


def hh_sector(S):
    """HH_n^w ＝ dim C_n − rank b_n − rank b_{n+1}（只用 b）。"""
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
            echelon_add(piv, r)
        rank[n] = len(piv)
    return {n: S.cdim[n] - rank[n] - rank[n + 1] for n in range(N + 1)}


def hc_sector(S):
    """返回 dim HC_n、代表元、边界阶梯，以及 r[n][j] ＝ rank S^j: HC_n → HC_{n-2j}。"""
    N = S.N
    bnd = {}
    for n in range(N + 1):
        piv = {}
        for r in S.d_rows(n + 1):
            echelon_add(piv, r)
        bnd[n] = piv
    reps = {}
    for n in range(N + 1):
        Z = kernel(S.d_rows(n), S.tot_dim[n]) if n >= 1 else [1 << i for i in range(S.tot_dim[0])]
        piv = dict(bnd[n])
        reps[n] = [z for z in Z if echelon_add(piv, z)]
    rk = {}
    for n in range(N + 1):
        rk[n] = {0: len(reps[n])}
        for j in range(1, n // 2 + 1):
            sh = S.s_shift(n, j)
            piv = dict(bnd[n - 2 * j])
            rk[n][j] = sum(1 for z in reps[n] if echelon_add(piv, z >> sh))
    return reps, rk


def gate1(S, reps):
    for n in range(1, min(S.N, 4) + 1):
        rows_n, rows_m = S.d_rows(n), None
        if n >= 2:
            for v in rows_n:
                assert S.apply_d(n - 1, v) == 0, f"d^2 != 0 at n={n}"
    for n, zs in reps.items():
        for z in zs:
            if n >= 1:
                assert S.apply_d(n, z) == 0, f"rep not cycle n={n}"
            if n >= 3:
                assert S.apply_d(n - 2, z >> S.s_shift(n, 1)) == 0, f"S z not cycle n={n}"
    return True


def barcode(rk, N):
    """串：顶在 n、长 L（底 n−2(L−1)）。顶 > N−2 的截断，不报。"""
    def r(n, j):
        if n < 0 or n - 2 * j < 0:
            return 0
        return rk[n].get(j, 0)
    out = defaultdict(int)
    for n in range(N - 1):
        for L in range(1, n // 2 + 2):
            c = (r(n, L - 1) - r(n, L)) - (r(n + 2, L) - r(n + 2, L + 1))
            if c:
                out[(n, L)] = c
    return dict(out)


def run_group(name, N):
    G = Group(GROUPS[name])
    t0 = time.time()
    print(f"\n{'=' * 72}\nG = {name}   |G| = {G.d}   r = {G.r}   最高度 N = {N}\n{'=' * 72}")
    res = {}
    for w in range(G.d):
        S = Sector(G, w, N)
        hh = hh_sector(S)
        reps, rk = hc_sector(S)
        gate1(S, reps)
        hc = {n: rk[n][0] for n in rk}
        sr = {n: rk[n].get(1) for n in rk}
        res[w] = {"hh": hh, "hc": hc, "rk": rk, "sr": sr, "bar": barcode(rk, N)}
    print(f"闸① d²=0 · 代表元闭 · S 代表元闭：PASS   ({time.time() - t0:.1f}s)")

    g2 = all(res[w]["hh"][n] == math.comb(n + G.r - 1, G.r - 1)
             for w in res for n in range(N + 1))
    print(f"闸② HH 每扇区 ＝ C(n+r-1,r-1)：{'PASS' if g2 else 'FAIL —— 照报'}")
    if not g2:
        for w in res:
            print("   w", G.label(w), [res[w]["hh"][n] for n in range(N + 1)])

    tot = {n: sum(res[w]["hc"][n] for w in res) for n in range(N + 1)}
    if name == "Z2":
        want = {n: -(-n // 2) + 2 * (n % 2 == 0) for n in range(N + 1)}
    elif name == "Z2xZ2":
        want = {n: (lambda m: m * (m + 4))((n + 1) // 2) if n % 2 else (lambda m: (m + 1) * (m + 4))(n // 2)
                for n in range(N + 1)}
    else:
        want = None
    if want:
        g3 = all(tot[n] == want[n] for n in range(N + 1))
        print(f"闸③ 回归 v569 总 HC：{'PASS' if g3 else 'FAIL'}")

    print(f"\n总 HC_n： {[tot[n] for n in range(N + 1)]}")
    print(f"总 HH_n： {[sum(res[w]['hh'][n] for w in res) for n in range(N + 1)]}")

    # 扇区按读数分类
    classes = defaultdict(list)
    for w in res:
        key = (tuple(res[w]["hc"][n] for n in range(N + 1)),
               tuple(res[w]["sr"][n] for n in range(N + 1)))
        classes[key].append(w)
    print(f"\n扇区读数类 {len(classes)} 个（w ＝ 群元坐标，0…0 ＝ 原点扇区）")
    for (hcs, srs), ws in classes.items():
        tag = "  ← 原点" if 0 in ws else ""
        print(f"  w ∈ {{{', '.join(G.label(w) for w in ws)}}}{tag}")
        print(f"     HC_n      {list(hcs)}")
        print(f"     rank S    {['—' if x is None else x for x in srs]}   (n→n−2)")
        bar = res[ws[0]]["bar"]
        s = " · ".join(f"顶{n}长{L}×{c}" for (n, L), c in sorted(bar.items())) or "无"
        print(f"     串（顶≤N−2）{s}")
        bots = [hcs[m] - (srs[m] or 0) for m in range(N + 1)]
        print(f"     串底 dim ker S  {bots}   （顶 > N−2 的串在此计入，未截断）")
    return {"G": G, "res": res, "tot": tot, "classes": classes, "N": N}


def doubles(G):
    return {G.mul[g][g] for g in range(G.d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--maxdeg", type=int, default=None)
    args = ap.parse_args()
    out = {}
    for name in args.groups:
        d = 2 ** sum(GROUPS[name])
        N = args.maxdeg if args.maxdeg is not None else DEFAULT_MAXDEG[d]
        out[name] = run_group(name, N)

    print(f"\n{'=' * 72}\n判定\n{'=' * 72}")
    for name, o in out.items():
        res, N = o["res"], o["N"]
        anyS = any((res[w]["sr"][n] or 0) > 0 for w in res for n in range(2, N + 1))
        G = o["G"]
        live = {w for w in res if any((res[w]["sr"][n] or 0) > 0 for n in range(2, N + 1))}
        surj_live = all(res[w]["sr"][n] == res[w]["hc"][n - 2] for w in live for n in range(2, N + 1))
        orig = [ws for ws in o["classes"].values() if 0 in ws][0]
        D = doubles(G)
        p4 = (live == D) and (set(orig) == D)
        print(f"  {name:7s} Q1 {'PASS 有对号干涉' if anyS else 'FAIL S≡0'}"
              f"（S≠0 扇区 {{{', '.join(G.label(w) for w in sorted(live))}}}，其上 S 满射：{surj_live}）"
              f" · Q3 原点扇区{'独成一类 PASS' if len(orig) == 1 else f'与 {len(orig) - 1} 个非零扇区同读 FAIL'}"
              f" · P4 2G＝{{{', '.join(G.label(w) for w in sorted(D))}}} {'PASS' if p4 else 'FAIL'}")
    print("  ── Q2′ 同秩比较（进位深度）──")
    byr = defaultdict(list)
    for name, o in out.items():
        byr[o["G"].r].append(name)
    for r, names in sorted(byr.items()):
        if len(names) < 2:
            continue
        N = min(out[n]["N"] for n in names)

        def types(o):
            D = doubles(o["G"])
            live = [w for w in o["res"] if w in D]
            dead = [w for w in o["res"] if w not in D]

            def rd(w):
                return (tuple(o["res"][w]["hc"][n] for n in range(N + 1)),
                        tuple(o["res"][w]["sr"][n] for n in range(N + 1)))
            return {rd(w) for w in live}, {rd(w) for w in dead}, len(live), len(dead)
        ts = {n: types(out[n]) for n in names}
        same = (len({(frozenset(a), frozenset(b)) for a, b, _, _ in ts.values()}) == 1
                and all(len(a) == 1 and len(b) == 1 for a, b, _, _ in ts.values()))
        cnt = " · ".join(f"{n} 原点类 {ts[n][2]}／非 {ts[n][3]}" for n in names)
        print(f"  r={r}（n≤{N}）读数只依赖 (r, w∈2G)：{'PASS' if same else 'FAIL'}   {cnt}")
    print("  ── 两区互斥：2G 上 S 满射 ⟺ 连接映射 B: HC_(n-2)→HH_(n-1) 为 0；2G 外 S≡0 ⟺ B 单射 ──")
    for name, o in out.items():
        D, res, N = doubles(o["G"]), o["res"], o["N"]
        okA = all(res[w]["sr"][n] == res[w]["hc"][n - 2] for w in D for n in range(2, N + 1))
        okB = all(res[w]["sr"][n] == 0 for w in res if w not in D for n in range(2, N + 1))
        okC = all(res[w]["hc"][n] == res[w]["hh"][n] - res[w]["hc"][n - 1]
                  for w in res if w not in D for n in range(1, N + 1))
        print(f"  {name:7s} 2G 内 B＝0：{okA} · 2G 外 S＝0：{okB} · 2G 外 HC_n＝HH_n−HC_(n−1)：{okC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
