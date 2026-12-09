"""can_the_cyclic_order_compute_without_an_origin — 等权无起点（λ-复形）在 F_2 上何处够、何处须借原点。

对象：A = k[G]，G 有限交换 2-群（含 G 平凡即 A = k）。未规范化 C_n = A^{⊗(n+1)}，基 ＝ 元组 (g_0..g_n)。
  λ-复形 C^λ_n = C_n/(1−t)，t(g_0..g_n) ＝ (−1)^n (g_n, g_0..g_{n−1})：所有旋转认同 ＝ 不记起点、起点等权。
  (b,B) 双复形：B ＝ s∘N，N ＝ Σ 旋转（等权），s ＝ 在第 0 槽塞入单位元 1（借原点；规范化下 1 落他槽即 0 ＝ 用完即还）。
  ℚ 上两者同算 HC（Connes；树内实测 `谱序列 ⟦锚:第二轴是循环不是单纯⟧` HC(ℚ) 即 λ 算出）。F_2 上 λ 不算 HC（同处 ⚠）。
  b、t 保持元组乘积 w ⟹ 两复形皆按扇区 w 分块。

问句（v570）：循环序 ＝ 无序化的等权、不记起点即可运算？与 1D 序从原点起算不同？
机制预测（跑前）：n+1 偶时旋转群含半圈（一个 S⁰）。被半圈固定的元组 (h, h)（h 为前半段）乘积 ＝ (Πh)² ∈ 2G。
  奇阶稳定子的置换模在 F_2 上群同调高阶为 0 ⟹ 行正合 ⟹ λ ＝ HC。

预注册（跑前写定）：
  闸① 引理直验：扇区 w ∉ 2G 里，偶阶旋转稳定子的元组个数 ＝ 0（逐 n 计数）。
  闸② 对照臂：F_101 上 λ 每扇区 ＝ [1,0,1,0,…]（char 0 型：HH(kG)_w ＝ H_*(G;k) ＝ k 于 0 度，HC ＝ HC(k)）。不符 ⟹ 实现错。
  P-a（主）：w ∉ 2G 扇区，H_n(C^λ;F_2) ＝ HC_n^{(w)} 逐度。FAIL ⟺ 任一格不等。
  P-b：w ∈ 2G 扇区，存在 n ≥ 2 使二者不等。FAIL ⟺ 全等（则「须借原点」判否）。
  HC 参照：闭式（`does_the_hurewicz_class_decide_the_tower.py` 两臂对上的那条），只在实测度数内用：
     w ∈ 2G：1/((1−x)^r(1−x²)) · w ∉ 2G：1/((1−x)^r(1+x))，r ＝ 循环因子数；G 平凡：HC(F_2) ＝ [1,0,1,0,…]（文献）。
  辖域：有限度数（「实际域」）。
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402


def rank_mod(rows, p):
    """rows：dict(col→val)。mod p 高斯消元。"""
    if p == 2:
        piv = {}
        for r in rows:
            v = 0
            for c, x in r.items():
                if x % 2:
                    v ^= 1 << c
            while v:
                h = v.bit_length() - 1
                if h not in piv:
                    piv[h] = v
                    break
                v ^= piv[h]
        return len(piv)
    piv = {}
    rk = 0
    for r in rows:
        r = {c: x % p for c, x in r.items() if x % p}
        while r:
            c = max(r)
            if c not in piv:
                inv = pow(r[c], p - 2, p)
                piv[c] = {k: v * inv % p for k, v in r.items()}
                rk += 1
                break
            f = r[c]
            for k, v in piv[c].items():
                r[k] = (r.get(k, 0) - f * v) % p
                if r[k] == 0:
                    del r[k]
    return rk


class Lam:
    def __init__(self, G, w, p, N):
        self.G, self.w, self.p, self.N = G, w, p, N
        self.orb = {}   # n → (reps list, index: tuple → (rep_idx, sign) or None if killed)
        for n in range(N + 2):
            self.orb[n] = self._orbits(n)

    def _orbits(self, n):
        G, p = self.G, self.p
        reps, where = [], {}
        for tail in itertools.product(range(G.d), repeat=n):
            q = 0
            for a in tail:
                q = G.mul[q][a]
            t0 = (G.mul[self.w][G.inv[q]],) + tail
            if t0 in where:
                continue
            # 轨道：rot^j t0，[rot^j r] ＝ (−1)^{n j}[r]
            orbit = []
            x = t0
            killed = False
            for j in range(n + 1):
                if j > 0 and x == t0:
                    if (n * j) % 2 == 1 and p != 2:
                        killed = True
                    break
                orbit.append((x, j))
                x = (x[-1],) + x[:-1]
            if killed:
                for y, _ in orbit:
                    where[y] = None
                continue
            idx = len(reps)
            reps.append(t0)
            for y, j in orbit:
                where[y] = (idx, (-1) ** (n * j))
        return reps, where

    def b_rows(self, n):
        G = self.G
        reps_n, _ = self.orb[n]
        _, where_m = self.orb[n - 1]
        rows = []
        for t in reps_n:
            acc = {}
            for i in range(n):
                s = t[:i] + (G.mul[t[i]][t[i + 1]],) + t[i + 2:]
                e = where_m[s]
                if e is not None:
                    acc[e[0]] = acc.get(e[0], 0) + (-1) ** i * e[1]
            s = (G.mul[t[n]][t[0]],) + t[1:n]
            e = where_m[s]
            if e is not None:
                acc[e[0]] = acc.get(e[0], 0) + (-1) ** n * e[1]
            rows.append(acc)
        return rows

    def homology(self):
        dim = {n: len(self.orb[n][0]) for n in self.orb}
        rk = {0: 0}
        for n in range(1, self.N + 2):
            rk[n] = rank_mod(self.b_rows(n), self.p)
        return [dim[n] - rk[n] - rk[n + 1] for n in range(self.N + 1)]


def even_stab_count(G, w, n):
    cnt = 0
    for tail in itertools.product(range(G.d), repeat=n):
        q = 0
        for a in tail:
            q = G.mul[q][a]
        t0 = (G.mul[w][G.inv[q]],) + tail
        L = n + 1
        per = next(d for d in range(1, L + 1) if L % d == 0 and t0 == t0[d:] + t0[:d])
        if (L // per) % 2 == 0:
            cnt += 1
    return cnt


def series(r, origin, N):
    import sympy as sp
    x = sp.symbols("x")
    f = (1 / (1 - x ** 2) if origin else 1 / (1 + x)) / (1 - x) ** r
    s = sp.series(f, x, 0, N + 1).removeO()
    return [int(s.coeff(x, n)) for n in range(N + 1)]


CASES = [("trivial", (), 16), ("Z2", (1,), 14), ("Z4", (2,), 6), ("Z2xZ2", (1, 1), 6), ("Z2^3", (1, 1, 1), 3)]


def main():
    allA, allB, g1, g2 = True, True, True, True
    for name, exps, N in CASES:
        G = M.Group(exps) if exps else None
        if G is None:
            class T:
                d, r = 1, 0
                mul = [[0]]
                inv = [0]
                elems = [()]
            G = T()
        D = {G.mul[g][g] for g in range(G.d)}
        print(f"\n== G = {name}  |G| = {G.d}  2G = {sorted(D)}  N = {N}")
        for w in range(G.d):
            origin = w in D
            lam2 = Lam(G, w, 2, N).homology()
            lamp = Lam(G, w, 101, min(N, 5)).homology()
            ref = series(G.r, origin, N)
            ctrl = [1 if n % 2 == 0 else 0 for n in range(len(lamp))]
            ok_ctrl = lamp == ctrl
            g2 &= ok_ctrl
            ev = [even_stab_count(G, w, n) for n in range(min(N, 5) + 1)]
            if not origin:
                g1 &= all(c == 0 for c in ev)
            same = lam2 == ref
            mism = [n for n in range(N + 1) if lam2[n] != ref[n]]
            if origin:
                allB &= not same
            else:
                allA &= same
            tag = "原点类" if origin else "非原点"
            print(f"  w={w} {tag}  λ/F₂ {lam2}")
            print(f"          HC   {ref}   {'相等' if same else f'不等于度 {mism}'}")
            print(f"          λ/F₁₀₁ {lamp} {'✓' if ok_ctrl else '✗ 对照失败'} · 偶阶稳定子元组数(n≤5) {ev}")
    print("\n判定")
    print(f"  闸① 非原点扇区无偶阶稳定子元组：{'PASS' if g1 else 'FAIL'}")
    print(f"  闸② F_101 对照：{'PASS' if g2 else 'FAIL'}")
    print(f"  P-a 非原点扇区 λ ＝ HC：{'PASS' if allA else 'FAIL'}")
    print(f"  P-b 原点类扇区 λ ≠ HC：{'PASS' if allB else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
