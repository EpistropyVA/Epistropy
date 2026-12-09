"""does_an_odd_rotation_open_new_towers — 给 (ℤ/2)² 加一个内禀旋转 ρ，HC 的开塔扇区如何变。

对象：A₄ ＝ (ℤ/2)² ⋊ ⟨ρ⟩，ρ(x,y) ＝ (y, x+y)（3 阶；正四面体旋转群）。
      ⚠ F_2 上 90° 转动 (x,y)↦(−y,x) ≡ (y,x) ＝ 反射 σ：F_2 分不出 90° 转动与反射（−1＝1），
        故 F_2² 上内禀旋转只有 3 阶的 ρ。σ 的情形见 `does_the_twist_move_the_origin_class.py`（D₈）。
      F_2[A₄] 的 (b,B) 双复形，扇区按乘积的共轭类（同 D₈ 脚本）。另报 (HH, Connes B) 的同调
      （`which_differential_trims_the_diagonal_tower.py`：塔数 ＝ 该同调，D₈ 上 E² 退化）。

预注册（跑前写定）：
  机制：类 [x] 开塔 ⟺ x 在 H_1(C(x); F_2) 中为 0（D₈ 上已知：[x]＝0 不保证满塔，可开细塔）。
  预测：C(ρ) ＝ ℤ/3 奇阶 ⟹ H_*(ℤ/3;F_2) ＝ F_2 于 0 度 ⟹ 旋转类 HC ＝ [1,0,1,0]（单塔，同 HC(F_2)）；
        开塔类 ＝ {e}, {ρ}, {ρ²}；V₄ 非单位类 {v} 无塔（C(v) ＝ V₄，[v] ≠ 0）。
  闸① d² ＝ 0、代表元闭（同上游）。
  闸② HH：{v} ＝ n+1；{ρ}、{ρ²} ＝ [1,0,0,0]（文献：HH(kΓ)_[x] ＝ H_*(C(x);k)）。
  FAIL 格 ⟺ 开塔类 ≠ {e, ρ, ρ²}，或旋转类 HC ≠ [1,0,1,0]。
  辖域：n ≤ 3（|A₄| ＝ 12，dim C_n ＝ |K|·11^n）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402
import which_differential_trims_the_diagonal_tower as W  # noqa: E402

N = 3
W.N = N


class A4:
    def __init__(self):
        self.elems = [(a, b, k) for k in range(3) for a in (0, 1) for b in (0, 1)]
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = 12

        def rho(v, k):
            x, y = v
            for _ in range(k):
                x, y = y, (x + y) % 2
            return (x, y)

        def mul(p, q):
            a, b, k = p
            c, e, l = q
            c2, e2 = rho((c, e), k)
            return ((a + c2) % 2, (b + e2) % 2, (k + l) % 3)
        self.mul = [[self.idx[mul(x, y)] for y in self.elems] for x in self.elems]
        self.inv = [next(j for j in range(12) if self.mul[i][j] == 0) for i in range(12)]

    def label(self, i):
        a, b, k = self.elems[i]
        return f"{a}{b}" + ("ρ" * k)

    def classes(self):
        seen, out = set(), []
        for x in range(self.d):
            if x in seen:
                continue
            K = sorted({self.mul[self.mul[g][x]][self.inv[g]] for g in range(self.d)})
            seen |= set(K)
            out.append(K)
        return out


def main():
    G = A4()
    cls = G.classes()
    print(f"A₄ 共轭类 {[[G.label(x) for x in K] for K in cls]}   N = {N}")
    towers, g2, rot_ok = set(), True, True
    for K in cls:
        x = G.elems[K[0]]
        S = T.Sector(G, K, N)
        reps, rk = M.hc_sector(S)
        M.gate1(S, reps)
        h = T.hh(S)
        hc = [rk[n][0] for n in range(N + 1)]
        sr = [rk[n].get(1) for n in range(N + 1)]
        live = any((s or 0) > 0 for s in sr[2:])
        lab = G.label(K[0])
        kind = "e" if K[0] == 0 else ("v" if x[2] == 0 else "rot")
        if kind == "v":
            ok = h == [n + 1 for n in range(N + 1)]
        elif kind == "rot":
            ok = h == [1] + [0] * N
            rot_ok &= hc == [1 if n % 2 == 0 else 0 for n in range(N + 1)]
        else:
            ok = True
        g2 &= ok
        if live:
            towers.add(kind if kind != "rot" else lab)
        print(f"  类 {{{', '.join(G.label(y) for y in K)}}}  |C(x)| ＝ {12 // len(K)}")
        print(f"     HH {h} {'✓' if ok else '✗'}   HC {hc}   rank S {['—' if v is None else v for v in sr]}"
              f"   {'开塔' if live else 'S≡0'}")
        W.analyze("     (HH,B)", S, T.b_terms, hc)
    rot_labels = {G.label(K[0]) for K in cls if G.elems[K[0]][2] != 0}
    want = {"e"} | rot_labels
    print(f"\n闸① PASS（断言）· 闸② HH：{'PASS' if g2 else 'FAIL'}")
    print(f"开塔：{sorted(towers)}   预测 {sorted(want)}   旋转类 HC＝[1,0,1,0]：{rot_ok}")
    print(f"判定：{'PASS' if towers == want and rot_ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
