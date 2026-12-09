"""does_the_body_diagonal_rotation_make_the_trace_axis_an_origin — 框架 8 点加绕体对角线的 120° 转动，开塔扇区在哪。

对象：G ＝ (ℤ/2)³ ⋊ ⟨ρ⟩，ρ(x,y,z) ＝ (z,x,y)（坐标轮换 ＝ 绕 111 的 120° 转动，ω 类，3 阶）。|G| ＝ 24。
      111 ＝ 迹轴（`拓扑—几何互锁` 四名一物行：e₇＝(111)「第一个全向点，体对角线方向，4D 入口轴」）。
      F_2[G] 的 (b,B) 双复形，扇区按乘积共轭类（同 `does_the_twist_move_the_origin_class.py`）。
      上游：`does_an_odd_rotation_open_new_towers.py`（A₄：奇阶旋转类开纯塔；通则 x 奇阶 ⟹ x 为平方 ⟹ 开塔）。

预注册（跑前写定）：
  类（8 个）：e · 111（中心）· W1 ＝ 重 1 · W2 ＝ 重 2 · Eρ、Eρ²（偶重 v，3 阶）· Oρ、Oρ²（奇重 v，6 阶，(v,ρ)³ ＝ 111）。
  机制：[x] ＝ 0 于 H_1(C(x);F_2) ⟹ d₂ ＝ 0（D₈ 上见：不保证满塔，可开细塔）。
  预测开塔 ＝ {e, Eρ, Eρ²}；不开 ＝ {111, W1, W2, Oρ, Oρ²}。
    111：G^ab/2 ＝ F_2³/im(1+ρ) ＝ F_2（偶重向量为 im），111 奇重 ⟹ [111] ≠ 0 ⟹ 迹轴不成原点。
    Oρ：C ＝ ⟨x⟩ ≅ ℤ/6，x ↦ H_1(ℤ/6;F_2) 生成元 ⟹ 不开。Eρ：C ≅ ℤ/3 × ⟨111⟩，x 为平方 ⟹ 开。
  闸① d² ＝ 0、代表元闭。闸② HH：W1、W2 ＝ C(n+2,2)；Eρ、Oρ ＝ H_*(ℤ/6) ＝ [1,1,1]。
  判塔：rank S: HC_2 → HC_0 ＞ 0（⚠ 只此一格；1 度起步的塔漏检）。
  FAIL 格 ⟺ rank S₂ ＞ 0 的类 ≠ {e, Eρ, Eρ²}。辖域 n ≤ 2。
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402

N = 2


class Cube3:
    def __init__(self):
        self.elems = [(v, k) for k in range(3) for v in range(8)]
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = 24

        def rho(v, k):
            for _ in range(k):
                x, y, z = (v >> 2) & 1, (v >> 1) & 1, v & 1
                v = (z << 2) | (x << 1) | y
            return v

        def mul(p, q):
            (v, k), (u, l) = p, q
            return (v ^ rho(u, k), (k + l) % 3)
        self.mul = [[self.idx[mul(x, y)] for y in self.elems] for x in self.elems]
        self.inv = [next(j for j in range(24) if self.mul[i][j] == 0) for i in range(24)]
        assert self.elems[0] == (0, 0)

    def label(self, i):
        v, k = self.elems[i]
        return format(v, "03b") + "ρ" * k

    def kind(self, K):
        v, k = self.elems[K[0]]
        w = bin(v).count("1")
        if k == 0:
            return {0: "e", 3: "111", 1: "W1", 2: "W2"}[w]
        return ("E" if w % 2 == 0 else "O") + ("ρ" if k == 1 else "ρ²")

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
    G = Cube3()
    cls = G.classes()
    print(f"(ℤ/2)³⋊⟨ρ⟩ 共轭类 {len(cls)} 个，大小 {[len(K) for K in cls]}   N = {N}")
    towers, g2 = set(), True
    for K in cls:
        kd = G.kind(K)
        S = T.Sector(G, K, N)
        reps, rk = M.hc_sector(S)
        M.gate1(S, reps)
        h = T.hh(S)
        hc = [rk[n][0] for n in range(N + 1)]
        s2 = rk[2].get(1, 0)
        if kd in ("W1", "W2"):
            ok = h == [math.comb(n + 2, 2) for n in range(N + 1)]
        elif kd[0] in "EO":
            ok = h == [1] * (N + 1)
        else:
            ok = True
        g2 &= ok
        if s2 > 0:
            towers.add(kd)
        print(f"  {kd:4s} |K|={len(K)} |C|={24 // len(K):2d}  HH {h} {'✓' if ok else '✗'}  HC {hc}  rank S₂ {s2}"
              f"  {'开塔' if s2 else '—'}   {{{', '.join(G.label(x) for x in K)}}}")
    want = {"e", "Eρ", "Eρ²"}
    print(f"\n闸① PASS（断言）· 闸② HH：{'PASS' if g2 else 'FAIL'}")
    print(f"开塔：{sorted(towers)}   预测 {sorted(want)}")
    print(f"判定：{'PASS' if towers == want else 'FAIL'}（判塔只看 S: HC₂→HC₀）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
