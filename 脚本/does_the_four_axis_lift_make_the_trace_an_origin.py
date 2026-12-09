"""does_the_four_axis_lift_make_the_trace_an_origin — 四轴提升里迹轴 1111 是否成为原点（开塔）。

对象：BCC ＝ ℤ⁴ 沿 (1,1,1,1) 投影，四轴 t₁..t₄ ＝ 四条体对角，Σtᵢ ＝ 0（`同名登记 §50`、`W² ⟦锚:两实现即格夹层⟧`）。
      绕 z 的 90° 转动在四轴上为轮换 P ＝ (t₁t₂t₃t₄)，i² ＝ (t₁t₃)(t₂t₄)。
      G ＝ F_2⁴ ⋊ ⟨P⟩（|G| ＝ 64），模掉 ⟨1111⟩ 即 BCC 模 2L 的群（`does_the_bcc_carrier_keep_the_i_rotation_alive.py`）。
      1111 ＝ 四轴同权和 ＝ 体心那根核线；P 固定之 ⟹ 中心元，类大小 1（计算便宜）。

预注册（跑前写定）：
  机制：(v·P²)² ＝ v + P²v ∈ {(a+c, b+d, a+c, b+d)} ∋ 1111 ⟹ 1111 是平方 ⟹ ∈ Φ(G) ⟹ 开塔候选。
  对照：3D T_h 里 111 非平方、不开塔（`does_the_body_diagonal_rotation_make_the_trace_axis_an_origin.py` 实测）；
        无 P 的 F_2⁴ 里 1111 ∉ 2G ⟹ 不开（上游通则）。
  预测：1111 类开塔（rank S: HC₂ → HC₀ ＞ 0）；e 类开塔（平凡对照）。
  FAIL 格 ⟺ 1111 类 rank S₂ ＝ 0。辖域 n ≤ 2，只算两个中心类。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402

N = 2


def P_act(v):
    return ((v << 1) | (v >> 3)) & 0b1111


class Lift4:
    def __init__(self):
        self.elems = [(v, k) for k in range(4) for v in range(16)]
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = 64

        def pk(v, k):
            for _ in range(k):
                v = P_act(v)
            return v

        def mul(p, q):
            (v, k), (w, l) = p, q
            return (v ^ pk(w, k), (k + l) % 4)
        self.mul = [[self.idx[mul(x, y)] for y in self.elems] for x in self.elems]
        self.inv = [next(j for j in range(64) if self.mul[i][j] == 0) for i in range(64)]

    def label(self, i):
        v, k = self.elems[i]
        return format(v, "04b") + ("·P" + str(k) if k else "")


def main():
    G = Lift4()
    t = G.idx[(0b1111, 0)]
    assert all(G.mul[g][t] == G.mul[t][g] for g in range(64)), "1111 非中心"
    sq = {G.mul[g][g] for g in range(64)}
    print(f"1111 是某元素的平方：{t in sq}")
    res = {}
    for name, x in (("e", 0), ("1111", t)):
        t0 = time.time()
        S = T.Sector(G, [x], N)
        reps, rk = M.hc_sector(S)
        M.gate1(S, reps)
        hc = [rk[n][0] for n in range(N + 1)]
        s2 = rk[2].get(1, 0)
        res[name] = s2
        print(f"  {name:5s} HC {hc}  rank S₂ {s2}  {'开塔' if s2 else '—'}   ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n判定：1111 开塔 {'PASS' if res['1111'] > 0 else 'FAIL'} · e 对照 {'✓' if res['e'] > 0 else '✗'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
