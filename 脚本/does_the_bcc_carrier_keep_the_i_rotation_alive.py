"""does_the_bcc_carrier_keep_the_i_rotation_alive — BCC 顶点格模 2L 上 90° 转动保持 4 阶，HC 开塔扇区在哪。

对象：L ＝ {x ∈ ℤ³：三坐标同奇偶}（BCC），L/2L ≅ F_2³，基 u＝(1,1,1)、a＝(2,0,0)、b＝(0,2,0)。
      R ＝ 绕 z 轴 90°：(x,y,z) ↦ (−y,x,z)。模 2L：u ↦ u+a，a ↦ b，b ↦ a；R² ＝ 横切 u ↦ u+a+b ⟹ R 为 4 阶。
      `同名登记 §50` 逐字：「顶点格 L（坐标同奇偶，BCC）模 2L：阶 4 … ε_□ 显形为 transvection」；
      对照 SC：ℤ³ 模 2 只剩交换两坐标（阶 2）＝ `does_the_twist_move_the_origin_class.py` 的 D₈。
      G ＝ F_2³ ⋊ ⟨R⟩，|G| ＝ 32。F_2[G] 的 (b,B) 双复形，扇区按共轭类。

预注册（跑前写定）：
  必要条件（2-群）：开塔 ⟹ x ∈ Φ(C(x))（H_1(C(x);F_2) ＝ C(x)/Φ(C(x))）。脚本先算候选集。
  核心预测：R² 类开塔（R² ＝ R·R，R ∈ C(R²) ⟹ R² ∈ Φ(C(R²))）；R 类不开（R ↦ C(R)/Φ 非零）。
  FAIL 格 ⟺ R² 类 rank S₂ ＝ 0，或存在开塔类不在候选集内。
  判塔：rank S: HC₂ → HC₀ ＞ 0（只此一格；1 度起步的塔漏检）。辖域 n ≤ 2。
"""

import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402

N = 2

# R 在基 (u,a,b) 上的作用：位 2 ＝ u，位 1 ＝ a，位 0 ＝ b
def R_act(v):
    u, a, b = (v >> 2) & 1, (v >> 1) & 1, v & 1
    nu, na, nb = u, u ^ b, a          # u→u+a, a→b, b→a ⟹ 新系数：u'＝u，a'＝u+b，b'＝a
    return (nu << 2) | (na << 1) | nb


class BCC:
    def __init__(self):
        self.elems = [(v, k) for k in range(4) for v in range(8)]
        self.idx = {g: i for i, g in enumerate(self.elems)}
        self.d = 32

        def rk(v, k):
            for _ in range(k):
                v = R_act(v)
            return v
        assert rk(0b100, 4) == 0b100 and rk(0b100, 2) != 0b100, "R 非 4 阶"

        def mul(p, q):
            (v, k), (w, l) = p, q
            return (v ^ rk(w, k), (k + l) % 4)
        self.mul = [[self.idx[mul(x, y)] for y in self.elems] for x in self.elems]
        self.inv = [next(j for j in range(32) if self.mul[i][j] == 0) for i in range(32)]

    def label(self, i):
        v, k = self.elems[i]
        return format(v, "03b") + ("·R" + str(k) if k else "")

    def classes(self):
        seen, out = set(), []
        for x in range(self.d):
            if x in seen:
                continue
            K = sorted({self.mul[self.mul[g][x]][self.inv[g]] for g in range(self.d)})
            seen |= set(K)
            out.append(K)
        return out

    def frattini_contains(self, x):
        C = [g for g in range(self.d) if self.mul[g][x] == self.mul[x][g]]
        Cs = set(C)
        gens = set()
        for g in C:
            gens.add(self.mul[g][g])
            for h in C:
                gens.add(self.mul[self.mul[g][h]][self.mul[self.inv[g]][self.inv[h]]])
        sub = {0}
        frontier = [0]
        while frontier:
            nxt = []
            for s in frontier:
                for g in gens:
                    t = self.mul[s][g]
                    if t not in sub:
                        sub.add(t)
                        nxt.append(t)
            frontier = nxt
        assert sub <= Cs
        return x in sub, len(C)


def main():
    G = BCC()
    cls = G.classes()
    R2 = G.idx[(0, 2)]
    R1 = G.idx[(0, 1)]
    print(f"G ＝ F₂³⋊⟨R⟩ (BCC 模 2L)，|G| ＝ 32，共轭类 {len(cls)} 个，大小 {[len(K) for K in cls]}   N = {N}", flush=True)
    cand, towers, rows = set(), set(), []
    for K in cls:
        inF, csz = G.frattini_contains(K[0])
        lab = G.label(K[0])
        if inF:
            cand.add(lab)
        t0 = time.time()
        S = T.Sector(G, K, N)
        reps, rk = M.hc_sector(S)
        hc = [rk[n][0] for n in range(N + 1)]
        s2 = rk[2].get(1, 0)
        if s2:
            towers.add(lab)
        tag = " ← R²" if R2 in K else (" ← R" if R1 in K else "")
        print(f"  {{{', '.join(G.label(x) for x in K)}}}  |C|={csz:2d}  x∈Φ(C)：{'是' if inF else '否'}"
              f"  HC {hc}  rank S₂ {s2}  {'开塔' if s2 else '—'}{tag}   ({time.time() - t0:.0f}s)", flush=True)
    r2lab = G.label(next(K for K in cls if R2 in K)[0])
    print(f"\n候选（x∈Φ(C(x))）：{sorted(cand)}")
    print(f"开塔：{sorted(towers)}")
    ok_core = r2lab in towers
    ok_nec = towers <= cand
    print(f"核心预测 R² 开塔：{'PASS' if ok_core else 'FAIL'} · 开塔 ⊆ 候选：{'PASS' if ok_nec else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
