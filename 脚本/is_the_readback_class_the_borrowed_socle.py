"""
is_the_readback_class_the_borrowed_socle.py

算什么：`W³ ⟦锚:π缺口即四面奇偶⟧` 两扇区缺口在 R ＝ ℤ/m（m 偶）下的类泛函，穷举 r(Z)^ε 全部元素逐个判。
        固定面 f 上 g 取 −1 ⟹ ε＝＋ 的自检 c ＝ −c 逼出 c_f ∈ R[2] ＝ {0, m/2}（socle），边界 im(1＋g) ＝ 0；
        ε＝− 的边界 im(1−g) ＝ 2R。模型（逐面 Tate，自由轨道 Tate 为 0）给出：
          φ₊(x) ＝ #{固定面 f : c_f ＝ m/2} mod 2      φ₋(x) ＝ Σ_f c_f mod 2
        若两者都是「同一组 4 面上的全 1」⟹ ℤ/4 两扇区各一位 ＝ 同一个 𝔽₂ 奇偶读两次（子端 ι 一次、商端 π 一次）。
辖域：典范标号、正规基、面按顶点排序定向（同上游 `does_the_pi_turn_gap_survive_integer_coefficients.py`）。
      m ＝ 4 三个 π 全量；m ＝ 8 只 π#0。
预注册（运行前写）：
  P2 ∀ x ∈ r(Z)^＋：x ∉ r(Z^＋) ⟺ φ₊(x) ＝ 1。FAIL 格：任一 x 违反（两方向分别计数）。
  P3 ∀ x ∈ r(Z)^−：x ∉ r(Z^−) ⟺ φ₋(x) ＝ 1。FAIL 格：同上。
  P5 m ＝ 8 下 P2、P3 照式（socle ＝ {0,4}）。FAIL 格：同上。
  C 对照（预期 FAIL）：φ 改取另一个 π 的 4 张固定面 ⟹ 等价必破。若它也 PASS ⟹ 读数器无鉴别力，P2/P3/P5 作废。
  L 存活：每格报 |r(Z)^ε|、|r(Z^ε)|、φ＝1 计数；|r(Z)^ε| ≠ 上游表值（m＝4：4096／65536）⟹ 枚举错，作废。
不设的闸（字面 True）：「r(Z)^＋ 固定面坐标 ∈ {0, m/2}」由 gx ＝ x 直接逼出；ι／π 的诱导映射由 2 ↦ 0 与 ∂ 线性直接给出。
"""
import io
import builtins
import runpy
import contextlib

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_the_readback_class_the_borrowed_socle_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def load_upstream():
    real_open, real_bopen = io.open, builtins.open

    def guard_open(path, mode="r", *a, **k):
        if "w" in mode and str(path).startswith(BASE):
            return io.StringIO()
        return real_open(path, mode, *a, **k)

    io.open = builtins.open = guard_open
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(BASE + "/does_the_pi_turn_gap_survive_integer_coefficients.py")
    finally:
        io.open, builtins.open = real_open, real_bopen


def span(gens, m):
    """⟨gens⟩ ⊂ (ℤ/m)^12 全部元素（逐生成元闭包）。"""
    S = {tuple([0] * 12)}
    for g in gens:
        g = tuple(x % m for x in g)
        if not any(g):
            continue
        new = set(S)
        frontier = set(S)
        while frontier:
            nxt = set()
            for s in frontier:
                t = tuple((a + b) % m for a, b in zip(s, g))
                if t not in new:
                    new.add(t)
                    nxt.add(t)
            frontier = nxt
        S = new
    return S


def sector_sets(U, gp, eps, m):
    BD, NF, HS, kernel_mod = U["BD"], U["NF"], U["HS"], U["kernel_mod"]
    img, sg = gp
    G1 = [[0] * NF for _ in range(NF)]
    for j in range(NF):
        G1[img[j]][j] += eps * sg[j]
        G1[j][j] -= 1
    sub = [[z[j] for j in HS] for z in kernel_mod(BD + G1, NF, m)]
    big = [[z[j] for j in HS] for z in kernel_mod(BD + [G1[j] for j in HS], NF, m)]
    return span(big, m), span(sub, m)


def phi(x, pos, eps, m):
    if eps > 0:
        return sum(1 for p in pos if x[p] == m // 2) % 2
    return sum(x[p] for p in pos) % 2


def judge(BIG, SUB, pos, eps, m):
    """返回 (违例：在 SUB 而 φ＝1, 违例：不在 SUB 而 φ＝0, φ＝1 计数)。"""
    a = b = n1 = 0
    for x in BIG:
        f = phi(x, pos, eps, m)
        n1 += f
        inside = x in SUB
        if inside and f:
            a += 1
        if not inside and not f:
            b += 1
    return a, b, n1


def main():
    U = load_upstream()
    HS, PI = U["HS"], U["PI"]
    fixed_pos = []
    for img, sg in PI:
        fx = [j for j in HS if img[j] == j]
        assert len(fx) == 4 and all(sg[j] == -1 for j in fx)
        fixed_pos.append([HS.index(j) for j in fx])
    WANT_BIG = {(4, 1): 4096, (4, -1): 65536}
    ok = True
    ctrl_fail = 0
    ctrl_n = 0
    for m, pis in ((4, (0, 1, 2)), (8, (0,))):
        for k in pis:
            for eps in (1, -1):
                BIG, SUB = sector_sets(U, PI[k], eps, m)
                tag = f"m＝{m} π#{k} ε＝{'+' if eps > 0 else '−'}"
                live = len(BIG) == 2 * len(SUB)
                if (m, eps) in WANT_BIG:
                    live &= len(BIG) == WANT_BIG[(m, eps)]
                a, b, n1 = judge(BIG, SUB, fixed_pos[k], eps, m)
                p = live and a == 0 and b == 0 and n1 > 0
                ok &= p
                name = "P5" if m == 8 else ("P2" if eps > 0 else "P3")
                log(f"{tag}：|r(Z)^ε| {len(BIG)} · |r(Z^ε)| {len(SUB)} · φ＝1 {n1} · 违例 在内φ1 {a}／在外φ0 {b} —— {name} {'PASS' if p else 'FAIL'}")
                for k2 in range(3):
                    if k2 == k:
                        continue
                    ca, cb, cn = judge(BIG, SUB, fixed_pos[k2], eps, m)
                    ctrl_n += 1
                    if ca or cb:
                        ctrl_fail += 1
                    log(f"    C 对照 φ 取 π#{k2} 的 4 面：违例 {ca}／{cb} —— {'FAIL（预期）' if ca or cb else 'PASS（无鉴别力！）'}")
    cok = ctrl_fail == ctrl_n
    log(f"\nC 对照 {ctrl_fail}/{ctrl_n} 按预期 FAIL —— {'读数器有鉴别力' if cok else '读数器无鉴别力，主判作废'}")
    log(f"总判 : {'PASS' if ok and cok else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
