"""
is_the_sign_sector_gap_a_crossing_parity.py

算什么：ℤ 系数下 π 转动的反不变扇区缺口（指数 2，见 `does_the_pi_turn_gap_survive_integer_coefficients.py`）由哪个模 2 泛函定义，
        以及 4 张被反定向的固定穿原点面（「界面」）上的带号系数和 k 在两格里各取哪些值。
        k(x) ＝ Σ_{固定面 f} x_f（面按顶点排序定向；g·[f] ＝ −[f]）。
        L_big ＝ r(Z)^−（ℤ 上 r 像中 g x ＝ −x 者），L_small ＝ r(Z^−)；L_small ⊂ L_big 指数 2 ⟹ 存在唯一非零 φ ∈ (ℤ/2)^12
        使 L_small ＝ {x ∈ L_big : φ·x ≡ 0}。
辖域：典范标号、正规基；三个 π 转动；系数 ℤ。
预注册（运行前写）：
  K1 φ 的支集恰为 4 张固定面（全 1），不碰 8 张自由轨道面。FAIL 格：照报支集。
  K2 k 在 L_big 上取遍 ℤ（gcd ＝ 1），在 L_small 上只取偶数（gcd ＝ 2）。FAIL 格：照报两个 gcd。
"""
import io
import builtins
import runpy
import contextlib
from math import gcd
from functools import reduce

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_the_sign_sector_gap_a_crossing_parity_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


_real_open, _real_bopen = io.open, builtins.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        S = runpy.run_path(BASE + "/does_the_pi_turn_gap_survive_integer_coefficients.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

BD, NF, HS, PI, kernel_mod = S["BD"], S["NF"], S["HS"], S["PI"], S["kernel_mod"]


def rank2(vs):
    basis = {}
    r = 0
    for v in vs:
        w = v
        while w:
            h = w.bit_length() - 1
            if h in basis:
                w ^= basis[h]
            else:
                basis[h] = w
                r += 1
                break
    return r


ok = True
for t, (img, sg) in enumerate(PI):
    G1 = [[0] * NF for _ in range(NF)]
    for j in range(NF):
        G1[img[j]][j] += -sg[j]
        G1[j][j] -= 1
    small = [[z[j] for j in HS] for z in kernel_mod(BD + G1, NF, 0)]
    big = [[z[j] for j in HS] for z in kernel_mod(BD + [G1[j] for j in HS], NF, 0)]
    fixed = [k for k, j in enumerate(HS) if img[j] == j]
    to_mask = lambda v: sum((x % 2) << k for k, x in enumerate(v))
    sm, bm = [to_mask(v) for v in small], [to_mask(v) for v in big]
    # φ：在 small mod 2 上全零、在 big mod 2 上不全零
    cands = [phi for phi in range(1, 1 << 12)
             if all(bin(phi & v).count("1") % 2 == 0 for v in sm) and any(bin(phi & v).count("1") % 2 for v in bm)]
    fixmask = sum(1 << k for k in fixed)
    # 指数 2 ⟹ φ 在 big 上的限制唯一；不同 φ 若在 big 上同值则等价，取在 big 张成上等价类
    span_big = rank2(bm)
    classes = {}
    for phi in cands:
        key = tuple(bin(phi & v).count("1") % 2 for v in bm)
        classes.setdefault(key, []).append(phi)
    k1 = len(classes) == 1 and fixmask in cands
    kval = lambda v: sum(v[k] for k in fixed)
    g_big = reduce(gcd, [abs(kval(v)) for v in big], 0)
    g_small = reduce(gcd, [abs(kval(v)) for v in small], 0)
    k2 = g_big == 1 and g_small == 2
    ok &= k1 and k2
    log(f"π #{t}：r(Z)^− 生成元 {len(big)}（mod 2 秩 {span_big}）· r(Z^−) {len(small)}")
    log(f"  K1 定义缺口的 φ 等价类数 {len(classes)} · 固定面全 1 在其中 {fixmask in cands} · 该类最小支集 {min(bin(p).count('1') for p in cands) if cands else None} —— {'PASS' if k1 else 'FAIL'}")
    log(f"  K2 k 的 gcd：L_big {g_big} · L_small {g_small} —— 预注册 1／2 {'PASS' if k2 else 'FAIL'}")
log(f"\n总判 : {'PASS' if ok else 'FAIL（见上）'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
