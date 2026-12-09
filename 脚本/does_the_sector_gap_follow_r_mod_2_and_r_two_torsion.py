"""
does_the_sector_gap_follow_r_mod_2_and_r_two_torsion.py

算什么：π 转动 P 半两扇区缺口随系数环 R ＝ ℤ/m 的变化，检验逐面 Tate ＋ 万有系数模型
        gap₋(R) ≅ R/2R，gap₊(R) ≅ R[2]（R 的 2-挠）。缺口定义同 `does_the_pi_turn_gap_survive_integer_coefficients.py`。
辖域：π #0（三者对称，见上游读数）；R ＝ ℤ/3、ℤ/6、ℤ/8。
预注册（模型给出，运行前写）：ℤ/3：gap₊ 1、gap₋ 1 · ℤ/6：2、2 · ℤ/8：2、2。FAIL 格：任一不符 ⟹ 模型不成立。
"""
import io
import builtins
import runpy
import contextlib

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_sector_gap_follow_r_mod_2_and_r_two_torsion_results.txt"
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

BD, NF, HS, PI, kernel_mod, group_size = S["BD"], S["NF"], S["HS"], S["PI"], S["kernel_mod"], S["group_size"]
img, sg = PI[0]
WANT = {3: (1, 1), 6: (2, 2), 8: (2, 2)}
ok = True
for m, want in WANT.items():
    got = []
    for eps in (1, -1):
        G1 = [[0] * NF for _ in range(NF)]
        for j in range(NF):
            G1[img[j]][j] += eps * sg[j]
            G1[j][j] -= 1
        sub = [[z[j] for j in HS] for z in kernel_mod(BD + G1, NF, m)]
        big = [[z[j] for j in HS] for z in kernel_mod(BD + [G1[j] for j in HS], NF, m)]
        got.append(group_size(big, 12, m) // group_size(sub, 12, m))
    p = tuple(got) == want
    ok &= p
    log(f"ℤ/{m}：gap₊ {got[0]} · gap₋ {got[1]} —— 模型 {want} {'PASS' if p else 'FAIL'}")
log(f"总判 : {'PASS' if ok else 'FAIL'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
