"""kagome_degen.py  (rebuild from output; specification insufficient)

What it computes
    Open rectangular Kagome patches (nearest-neighbour graph, bond 0.5, flat band at lambda = -2).
    For each patch: V, E, F (= number of triangles), b0, chi = V - E + F, beta_1 = b0 - chi
    (beta_2 = 0 for a planar 2-complex), flat-band dimension, and the corner deviation
    delta = P_flat(k,k) - deg(k), where k is the site closest to the bottom-left box corner.
    Part 1: patch 1 = the box of verify_kagome.py section [4] (centre (cx,cy), Wx = 1.5,
            Wy = sqrt(3)).
    Part 2: scan of axis-aligned box cuts (x edges on a 1/8 grid, y edges on a sqrt(3)/8 grid
            offset from -3, same grid as the search that located it) keeping V = 37, E = 60;
            every distinct (F, b0, flat, delta, deg) class is listed.

Scope
    Axis-aligned rectangular cuts only; corner rule = closest site to the box corner (x0, y0);
    |x1-x0|, |y1-y0| <= 4.5; floating eigh, flat tolerance 1e-6. The cut family that the
    original kagome_degen.py used ("different spatial cut parameters", "Symmetric Cut" /
    "Shifted Cut") is not recorded anywhere; this scan is a stand-in family, not that one.

Basis
    Cited by product/math/Fano-SC协边流形与边界层析.md, 拓扑退化压力测试
    ("两补丁对比(V=41/E=68 vs V=37/E=60,χ/β₁全同,脚本kagome_degen.py)").
    Old readings (the only ones; no _results.txt ever existed; the original was a Gemini run,
    not in any Claude transcript): audit_provenance.md section 2, quoting claude-mem
    observation #2764 (2026-07-03):
        Configuration 0 (Symmetric Cut): V=41, E=68, delta = -2.818878
        Configuration 2 (Shifted Cut):   V=37, E=60, delta = -1.819475
    Lattice construction follows verify_kagome.py (same v1, v2, offsets, cx, cy).

Rebuild note
    重建件：v543 按 audit_provenance.md §2 旧读数复现，规格不足，按输出反推、见过旧值。
    Part 2 is a SELECTION: the scan returns several V=37/E=60 classes and the gate asks only
    whether one of them carries the old delta. It shows that such a patch exists; it does not
    identify the original cut, and it is not an independent source.

Reconciliation gate
    G1 patch 1: V=41, E=68, chi=-7, beta_1=8, delta rounds to -2.818878 (6 dp).
    G2 some scanned V=37/E=60 class has chi=-7, beta_1=8 and delta rounding to -1.819475 (6 dp).

Falsification arm (python kagome_degen.py --falsify ; writes no file)
    --falsify moves the flat-band target from lambda = -2 to lambda = +2 (not in the spectrum
    as a degenerate level). Predicted: G1 and G2 both FAIL (flat = 0, delta = -deg);
    the V/E/F/chi columns stay identical to the normal run.
"""
import io, os, sys, itertools
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
NAME = "kagome_degen"
FALSIFY = "--falsify" in sys.argv
LAM = 2.0 if FALSIFY else -2.0
OLD = {"patch1": (41, 68, -2.818878), "patch2": (37, 60, -1.819475)}

v1 = np.array([1.0, 0.0]); v2 = np.array([0.5, np.sqrt(3.0)/2.0])
off = {'A': np.array([0.0, 0.0]), 'B': np.array([0.5, 0.0]), 'C': np.array([0.25, np.sqrt(3.0)/4.0])}
cx, cy = 0.25, np.sqrt(3.0)/4.0
ALL = np.array([i*v1 + j*v2 + off[s] for i in range(-8, 9) for j in range(-8, 9) for s in 'ABC'])
# verify_kagome.py site order (i, j in -20..20): patch 1 uses it so that the corner tie-break matches
ALL20 = np.array([i*v1 + j*v2 + off[s] for i in range(-20, 21) for j in range(-20, 21) for s in 'ABC'])


def mask(x0, x1, y0, y1, G=None):
    G = ALL if G is None else G
    return (G[:, 0] >= x0-1e-5) & (G[:, 0] <= x1+1e-5) & (G[:, 1] >= y0-1e-5) & (G[:, 1] <= y1+1e-5)


def patch(x0, x1, y0, y1, G=None):
    G = ALL if G is None else G
    P = G[mask(x0, x1, y0, y1, G)]; n = len(P)
    D = np.linalg.norm(P[:, None, :]-P[None, :, :], axis=2)
    A = (np.abs(D-0.5) < 1e-5).astype(float)
    E = int(A.sum()//2)
    F = sum(1 for a, b, c in itertools.combinations(range(n), 3) if A[a, b] and A[b, c] and A[a, c])
    seen = set(); b0 = 0
    for s in range(n):
        if s in seen: continue
        b0 += 1; st = [s]; seen.add(s)
        while st:
            u = st.pop()
            for v in np.nonzero(A[u])[0]:
                if v not in seen: seen.add(v); st.append(v)
    ev, V = np.linalg.eigh(A)
    Vf = V[:, np.abs(ev-LAM) < 1e-6]
    Pr = Vf @ Vf.T
    # corner rule copied from verify_kagome.py: per-site norm, first minimum in site order.
    # Two sites can sit at distance 0.5 from the box corner; the float tie-break then decides.
    corner = np.array([x0, y0])
    k = int(np.argmin([np.linalg.norm(pos - corner) for pos in P]))
    deg = int(A[k].sum())
    chi = n-E+F
    return dict(V=n, E=E, F=F, b0=b0, chi=chi, beta1=b0-chi, flat=Vf.shape[1], dev=Pr[k, k]-deg, deg=deg)


out = []; w = out.append
w("Kagome twin-patch degeneracy: rebuild from output (specification insufficient)")
w("flat-band target lambda = %+.1f" % LAM)
w("")
w("== patch 1: verify_kagome.py box (Wx = 1.5, Wy = sqrt(3)) ==")
p1 = patch(cx-1.5, cx+1.5, cy-np.sqrt(3.0), cy+np.sqrt(3.0), ALL20)
w("  V=%d E=%d F=%d b0=%d chi=%d beta_1=%d flat=%d corner deg=%d delta=%.12f"
  % (p1['V'], p1['E'], p1['F'], p1['b0'], p1['chi'], p1['beta1'], p1['flat'], p1['deg'], p1['dev']))

w("")
w("== patch 2 search: axis-aligned cuts with V=37, E=60 ==")
classes = {}
xs = np.round(np.arange(-3.0, 0.01, 0.125), 4)
ys = np.round(np.arange(-3.0, 0.01, np.sqrt(3)/8), 4)
for x0 in xs:
    for x1 in np.round(np.arange(0.25, 3.3, 0.125), 4):
        for y0 in ys:
            for y1 in np.round(np.arange(0.0, 3.3, np.sqrt(3)/8), 4):
                if x1-x0 > 4.5 or y1-y0 > 4.5: continue
                if mask(x0, x1, y0, y1).sum() != 37: continue
                r = patch(x0, x1, y0, y1)
                if r['E'] != 60: continue
                key = (r['F'], r['b0'], r['chi'], r['beta1'], r['flat'], round(r['dev'], 6), r['deg'])
                if key not in classes: classes[key] = [(float(x0), float(x1), float(y0), float(y1)), 0]
                classes[key][1] += 1
w("  distinct classes: %d" % len(classes))
for k, (box, cnt) in sorted(classes.items()):
    w("  F=%2d b0=%d chi=%3d beta_1=%2d flat=%d delta=%+.6f deg=%d   boxes=%4d  first box x[%.3f,%.3f] y[%.4f,%.4f]"
      % (k[0], k[1], k[2], k[3], k[4], k[5], k[6], cnt, box[0], box[1], box[2], box[3]))
chi7 = [k for k in classes if k[2] == -7 and k[3] == 8]
w("  classes with chi=-7, beta_1=8: %d ; their deltas: %s" % (len(chi7), sorted(k[5] for k in chi7)))

G1 = (p1['V'], p1['E'], p1['chi'], p1['beta1']) == (41, 68, -7, 8) and round(p1['dev'], 6) == OLD['patch1'][2]
G2 = any(k[5] == OLD['patch2'][2] for k in chi7)
w("")
w("== reconciliation vs audit_provenance.md section 2 (old readings) ==")
w("  G1 patch 1 V=41 E=68 chi=-7 beta_1=8 delta=-2.818878 : %s  (new delta %.6f)" % ("PASS" if G1 else "FAIL", p1['dev']))
w("  G2 a V=37 E=60 chi=-7 beta_1=8 class with delta=-1.819475 : %s  (selection among %d chi=-7 classes)"
  % ("PASS" if G2 else "FAIL", len(chi7)))
txt = "\n".join(out)
print(txt)
if not FALSIFY:
    io.open(NAME + "_results.txt", "w", encoding="utf-8").write(txt + "\n")
    assert G1 and G2, "reconciliation gate FAILED"
else:
    assert not G1 and not G2, "falsification arm did not fire as predicted"
    print("  arm: FIRED as predicted (G1 and G2 both FAIL)")
