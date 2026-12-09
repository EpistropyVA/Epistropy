"""box_corner_kill.py  (transcript recovery)

What it computes
    Genuinely open W x W x W BCC box (20 local faces per body centre, hopping blocks T(R) from
    face adjacency), direct dense diagonalisation, flat band at lambda = -3 (tolerance 1e-7);
    corner cell (0,0,0), deg 3: dev_corner = Tr[P_flat(corner,corner)] - 3, compared with the
    image-formula prediction corner_pred = 0.013861472526 and delta_inf = 0.013861472502.

Scope
    W in {5,6,7,8,10}; corner stratum only (face/edge strata are other scripts); float64 eigh.
    W = 10 is a 20000 x 20000 dense eigh (the original run took 370.6 s).

Basis
    Cited by product/math/Fano-SC协边流形与边界层析.md, BCC 脚本户口行
    ("审计: scratchpad/box_corner_kill.py + Gemini复跑").
    Code recovered verbatim from the Write tool call in the original run
    (line 38,
    2026-07-03T15:52:20Z; original path was a Temp scratchpad). Lines 1-86 of that file (all
    functions, including its own docstring below) are kept byte-for-byte; only the
    __main__ block is replaced (per-W cache, results file, reconciliation gate, arm).
    The original run output (same transcript, line 42) is kept verbatim as
    box_corner_kill_results_old.txt: it is the only old reading (no _results.txt existed).

Rebuild note
    重建件：v543 按 `box_corner_kill_results_old.txt`（原始输出）复现，同方法、见过旧值
    (same code re-run: one reading plus one re-run, not an independent source).

Reconciliation gate
    Per W: proj and dev_corner must match the old 12-decimal strings exactly; diff_vs_pred
    (at ~1e-13, i.e. float64 noise floor for W >= 7) and maxflatdev are compared with absolute
    tolerances 1e-12 and 1e-13 respectively, because they sit at rounding level and depend on
    the LAPACK build. Timings are not compared.

Usage (segmented; each W is cached in box_corner_kill_cache.json)
    python box_corner_kill.py            # W = 5 6 7 8 (plus any cached W)
    python box_corner_kill.py 10         # W = 10 alone
    python box_corner_kill.py --falsify  # arm, W = 5 6 7 8, writes no file, no cache

Falsification arm
    --falsify zeroes the z-direction hopping blocks T(0,0,+-1) before building the box
    (the box decouples into W independent open W x W slabs). Predicted: the proj and
    dev_corner strings differ from the old reading at every W computed (5,6,7,8); the two
    header lines (corner_pred, delta_inf constants) stay identical.
"""
"""
Adversarial kill-test: genuinely-open W x W x W BOX, corner cell (0,0,0),
deg=3. Compute dev_corner = Tr[P_flat(corner,corner)] - 3 by DIRECT
diagonalization (no images, no bulk kernel). Compare to the image formula
corner_pred = 3*(1+S1) + 3*D2 + T3 and to delta_inf = 0.013861472502.

If the direct open-box corner does NOT converge to the image prediction,
the corner leg of the chain is BROKEN.

Reuses ONLY the T(R) hopping-block construction (the Hamiltonian definition).
"""
import itertools, time
import numpy as np

def enumerate_simplex_faces(i, j, k):
    bc_v = ('bc', i, j, k)
    corners = []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        ox, oy, oz = i + dx, j + dy, k + dz
        corners.append(((ox + oy + oz) % 2, ('c', ox, oy, oz)))
    even = [v for p, v in corners if p == 0]
    odd = [v for p, v in corners if p == 1]
    faces = []
    for tet in (even, odd):
        simplex = [bc_v] + tet
        for combo in itertools.combinations(simplex, 3):
            faces.append(frozenset(combo))
    assert len(faces) == 20
    return faces

def translate_vertex(v, s):
    if v[0] == 'bc':
        return ('bc', v[1]+s[0], v[2]+s[1], v[3]+s[2])
    return ('c', v[1]+s[0], v[2]+s[1], v[3]+s[2])

def translate_face(f, s):
    return frozenset(translate_vertex(v, s) for v in f)

REF_FACES = enumerate_simplex_faces(0,0,0)
def bc_faces(i,j,k):
    return [translate_face(f,(i,j,k)) for f in REF_FACES]

def adjacency_block(fa, fb):
    M = np.zeros((len(fa), len(fb)))
    for a in range(len(fa)):
        for b in range(len(fb)):
            if len(fa[a] & fb[b]) == 2:
                M[a,b] = 1.0
    return M

DISPS = [(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
def build_T():
    f0 = bc_faces(0,0,0)
    return {R: adjacency_block(f0, bc_faces(*R)) for R in DISPS}

def box_corner_dev(T, W):
    """Open in x,y,z (W^3 cells). Corner cell (0,0,0), deg=3."""
    T0=T[(0,0,0)]; Txp,Txm=T[(1,0,0)],T[(-1,0,0)]
    Typ,Tym=T[(0,1,0)],T[(0,-1,0)]; Tzp,Tzm=T[(0,0,1)],T[(0,0,-1)]
    def idx(i,j,k): return (i*W*W + j*W + k)
    ncell=W**3; n=20*ncell
    H=np.zeros((n,n))
    for i in range(W):
        for j in range(W):
            for k in range(W):
                r0=idx(i,j,k)*20
                H[r0:r0+20, r0:r0+20]=T0
                if i+1<W:
                    r1=idx(i+1,j,k)*20
                    H[r0:r0+20,r1:r1+20]=Txp; H[r1:r1+20,r0:r0+20]=Txm
                if j+1<W:
                    r1=idx(i,j+1,k)*20
                    H[r0:r0+20,r1:r1+20]=Typ; H[r1:r1+20,r0:r0+20]=Tym
                if k+1<W:
                    r1=idx(i,j,k+1)*20
                    H[r0:r0+20,r1:r1+20]=Tzp; H[r1:r1+20,r0:r0+20]=Tzm
    evals,evecs=np.linalg.eigh(H)
    dev=np.abs(evals-(-3.0))
    mask=dev<1e-7
    fi=np.where(mask)[0]
    maxdev=float(dev[fi].max()) if fi.size else 0.0
    r0=idx(0,0,0)*20
    V0=evecs[r0:r0+20, fi]
    proj=float(np.real(np.trace(V0@V0.conj().T)))
    return proj-3.0, maxdev, proj

# ---------------------------------------------------------------------------
# replaced __main__ block (rebuild v543)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import io, json, os, re, sys
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    NAME = "box_corner_kill"
    FALSIFY = "--falsify" in sys.argv
    args = [int(a) for a in sys.argv[1:] if a.isdigit()]
    Ws = args if args else [5, 6, 7, 8]
    cache_p = NAME + "_cache.json"
    cache = {} if FALSIFY or not os.path.exists(cache_p) else json.load(io.open(cache_p, encoding="utf-8"))

    T = build_T()
    if FALSIFY:
        T[(0, 0, 1)] = np.zeros_like(T[(0, 0, 1)])
        T[(0, 0, -1)] = np.zeros_like(T[(0, 0, -1)])
    corner_pred = 0.013861472526
    delta_inf = 0.013861472502
    for W in Ws:
        if str(W) in cache:
            continue
        t = time.time()
        dev, md, proj = box_corner_dev(T, W)
        cache[str(W)] = dict(dev=dev, md=md, proj=proj, sec=time.time() - t)
        if not FALSIFY:
            json.dump(cache, io.open(cache_p, "w", encoding="utf-8"), indent=1)
        print("computed W=%d in %.1fs" % (W, time.time() - t), flush=True)

    out = []
    out.append(f"image corner_pred = {corner_pred:.12f}")
    out.append(f"delta_inf         = {delta_inf:.12f}")
    for W in sorted(int(k) for k in cache):
        c = cache[str(W)]
        dev, md, proj = c["dev"], c["md"], c["proj"]
        out.append(f"W={W:>2} dim={20*W**3:>6}: proj={proj:.12f} dev_corner={dev:.12f} "
                   f"diff_vs_pred={dev-corner_pred:+.3e} maxflatdev={md:.1e} ({c['sec']:.1f}s)")
    txt = "\n".join(out)
    print(txt)
    if not FALSIFY:
        io.open(NAME + "_results.txt", "w", encoding="utf-8").write(txt + "\n")

    # ---- reconciliation gate ----
    pat = re.compile(r"W=\s*(\d+) dim=\s*(\d+): proj=(\S+) dev_corner=(\S+) diff_vs_pred=(\S+) maxflatdev=(\S+)")
    def rows(lines):
        r = {}
        for l in lines:
            m = pat.search(l)
            if m:
                r[int(m.group(1))] = m.groups()[1:]
        return r
    old_lines = io.open(NAME + "_results_old.txt", encoding="utf-8").read().rstrip("\n").split("\n")
    old, new = rows(old_lines), rows(out)
    print("")
    print("== reconciliation vs %s_results_old.txt (transcript output) ==" % NAME)
    hdr_same = old_lines[:2] == out[:2]
    print("  header lines identical : %s" % hdr_same)
    exact_ok = 0; exact_n = 0; tol_ok = 0; tol_n = 0; bad = []
    for W in sorted(new):
        if W not in old:
            print("  W=%d : no old value" % W); continue
        o, n = old[W], new[W]
        for k, lab in ((0, "dim"), (1, "proj"), (2, "dev_corner")):
            exact_n += 1
            if o[k] == n[k]: exact_ok += 1
            else: bad.append((W, lab, o[k], n[k]))
        for k, lab, tol in ((3, "diff_vs_pred", 1e-12), (4, "maxflatdev", 1e-13)):
            tol_n += 1
            if abs(float(o[k]) - float(n[k])) <= tol: tol_ok += 1
            else: bad.append((W, lab, o[k], n[k]))
        print("  W=%-2d old proj=%s diff=%s mfd=%s | new proj=%s diff=%s mfd=%s"
              % (W, o[1], o[3], o[4], n[1], n[3], n[4]))
    print("  exact strings (dim, proj, dev_corner) : %d/%d" % (exact_ok, exact_n))
    print("  tolerance values (diff_vs_pred 1e-12, maxflatdev 1e-13) : %d/%d" % (tol_ok, tol_n))
    for b in bad:
        print("  MISMATCH W=%d %s old=%s new=%s" % b)
    missing = sorted(set(old) - set(new))
    if missing:
        print("  not computed in this run (old value unreconciled): W = %s" % missing)
    if not FALSIFY:
        assert hdr_same and not bad, "reconciliation gate FAILED"
        print("  gate: PASS")
    else:
        hit = [W for W in sorted(new) if old[W][1] != new[W][1] and old[W][2] != new[W][2]]
        print("  falsification arm: proj/dev differ at W = %s of computed %s ; header identical %s"
              % (hit, sorted(new), hdr_same))
        assert hit == sorted(new) and hdr_same, "falsification arm did not fire as predicted"
        print("  arm: FIRED as predicted")
