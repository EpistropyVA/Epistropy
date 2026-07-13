"""
W3: Observer-flow study of the intrinsic (fixed, position-independent) face-Voronoi
partition of the rhombic dodecahedron.

Station vertices (8): u in {+-1}^3.
Mid vertices (6): +-2 e_i.
12 rhombic faces, each face = (S1, M_i, S2, M_j) cyclic, side sqrt(3),
diagonals 2 (station-station) and 2*sqrt(2) (mid-mid).

Intrinsic partition per face (2D model S1=(1,0), S2=(-1,0), M1=(0,sqrt2), M2=(0,-sqrt2)):
  S-corner pentagon (attached to S1): [S1, (1/2,sqrt2/2), (0,sqrt2/4), (0,-sqrt2/4), (1/2,-sqrt2/2)]
  S-corner pentagon (attached to S2): mirror x -> -x
  M-corner kite (attached to M1): [M1, (1/2,sqrt2/2), (0,sqrt2/4), (-1/2,sqrt2/2)]
  M-corner kite (attached to M2): mirror y -> -y

This script:
  T0 builds the partition in 3D (isometric affine embedding per face) and checks areas.
  T1 computes the embedded-center (origin) solid-angle reading R0.
  T2 computes single-direction outside-observer readings R(D, what).
  T3 computes direction-averaged flow Rbar(D) via Monte Carlo, and fits convergence to 5/3.
  T4 computes the inside branch R(t, what) approaching each wall type.
"""

import math
import numpy as np

SQRT2 = math.sqrt(2.0)
RNG_SEED = 20260712

# ----------------------------------------------------------------------------
# Geometry: build the 12 faces, each with 3D corner coords, center, orthonormal
# in-plane basis (e_u along S1-S2 diagonal direction, e_v along M_i-M_j diagonal
# direction), and outward unit normal.
# ----------------------------------------------------------------------------

def build_faces():
    faces = []
    for k in range(3):
        others = [x for x in range(3) if x != k]
        i, j = others[0], others[1]
        for si in (1, -1):
            for sj in (1, -1):
                S1 = np.zeros(3); S1[k] = 1.0; S1[i] = si; S1[j] = sj
                S2 = np.zeros(3); S2[k] = -1.0; S2[i] = si; S2[j] = sj
                Mi = np.zeros(3); Mi[i] = 2.0 * si
                Mj = np.zeros(3); Mj[j] = 2.0 * sj
                C = 0.5 * (S1 + S2)
                e_u = S1 - C                       # norm should be exactly 1
                e_v = (Mi - C) / SQRT2              # norm should be exactly 1
                n = np.cross(S2 - S1, Mj - Mi)
                n = n / np.linalg.norm(n)
                if np.dot(n, C) < 0:
                    n = -n
                faces.append(dict(k=k, i=i, j=j, si=si, sj=sj,
                                   S1=S1, S2=S2, Mi=Mi, Mj=Mj, C=C,
                                   e_u=e_u, e_v=e_v, n=n))
    assert len(faces) == 12
    return faces


# 2D region vertex lists (S-pentagons and M-kites), in the S1=(1,0), S2=(-1,0),
# M1=(0,sqrt2), M2=(0,-sqrt2) model.
def region_2d_vertices():
    pentagon_S1 = [
        (1.0, 0.0),
        (0.5, SQRT2 / 2.0),
        (0.0, SQRT2 / 4.0),
        (0.0, -SQRT2 / 4.0),
        (0.5, -SQRT2 / 2.0),
    ]
    pentagon_S2 = [(-x, y) for (x, y) in pentagon_S1]
    kite_M1 = [
        (0.0, SQRT2),
        (0.5, SQRT2 / 2.0),
        (0.0, SQRT2 / 4.0),
        (-0.5, SQRT2 / 2.0),
    ]
    kite_M2 = [(x, -y) for (x, y) in kite_M1]
    return dict(S1=pentagon_S1, S2=pentagon_S2, M1=kite_M1, M2=kite_M2)


def map_region_to_3d(face, verts_2d):
    C, e_u, e_v = face['C'], face['e_u'], face['e_v']
    return [C + x * e_u + y * e_v for (x, y) in verts_2d]


def polygon_area_3d(verts):
    # fan triangulation area (works for planar simple convex polygon)
    v0 = verts[0]
    area = 0.0
    for a in range(1, len(verts) - 1):
        cr = np.cross(verts[a] - v0, verts[a + 1] - v0)
        area += 0.5 * np.linalg.norm(cr)
    return area


def polygon_area_2d(verts):
    x = [p[0] for p in verts]
    y = [p[1] for p in verts]
    n = len(verts)
    s = 0.0
    for a in range(n):
        b = (a + 1) % n
        s += x[a] * y[b] - x[b] * y[a]
    return abs(s) / 2.0


# ----------------------------------------------------------------------------
# Solid angle: van Oosterom-Strackee per triangle, fan triangulation per polygon
# ----------------------------------------------------------------------------

def tri_solid_angle(O, A, B, C):
    a = A - O
    b = B - O
    c = C - O
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    nc = np.linalg.norm(c)
    num = np.dot(a, np.cross(b, c))
    den = na * nb * nc + np.dot(a, b) * nc + np.dot(b, c) * na + np.dot(c, a) * nb
    return 2.0 * math.atan2(num, den)


def polygon_solid_angle(O, verts):
    v0 = verts[0]
    total = 0.0
    for a in range(1, len(verts) - 1):
        total += abs(tri_solid_angle(O, v0, verts[a], verts[a + 1]))
    return total


# ----------------------------------------------------------------------------
# Build the fixed partition once (T0), reused by T1-T4
# ----------------------------------------------------------------------------

def build_partition():
    faces = build_faces()
    verts2d = region_2d_vertices()
    # per face: list of (class, 3d-vertex-list)
    partition = []
    for f in faces:
        regions = []
        for tag, key in (('station', 'S1'), ('station', 'S2'),
                          ('mid', 'M1'), ('mid', 'M2')):
            v3 = map_region_to_3d(f, verts2d[key])
            regions.append((tag, v3))
        partition.append(dict(face=f, regions=regions))
    return partition, verts2d


def main():
    lines = []
    def out(s=""):
        lines.append(s)

    out("=" * 78)
    out("W3 observer-flow study: rhombic dodecahedron intrinsic face-Voronoi partition")
    out("=" * 78)

    partition, verts2d = build_partition()

    # ------------------------------------------------------------------
    # T0
    # ------------------------------------------------------------------
    out("\n----- T0: build intrinsic partition in 3D, verify areas -----")

    expected_pent = 5.0 * SQRT2 / 8.0
    expected_kite = 3.0 * SQRT2 / 8.0
    out(f"Expected pentagon area (S-corner): {expected_pent:.12f}")
    out(f"Expected kite area (M-corner):     {expected_kite:.12f}")

    # 2D shoelace sanity check on the raw region definitions
    area2d_S1 = polygon_area_2d(verts2d['S1'])
    area2d_S2 = polygon_area_2d(verts2d['S2'])
    area2d_M1 = polygon_area_2d(verts2d['M1'])
    area2d_M2 = polygon_area_2d(verts2d['M2'])
    out(f"2D shoelace areas: S1={area2d_S1:.12f} S2={area2d_S2:.12f} "
        f"M1={area2d_M1:.12f} M2={area2d_M2:.12f}")

    t0_pass = True
    tol0 = 1e-11

    # check basis orthonormality for every face
    max_eu_err = 0.0
    max_ev_err = 0.0
    max_orth_err = 0.0
    for f in [p['face'] for p in partition]:
        max_eu_err = max(max_eu_err, abs(np.linalg.norm(f['e_u']) - 1.0))
        max_ev_err = max(max_ev_err, abs(np.linalg.norm(f['e_v']) - 1.0))
        max_orth_err = max(max_orth_err, abs(np.dot(f['e_u'], f['e_v'])))
    out(f"max |e_u|-1 err = {max_eu_err:.3e}, max |e_v|-1 err = {max_ev_err:.3e}, "
        f"max e_u.e_v err = {max_orth_err:.3e}")
    if max_eu_err > tol0 or max_ev_err > tol0 or max_orth_err > tol0:
        t0_pass = False

    # side length check (sqrt3) and diagonal checks (2, 2*sqrt2) on all faces
    side_expected = math.sqrt(3.0)
    max_side_err = 0.0
    max_diag1_err = 0.0
    max_diag2_err = 0.0
    for f in [p['face'] for p in partition]:
        d_S1Mi = np.linalg.norm(f['S1'] - f['Mi'])
        d_MiS2 = np.linalg.norm(f['Mi'] - f['S2'])
        d_S2Mj = np.linalg.norm(f['S2'] - f['Mj'])
        d_MjS1 = np.linalg.norm(f['Mj'] - f['S1'])
        for d in (d_S1Mi, d_MiS2, d_S2Mj, d_MjS1):
            max_side_err = max(max_side_err, abs(d - side_expected))
        max_diag1_err = max(max_diag1_err, abs(np.linalg.norm(f['S1'] - f['S2']) - 2.0))
        max_diag2_err = max(max_diag2_err, abs(np.linalg.norm(f['Mi'] - f['Mj']) - 2.0 * SQRT2))
    out(f"max side-length err (vs sqrt3) = {max_side_err:.3e}")
    out(f"max diagonal1 err (vs 2)       = {max_diag1_err:.3e}")
    out(f"max diagonal2 err (vs 2sqrt2)  = {max_diag2_err:.3e}")
    if max_side_err > tol0 or max_diag1_err > tol0 or max_diag2_err > tol0:
        t0_pass = False

    # per-region 3D area checks
    max_pent_err = 0.0
    max_kite_err = 0.0
    total_area = 0.0
    for p in partition:
        for tag, v3 in p['regions']:
            a3 = polygon_area_3d(v3)
            total_area += a3
            if tag == 'station':
                max_pent_err = max(max_pent_err, abs(a3 - expected_pent))
            else:
                max_kite_err = max(max_kite_err, abs(a3 - expected_kite))
    out(f"max pentagon(3D) area err = {max_pent_err:.3e}")
    out(f"max kite(3D) area err     = {max_kite_err:.3e}")
    out(f"total partition area = {total_area:.12f}  (expected 24*sqrt2 = {24*SQRT2:.12f})")
    if max_pent_err > tol0 or max_kite_err > tol0 or abs(total_area - 24 * SQRT2) > 1e-10:
        t0_pass = False

    out(f"T0 GATE: {'PASS' if t0_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # T1: embedded center reading R0
    # ------------------------------------------------------------------
    out("\n----- T1: embedded (origin) center reading R0 -----")
    O = np.zeros(3)
    station_omegas = []
    mid_omegas = []
    for p in partition:
        for tag, v3 in p['regions']:
            om = polygon_solid_angle(O, v3)
            if tag == 'station':
                station_omegas.append(om)
            else:
                mid_omegas.append(om)

    station_omegas = np.array(station_omegas)
    mid_omegas = np.array(mid_omegas)
    total_omega = station_omegas.sum() + mid_omegas.sum()
    out(f"# station regions = {len(station_omegas)}, # mid regions = {len(mid_omegas)}")
    out(f"total solid angle = {total_omega:.12f}  (expected 4*pi = {4*math.pi:.12f})")
    out(f"station omega values: min={station_omegas.min():.12f} max={station_omegas.max():.12f} "
        f"spread={station_omegas.max()-station_omegas.min():.3e}")
    out(f"mid omega values:     min={mid_omegas.min():.12f} max={mid_omegas.max():.12f} "
        f"spread={mid_omegas.max()-mid_omegas.min():.3e}")

    station_sum0 = station_omegas.sum()
    mid_sum0 = mid_omegas.sum()
    R0 = station_sum0 / mid_sum0
    out(f"per-region station solid angle (each of 24, equal): {station_omegas.mean():.12f}")
    out(f"per-region mid solid angle (each of 24, equal):     {mid_omegas.mean():.12f}")
    out(f"R0 = station_sum/mid_sum = {R0:.12f}")

    known_direction_voronoi = 1.45902
    out(f"known separate direction-Voronoi value (different construction): {known_direction_voronoi}")
    diff_known = R0 - known_direction_voronoi
    out(f"R0 - known_value = {diff_known:.6f}  -> "
        f"{'EQUAL (within 1e-5)' if abs(diff_known) < 1e-5 else 'NOT EQUAL'} (AS-IS; different partitions, no reconciliation expected)")

    t1_pass = (abs(total_omega - 4 * math.pi) < 1e-10
               and (station_omegas.max() - station_omegas.min()) < 1e-9
               and (mid_omegas.max() - mid_omegas.min()) < 1e-9)
    out(f"T1 GATE: {'PASS' if t1_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # T2: outside observer, single directions
    # ------------------------------------------------------------------
    out("\n----- T2: outside observer, single-direction readings R(D, what) -----")

    axes = {
        'station_axis (1,1,1)/sqrt3': np.array([1, 1, 1]) / math.sqrt(3.0),
        'mid_axis (1,0,0)': np.array([1.0, 0.0, 0.0]),
        'face_axis (1,1,0)/sqrt2': np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
    }
    D_list = [2.2, 2.5, 3, 4, 6, 10, 20, 50]

    def compute_reading(c, faces_partition, restrict_visible=True):
        station_sum = 0.0
        mid_sum = 0.0
        n_visible = 0
        for p in faces_partition:
            f = p['face']
            visible = True
            if restrict_visible:
                visible = np.dot(c - f['C'], f['n']) > 0
            if visible:
                n_visible += 1
                for tag, v3 in p['regions']:
                    om = polygon_solid_angle(c, v3)
                    if tag == 'station':
                        station_sum += om
                    else:
                        mid_sum += om
        return station_sum, mid_sum, n_visible

    t2_all_readings = []
    out(f"{'axis':28s} {'D':>6s} {'n_vis_faces':>12s} {'station_sum':>14s} {'mid_sum':>14s} {'R':>12s}")
    for axname, what in axes.items():
        for D in D_list:
            c = D * what
            s_sum, m_sum, nvis = compute_reading(c, partition, restrict_visible=True)
            R = s_sum / m_sum
            t2_all_readings.append(R)
            out(f"{axname:28s} {D:6.2f} {nvis:12d} {s_sum:14.8f} {m_sum:14.8f} {R:12.8f}")

    t2_pass = True
    for axname, what in axes.items():
        for D in D_list:
            c = D * what
            _, _, nvis = compute_reading(c, partition, restrict_visible=True)
            if nvis < 1 or nvis > 11:
                t2_pass = False  # sanity: should be a proper subset for outside observer
    out(f"T2 GATE: {'PASS' if t2_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # T3: direction-averaged flow Rbar(D)
    # ------------------------------------------------------------------
    out("\n----- T3: direction-averaged flow Rbar(D), Monte Carlo N=3000 -----")

    N_MC = 3000
    D_list_3 = [2.5, 3, 4, 6, 10, 20, 50]
    rng = np.random.default_rng(RNG_SEED)
    directions = rng.normal(size=(N_MC, 3))
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

    target = 5.0 / 3.0
    rbar_results = []
    out(f"{'D':>6s} {'Rbar':>14s} {'stderr':>12s} {'Rbar-5/3':>14s}")
    for D in D_list_3:
        Rs = np.empty(N_MC)
        for idx in range(N_MC):
            c = D * directions[idx]
            s_sum, m_sum, _ = compute_reading(c, partition, restrict_visible=True)
            Rs[idx] = s_sum / m_sum
        mean_R = Rs.mean()
        stderr_R = Rs.std(ddof=1) / math.sqrt(N_MC)
        rbar_results.append((D, mean_R, stderr_R))
        out(f"{D:6.2f} {mean_R:14.8f} {stderr_R:12.2e} {mean_R - target:14.8f}")

    # fit (Rbar(D) - 5/3) against 1/D and 1/D^2, single coefficient, least squares through origin
    Ds = np.array([r[0] for r in rbar_results])
    Ys = np.array([r[1] - target for r in rbar_results])
    x1 = 1.0 / Ds
    x2 = 1.0 / Ds ** 2
    c1 = np.dot(x1, Ys) / np.dot(x1, x1)
    resid1 = Ys - c1 * x1
    rss1 = np.dot(resid1, resid1)
    c2 = np.dot(x2, Ys) / np.dot(x2, x2)
    resid2 = Ys - c2 * x2
    rss2 = np.dot(resid2, resid2)
    out(f"\nFit (Rbar(D)-5/3) ~ c1 * (1/D):    c1 = {c1:.8f}, RSS = {rss1:.3e}")
    out(f"Fit (Rbar(D)-5/3) ~ c2 * (1/D^2):  c2 = {c2:.8f}, RSS = {rss2:.3e}")
    better_fit = "1/D" if rss1 < rss2 else "1/D^2"
    out(f"Better fit: {better_fit}")

    t3_pass = True
    # check monotonic-ish convergence toward target as D grows (last D should be closest)
    diffs = [abs(r[1] - target) for r in rbar_results]
    if diffs[-1] > diffs[0]:
        t3_pass = False
    out(f"T3 GATE: {'PASS' if t3_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # T4: inside branch
    # ------------------------------------------------------------------
    out("\n----- T4: inside branch R(t, what) approaching each wall type -----")

    exit_distances = {
        'station_axis (1,1,1)/sqrt3': math.sqrt(3.0),
        'mid_axis (1,0,0)': 2.0,
        'face_axis (1,1,0)/sqrt2': math.sqrt(2.0),
    }
    ratios = [0.0, 0.25, 0.5, 0.75, 0.9]

    t4_pass = True
    out(f"{'axis':28s} {'t/exit':>8s} {'t':>10s} {'station_sum':>14s} {'mid_sum':>14s} {'R':>12s}")
    t4_results = {}
    for axname, what in axes.items():
        exit_d = exit_distances[axname]
        t4_results[axname] = []
        for ratio in ratios:
            t = ratio * exit_d
            c = t * what
            # all faces are visible from an interior point of a convex body:
            # the outside half-space visibility test (c-C).n>0 is only meaningful
            # for observers outside each face's plane, so it is bypassed here.
            s_sum, m_sum, nvis = compute_reading(c, partition, restrict_visible=False)
            if nvis != 12:
                t4_pass = False
            R = s_sum / m_sum
            t4_results[axname].append((ratio, t, R))
            out(f"{axname:28s} {ratio:8.2f} {t:10.6f} {s_sum:14.8f} {m_sum:14.8f} {R:12.8f}")

    # sanity: ratio=0 should reproduce R0
    for axname in axes:
        ratio0_R = t4_results[axname][0][2]
        if abs(ratio0_R - R0) > 1e-9:
            t4_pass = False
    out(f"T4 GATE: {'PASS' if t4_pass else 'FAIL'}")

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------
    out("\n" + "=" * 78)
    out("SUMMARY")
    out("=" * 78)
    out(f"R0 (embedded center reading) = {R0:.12f}")

    all_readings = list(t2_all_readings)
    for axname in axes:
        for (ratio, t, R) in t4_results[axname]:
            all_readings.append(R)
    all_readings.append(R0)
    lo, hi = min(all_readings), max(all_readings)
    out(f"Interval of readings encountered across T2-T4: [{lo:.8f}, {hi:.8f}]")
    out(f"Reference points: R0 = {R0:.8f}, R_face (intrinsic area ratio) = {5/3:.8f}")

    out("\nRbar(D) table (direction-averaged, Monte Carlo N=3000, seed=%d):" % RNG_SEED)
    for D, mean_R, stderr_R in rbar_results:
        out(f"  D={D:6.2f}  Rbar={mean_R:.8f}  stderr={stderr_R:.2e}")
    out(f"Fitted convergence power: better fit = {better_fit} "
        f"(c1={c1:.6f} RSS={rss1:.3e} vs c2={c2:.6f} RSS={rss2:.3e})")

    # monotonic bracket check: does R flow monotonically from R0 toward 5/3 under
    # direction averaging as D increases from just-outside to infinity?
    rbar_vals = [r[1] for r in rbar_results]
    diffs_to_target = [abs(v - target) for v in rbar_vals]
    monotonic_decrease = all(diffs_to_target[k] >= diffs_to_target[k + 1] - 1e-9
                              for k in range(len(diffs_to_target) - 1))
    brackets = (min(rbar_vals + [R0]) <= target <= max(rbar_vals + [R0])) or \
               (lo <= target <= hi)
    out(f"\nDoes the flow bracket [R0 ... 5/3] monotonically under direction averaging? "
        f"{'YES' if (monotonic_decrease) else 'NO'} (AS-IS)")
    out(f"(Rbar(D) sequence monotonically approaches 5/3 as D grows: {monotonic_decrease}; "
        f"5/3 lies within encountered interval: {lo <= target <= hi})")

    out("\nOverall gates: T0=%s T1=%s T2=%s T3=%s T4=%s" % (
        'PASS' if t0_pass else 'FAIL',
        'PASS' if t1_pass else 'FAIL',
        'PASS' if t2_pass else 'FAIL',
        'PASS' if t3_pass else 'FAIL',
        'PASS' if t4_pass else 'FAIL',
    ))

    text = "\n".join(lines)
    print(text)

    out_path = r"d:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\角亏格与边界微扰\w3_observer_flow_results.txt"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
