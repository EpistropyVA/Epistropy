"""R^6 = C^3: the metric of the regular 6-simplex cannot tell the handshake torus's two colours / three families apart.
Does a non-metric structure (the Kähler form omega of a complex structure) still carry it?

Vertices z_k = (zeta^{f k})_{f in S} in C^3, zeta = e^{2 pi i/7}. omega(u, v) = Im <u, v>_herm = sum_f Im(conj(u_f) v_f).
Signed symplectic area of triangle (a, b, c) taken in the cyclic order a -> b -> c given by the face list.
T = A ∪ B, A = {i, i+1, i+3}, B = {i, i+2, i+3}, faces listed in that order.
Pre-registered:
    H1  S = {1,2,4}: all 21 squared distances equal (= 7); all 14 metric triangle areas equal
    H2  S = {1,2,4}: omega takes one value on all A faces and one on all B faces, opposite in sign, magnitude a rational multiple of sqrt 7
    H3  x -> 2x (Frobenius) preserves omega on every face; x -> -x sends omega(face) to -omega(image face)
    X1  falsification: S = {1,2,3} used as complex coordinates: omega is NOT constant-and-opposite on A / B
"""
import itertools

import numpy as np

N = 7
zeta = np.exp(2j * np.pi / N)
A = [(i % N, (i + 1) % N, (i + 3) % N) for i in range(N)]
B = [(i % N, (i + 2) % N, (i + 3) % N) for i in range(N)]


def Z(S):
    return np.array([[zeta ** (f * k) for f in S] for k in range(N)])


def omega(P, tri):
    a, b, c = tri
    u, v = P[b] - P[a], P[c] - P[a]
    return float(np.sum(np.imag(np.conj(u) * v))) / 2


def metric_area(P, tri):
    a, b, c = tri
    u, v = P[b] - P[a], P[c] - P[a]
    uu, vv, uv = np.vdot(u, u).real, np.vdot(v, v).real, np.vdot(u, v).real
    return np.sqrt(max(uu * vv - uv * uv, 0)) / 2


def report(S, tag):
    P = Z(S)
    d2 = sorted({round(float(np.vdot(P[i] - P[j], P[i] - P[j]).real), 9) for i, j in itertools.combinations(range(N), 2)})
    ma = sorted({round(metric_area(P, t), 9) for t in A + B})
    wa = sorted({round(omega(P, t), 9) for t in A})
    wb = sorted({round(omega(P, t), 9) for t in B})
    print(f"{tag} S={S}: squared distances {d2} · metric areas {ma}")
    print(f"   omega on A faces {wa} · on B faces {wb} · omega/sqrt7: A {[round(x / np.sqrt(7), 9) for x in wa]} B {[round(x / np.sqrt(7), 9) for x in wb]}")
    return P, wa, wb


if __name__ == "__main__":
    P, wa, wb = report((1, 2, 4), "H1/H2")
    h2 = len(wa) == 1 and len(wb) == 1 and abs(wa[0] + wb[0]) < 1e-9 and abs(wa[0]) > 1e-9
    print(f"H2 one value per colour, opposite sign: {h2}")
    # H3
    face = {tuple(sorted(t)): t for t in A + B}

    def oriented_image(t, g):
        img = tuple(g(x) % N for x in t)
        key = tuple(sorted(img))
        ref = face[key]
        # parity of img relative to the listed cyclic order ref
        pos = [ref.index(x) for x in img]
        cyc = (pos[1] - pos[0]) % 3 == 1
        return ref, (1 if cyc else -1)

    ok2 = ok_m1 = True
    for t in A + B:
        r, s = oriented_image(t, lambda x: 2 * x)
        ok2 &= abs(omega(P, t) - s * omega(P, r)) < 1e-9
        r, s = oriented_image(t, lambda x: -x)
        ok_m1 &= abs(omega(P, t) + s * omega(P, r)) < 1e-9
    print(f"H3 x->2x preserves omega: {ok2} · x->-x reverses omega: {ok_m1}")
    _, wa3, wb3 = report((1, 2, 3), "X1")
    x1 = len(wa3) == 1 and len(wb3) == 1 and abs(wa3[0] + wb3[0]) < 1e-9 and abs(wa3[0]) > 1e-9
    print(f"X1 S={{1,2,3}} also separates colours cleanly: {x1} (predicted False)")


# 补出处（v643）：在 T 的整系数基本闭链（相容定向）上读带号 omega —— 每个 S 下 A 面、B 面各几个值、符号集、omega(T) 总和（原存档手附段，出自 _eda.py）
if __name__ == "__main__":
    import sympy as sp

    # 预注册：存档手附段逐字值（运行前写入，不随读数改）
    EXPECT_SIGNED = {
        (1, 2, 4): "S=(1, 2, 4): signed omega on oriented T: A [1.984313] B [-1.984313] · signs {1, -1} · total omega(T) = 0.0",
        (1, 2, 3): "S=(1, 2, 3): signed omega on oriented T: A [0.661438] B [-0.661438] · signs {1, -1} · total omega(T) = 0.0",
        (1, 2): "S=(1, 2): signed omega on oriented T: A [1.322876] B [-1.322876] · signs {1, -1} · total omega(T) = 0.0",
    }
    faces_T = [tuple(sorted(t)) for t in A + B]
    edges_T = sorted({e for f in faces_T for e in itertools.combinations(f, 2)})
    ei_T = {e: i for i, e in enumerate(edges_T)}
    d2_T = sp.zeros(len(edges_T), len(faces_T))
    for j, (a, b, c) in enumerate(faces_T):
        d2_T[ei_T[(b, c)], j] += 1
        d2_T[ei_T[(a, c)], j] -= 1
        d2_T[ei_T[(a, b)], j] += 1
    ns_T = d2_T.nullspace()
    assert len(ns_T) == 1
    z_T = [int(x) for x in ns_T[0] / ns_T[0][0]]
    for S in EXPECT_SIGNED:
        P_S = Z(S)
        vals = [s * omega(P_S, f) for f, s in zip(faces_T, z_T)]
        signs = {int(np.sign(round(v, 9))) for v in vals}
        got = (f"S={S}: signed omega on oriented T: A {sorted({round(v, 6) for v in vals[:7]})} "
               f"B {sorted({round(v, 6) for v in vals[7:]})} · signs {signs} · total omega(T) = {round(sum(vals), 6)}")
        print(got)
        want = EXPECT_SIGNED[S]
        print(f"   补出处 S={S}: " + ("MATCH" if got == want else f"MISMATCH 预期 {want!r} 实得 {got!r}"))
