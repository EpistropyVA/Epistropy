"""Binary-first alternative to the midpoint lift (`does_the_next_period_plug_in_through_the_body_centre`):
the next period adds ONE BIT per vertex, F2^3 -> F2^4 — no 1/2, no subdivision. T = F ∪ m(F) at K coordinates, vertex k -> (K(k), b_k).
Does T embed linearly in R^4 for some b in {0,1}^7?  Known: T embeds in R^4 as a subcomplex of ∂C(7,4) (`谱序列 ⟦锚:握手环面是Heegaard面⟧`),
so embeddability of the abstract T is not in question; the question is whether the 4-cube vertex set realises it.
Pre-registered FAIL cell: 0/128 (vertex bits cannot resolve the K collisions). Gate: b = 0 (flat, = K map) must FAIL (T does not embed at K).
Read: number of embedding bit vectors; orbits under <phi (Frobenius), complement b -> 1-b>; Hamming weights.
"""
import itertools

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M


def embeds(b):
    V = {k: np.array([*M.coord[k], float(b[k])]) for k in range(7)}
    for t1, t2 in itertools.combinations(M.faces, 2):
        if M.bad_pair(V, t1, t2) or M.bad_pair(V, t2, t1):
            return False
    return True


if __name__ == "__main__":
    assert not embeds((0,) * 7), "gate: flat K map must not embed"
    print("gate: b = 0 (K map, flat) does not embed — ok")
    good = [b for b in itertools.product((0, 1), repeat=7) if embeds(b)]
    print(f"embedding bit vectors {len(good)} / 128")
    phi = lambda b: tuple(b[(k * 4) % 7] for k in range(7))       # b'(2k) = b(k)
    left, orbits = set(good), []
    while left:
        s = left.pop()
        orb, fr = {s}, [s]
        while fr:
            x = fr.pop()
            for y in (phi(x), tuple(1 - v for v in x)):
                if y not in orb:
                    orb.add(y)
                    fr.append(y)
        left -= orb
        orbits.append(orb)
    for o in orbits:
        r = min(o)
        ones = [k for k in range(7) if r[k]]
        print(f"   orbit size {len(o)} · rep {r} · lifted vertices (beta^k) {ones} · their K coords {[M.coord[k] for k in ones]}")


# 补出处（v643）：阳性对照——同一 LP 判据（embeds 的循环：M.faces 两两 bad_pair 双向）作用于三角矩坐标
#   vertex beta^k -> (cos pθ_k, sin pθ_k, cos qθ_k, sin qθ_k), θ_k = 2πk/7, 频率 (p,q) = (1,2), (1,3), (2,3)
#   判据若对一个已知嵌入（∂C(7,4) 的子复形）也报不嵌入，上面的 0/128 就不可信
if __name__ == "__main__":
    EXPECTED = "frequencies (1,2), (1,3), (2,3): all embed"          # 预注册：存档逐字读数

    def embeds_V(V):
        for t1, t2 in itertools.combinations(M.faces, 2):
            if M.bad_pair(V, t1, t2) or M.bad_pair(V, t2, t1):
                return False
        return True

    trig = lambda p, q: {k: np.array([np.cos(2 * np.pi * p * k / 7), np.sin(2 * np.pi * p * k / 7),
                                      np.cos(2 * np.pi * q * k / 7), np.sin(2 * np.pi * q * k / 7)]) for k in range(7)}
    FREQ = ((1, 2), (1, 3), (2, 3))
    res = {pq: embeds_V(trig(*pq)) for pq in FREQ}
    fs = ", ".join(f"({p},{q})" for p, q in FREQ)
    got = f"frequencies {fs}: all embed" if all(res.values()) else f"frequencies {fs}: " + ", ".join(
        f"({p},{q}) {'embeds' if v else 'does not embed'}" for (p, q), v in res.items())
    print(f"positive control (code, 补出处 v643): same LP judge on trig moment coordinates, {got}.")
    print("    MATCH" if got == EXPECTED else f"    MISMATCH 预期 {EXPECTED} 实得 {got}")
