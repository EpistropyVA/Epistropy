"""Which complex singularity sets the real-space decay of the E=-3 flat-band projector kernel P(R)?

Model: 20-band face-adjacency Bloch Hamiltonian H(z) = T0 + sum_i (T_{+e_i} z_i + T_{-e_i}/z_i), z_i = e^{i k_i}
(blocks from prime_generation_L_scan.build_transfer_blocks_L3; only on-site and axis hops are nonzero).
Convention: P(R) = (2pi)^-3 int P(k) e^{-i k.R} dk  =>  along R=(n,n,n) on z=(t,t,t) the phase is t^{-3n}.
Since -3 is a semisimple 6-fold eigenvalue for all z, P(z) = q(H(z))/G(z) with G(z)=G(-3;z) = e_14(eig(H+3)),
so P is rational and singular only on V(G). Theory tested: decay rate along R = support function h_B(R) of the
complement component B of the amoeba of G containing 0; by the O_h symmetry of G (permutations, z_i -> 1/z_i)
and convexity of B, h_B(111)=3 s*, h_B(110)=2 b*, h_B(100)=a*, with s*,b*,a* the first amoeba hit along
(s,s,s), (b,b,0), (a,0,0).

Sections: C3 toy (sawtooth chain) | C1 real grid 32^3, 48^3 | amoeba rays | contour-shifted decay (C2 + kappa).
Run: python which_complex_singularity_sets_the_flat_band_projector_decay.py  -> *_results.txt, cache *_cache.json
(heavy section resumable per (direction, N, shift) item).
"""
import os, sys, json, math, time
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prime_generation_L_scan as PL

CACHE = os.path.join(HERE, 'which_complex_singularity_sets_the_flat_band_projector_decay_cache.json')
OUT = os.path.join(HERE, 'which_complex_singularity_sets_the_flat_band_projector_decay_results.txt')
T = {R: np.asarray(b, float) for R, b in PL.build_transfer_blocks_L3().items() if np.abs(b).sum() > 0}
assert set(T) == {(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}
LINES = []


def emit(s=''):
    print(s, flush=True); LINES.append(s)


def Hz(z):
    z = np.asarray(z, complex)
    H = np.broadcast_to(T[(0, 0, 0)], z.shape[:-1] + (20, 20)).astype(complex).copy()
    for i in range(3):
        e = [0, 0, 0]; e[i] = 1; em = [0, 0, 0]; em[i] = -1
        H += z[..., i, None, None] * T[tuple(e)] + (1 / z[..., i])[..., None, None] * T[tuple(em)]
    return H


def G(z):
    """G(-3;z) = product of the 14 eigenvalues of H(z)+3 of largest modulus (the other 6 are exactly 0)."""
    ev = np.linalg.eigvals(Hz(z) + 3 * np.eye(20))
    idx = np.argsort(np.abs(ev), axis=-1)[..., 6:]
    return np.prod(np.take_along_axis(ev, idx, -1), -1)


def riesz(z):
    """Riesz projector onto ker(H(z)+3) (semisimple): P = R (L R)^-1 L, R right / L left null vectors."""
    B = Hz(z) + 3 * np.eye(20)
    U, S, Vh = np.linalg.svd(B)
    R = np.conj(np.swapaxes(Vh[..., -6:, :], -1, -2))
    L = np.conj(np.swapaxes(U[..., :, -6:], -1, -2))
    return R @ np.linalg.solve(L @ R, L), S[..., -7]


# ---------------------------------------------------------------- C3 toy
def c3_toy():
    emit('## C3 toy: sawtooth chain, base hop t=1, apex hop sqrt2, apex onsite 0')
    emit('   H(z) = [[z+1/z, sqrt2(1+1/z)],[sqrt2(1+z), 0]]; flat E=-2, other band E=2+z+1/z.')
    emit('   P = (H-E2)/(E1-E2), denominator -(z^2+4z+1)/z: poles z=-2+-sqrt3; amoeba component of 0 = (log(2-sqrt3), log(2+sqrt3))')
    emit('   hand: kappa = h_B(+1) = log(2+sqrt3) = %.9f, ratio -> 2-sqrt3 = %.9f, simple pole in 1D => no power prefactor'
         % (math.log(2 + math.sqrt(3)), 2 - math.sqrt(3)))
    N = 512; k = 2 * np.pi * np.arange(N) / N; z = np.exp(1j * k); s2 = math.sqrt(2)
    H = np.zeros((N, 2, 2), complex); H[:, 0, 0] = z + 1 / z; H[:, 0, 1] = s2 * (1 + 1 / z); H[:, 1, 0] = s2 * (1 + z)
    ev, V = np.linalg.eigh(H); assert np.allclose(ev[:, 0], -2)
    Pk = V[:, :, :1] @ np.conj(np.swapaxes(V[:, :, :1], 1, 2))
    Pn = np.fft.fft(Pk, axis=0) / N  # sum_k P(k) e^{-i k n}
    nr = [np.linalg.norm(Pn[n]) for n in range(0, 16)]
    rat = [nr[n + 1] / nr[n] for n in range(1, 14)]
    emit('   numeric N=512: ratios n=1..13: ' + ' '.join('%.9f' % r for r in rat))
    ok = abs(rat[-1] - (2 - math.sqrt(3))) < 1e-6
    emit('   C3 %s (|last ratio - (2-sqrt3)| = %.2e)' % ('PASS' if ok else 'FAIL', abs(rat[-1] - (2 - math.sqrt(3)))))
    return ok


# ---------------------------------------------------------------- C1 real grid
def real_grid(N, ns):
    k = 2 * np.pi * np.arange(N) / N
    out = {n: np.zeros((20, 20), complex) for n in ns}
    for a in range(N):
        kk = np.stack(np.meshgrid(k[a:a + 1], k, k, indexing='ij'), -1).reshape(-1, 3)
        ev, V = np.linalg.eigh(Hz(np.exp(1j * kk)))
        idx = np.argsort(np.abs(ev + 3), -1)[:, :6]
        Vf = np.take_along_axis(V, idx[:, None, :], 2)
        Pk = Vf @ np.conj(np.swapaxes(Vf, 1, 2))
        for R in ns:
            out[R] += np.einsum('m,mij->ij', np.exp(-1j * kk @ np.array(R, float)), Pk)
    return {R: out[R] / N ** 3 for R in ns}


def c1():
    emit('## C1: real 3D k-grid, eigh, 6 eigenvectors nearest -3; ||P(n,n,n)||_F')
    ref = [0.0091, 0.0130, 0.0145]; ok = True
    for N in (32, 48):
        ns = [(n, n, n) for n in range(5)]
        P = real_grid(N, ns); nr = [np.linalg.norm(P[R]) for R in ns]
        rat = [nr[i + 1] / nr[i] for i in range(1, 4)]
        emit('   N=%d norms n=0..4: %s' % (N, ' '.join('%.6e' % v for v in nr)))
        emit('   N=%d ratios 1->2,2->3,3->4: %s' % (N, ' '.join('%.6f' % r for r in rat)))
        ok &= all(abs(a - b) < 6e-5 for a, b in zip(rat, ref))
    emit('   C1 %s vs 0.0091/0.0130/0.0145' % ('PASS' if ok else 'FAIL'))
    return ok


# ---------------------------------------------------------------- amoeba rays
M = 64; U1 = np.exp(2j * np.pi * np.arange(M) / M)


def roots_line(dirv, ph):
    z = np.stack([U1 ** d * np.exp(1j * p) for d, p in zip(dirv, ph)], -1)
    c = np.fft.fft(G(z)) / M; K = 14 * sum(dirv)
    a = np.array([c[j % M] for j in range(-K, K + 1)])
    nz = np.nonzero(np.abs(a) > 1e-9 * np.abs(a).max())[0]; a = a[nz[0]:nz[-1] + 1]
    return np.roots(a[::-1])


def smin(dirv, ph):
    return np.min(np.abs(np.log(np.abs(roots_line(dirv, ph)))))


def amoeba():
    emit('## Amoeba of G(-3;z): first hit along rays; z=(t e^{i0}, t^{d2} e^{i al}, t^{d3} e^{i be}), scan (al,be) 41x41 + Nelder-Mead')
    z0 = np.array([0.3 + 0.8j, -1.1 + 0.2j, 0.5 - 1.7j])
    emit('   symmetry check |G(z)-G(sigma z)|/|G|: inv z1 %.1e | swap12 %.1e | cycle %.1e | z1->-z1 %.1e (not a symmetry) | all->-z %.1e'
         % tuple(abs(G(w) - G(z0)) / abs(G(z0)) for w in [
             [1 / z0[0], z0[1], z0[2]], [z0[1], z0[0], z0[2]], [z0[2], z0[0], z0[1]], [-z0[0], z0[1], z0[2]], -z0]))
    r3 = 2 + math.sqrt(3); rf = (19 + 2 * math.sqrt(78)) / 7; ra = (11 + 3 * math.sqrt(13)) / 2
    exact = {(1, 1, 1): ('log r3, r3=2+sqrt3 (z^2-4z+1)', math.log(r3)),
             (1, 1, 0): ('log rho_f, rho_f=(19+2sqrt78)/7 (7z^2-38z+7)', math.log(rf)),
             (1, 0, 0): ('log rho_a, rho_a=(11+3sqrt13)/2 (z^2-11z+1)', math.log(ra))}
    res = {}
    for dirv in [(1, 1, 1), (1, 1, 0), (1, 0, 0)]:
        grid = np.linspace(0, np.pi, 41); best = (9, None)
        for al in grid:
            for be in grid:
                s = smin(dirv, (0, al, be))
                if s < best[0]: best = (s, (al, be))
        # all grid minima within 1e-6 of best (degeneracy of minimizer)
        o = minimize(lambda p: smin(dirv, (0, p[0], p[1])), best[1], method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-14))
        r = roots_line(dirv, (0, *o.x)); r = r[np.argsort(np.abs(np.log(np.abs(r))))]
        nm, ex = exact[dirv]
        emit('   ray %s: s_min=%.12f at phases(al,be)=(%.6f,%.6f); nearest roots t=%s' % (
            dirv, o.fun, o.x[0] % (2 * np.pi), o.x[1] % (2 * np.pi), ', '.join('%.8f%+.1ej' % (x.real, x.imag) for x in r[:2])))
        emit('        identified %s = %.12f  (diff %.1e)' % (nm, ex, o.fun - ex))
        res[dirv] = ex
    # direct zero checks at the exact points (the deck image of each hit point)
    for zp, nm in [((r3,) * 3, '(r3,r3,r3)'), ((rf, rf, 1.0), '(rho_f,rho_f,1)'), ((-rf, -rf, -1.0), '(-rho_f,-rho_f,-1) [hit point]'),
                   ((ra, 1.0, 1.0), '(rho_a,1,1)'), ((-ra, -1.0, -1.0), '(-rho_a,-1,-1) [hit point]')]:
        zp = np.array(zp, complex)
        emit('   |G| at %s = %.2e  (|G| at |z| same moduli, generic phase: %.2e)' % (
            nm, abs(G(zp)), abs(G(np.abs(zp) * np.exp(1j * np.array([0.3, 0.7, 1.1]))))))
    return res


# ---------------------------------------------------------------- contour-shifted decay
def shifted_kernel(dirv, N, x, nmax):
    """P(n*dirv) e^{x.(n dirv)} for n=0..nmax from an N^3 FFT on the torus |z_i|=e^{x_i}."""
    k = 2 * np.pi * np.arange(N) / N
    acc = np.zeros((nmax + 1, 20, 20), complex); smin_ = np.inf
    Rs = np.array([[n * d for d in dirv] for n in range(nmax + 1)], float)
    for a in range(N):
        kk = np.stack(np.meshgrid(k[a:a + 1], k, k, indexing='ij'), -1).reshape(-1, 3)
        Pz, s7 = riesz(np.exp(np.array(x) + 1j * kk)); smin_ = min(smin_, s7.min())
        acc += (np.exp(-1j * Rs @ kk.T) @ Pz.reshape(-1, 400)).reshape(-1, 20, 20)
    return acc / N ** 3, smin_


def decay(ex):
    emit('## Contour-shifted decay: torus |z_i|=e^{x_i}, x = theta * (boundary point), Riesz projector via SVD null spaces')
    cache = json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}
    bpt = {(1, 1, 1): lambda s: (s, s, s), (1, 1, 0): lambda s: (s, s, 0.0), (1, 0, 0): lambda s: (s, 0.0, 0.0)}
    nmax = {(1, 1, 1): 24, (1, 1, 0): 30, (1, 0, 0): 40}
    items = [(d, N, th) for d in [(1, 1, 1), (1, 1, 0), (1, 0, 0)] for (N, th) in [(48, 0.0), (48, 0.8), (64, 0.8)]]
    for d, N, th in items:
        key = '%s|%d|%.2f' % (d, N, th)
        if key in cache: continue
        t0 = time.time(); x = bpt[d](th * ex[d])
        A, s7 = shifted_kernel(d, N, x, nmax[d])
        nr = [float(np.linalg.norm(A[n])) - 0 for n in range(nmax[d] + 1)]
        # log||P(n d)|| = log nr - x.(n d)
        lp = [math.log(nr[n]) - n * float(np.dot(x, d)) for n in range(nmax[d] + 1)]
        cache[key] = dict(logP=lp, min_sigma7=float(s7), sec=time.time() - t0)
        json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
        print('done', key, '%.1fs' % (time.time() - t0), flush=True)
    kap = {}
    for d in [(1, 1, 1), (1, 1, 0), (1, 0, 0)]:
        kth = sum(d) * ex[d]
        emit('   direction %s: predicted kappa = h_B = %.10f, ratio e^-kappa = %.8f' % (d, kth, math.exp(-kth)))
        L = {}
        for N, th in [(48, 0.0), (48, 0.8), (64, 0.8)]:
            c = cache['%s|%d|%.2f' % (d, N, th)]; L[(N, th)] = np.array(c['logP'])
            emit('     N=%d theta=%.1f min sigma_7=%.2e  log10||P(n d)|| n=0,4,8,..: %s' % (
                N, th, c['min_sigma7'], ' '.join('%.3f' % (v / math.log(10)) for v in c['logP'][::4])))
        a, b = L[(48, 0.8)], L[(64, 0.8)]; nm = len(a) - 1
        gridagree = np.max(np.abs(a - b)); lowagree = np.max(np.abs(a[:5] - L[(48, 0.0)][:5]))
        emit('     max|logP(48)-logP(64)| (shifted) = %.1e ; max|shifted-unshifted| n<=4 = %.1e' % (gridagree, lowagree))
        lr = -(b[1:] - b[:-1])  # kappa_n = -log(P(n+1)/P(n)), n=0..nm-1
        ns = np.arange(nm)
        emit('     ratios n->n+1 (n=1..6): %s ; ... n=%d->%d: %.8f' % (
            ' '.join('%.6f' % math.exp(-v) for v in lr[1:7]), nm - 1, nm, math.exp(-lr[-1])))
        # extrapolation: kappa_n = kappa + alpha*log(1+1/n) + c2/n^2 + c3/n^3 (least squares, n >= nm/3)
        sel = ns >= max(3, nm // 3); n_ = ns[sel].astype(float)
        X = np.stack([np.ones_like(n_), np.log1p(1 / n_), 1 / n_ ** 2, 1 / n_ ** 3], 1)
        co, *_ = np.linalg.lstsq(X, lr[sel], rcond=None)
        X2 = X[:, :3]; co2, *_ = np.linalg.lstsq(X2, lr[sel], rcond=None)
        emit('     fit kappa_n = kappa + alpha log(1+1/n) + c2/n^2 (+c3/n^3), n in [%d,%d]: kappa=%.8f alpha=%.4f | 3-term: kappa=%.8f alpha=%.4f'
             % (n_[0], n_[-1], co[0], co[1], co2[0], co2[1]))
        emit('     one-step fit - kappa_pred = %.2e  [superseded by far-field section: one-step ratios carry the (-1)^n beat on (100) and the transient on (110)]' % (co[0] - kth))
        kap[d] = (co[0], kth, co[1])
    return kap


def decay_far(ex):
    emit('## Far-field refinement: theta=0.9, N=64 and 96, n up to 60; two-step kappa_n := -(1/2) log(P(n+2)/P(n))')
    emit('   (two-step removes the (-1)^n beat from the pair of minimal points z and -z on the same torus fibre)')
    cache = json.load(open(CACHE, encoding='utf-8')) if os.path.exists(CACHE) else {}
    bpt = {(1, 1, 1): lambda s: (s, s, s), (1, 1, 0): lambda s: (s, s, 0.0), (1, 0, 0): lambda s: (s, 0.0, 0.0)}
    NM = 60; out = {}
    for d in [(1, 1, 1), (1, 1, 0), (1, 0, 0)]:
        for N in (64, 96):
            key = '%s|%d|0.90|far' % (d, N)
            if key in cache: continue
            t0 = time.time(); x = bpt[d](0.9 * ex[d])
            A, s7 = shifted_kernel(d, N, x, NM)
            cache[key] = dict(logP=[math.log(float(np.linalg.norm(A[n]))) - n * float(np.dot(x, d)) for n in range(NM + 1)],
                              min_sigma7=float(s7), sec=time.time() - t0)
            json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
            print('done', key, '%.1fs' % (time.time() - t0), flush=True)
    for d in [(1, 1, 1), (1, 1, 0), (1, 0, 0)]:
        kth = sum(d) * ex[d]
        a = np.array(cache['%s|64|0.90|far' % (d,)]['logP']); b = np.array(cache['%s|96|0.90|far' % (d,)]['logP'])
        k2 = -(b[2:] - b[:-2]) / 2; n = np.arange(len(k2)).astype(float)
        emit('   %s: kappa_pred=%.8f | max_{n<=58}|logP64-logP96|=%.1e | kappa_n at n=10,20,30,40,50,58: %s' % (
            d, kth, np.max(np.abs(a - b)[:59]), ' '.join('%.6f' % k2[i] for i in (10, 20, 30, 40, 50, 58))))
        emit('      (n+1)(kappa_n - kappa_pred) [-> alpha if prefactor n^-alpha] at n=10,20,30,40,50,58: %s' % (
            ' '.join('%.4f' % ((i + 1) * (k2[i] - kth)) for i in (10, 20, 30, 40, 50, 58))))
        sel = (n >= 30) & (n <= 56); m_ = n[sel] + 1  # (110) has a transient bump up to n~25 (see (n+1)(...) row)
        X = np.stack([np.ones_like(m_), 1 / m_, 1 / m_ ** 2, 1 / m_ ** 3], 1)
        co, *_ = np.linalg.lstsq(X, k2[sel], rcond=None)
        co3, *_ = np.linalg.lstsq(X[:, :3], k2[sel], rcond=None)
        emit('      fit kappa_n = kappa + c1/(n+1) + c2/(n+1)^2 (+c3/(n+1)^3), n in [30,56]: kappa=%.9f c1=%.4f | 3-term kappa=%.9f c1=%.4f | diff vs pred %.1e / %.1e'
             % (co[0], co[1], co3[0], co3[1], co[0] - kth, co3[0] - kth))
        out[d] = (co3[0], kth, co3[1])
    return out


if __name__ == '__main__':
    t0 = time.time()
    emit('# which_complex_singularity_sets_the_flat_band_projector_decay')
    ok3 = c3_toy(); ok1 = c1(); ex = amoeba(); decay(ex); kap = decay_far(ex)
    ok2 = all(abs(k[0] - k[1]) < 2e-3 for d, k in kap.items() if d != (1, 1, 1))
    ok111 = abs(kap[(1, 1, 1)][0] - kap[(1, 1, 1)][1]) < 2e-3
    head = 'C1 %s | C2 %s (3-term far fit within 2e-3 on (110),(100)) | C3 %s | kappa(111) fit %.6f vs 3 log r3 = %.6f (%s)' % (
        'PASS' if ok1 else 'FAIL', 'PASS' if ok2 else 'FAIL', 'PASS' if ok3 else 'FAIL',
        kap[(1, 1, 1)][0], kap[(1, 1, 1)][1], 'match' if ok111 else 'MISMATCH')
    emit(head); emit('elapsed %.0fs' % (time.time() - t0))
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(head + '\nScope: E=-3 flat-band Riesz projector of the 20-band face-adjacency Bloch H; float64; '
                'amoeba via univariate roots on rays + Nelder-Mead over phases; decay via contour-shifted FFT.\n\n')
        f.write('\n'.join(LINES) + '\n')
