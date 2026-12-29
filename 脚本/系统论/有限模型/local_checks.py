"""仅验面方程、传递及指定对照，不导入旧实验。"""
from collections import deque
from itertools import combinations
from pathlib import Path
import sys

_scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_scripts))
from experiment import Experiment


def rank(rows):
    basis = {}
    for x in rows:
        while x:
            k = x.bit_length()
            if k not in basis:
                basis[k] = x
                break
            x ^= basis[k]
    return len(basis)


def face(s):
    return frozenset(map(int, s))


def transfer(frame, target):
    assert len(set(frame) & target) == 2
    new, = target.difference(frame)
    return ''.join(str(i if i in target else new) for i in frame)


def walk(path, colors):
    frame = '013'
    for token in path.split():
        assert face(token) in colors
        frame = transfer(tuple(map(int, frame)), face(token))
    return frame


def main():
    paths = {
        '023 013': '013',
        '023 235 356 346 134 013': '013',
        '023 235 245 124 134 013': '130',
        '023 602 460 346 134 013': '301',
    }
    with Experiment(__file__, goal="复核两点校验及三条闭路",
                    scope="固定十四面，𝔽₂；对偶图逐步换框，锥顶固定",
                    method="边空间的方程行消元，固定起框的可达态闭包") as e:
        e.register('zero', '全零边通过面检及比较')
        e.register('rank', '面检秩13，并入比较秩15，顶点差空间维6且包含于联合解空间')
        e.register('redundancy', '少测任一面都会改变解空间（检验「依赖全部面检」的强读法）', expect=False)
        e.register('control', '仅23边为1时，两点比较能告警', expect=False)
        e.register('paths', '指定回程去向及折返校准', keys=list(paths))
        e.register('closure', '所有可达闭路去向恰三种，邻面异色且对偶图连通')
        vertices = range(7)
        h = [1, 2, 4, 3, 6, 7, 5]
        bit = {frozenset(ij): 1 << n for n, ij in enumerate(combinations(vertices, 2))}
        colors = {frozenset((t+i) % 7 for i in base): b for b, base
                  in enumerate(((0,1,3), (0,2,3))) for t in vertices}
        assert len(colors) == 14 and sorted(h) == list(range(1, 8))
        assert all(h[i] ^ h[j] ^ h[k] == 0 for (i,j,k), b in colors.items() if b == 0)
        D = [sum(v for edge, v in bit.items() if edge <= t) for t in colors]
        dx = [sum(v for edge, v in bit.items() if i in edge) for i in vertices]
        S = [sum(bit[frozenset((i,j))] for j in vertices if j != i and h[j] & p)
             ^ sum(bit[frozenset((k,j))] for j in vertices if j != k and h[j] & p)
             for p in (1,2,4) for i,k in [(0,1)]]
        def fails(rows, word):
            return sum((row & word).bit_count() % 2 for row in rows)
        z = fails(D + S, 0)
        e.observe('zero', z == 0, evidence=z)
        counts = [rank(D), rank(D + S), rank(dx), sum(fails(D + S, x) for x in dx)]
        e.observe('rank', counts == [13,15,6,0], evidence=counts)
        ranks = [rank(D[:i]+D[i+1:]) for i in range(len(D))]
        e.observe('redundancy', all(r < rank(D) for r in ranks), evidence=ranks)
        changed = bit[face('23')]
        assert fails(D, changed) == 2
        e.observe('control', fails(S, changed) > 0, evidence=[fails(D, changed), fails(S, changed)])
        for path, answer in paths.items():
            result = walk(path, colors)
            e.observe('paths', result == answer, key=path, evidence=result)
        adjacent = {t:[u for u in colors if len(t & u) == 2] for t in colors}
        seen, queue = {'013'}, deque(['013'])
        while queue:
            current = queue.popleft()
            for t in adjacent[face(current)]:
                nxt = transfer(tuple(map(int, current)), t)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        closed = sorted(s for s in seen if face(s) == face('013'))
        bad = sum(colors[t] == colors[u] for t in colors for u in adjacent[t])
        n = len(set(map(face, seen)))
        e.observe('closure', closed == ['013','130','301'] and n == 14 and bad == 0,
                  evidence=dict(closed=closed, states=len(seen), faces=n, conflicts=bad))
    return e.exit_code


if __name__ == '__main__':
    raise SystemExit(main())
