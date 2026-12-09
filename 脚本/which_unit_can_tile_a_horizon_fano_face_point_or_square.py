# Horizon cell candidates: Fano (with incidence), shared face, handshake point / S0, SC square (non-native).
# K2: copies glue into a closed surface, every edge in exactly two cells (two sides)
# K3: can the closed surface be S^2 (chi = 2)?
import itertools
from collections import Counter, defaultdict

def surface_report(tris, name):
    edges = Counter()
    for t in tris:
        for e in itertools.combinations(sorted(t), 2):
            edges[e] += 1
    verts = sorted({v for t in tris for v in t})
    closed = all(c == 2 for c in edges.values())
    # vertex links must be single cycles
    links_ok = True
    for v in verts:
        adj = defaultdict(set)
        for t in tris:
            if v in t:
                a, b = [x for x in t if x != v]
                adj[a].add(b); adj[b].add(a)
        if any(len(s) != 2 for s in adj.values()):
            links_ok = False; break
        start = next(iter(adj)); seen = {start}; prev, cur = None, start
        while True:
            nxt = [x for x in adj[cur] if x != prev]
            if not nxt or nxt[0] == start: break
            prev, cur = cur, nxt[0]; seen.add(cur)
        if len(seen) != len(adj):
            links_ok = False; break
    # orientability: propagate orientations across shared edges
    orient = {}
    orientable = True
    if closed and links_ok:
        tri_list = [tuple(t) for t in tris]
        orient[0] = tri_list[0]
        stack = [0]
        def dir_edges(o): return {(o[0], o[1]), (o[1], o[2]), (o[2], o[0])}
        while stack and orientable:
            i = stack.pop()
            for j, t in enumerate(tri_list):
                if j == i or len(set(t) & set(tri_list[i])) != 2: continue
                a, b = sorted(set(t) & set(tri_list[i]))
                oi = dir_edges(orient[i])
                c = [x for x in t if x not in (a, b)][0]
                want = (b, a, c) if (a, b) in oi else (a, b, c)  # shared edge must be traversed oppositely
                if j in orient:
                    if dir_edges(orient[j]) != dir_edges(want): orientable = False; break
                else:
                    orient[j] = want; stack.append(j)
    chi = len(verts) - len(edges) + len(tris)
    degs = Counter(v for t in tris for v in t)
    print(f"{name}: V={len(verts)} E={len(edges)} F={len(tris)} chi={chi} closed(each edge x2)={closed} "
          f"links-are-cycles={links_ok} orientable={orientable if closed and links_ok else '-'} "
          f"degrees={sorted(set(degs.values()))}")
    return closed and links_ok, chi

fanoA = [tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)]   # difference set {0,1,3}
fanoB = [tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)]   # difference set {0,2,3}
for F in (fanoA, fanoB):  # each is a Fano plane: every pair of points in exactly one line
    pc = Counter(e for t in F for e in itertools.combinations(t, 2))
    assert len(pc) == 21 and set(pc.values()) == {1}

print("Fano unit (lines as triangles, incidence kept):")
surface_report(fanoA, "  1 copy ")
surface_report(fanoA + fanoB, "  2 copies (A ∪ B)")
eA = {e for t in fanoA for e in itertools.combinations(t, 2)}
eB = {e for t in fanoB for e in itertools.combinations(t, 2)}
print("  every edge has one triangle from A and one from B:", eA == eB and len(eA) == 21)

# bound: in any closed surface built from Fano units with incidence, a vertex of a unit lies on 3 of its
# triangles that pairwise share only that vertex (lines through a point) => link needs >= 2 units => deg >= 6
# => chi = sum_v (1 - deg/6) <= 0. Check the premise on the unit:
lines_at_0 = [t for t in fanoA if 0 in t]
shared = [set(a) & set(b) for a, b in itertools.combinations(lines_at_0, 2)]
print("  lines through a point pairwise meet only there:", all(s == {0} for s in shared),
      "=> deg >= 6 => chi <= 0 (never S^2)")

# control: octahedron (S^2), degree 4 everywhere
octa = [(0,2,4),(0,2,5),(0,3,4),(0,3,5),(1,2,4),(1,2,5),(1,3,4),(1,3,5)]
surface_report(octa, "control octahedron")

# SC square (non-native face): cube surface, 6 squares -> chi = 8 - 12 + 6 = 2; corner defect pi/2 x 8 = 4pi
print("SC cube surface (6 squares): chi =", 8 - 12 + 6, "; corner angle sum 3*(pi/2) -> defect pi/2, x8 = 4pi")
