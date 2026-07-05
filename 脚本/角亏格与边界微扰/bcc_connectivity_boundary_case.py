"""
bcc_connectivity_boundary_case.py — v2. Two experiments for the general-L
connectivity lemma (doc 2.2 residual item).

Moves preserve the multiset of letters, so the lemma's correct statement is:
  within each class (first letter, last letter, MULTISET), the R1+R2 rewrite
  graph is connected.
(v1 of this script chased "reach second letter c" without checking that the
class contains such a word — vacuous UNREACHABLEs. Kept as a lesson.)

E1: exhaustive component count per class, L=4..8, full 6-letter alphabet.
E2: boundary-case mechanism display — for trapped words w = a u c u ...
    whose class DOES contain a word with second letter c, print the shortest
    move sequence reaching one (to read off the general escape move).

R1: swap (t,t+1), 2<=t<=L-2 (1-indexed), result repeat-free.
R2: window i j i k i -> i k i j i, i,j,k pairwise distinct, window anywhere.
"""
import itertools, os, time
from collections import deque, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_connectivity_boundary_case_results.txt")

def log(msg=""):
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n"); f.flush()

open(OUT, "w").close()

LETTERS = "XxYyZz"

def repeat_free(w):
    return all(w[i] != w[i+1] for i in range(len(w)-1))

def neighbors(w):
    L = len(w); out = []
    for t in range(1, L-2):                       # R1, 0-indexed pos t,t+1
        if w[t] != w[t+1]:
            v = w[:t] + w[t+1] + w[t] + w[t+2:]
            if repeat_free(v):
                out.append((v, "R1@%d" % (t+1)))
    for q in range(0, L-4):                       # R2 window q..q+4
        i, j, i2, k, i3 = w[q:q+5]
        if i == i2 == i3 and j != k and j != i and k != i:
            v = w[:q] + i + k + i + j + i + w[q+5:]
            out.append((v, "R2@%d" % (q+1)))
    return out

def all_words(L):
    stack = [c for c in LETTERS]
    for w0 in stack:
        if L == 1:
            yield w0
    def rec(w):
        if len(w) == L:
            yield w; return
        for c in LETTERS:
            if c != w[-1]:
                yield from rec(w + c)
    for c in LETTERS:
        yield from rec(c)

def key(w):
    return (w[0], w[-1], "".join(sorted(w)))

log("[E1] components per (first,last,multiset) class, R1+R2")
for L in (4, 5, 6, 7, 8):
    t0 = time.time()
    classes = defaultdict(list)
    for w in all_words(L):
        classes[key(w)].append(w)
    ncls = len(classes); bad = 0; maxcls = 0
    for k, words in classes.items():
        maxcls = max(maxcls, len(words))
        wset = set(words)
        seen = set(); comps = 0
        for w in words:
            if w in seen:
                continue
            comps += 1
            if comps > 1:
                bad += 1
                log("  L=%d SPLIT class %s (size %d)" % (L, k, len(words)))
                break
            dq = deque([w]); seen.add(w)
            while dq:
                u = dq.popleft()
                for v, _ in neighbors(u):
                    if v in wset and v not in seen:
                        seen.add(v); dq.append(v)
    log("L=%d: %d classes (max size %d), split classes: %d   (%.1fs)"
        % (L, ncls, maxcls, bad, time.time() - t0))

log("")
log("[E2] boundary-case escape paths: trapped w = a u c u ..., target = word")
log("     in same class with second letter c (existence checked first)")

def bfs_to_second_letter(w0, c):
    seen = {w0: None}; dq = deque([w0])
    while dq:
        w = dq.popleft()
        if w[1] == c:
            path = []
            while seen[w] is not None:
                w, mv = seen[w]
                path.append(mv)
            return list(reversed(path))
        for v, mv in neighbors(w):
            if v not in seen:
                seen[v] = (w, mv); dq.append(v)
    return None

def class_has_second(w, c):
    from collections import Counter
    rem = Counter(w[1:])          # letters for positions 2..L (c among them)
    rem[c] -= 1
    if rem[c] < 0:
        return False
    # need arrangement of rem after prefix w0 c, ending with w[-1], repeat-free
    # cheap check via greedy feasibility: max count <= ceil(slots/2) etc.
    # do exact tiny search (L<=8 fine)
    target_last = w[-1]
    slots = len(w) - 2
    memo = set()
    def rec(prev, cnt, left):
        if left == 0:
            return prev == "DONE"
        state = (prev, tuple(sorted(cnt.items())))
        if state in memo:
            return False
        for ch, n in list(cnt.items()):
            if n > 0 and ch != prev:
                if left == 1 and ch != target_last:
                    continue
                cnt[ch] -= 1
                if rec(ch, cnt, left - 1):
                    cnt[ch] += 1
                    return True
                cnt[ch] += 1
        memo.add(state)
        return False
    return rec(c, rem, slots)

for L in (6, 7, 8):
    t0 = time.time()
    total = feasible = fail = 0
    worst = (0, None, None)
    for a, u, c in itertools.permutations(LETTERS, 3):
        prefix = a + u + c + u
        for tail in itertools.product(LETTERS, repeat=L-4):
            w = prefix + "".join(tail)
            if not repeat_free(w):
                continue
            total += 1
            if not class_has_second(w, c):
                continue
            feasible += 1
            path = bfs_to_second_letter(w, c)
            if path is None:
                fail += 1
                log("  REAL UNREACHABLE: %s target-c=%s" % (w, c))
            elif len(path) > worst[0]:
                worst = (len(path), w, path)
    log("L=%d trapped %d, feasible-target %d, unreachable %d, max path %d (%.1fs)"
        % (L, total, feasible, fail, worst[0], time.time() - t0))
    log("  worst: %s : %s" % (worst[1], worst[2]))

log("done")
