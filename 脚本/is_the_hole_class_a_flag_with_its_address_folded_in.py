"""Two checks after the augmented-char-2 run.

A. m = 4, transvection sigma_c = 1 + phi (x) c, axis W = ker phi, centre c in W.
   Hole H = W / <c>, 3 non-zero classes.
   A1 each non-zero class is a pair {w, w + c} (two-in-one) and {c, w, w + c} is a line of PG(W)
   A2 the 3 classes are exactly the 3 lines of PG(W) through c  ->  over the 7 centres: 21 = flags of PG(W)
B. Unit check of the dot product: Q(x) = x . x for cube vertices x in {0,1}^m.
   B1 over F2, Q is additive (the square's unit is lost)
   B2 lifting coefficients to Z/2^j records |x|^2 exactly iff 2^j > m; first failing m for j = 1, 2, 3
   B3 the cross term returns at Z/4: q(x+y) = q(x) + q(y) + 2 x.y  mod 4  (x + y taken in F2, lifted)
"""
import itertools


def vecs(m):
    return list(itertools.product((0, 1), repeat=m))


def add(x, y):
    return tuple((a + b) % 2 for a, b in zip(x, y))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


# A: phi = last coordinate functional on F2^4 -> W = {x : x4 = 0}
W = [x for x in vecs(4) if x[3] == 0]
zero = (0, 0, 0, 0)
a1 = a2 = 0
flags = set()
for c in W:
    if c == zero:
        continue
    classes = {frozenset((w, add(w, c))) for w in W if w not in (zero, c)}
    a1 += len(classes) == 3 and all(len(k) == 2 for k in classes)
    lines_through_c = {frozenset((c, w, add(w, c))) for w in W if w not in (zero, c)}
    a2 += {k | {c} for k in classes} == lines_through_c and len(lines_through_c) == 3
    for L in lines_through_c:
        flags.add((c, L))
all_lines = {frozenset((x, y, add(x, y))) for x in W for y in W if len({x, y, add(x, y), zero}) == 4}
print(f"A1 hole classes are pairs {{w, w+c}} (two-in-one): {a1}/7")
print(f"A2 classes = lines through c: {a2}/7 · total {len(flags)} = flags of PG(W) "
      f"({len(all_lines)} lines x 3 points = {3 * len(all_lines)})")

# B
b1 = all((dot(add(x, y), add(x, y)) - dot(x, x) - dot(y, y)) % 2 == 0 for x in vecs(4) for y in vecs(4))
print(f"B1 F2: Q additive on {{0,1}}^4: {b1}")
for j in (1, 2, 3):
    first_fail = next((m for m in range(1, 9) if any(dot(x, x) % (2 ** j) != dot(x, x) for x in vecs(m))), None)
    print(f"B2 Z/{2 ** j}: records |x|^2 exactly up to m = {first_fail - 1} (fails first at m = {first_fail}) · "
          f"predicted 2^j - 1 = {2 ** j - 1}")
b3 = all((dot(add(x, y), add(x, y)) - dot(x, x) - dot(y, y) - 2 * dot(x, y)) % 4 == 0
         for m in range(1, 7) for x in vecs(m) for y in vecs(m))
print(f"B3 Z/4: q(x+y) = q(x) + q(y) + 2 x.y for m <= 6: {b3}")
