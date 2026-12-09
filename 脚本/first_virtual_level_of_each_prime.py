"""First virtual-gluing level of each odd prime: n = ord_p(2) (p | 2^n - 1, Singer cycle of F_{2^n}^x),
versus the smallest lattice rank d = p - 1 with an element of order p in GL(d,Z) (standard fact, not computed here).
Pre-registered FAIL cell: p = 7 must give n = 3 (7 = 2^3 - 1)."""
def ordp(p):
    n, x = 1, 2 % p
    while x != 1:
        x = x * 2 % p; n += 1
    return n
ps = [p for p in range(3, 128) if all(p % q for q in range(2, p))]
for p in ps:
    print(f"p={p:3d}  n=ord_p(2)={ordp(p):3d}  d=p-1={p-1:3d}  virtual ahead by {p-1-ordp(p)}")
assert ordp(7) == 3
print("FAIL cell p=7 -> n=3: PASS")
