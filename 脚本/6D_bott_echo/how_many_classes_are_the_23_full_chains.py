"""How many isomorphism classes are the 23 full chains?

`does_the_bigraded_page_resolve_what_the_total_cannot.py` counts 54 in classes
but 23 and 8 in paths (`sum(1 for r in rows ...)` over the 126 rows). This runs
that script in memory with one injected print and reports the chain count in
both units. The source script and its results file are not touched.

Second path, by hand: Q4 of the source gives full chain => |Stab| > 1, so no
full chain sits in an orbit of size 6; the 15 paths outside size 1 are then
15/3 = 5 classes, and 8 + 5 = 13.
"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "does_the_bigraded_page_resolve_what_the_total_cannot.py")
OUT = os.path.join(HERE, "how_many_classes_are_the_23_full_chains_results.txt")
MARKER = '    n_chain = sum(1 for r in rows if r["filt"] == "full chain")\n'
PROBE = (
    '    _ch = [r for r in rows if r["filt"] == "full chain"]\n'
    '    print("CHAINS", len(_ch), len({canon[r["i"]] for r in _ch}),\n'
    '          sorted(Counter(r["orbit_size"] for r in _ch).items()))\n'
)


def main():
    src = open(SRC, encoding="utf-8").read()
    assert src.count(MARKER) == 1, "source changed: injection point not unique"
    src = src.replace(MARKER, MARKER + PROBE)
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
    line = next(x for x in buf.getvalue().splitlines() if x.startswith("CHAINS"))
    _, paths, classes, rest = line.split(" ", 3)
    paths, classes = int(paths), int(classes)
    report = [
        f"full chains in paths   : {paths}",
        f"full chains in classes : {classes}",
        f"(orbit size, paths)    : {rest}",
        f"[{'PASS' if paths == 23 else 'FAIL'}] paths reproduce the archived 23",
        f"[{'PASS' if classes == 8 + 15 // 3 else 'FAIL'}] classes == 8 + 15/3 (hand path, docstring)",
    ]
    text = "\n".join(report) + "\n"
    open(OUT, "w", encoding="utf-8").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
