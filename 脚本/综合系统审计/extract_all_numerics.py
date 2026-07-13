#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full unfiltered numeric-literal statistical inventory.
Walks two directory trees, extracts every int/float literal from .py files (via ast)
and every decimal/fraction token from *.txt cache files (via regex), clusters values
by relative closeness, and writes a report.
"""
import ast
import linecache
import math
import os
import re
import sys
from datetime import datetime

REPO_ROOT = r"d:\AI thoery"
SCOPE_DIRS = [
    os.path.join(REPO_ROOT, ".agent", "scripts", "有趣的拓扑和几何的互洽"),
    os.path.join(REPO_ROOT, ".agent", "scripts", "Fano-SC晶格鞍型流形W2与维度树脚本集合"),
]
OUT_MD = os.path.join(SCOPE_DIRS[0], "综合系统审计", "full_numeric_inventory.md")

DEC_RE = re.compile(r"-?\d+\.\d+")
FRAC_RE = re.compile(r"\b\d+/\d+\b")

unparseable = []
raw_items = []  # each: dict(value, file, line, text, kind)

def rel_path(p):
    try:
        return os.path.relpath(p, REPO_ROOT)
    except ValueError:
        return p

def sig_figs(x):
    if x == 0:
        return 1
    s = repr(abs(x))
    s = s.split("e")[0]
    s = s.lstrip("0").lstrip(".")
    s = s.replace(".", "")
    s = s.rstrip("0")
    return max(len(s), 1)

def walk_py(path):
    global unparseable
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except Exception as e:
        unparseable.append((rel_path(path), f"read-error: {e}"))
        return
    try:
        tree = ast.parse(src, filename=path)
    except Exception as e:
        unparseable.append((rel_path(path), f"parse-error: {e}"))
        return

    linecache.checkcache(path)

    def src_line(lineno):
        try:
            return linecache.getline(path, lineno).strip()
        except Exception:
            return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            lineno = getattr(node, "lineno", -1)
            raw_items.append({
                "value": float(node.value),
                "file": rel_path(path),
                "line": lineno,
                "text": src_line(lineno),
                "kind": "py_const",
            })
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            l, r = node.left, node.right
            if (isinstance(l, ast.Constant) and isinstance(l.value, (int, float)) and not isinstance(l.value, bool)
                    and isinstance(r, ast.Constant) and isinstance(r.value, (int, float)) and not isinstance(r.value, bool)):
                lineno = getattr(node, "lineno", -1)
                num, den = l.value, r.value
                if den != 0:
                    raw_items.append({
                        "value": float(num) / float(den),
                        "file": rel_path(path),
                        "line": lineno,
                        "text": src_line(lineno),
                        "kind": f"py_fraction {num}/{den}",
                    })

def walk_txt(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        unparseable.append((rel_path(path), f"read-error(txt): {e}"))
        return
    for i, line in enumerate(lines, start=1):
        for m in DEC_RE.finditer(line):
            try:
                v = float(m.group())
            except ValueError:
                continue
            raw_items.append({
                "value": v,
                "file": rel_path(path),
                "line": i,
                "text": line.strip()[:200],
                "kind": "txt_decimal",
            })
        for m in FRAC_RE.finditer(line):
            tok = m.group()
            num_s, den_s = tok.split("/")
            try:
                num, den = int(num_s), int(den_s)
                if den == 0:
                    continue
                v = num / den
            except ValueError:
                continue
            raw_items.append({
                "value": v,
                "file": rel_path(path),
                "line": i,
                "text": line.strip()[:200],
                "kind": f"txt_fraction {num}/{den}",
            })

def main():
    py_files = []
    txt_files = []
    for root_dir in SCOPE_DIRS:
        for dirpath, dirnames, filenames in os.walk(root_dir):
            for fn in filenames:
                full = os.path.join(dirpath, fn)
                if fn.endswith(".py"):
                    py_files.append(full)
                elif fn.endswith(".txt"):
                    txt_files.append(full)

    print(f"Found {len(py_files)} .py files and {len(txt_files)} .txt files", flush=True)

    count = 0
    for p in py_files:
        walk_py(p)
        count += 1
        if count % 25 == 0:
            print(f"  processed {count}/{len(py_files)} .py files, raw_items so far={len(raw_items)}", flush=True)
    print(f"Done .py: {count} files, raw_items={len(raw_items)}", flush=True)

    count2 = 0
    for p in txt_files:
        walk_txt(p)
        count2 += 1
        if count2 % 25 == 0:
            print(f"  processed {count2}/{len(txt_files)} .txt files, raw_items so far={len(raw_items)}", flush=True)
    print(f"Done .txt: {count2} files, raw_items={len(raw_items)}", flush=True)

    total_files_scanned = len(py_files) + len(txt_files)
    total_raw = len(raw_items)

    # Clustering: sort by value, greedily group consecutive within rel diff < 1e-4
    # or identical after rounding to 6 sig figs.
    items_sorted = sorted(raw_items, key=lambda d: d["value"])

    def round_sig(x, sig=6):
        if x == 0:
            return 0.0
        d = math.ceil(math.log10(abs(x)))
        power = sig - d
        factor = 10 ** power
        return round(x * factor) / factor

    clusters = []
    cur_cluster = None
    for it in items_sorted:
        v = it["value"]
        if cur_cluster is None:
            cur_cluster = {"values": [v], "items": [it]}
            continue
        last_v = cur_cluster["values"][-1]
        same = False
        if last_v == 0 and v == 0:
            same = True
        elif last_v != 0:
            rel_diff = abs(v - last_v) / abs(last_v)
            if rel_diff < 1e-4:
                same = True
        if not same:
            try:
                if round_sig(v) == round_sig(last_v):
                    same = True
            except (ValueError, OverflowError):
                pass
        if same:
            cur_cluster["values"].append(v)
            cur_cluster["items"].append(it)
        else:
            clusters.append(cur_cluster)
            cur_cluster = {"values": [v], "items": [it]}
    if cur_cluster is not None:
        clusters.append(cur_cluster)

    print(f"Built {len(clusters)} clusters", flush=True)

    cluster_infos = []
    for c in clusters:
        rep = c["values"][len(c["values"]) // 2]
        distinct_files = sorted(set(it["file"] for it in c["items"]))
        examples = c["items"][:5]
        cluster_infos.append({
            "rep": rep,
            "count": len(c["items"]),
            "distinct_file_count": len(distinct_files),
            "distinct_files": distinct_files,
            "examples": examples,
        })

    table_a = [c for c in cluster_infos if c["distinct_file_count"] >= 3]
    table_a.sort(key=lambda c: (-c["distinct_file_count"], -c["count"]))

    table_b = [c for c in cluster_infos if c["distinct_file_count"] == 2]
    table_b.sort(key=lambda c: -c["count"])

    singletons = [c for c in cluster_infos if c["distinct_file_count"] == 1]

    def is_round(v):
        # round number: integer-valued, or matches typical structural constants
        if abs(v - round(v)) < 1e-9:
            return True
        return False

    non_round_singletons = [c for c in singletons if not is_round(c["rep"])]
    non_round_singletons.sort(key=lambda c: -sig_figs(c["rep"]))
    sample_singletons = non_round_singletons[:30]

    # Write report
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Full Numeric Literal Inventory (unfiltered, mechanical extraction)\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write("Scope:\n\n")
        for d in SCOPE_DIRS:
            f.write(f"- `{rel_path(d)}`\n")
        f.write("\n")
        f.write(
            "**Note**: This is a raw, unfiltered mechanical extraction of every int/float literal "
            "(via `ast`) in `.py` files and every decimal/fraction token (via regex) in `*.txt` cache "
            "files under the scope above. It includes loop indices, array sizes, tolerances, print "
            "formatting widths, etc. alongside genuinely meaningful derived constants. Human filtering "
            "is required to separate signal from structural noise. Clustering groups numerically close "
            "values (relative difference < 1e-4, or equal after rounding to 6 significant figures) "
            "across all files/lines.\n\n"
        )
        f.write(f"- Total files scanned: {total_files_scanned} ({len(py_files)} .py + {len(txt_files)} .txt)\n")
        f.write(f"- Total raw numeric extractions: {total_raw}\n")
        f.write(f"- Total clusters: {len(clusters)}\n")
        f.write(f"- Clusters with distinct_file_count >= 3: {len(table_a)}\n")
        f.write(f"- Clusters with distinct_file_count == 2: {len(table_b)}\n")
        f.write(f"- Clusters with distinct_file_count == 1 (singletons): {len(singletons)}\n\n")

        f.write("## Table A — cross-file recurrence (distinct_file_count >= 3), highest signal\n\n")
        f.write("| rep value | count | distinct files | example files (up to 5) |\n")
        f.write("|---|---|---|---|\n")
        for c in table_a:
            ex = "; ".join(f"{it['file']}:{it['line']} `{it['text'][:60]}`" for it in c["examples"])
            f.write(f"| {c['rep']:.10g} | {c['count']} | {c['distinct_file_count']} | {ex} |\n")
        f.write("\n")

        f.write("## Table B — distinct_file_count == 2\n\n")
        f.write("| rep value | count | distinct files | example files (up to 5) |\n")
        f.write("|---|---|---|---|\n")
        for c in table_b:
            ex = "; ".join(f"{it['file']}:{it['line']} `{it['text'][:60]}`" for it in c["examples"])
            f.write(f"| {c['rep']:.10g} | {c['count']} | {c['distinct_file_count']} | {ex} |\n")
        f.write("\n")

        f.write("## Singletons (distinct_file_count == 1) — summary only\n\n")
        f.write(f"Total singleton clusters: {len(singletons)}\n\n")
        f.write(
            f"Sample of up to 30 non-round singleton values (excludes integer-valued numbers like "
            f"1.0, 2.0, 48.0, 100.0), sorted by significant-digit count descending — these are more "
            f"likely to be genuinely derived/interesting rather than structural/indexing constants:\n\n"
        )
        f.write("| rep value | sig figs | file:line | source text |\n")
        f.write("|---|---|---|---|\n")
        for c in sample_singletons:
            it = c["examples"][0]
            f.write(f"| {c['rep']:.12g} | {sig_figs(c['rep'])} | {it['file']}:{it['line']} | `{it['text'][:80]}` |\n")
        f.write("\n")

        f.write("## Unparseable files\n\n")
        if unparseable:
            for fn, reason in unparseable:
                f.write(f"- `{fn}` — {reason}\n")
        else:
            f.write("(none)\n")

    print(f"Report written to {OUT_MD}", flush=True)
    print(f"SUMMARY total_files_scanned={total_files_scanned} total_raw={total_raw} "
          f"clusters_ge3={len(table_a)}", flush=True)
    print("TOP10:", flush=True)
    for c in table_a[:10]:
        print(f"  value={c['rep']:.10g} distinct_files={c['distinct_file_count']} count={c['count']}", flush=True)

if __name__ == "__main__":
    main()
