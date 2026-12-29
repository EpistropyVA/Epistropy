"""在空目录重算系统论的有限例，逐项对照并排的参考结果。Python 3.11+。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1]
ENTRIES = [
    "系统论/replay_local_history.py",
    "王冠/crown_scan.py",
    "系统论/delivery_records.py",
    "角亏格与边界微扰/bcc_full_alphabet_normal_form.py",
    "角亏格与边界微扰/bcc_bounce_layer_merged_law.py",
    "系统论/replay_compatibility.py",
    "系统论/axis_pairs.py",
    "系统论/有限模型/links.py",
    "系统论/旋转楼梯/check_delivery.py",
    "系统论/period_handoff.py",
    "系统论/旋转楼梯/check_fan.py",
    "系统论/contraction_order.py",
    "系统论/radial_history.py",
    "系统论/finite_registration.py",
    "系统论/replay_face_queries.py",
    "系统论/有限模型/local_checks.py",
    "系统论/seven_transfer.py",
    "系统论/W2/does_the_winning_family_set_the_inner_kernel_everywhere.py",
    "系统论/replay_crown_overlap.py",
    "系统论/dual_coverage.py",
    "系统论/有限模型/queries.py",
    "系统论/有限模型/review.py",
    "系统论/有限模型/verify.py",
    "系统论/有限模型/seam.py",
    "系统论/有限模型/cube_pair_recheck.py",
    "系统论/有限模型/ring.py",
    "系统论/frame_delivery.py",
    "系统论/有限模型/minimal_sources.py",
    "系统论/有限模型/fill_rules.py",
    "系统论/有限模型/writeback.py",
    "系统论/有限模型/batch_links.py",
    "系统论/有限模型/pulse.py",
    "系统论/有限模型/leg_trace.py",
    "系统论/有限模型/periodic.py",
    "6D_bott_echo/does_the_8d_closure_depend_on_the_7d_choice.py",
    "系统论/有限模型/tetra_gamma.py",
    "系统论/check_lift.py",
    "系统论/time_join.py",
]
SUPPORT = [
    "do_the_heegaard_kernels_decide_which_W2_pairs_fit_results.txt",
    "does_W2_168_stay_out_under_every_torus_embedding_results.txt",
    "experiment.py",
    "系统论/inputs/A.json",
    "系统论/inputs/A3.json",
    "系统论/有限模型/inputs/prefix_axes.json",
    "系统论/有限模型/inputs/problem.txt",
    "系统论/有限模型/inspect_rows.py",
    "角亏格与边界微扰/bcc_diagonal_channel_composition.py",
    "角亏格与边界微扰/bcc_image_method_test.py",
]
ARGS = {
    "replay_local_history.py": ["--samples"],
    "replay_face_queries.py": ["--a", "脚本/系统论/inputs/A.json"],
}
TIMED = {
    "bcc_bounce_layer_merged_law.py", "bcc_full_alphabet_normal_form.py",
    "does_the_8d_closure_depend_on_the_7d_choice.py",
}
PART_A = "does_the_winning_family_set_the_inner_kernel_everywhere.py"


def result(entry):
    return entry.with_name(entry.stem + "_results.txt")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj.pop("run_id")
    expected = obj.pop("content_sha256")
    body = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if digest(body.encode("utf-8")) != expected:
        raise ValueError("记录内容摘要不符")
    obj["task"].pop("python")
    return obj


def compare(entry, folder):
    ref = SCRIPTS / result(entry)
    fresh = folder / result(entry)
    if entry.name in TIMED or entry.name == PART_A:
        a, b = [p.read_text(encoding="utf-8") for p in (ref, fresh)]
        if entry.name in TIMED:
            # 仅略过末尾耗时。保留各层的覆盖数和失败计数。
            a, b = [re.sub(r"(?:total|耗时) [0-9.]+s\n?\Z", "", t) for t in (a, b)]
        if a != b:
            raise ValueError("文本读数不同")
        return "逐行相符"
    a, b = record(ref), record(fresh)
    if b["summary"]["exit_code"] != 0:
        raise ValueError(str(b["summary"]))
    if a != b:
        keys = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
        raise ValueError("结果不同，核查 " + ", ".join(sorted(keys)))
    return f'{len(b["observations"])} 条观察相符'


def run(entries, work, jobs):
    # 显式清单。只复制程序和输入，不把本次要生成的 38 份结果带入工作目录。
    folder = work / "脚本"
    for rel in ENTRIES + SUPPORT:
        src, dst = SCRIPTS / rel, folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Git 检出时可能转换行尾。公开脚本和样本都用 UTF-8、LF。
        dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))

    def one(entry):
        cmd = [sys.executable, "-B", "-E", "-X", "utf8",
               str(Path("脚本") / entry), *ARGS.get(entry.name, [])]
        log = work / (entry.stem + ".log")
        with log.open("wb") as output:
            proc = subprocess.run(cmd, cwd=work, stdout=output, stderr=subprocess.STDOUT)
        try:
            if proc.returncode:
                tail = log.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise ValueError(f"退出 {proc.returncode}\n{tail}")
            detail = compare(entry, folder)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"FAIL  {entry}  {error}", flush=True)
            return False
        print(f"OK  {entry}  {detail}", flush=True)
        return True

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        count = sum(pool.map(one, entries))
    print(f"相符 {count}/{len(entries)}")
    return 0 if count == len(entries) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="脚本文件名，可略去 .py，默认全部")
    parser.add_argument("--list", action="store_true", help="仅列出入口")
    parser.add_argument("--jobs", type=int, default=2, help="同时运行的脚本数，默认 2")
    parser.add_argument("--out", type=Path, help="在新目录保留复算副本、输出和日志")
    options = parser.parse_args()
    if options.list:
        print("\n".join(ENTRIES))
        return 0
    if options.jobs < 1:
        parser.error("--jobs 须为正整数")
    wanted = {s.removesuffix(".py") for s in options.names}
    entries = [Path(s) for s in ENTRIES if not wanted or Path(s).stem in wanted]
    unknown = wanted - {p.stem for p in entries}
    if unknown:
        parser.error("未知脚本 " + ", ".join(sorted(unknown)))
    if options.out:
        work = options.out.resolve()
        work.mkdir(parents=True, exist_ok=False)
        return run(entries, work, options.jobs)
    with TemporaryDirectory() as temp:
        return run(entries, Path(temp), options.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
