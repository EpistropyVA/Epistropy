"""有限实验的四区记录。Python 3.11+，用 -X utf8，确保 脚本 在模块路径中。

    from experiment import Experiment

    with Experiment(__file__, goal="连续整数积的奇偶性", scope="0..9",
                    method="逐项整数乘法取余") as e:
        e.register("A", "积是偶数", keys=range(10))
        e.register("B", "加一后仍偶", expect=False)
        for i in range(10):
            p = i * (i + 1)
            e.observe("A", p % 2 == 0, key=i, evidence={"积": p})
        e.observe("B", (p + 1) % 2 == 0, evidence=p + 1)
    raise SystemExit(e.exit_code)

首次 observe/note 后冻结登记。keys 为有限序列，重数按 JSON 键逐一消耗，
元组与数组等同，省略时只测一项。证据用 JSON 值，有理数建议用精确字符串。
inputs=[路径,...] 列外部数据与算法文件，相对路径从 cwd 算。只核显式输入
的首尾指纹。登记和测量均驻内存，不判断计算独立性或证明等级。
分片时每轮给 batch 一个全新的共同令牌。各片使用同版脚本、同一任务和依赖，
在不同目录登记局部键。汇总时登记全集，用 merge 代替 observe。

退出 with 原子替换并排 *_results.txt（UTF-8 JSON），异常也保存已交读数并重抛。
仅凭本次终端回执的 run_id 和 sha256 回取，强杀或写失败时旧结果可能仍在。
exit_code 为 0 预测全中、1 有失配、2 登记或执行不完整。note 单列，不计命中。
未捕获异常由 Python 给进程退出码及 traceback，文件内 exit_code 仍为 2。
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _copy(value):
    # 冻结容器，避免后续原地运算改掉已记录的证据。
    return json.loads(_json(value))


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("需非空文字")
    return value


def _fingerprint(path):
    with path.open("rb") as f:
        return {"name": path.name, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def read_result(path, *, run_id, sha256):
    """核单次回执，拒收错版或被改写的原件。"""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("结果文件摘要不符")
    result = json.loads(data)
    if result["run_id"] != run_id:
        raise ValueError("运行编号不符")
    return result


class Experiment:
    def __init__(self, script, *, goal, scope, method, inputs=(), batch=None):
        script = Path(script).resolve()
        self.path = script.with_name(script.stem + "_results.txt")
        inputs = list(map(Path, inputs))
        self._files = [script, Path(__file__).resolve(), *(p.resolve() for p in inputs)]
        if self.path.resolve() in self._files:
            raise ValueError("输出目标与输入重合")
        self._task = dict(goal=_label(goal), scope=_label(scope), method=_label(method))
        # 单脚本可按相对路径搬去沙箱。输入路径相对于脚本目录，避免写出机器路径。
        self._task["inputs"] = [p.relative_to(Path(__file__).resolve().parent).as_posix() for p in self._files[2:]]
        self._task["batch"] = None if batch is None else _label(batch)
        self._sources = []
        self._plan = {}
        self._remaining = {}
        self._rows = []
        self._notes = []
        self._state = "new"
        self.exit_code = 2

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("每次运行需独立实例")
        seconds, ns = divmod(time.time_ns(), 10**9)
        # 再取单调钟，区分同一墙钟刻度上的重跑。沙箱对账只略过时间。
        utc = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(seconds))
        ms, sub = divmod(time.monotonic_ns(), 10**6)
        self.run_id = f"{utc} UTC +{ns / 10**6:.6f}ms monotonic={ms}.{sub:06d}ms"
        self._task.update(files=list(map(_fingerprint, self._files)), python=sys.version.split()[0])
        self._state = "register"
        return self

    def register(self, name, claim, *, keys=(None,), expect=True):
        if self._state != "register":
            raise RuntimeError("登记已关闭，事后发现用 note")
        if _label(name) in self._plan or type(expect) is not bool:
            raise ValueError("编号重复或预测非布尔值")
        keys = _copy(list(keys))
        if not keys:
            raise ValueError("空域")
        self._plan[name] = dict(claim=_label(claim), keys=keys, expect=expect)
        self._remaining[name] = Counter(map(_json, keys))

    def _start(self, evidence):
        if self._state not in ("register", "observe"):
            raise RuntimeError("须在 with 块内交读数")
        self._state = "observe"
        evidence = _copy(evidence)
        if evidence is None or evidence in ("", [], {}):
            raise ValueError("证据为空")
        return evidence

    def observe(self, name, actual, *, key=None, evidence):
        evidence = self._start(evidence)
        if type(actual) is not bool:
            raise TypeError("actual 需布尔值")
        key = _copy(key)
        token = _json(key)
        row = dict(name=_label(name), key=key, actual=actual, evidence=evidence)
        if name not in self._plan or not self._remaining[name][token]:
            row.update(status="extra")
        else:
            self._remaining[name][token] -= 1
            expect = self._plan[name]["expect"]
            row.update(expect=expect, status="match" if actual == expect else "mismatch")
        self._rows.append(row)

    def note(self, finding, *, evidence):
        self._notes.append(dict(finding=_label(finding), evidence=self._start(evidence)))

    def merge(self, receipts):
        """一次交齐 (原件路径, run_id, sha256)。先核批次和登记，再回放实测。"""
        if self._state != "register" or not self._task["batch"]:
            raise RuntimeError("须在登记后、实测前合并，且指定 batch")
        parts = []
        seen = set()
        coverage = {name: Counter() for name in self._plan}
        receipts = list(receipts)
        if any(Path(path).resolve() == self.path.resolve() for path, _, _ in receipts):
            self._state = "conflict"
            raise ValueError("汇总会覆盖分片，须另选目录")
        for path, run_id, digest in receipts:
            part = read_result(path, run_id=run_id, sha256=digest)
            if run_id in seen or part["task"] != self._task or part["sources"]:
                raise ValueError("重复分片、任务来源不符或嵌套合并")
            seen.add(run_id)
            if part["summary"]["exit_code"] not in (0, 1):
                raise ValueError("分片执行不完整")
            for name, plan in part["plan"].items():
                if name not in self._plan or plan != dict(self._plan[name], keys=plan["keys"]):
                    raise ValueError("分片命题或预测不符")
                coverage[name].update(map(_json, plan["keys"]))
            parts.append((part, digest))
        if not parts or coverage != self._remaining:
            raise ValueError("分片登记键或重数不符")
        for part, digest in parts:
            self._sources.append(dict(run_id=part["run_id"], sha256=digest))
            for row in part["observations"]:
                self.observe(row["name"], row["actual"], key=row["key"], evidence=row["evidence"])
                self._rows[-1]["source"] = part["run_id"]
            self._notes.extend(dict(n, source=part["run_id"]) for n in part["notes"])

    def _report(self, error):
        missing = [dict(name=name, key=json.loads(k), count=n)
                   for name, counts in self._remaining.items() for k, n in counts.items() if n]
        counts = Counter(match=0, mismatch=0, extra=0, missing=sum(x["count"] for x in missing))
        counts.update(r["status"] for r in self._rows)
        errors = [] if error is None else [f"{type(error).__name__}: {error}"]
        if not self._plan:
            errors.append("无登记")
        try:
            if list(map(_fingerprint, self._files)) != self._task["files"]:
                errors.append("运行期间脚本、工具或输入变化")
        except OSError as exc:
            errors.append(str(exc))
        code = 2 if errors or missing or counts["extra"] else int(bool(counts["mismatch"]))
        body = dict(task=self._task, plan=self._plan, sources=self._sources,
                    observations=self._rows, notes=self._notes,
                    summary=dict(exit_code=code, counts=counts, missing=missing, errors=errors))
        return dict(run_id=self.run_id, content_sha256=hashlib.sha256(_json(body).encode()).hexdigest(), **body)

    def __exit__(self, exc_type, error, tb):
        if self._state == "conflict":
            return False
        self._state = "done"
        result = self._report(error)
        data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        f = NamedTemporaryFile(dir=self.path.parent, delete=False)
        try:
            with f:
                f.write(data)
            Path(f.name).replace(self.path)
        finally:
            Path(f.name).unlink(missing_ok=True)
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.exit_code = result["summary"]["exit_code"]
        self._print(result["summary"])

    def _print(self, summary):
        print(f"run_id={self.run_id} exit={self.exit_code}", _json(summary["counts"]),
              f"notes={len(self._notes)}")
        samples = {}
        totals = {name: Counter() for name in self._plan}
        for row in self._rows:
            name = row["name"]
            if row["status"] != "extra":
                totals[name][row["status"]] += 1
                if name not in samples or (row["status"] == "mismatch" and samples[name]["status"] == "match"):
                    samples[name] = row
        names = sorted(self._plan, key=lambda n: totals[n]["match"] == len(self._plan[n]["keys"]))
        if len(names) > 12:
            print(f"共 {len(names)} 个编号，展示前 12 个，未全中优先")
        for name in names[:12]:
            plan = self._plan[name]
            r = samples.get(name)
            sample = (f'key={_json(r["key"])[:80]} actual={r["actual"]} '
                      f'evidence={_json(r["evidence"])[:150]}') if r else "未测"
            print(name, plan["claim"], f'expect={plan["expect"]}',
                  f'命中={totals[name]["match"]}/{len(plan["keys"])}', sample)
        for label, items in (("漏项", summary["missing"]), ("多项", [r for r in self._rows if r["status"] == "extra"]),
                             ("错误", summary["errors"]), ("发现", self._notes)):
            for item in items[:3]:
                print(label, _json(item)[:200])
        print(f"{self.path} sha256={self.sha256}")
