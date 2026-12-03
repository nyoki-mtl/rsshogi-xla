"""StableHLO の MLIR を TPU で実行し、JAX のプロファイラで演算ごとの時間を集計する。

Colab の TPU VM の Python で実行する診断用のスクリプトで、rsshogi-xla の実行経路には使わない。
example を RSSHOGI_XLA_MLIR_OUT 付きで実行して書き出した MLIR と入力の JSON を読み込む。
JSON の入力が file を持つ場合は、MLIR と同じディレクトリの gzip のバイナリから先頭の rows 行を読む。
対象は環境変数 PROFILE_MLIR（既定 /content/program.mlir）で指定する。
"""

import collections
import glob
import gzip
import json
import os
import re
import shutil
import time

import jax
import numpy as np
from jax._src import xla_bridge
from jax._src.lib import xla_client

mlir_path = os.environ.get("PROFILE_MLIR", "/content/program.mlir")
trace_dir = os.environ.get("PROFILE_TRACE_DIR", "/content/trace")
top = int(os.environ.get("PROFILE_TOP", "40"))

text = open(mlir_path).read()
spec = json.load(open(mlir_path + ".inputs.json"))
backend = xla_bridge.get_backend()
device = backend.local_devices()[0]
print("device:", device.device_kind)
started = time.time()
executable = backend.compile_and_load(text, xla_client.DeviceList((device,)), xla_client.CompileOptions())
print(f"compile_seconds: {time.time() - started:.3f}")


def load_input(item):
    """JSON の値か、先頭の rows 行だけを書いた gzip のバイナリから入力を作り、残りの行を 0 で埋める。"""
    if "file" not in item:
        return np.array(item["data"], dtype=item["dtype"]).reshape(item["shape"])
    path = os.path.join(os.path.dirname(mlir_path), item["file"] + ".gz")
    rows = np.frombuffer(gzip.open(path).read(), dtype=item["dtype"])
    values = np.zeros(item["shape"], dtype=item["dtype"])
    values[: item["rows"]] = rows.reshape([item["rows"], *item["shape"][1:]])
    return values


arguments = [jax.device_put(load_input(item), device) for item in spec]
# JSON にない残りの引数（重みなど）は、MLIR の型から乱数で埋める。
signature = next(line for line in text.splitlines() if "func.func public @main" in line)
parameter_types = re.findall(r"%arg\d+: tensor<([^>]*)>", signature)
rng = np.random.default_rng(0)
for parameter in parameter_types[len(arguments):]:
    *dims, dtype = parameter.split("x")
    shape = [int(dim) for dim in dims]
    if dtype == "f32":
        values = rng.uniform(-0.03, 0.03, size=shape).astype(np.float32)
    else:
        values = np.zeros(shape, dtype={"i32": np.int32, "ui32": np.uint32, "i1": np.bool_}[dtype])
    arguments.append(jax.device_put(values, device))
outputs = executable.execute(arguments)
jax.block_until_ready(outputs)
for index, output in enumerate(outputs):
    if output.size <= 4:
        print(f"output {index}: {np.asarray(output).tolist()}")

shutil.rmtree(trace_dir, ignore_errors=True)
started = time.time()
with jax.profiler.trace(trace_dir, create_perfetto_trace=True):
    outputs = executable.execute(arguments)
    jax.block_until_ready(outputs)
print(f"traced_run_seconds: {time.time() - started:.3f}")

path = glob.glob(os.path.join(trace_dir, "**", "*.trace.json.gz"), recursive=True)[0]
trace = json.load(gzip.open(path))
events = trace["traceEvents"] if isinstance(trace, dict) else trace
process_names = {}
thread_names = {}
for event in events:
    if event.get("ph") == "M" and event.get("name") == "process_name":
        process_names[event["pid"]] = event["args"]["name"]
    if event.get("ph") == "M" and event.get("name") == "thread_name":
        thread_names[(event["pid"], event["tid"])] = event["args"]["name"]
print("threads:", sorted({(process_names.get(p, p), n) for (p, _), n in thread_names.items()})[:20])

totals = collections.defaultdict(float)
counts = collections.Counter()
categories = collections.defaultdict(float)
# 融合の名前はコンパイルごとに変わるため、構成の間では出力の型で対応を取る。
first_args = {}
for event in events:
    if event.get("ph") != "X":
        continue
    process = process_names.get(event["pid"], "")
    thread = thread_names.get((event["pid"], event["tid"]), "")
    if "TPU" not in process or "Ops" not in thread:
        continue
    name = event["name"]
    first_args.setdefault(name, event.get("args", {}))
    totals[name] += event.get("dur", 0)
    counts[name] += 1
    args = event.get("args", {})
    categories[args.get("hlo_category", args.get("category", "?"))] += event.get("dur", 0)

total = sum(totals.values())
print(f"device_op_microseconds: {total:.0f} over {sum(counts.values())} op executions")
print("by category:")
for category, micros in sorted(categories.items(), key=lambda item: -item[1])[:15]:
    print(f"  {category:30s} {micros:12.0f} us {100 * micros / max(total, 1):5.1f}%")
print("top ops:")
for name, micros in sorted(totals.items(), key=lambda item: -item[1])[:top]:
    print(f"  {name:50s} {micros:12.0f} us {counts[name]:8d} calls {micros / counts[name]:8.2f} us/call")
    args = first_args[name]
    detail = args.get("long_name") or args.get("hlo_op") or str(args)
    print(f"    {str(detail)[:400]}")
    # 1 回の実行あたりの値。演算が MXU 律速か帯域律速かの見積もりに使う。
    print(f"    model_flops {args.get('model_flops', '?')} bytes_accessed {args.get('bytes_accessed', '?')}")
if first_args:
    print("op args keys:", sorted(next(iter(first_args.values())).keys()))

hlo = executable.hlo_modules()[0].to_string()
# PROFILE_GREP に正規表現を指定すると、最適化後の HLO で一致する行の数と先頭の行を表示する。
# 融合の名前はコンパイルごとに変わるため、構成の間では型で探す。
pattern = os.environ.get("PROFILE_GREP", "")
if pattern:
    matches = [line.strip() for line in hlo.splitlines() if re.search(pattern, line)]
    print(f"hlo lines matching {pattern!r}: {len(matches)}")
    for line in matches[:20]:
        print(f"  {line[:400]}")

# PROFILE_SHOW に演算名をカンマ区切りで指定すると、その演算とフュージョン本体の HLO を表示する。
show = [name for name in os.environ.get("PROFILE_SHOW", "").split(",") if name]
if show:
    for name in show:
        for line in hlo.splitlines():
            if f"%{name} = " in line:
                print(line.strip()[:600])
                called = line.split("calls=%")[-1].split(",")[0].split(" ")[0] if "calls=%" in line else None
                if called:
                    body = hlo.split(f"%{called} ")[1].split("\n}\n")[0] if f"%{called} " in hlo else ""
                    print("  body:", "\n    ".join(l.strip()[:300] for l in body.splitlines()[:40]))
