#!/usr/bin/env bash
# example が組み立てる StableHLO を Colab の TPU で JAX のプロファイラにかけ、演算ごとの時間を表示する。
#
# 使い方:
#   scripts/colab/profile_example.sh <example> [args...]
#
# example を WSL の CPU プラグインで 1 回実行して MLIR と入力を書き出し、VM へ送って profile_mlir.py を実行する。
# JAX が TPU を握ったままにならないよう、VM 側ではカーネルとは別のプロセスで実行する。
# PROFILE_SHOW に演算名をカンマ区切りで渡すと、その演算の HLO も表示する。
# PROFILE_GREP に正規表現を渡すと、最適化後の HLO で一致する行を表示する。
# RSSHOGI_XLA_EXAMPLE_BINARY にビルド済みの example を渡すと、ビルドせずにそれで MLIR を書き出す。
# colab exec は VM 上の失敗を終了コードに反映しないため、run_example.sh と同じく
# VM 上の終了コードを出力の最後の行で受け取って判定する。
set -euo pipefail

CONFIG="${RSSHOGI_XLA_COLAB_CONFIG:-$HOME/.config/rsshogi-xla/colab-sessions.json}"
SESSION="${RSSHOGI_XLA_COLAB_SESSION:-rsxla-tpu}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
: "${RSSHOGI_XLA_PJRT_PLUGIN:?set RSSHOGI_XLA_PJRT_PLUGIN to the local CPU plugin}"

example="${1:?usage: $0 <example> [args...]}"
shift
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

binary="${RSSHOGI_XLA_EXAMPLE_BINARY:-}"
if [[ -z "$binary" ]]; then
  (cd "$ROOT" && cargo build --locked --release -p rsshogi-xla --example "$example")
  binary="$TARGET_DIR/release/examples/$example"
fi
sha256sum "$binary"
RSSHOGI_XLA_MLIR_OUT="$work/program.mlir" "$binary" "$@" >/dev/null
colab_cmd() { colab --config "$CONFIG" "$@"; }
colab_cmd upload -s "$SESSION" "$work/program.mlir" /content/program.mlir
colab_cmd upload -s "$SESSION" "$work/program.mlir.inputs.json" /content/program.mlir.inputs.json
# 段のバッファなど、JSON の外に書き出した入力は gzip で圧縮して送る。
for input in "$work"/program.mlir.in*.bin; do
  [[ -e "$input" ]] || continue
  gzip -1 "$input"
  colab_cmd upload -s "$SESSION" "$input.gz" "/content/$(basename "$input").gz"
done
colab_cmd upload -s "$SESSION" "$ROOT/scripts/colab/profile_mlir.py" /content/profile_mlir.py
cat > "$work/runner.py" <<PY
import os, subprocess, sys
env = dict(os.environ, PROFILE_SHOW="${PROFILE_SHOW:-}", PROFILE_TOP="${PROFILE_TOP:-40}",
           PROFILE_GREP=r"${PROFILE_GREP:-}")
result = subprocess.run([sys.executable, "/content/profile_mlir.py"], env=env, capture_output=True, text=True)
print(result.stdout, end="")
print(result.stderr[-3000:], end="", file=sys.stderr)
print(f"\n[rsshogi-xla] exit_code: {result.returncode}")
PY
colab_cmd exec -s "$SESSION" --timeout "${RSSHOGI_XLA_COLAB_TIMEOUT:-3600}" -f "$work/runner.py" \
  | tee "$work/log"
code="$(sed -n 's/^\[rsshogi-xla\] exit_code: //p' "$work/log" | tail -n 1)"
if [[ "$code" != 0 ]]; then
  echo "[rsshogi-xla] profile_mlir.py failed on the VM (exit code: ${code:-not reported})" >&2
  exit 1
fi
