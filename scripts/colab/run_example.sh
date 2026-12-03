#!/usr/bin/env bash
# rsshogi-xla の example を release でビルドし、Colab の TPU セッションで libtpu を使って実行する。
#
# 使い方:
#   scripts/colab/run_example.sh <example> [args...]
#
# WSL の Ubuntu 24.04 でビルドしたバイナリを、同じ glibc を持つ Colab の VM へ送る。
# example には RSSHOGI_XLA_PJRT_PLUGIN として VM 上の libtpu.so のパスを渡す。
# セッションは scripts/colab/session.sh start で事前に確保する。
# 実行の待ち時間の上限は RSSHOGI_XLA_COLAB_TIMEOUT（秒、既定 3600）で指定する。
# RSSHOGI_XLA_REMOTE_ENV に空白区切りの NAME=VALUE を渡すと、VM 上の example の環境変数に加える。
# RSSHOGI_XLA_EXAMPLE_BINARY にビルド済みの example を渡すと、ビルドせずにそれを送る。
# 同じセッションで別の revision のバイナリを比べるときに使い、送ったバイナリの SHA-256 を表示する。
#
# colab exec は VM 上の失敗を終了コードに反映しないため、VM 上の example の終了コードを
# 出力の最後の行で受け取り、0 でなければ、または受け取れなければ失敗する。
set -euo pipefail

CONFIG="${RSSHOGI_XLA_COLAB_CONFIG:-$HOME/.config/rsshogi-xla/colab-sessions.json}"
SESSION="${RSSHOGI_XLA_COLAB_SESSION:-rsxla-tpu}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

example="${1:?usage: $0 <example> [args...]}"
shift

binary="${RSSHOGI_XLA_EXAMPLE_BINARY:-}"
if [[ -z "$binary" ]]; then
  (cd "$ROOT" && cargo build --locked --release -p rsshogi-xla --example "$example")
  binary="$TARGET_DIR/release/examples/$example"
fi
sha256sum "$binary"
colab --config "$CONFIG" upload -s "$SESSION" "$binary" "/content/$example"

runner="$(mktemp --suffix=.py)"
log="$(mktemp)"
trap 'rm -f "$runner" "$log"' EXIT
python3 - "$example" "$@" > "$runner" <<'PY'
import json
import os
import sys

example, args = sys.argv[1], sys.argv[2:]
print(f"""
import os, subprocess, sys
import libtpu
binary = "/content/{example}"
os.chmod(binary, 0o755)
env = dict(os.environ, RSSHOGI_XLA_PJRT_PLUGIN=libtpu.get_library_path())
env.update(item.split("=", 1) for item in {json.dumps(os.environ.get("RSSHOGI_XLA_REMOTE_ENV", "").split())})
result = subprocess.run([binary, *{json.dumps(args)}], env=env, capture_output=True, text=True)
print(result.stdout, end="")
print(result.stderr[-4000:], end="", file=sys.stderr)
print(f"\\n[rsshogi-xla] exit_code: {{result.returncode}}")
""")
PY
colab --config "$CONFIG" exec -s "$SESSION" --timeout "${RSSHOGI_XLA_COLAB_TIMEOUT:-3600}" -f "$runner" \
  | tee "$log"
code="$(sed -n 's/^\[rsshogi-xla\] exit_code: //p' "$log" | tail -n 1)"
if [[ "$code" != 0 ]]; then
  echo "[rsshogi-xla] $example failed on the VM (exit code: ${code:-not reported})" >&2
  exit 1
fi
