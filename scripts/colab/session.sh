#!/usr/bin/env bash
# Colab の TPU セッションを確保、停止、確認する。
#
# 使い方:
#   scripts/colab/session.sh start [v6e1|v5e1]
#   scripts/colab/session.sh stop
#   scripts/colab/session.sh status
#
# セッション状態は RSSHOGI_XLA_COLAB_CONFIG（既定 ~/.config/rsshogi-xla/colab-sessions.json）に
# 分けて保存し、利用者の既定の colab CLI 状態には触れない。
# セッション名は RSSHOGI_XLA_COLAB_SESSION（既定 rsxla-tpu）で指定する。
set -euo pipefail

CONFIG="${RSSHOGI_XLA_COLAB_CONFIG:-$HOME/.config/rsshogi-xla/colab-sessions.json}"
SESSION="${RSSHOGI_XLA_COLAB_SESSION:-rsxla-tpu}"
COLAB_PYTHON="${RSSHOGI_XLA_COLAB_PYTHON:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$(dirname "$CONFIG")"
colab_cmd() { colab --config "$CONFIG" "$@"; }
adopt_cmd() { (cd /tmp && "$COLAB_PYTHON" -I "$SCRIPT_DIR/adopt_assignment.py" "$@"); }

case "${1:-}" in
  start)
    tpu="${2:-v6e1}"
    accelerator="$(echo "$tpu" | tr '[:lower:]' '[:upper:]')"
    # colab new が失敗したときに今回の割り当てを見分けるため、その前の割り当てを記録する。
    before="$(mktemp)"
    trap 'rm -f "$before"' EXIT
    adopt_cmd snapshot "$before"
    if ! colab_cmd new -s "$SESSION" --tpu "$tpu"; then
      # colab new は割り当ての完了前に応答待ちで失敗することがある。
      # colab new の前に無かった同じ機種の割り当てが 1 件だけ現れたら、この状態ファイルへ引き継ぐ。
      echo "[rsshogi-xla] colab new failed; waiting for the assignment to appear" >&2
      for _ in $(seq 1 20); do
        status=0
        adopt_cmd adopt "$CONFIG" "$SESSION" "$accelerator" "$before" || status=$?
        if [[ "$status" == 0 ]]; then
          break
        elif [[ "$status" == 2 ]]; then
          echo "[rsshogi-xla] cannot tell which assignment is ours; check 'colab sessions' and stop unused ones" >&2
          exit 2
        fi
        sleep 15
      done
    fi
    colab_cmd status -s "$SESSION"
    colab usage
    ;;
  stop)
    colab_cmd stop -s "$SESSION"
    colab usage
    ;;
  status)
    colab_cmd sessions
    colab usage
    ;;
  *)
    echo "usage: $0 start [v6e1|v5e1] | stop | status" >&2
    exit 2
    ;;
esac
