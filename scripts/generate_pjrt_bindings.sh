#!/usr/bin/env bash
# OpenXLA の PJRT C API ヘッダから Rust バインディングを生成する。
#
# 固定した openxla/xla の commit からヘッダを取得し、bindgen の出力を
# crates/rsshogi-xla/src/pjrt/sys.rs に書き込む。
# LIBCLANG_PATH を libclang.so のあるディレクトリに設定して実行する。
# libclang に組み込みヘッダが付属しない環境では、BINDGEN_EXTRA_CLANG_ARGS で
# stddef.h と stdbool.h の場所を -isystem で渡す。
set -euo pipefail

XLA_COMMIT="${XLA_COMMIT:-f376e33a2b0759b7922641c3953ecf0ecb034359}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/crates/rsshogi-xla/src/pjrt/sys.rs"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/xla/pjrt/c"
for name in pjrt_c_api.h pjrt_c_api_macros.h; do
  curl -sSfL "https://raw.githubusercontent.com/openxla/xla/$XLA_COMMIT/xla/pjrt/c/$name" \
    -o "$WORK/xla/pjrt/c/$name"
done

bindgen "$WORK/xla/pjrt/c/pjrt_c_api.h" \
  --output "$OUT" \
  --rust-target 1.85 \
  --rust-edition 2024 \
  --allowlist-type 'PJRT_.*' \
  --allowlist-var 'PJRT_.*' \
  --default-enum-style consts \
  --no-doc-comments \
  --raw-line "// openxla/xla $XLA_COMMIT の xla/pjrt/c/pjrt_c_api.h から bindgen で生成した。" \
  --raw-line '// scripts/generate_pjrt_bindings.sh で再生成し、手で編集しない。' \
  -- -x c -std=c11 -I"$WORK"

echo "generated $OUT from openxla/xla $XLA_COMMIT"
