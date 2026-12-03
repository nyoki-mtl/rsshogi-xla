# 実行スクリプト

PJRT バインディングの生成と、TPU での実行に使うスクリプトを置く場所。
機種、dependency の版、入力、実行条件、artifact の出力先を引数または設定として明示する。

## PJRT バインディングの生成

generate_pjrt_bindings.sh は、固定した openxla/xla の commit から pjrt_c_api.h を取得し、
bindgen で crates/rsshogi-xla/src/pjrt/sys.rs を再生成する。
bindgen-cli と libclang が必要になる。

~~~sh
LIBCLANG_PATH=/path/to/libclang/dir \
BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-linux-gnu/13/include" \
scripts/generate_pjrt_bindings.sh
~~~

## Colab の TPU で実行する

colab/ のスクリプトは、WSL の Ubuntu 24.04 から colab CLI で TPU セッションを操作する。
セッション状態は ~/.config/rsshogi-xla/colab-sessions.json に分け、利用者の他のセッションに触れない。

~~~sh
scripts/colab/session.sh start v6e1
scripts/colab/run_example.sh pjrt_connection
scripts/colab/session.sh stop
~~~

run_example.sh は example を WSL で release ビルドし、VM へ送り、VM の libtpu.so を
RSSHOGI_XLA_PJRT_PLUGIN に指定して実行する。
VM と WSL の glibc が同じ版であることを前提にする。
colab exec は VM 上の失敗を終了コードに反映しないため、VM 上の example の終了コードを出力の最後の行で受け取り、
0 でなければ、または受け取れなければスクリプトを失敗させる。

同じセッションで別の revision の example を比べるときは、RSSHOGI_XLA_EXAMPLE_BINARY にビルド済みのバイナリを渡す。
run_example.sh と profile_example.sh は作業ツリーをビルドせずにそのバイナリを使い、SHA-256 を表示する。

colab new が応答待ちで失敗しても、サーバ側に割り当てが残ることがある。
session.sh start は colab new の前に全ての割り当てを記録し、失敗した場合は、
その後に現れた同じ機種の割り当てが 1 件だけなら adopt_assignment.py で引き継ぐ。
2 件以上現れた場合は、どれが今回の割り当てか区別できないため引き継がずに終了する。
課金を止めるため、結果を取得したら必ず session.sh stop を実行する。

## TPU 上のプロファイル

colab/profile_example.sh は example の StableHLO を書き出し、VM 上の JAX のプロファイラで演算ごとの時間を表示する。
JAX は計測にだけ使い、カーネルとは別のプロセスで実行して TPU を握ったままにしない。
PROFILE_SHOW に演算名を渡すと、その演算の最適化後の HLO も表示する。
PROFILE_GREP に正規表現を渡すと、最適化後の HLO で一致する行を表示する。融合の名前はコンパイルごとに変わるため、構成の間では型で探す。
上位の演算には、1 回の実行あたりの model_flops と bytes_accessed も表示する。
perft では、RSSHOGI_XLA_PERFT_MODULE に count か expand を指定し、最初の `局面名:depth` で count が受け取る段を入力にする。
段のバッファは有効な行だけを gzip で送り、VM で残りの行を 0 で埋める。

~~~sh
scripts/colab/profile_example.sh random_playout 256 320 1 1
PROFILE_SHOW=fusion.3 scripts/colab/profile_example.sh random_playout 256 320 1 1
RSSHOGI_XLA_PERFT_MODULE=count scripts/colab/profile_example.sh perft 128 1024 262144 startpos:5:0
~~~
