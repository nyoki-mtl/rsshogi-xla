# rsshogi-xla

[![Documentation](https://img.shields.io/badge/docs-mdBook-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://nyoki-mtl.github.io/rsshogi-xla/) [![MIT License](https://img.shields.io/badge/license-MIT-blue?style=flat-square&logo=opensourceinitiative&logoColor=white)](https://github.com/nyoki-mtl/rsshogi-xla/blob/main/LICENSE)

将棋のルールを Rust で計算グラフとして記述し、OpenXLA のデバイス（TPU など）で実行するためのライブラリ。
rsshogi が CPU で提供する局面、合法手、着手、千日手と入玉宣言の判定を、バッチのテンソル演算としてデバイス上で提供する。

Rust で StableHLO を組み立て、OpenXLA の PJRT C API で CPU プラグインや libtpu に渡して実行する。
ルールは rsshogi と照合している。
探索と評価器はこのリポジトリに含めず、上位のエンジン層が持つ。

## ドキュメント

- **[rsshogi-xla マニュアル（mdBook）](https://nyoki-mtl.github.io/rsshogi-xla/)**：導入ガイド、Rust API リファレンス、テンソル契約仕様、内部アルゴリズム、検証と TPU プロファイル解説。

## 構成要素

- board：正規化した局面のテンソル契約、利きテーブル、合法手マスク、局面のバッチと着手、千日手と入玉宣言、乱数対局、perft。
- labels：行動ラベル（rsshogi の MoveLabel）と rsshogi の指し手の変換。
- pjrt：OpenXLA の PJRT C API を実行時に読み込む接続層（CPU プラグインと libtpu）。
- stablehlo：StableHLO の MLIR テキストを組み立てる構築層。

## 開発

Rust 1.95.0 と make を使う。
以下のローカルチェックは PJRT プラグインなしで実行できる。

~~~sh
make check
make reference
~~~

make check は Rust の整形、lint、テスト、rustdoc、CPU 参照 example を実行する。
整形を書き換える場合は make format を使う。
just を導入した環境では just check も同じ入口になる。

任意の SFEN に対する参照合法手を表示する。

~~~sh
cargo run --locked -p rsshogi-xla --example reference_position -- "4k4/9/9/9/9/9/9/9/4K4 b - 1"
~~~

参照 example は固定した公開版 rsshogi 1.7.5 を使い、合法手を USI 表記でソートして出力する。
手の列挙順を比較条件に含めず、集合として照合するための入口である。
これは CPU 側の参照実行であり、XLA 実行を検証するものではない。

PJRT プラグインを使う検査は、Linux で RSSHOGI_XLA_PJRT_PLUGIN にプラグインの共有ライブラリを指定して実行する。

~~~sh
RSSHOGI_XLA_PJRT_PLUGIN=/path/to/libpjrt_cpu.so make check-xla
~~~

Colab の TPU で example を実行する手順は [scripts/README.md](scripts/README.md) にまとめる。

## 構成

~~~text
crates/rsshogi-xla/    将棋のルールのグラフ、PJRT 接続層、StableHLO 構築層、example
docs/book/            利用者向け文書の mdBook ソース
scripts/              バインディング生成と Colab TPU 実行のスクリプト
.github/workflows/    make check の CI と mdBook の GitHub Pages 公開
~~~

mdBook を導入した環境では make docs で利用者向け文書をビルドする。
生成した `docs/book/book/index.html` をブラウザーで開いて確認できる。

## 設計の方針

- rsshogi と同じ責務の分け方にする。局面は合法手、王手、千日手の状態、宣言勝ちの可否を返し、終局の規則は利用側が持つ。
- 局面と履歴は、上限が明示されたテンソルとしてデバイス上に保持する。
- 探索中のホストへの callback を使わずに済むよう、ルールの処理をすべてグラフで行う。
- コンパイル時間、実行時間、メモリ使用量を分けて測定する。

## 参考資料

- [OpenXLA](https://openxla.org/)
- [StableHLO 仕様](https://openxla.org/stablehlo/spec)
- [PJRT](https://openxla.org/xla/pjrt)
- [mctx](https://github.com/google-deepmind/mctx)
- [PGX](https://github.com/sotetsuk/pgx)

ライセンスは MIT。
