# rsshogi-xla

[![crates.io](https://img.shields.io/crates/v/rsshogi-xla?style=flat-square&logo=rust&logoColor=white)](https://crates.io/crates/rsshogi-xla) [![docs.rs](https://img.shields.io/docsrs/rsshogi-xla?style=flat-square&logo=rust&logoColor=white)](https://docs.rs/rsshogi-xla) [![Documentation](https://img.shields.io/badge/docs-mdBook-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://nyoki-mtl.github.io/rsshogi-xla/) [![MIT License](https://img.shields.io/badge/license-MIT-blue?style=flat-square&logo=opensourceinitiative&logoColor=white)](https://github.com/nyoki-mtl/rsshogi-xla/blob/main/LICENSE)

将棋のルールを Rust で計算グラフとして記述し、OpenXLA のデバイス（CPU プラグインや Cloud TPU の `libtpu` など）でバッチ実行するためのライブラリ。
`rsshogi` が CPU で提供する局面、合法手、着手、千日手と入玉宣言の判定を、ホストへの callback を伴わないテンソル演算としてデバイス上で提供する。

Rust で StableHLO の MLIR テキストを組み立て、OpenXLA の PJRT C API で CPU プラグインや `libtpu` に渡して実行する。
ルールの判定結果は `rsshogi` と照合している。
探索、評価器、終局規則はこのリポジトリに含めず、上位のエンジン層が持つ。

## インストール

Rust 1.95 以降（Edition 2024）に対応する。
グラフ構築とホスト側の局面変換だけであれば、C++ ツールチェーンや XLA ライブラリがない環境（Windows、macOS、Linux）でもそのままビルドできる。

### crates.io から導入する

`Cargo.toml` に `rsshogi-xla` とホスト側型定義用の `rsshogi`（`policy-labels` feature 有効）を追加する。
`rsshogi` をすでに固定しているプロジェクトでは、その版を `rsshogi-xla` が使う版に揃える。

```toml
[dependencies]
rsshogi = { version = "1.7.7", features = ["policy-labels"] }
rsshogi-xla = "0.1.0"
```

### ソースから導入する

リポジトリから直接参照する場合は `git` またはローカルの `path` を指定する。

```toml
[dependencies]
rsshogi = { version = "1.7.7", features = ["policy-labels"] }
rsshogi-xla = { git = "https://github.com/nyoki-mtl/rsshogi-xla" }
```

デバイス実行に必要な PJRT プラグイン（`libpjrt_cpu.so`、`libtpu.so`）の準備手順は [セットアップとプラグイン準備](https://nyoki-mtl.github.io/rsshogi-xla/getting-started/installation.html) を参照する。

## クイックスタート

`stablehlo::Builder` と `PositionGraph` で初期局面の合法手マスクを求める計算グラフを組み立て、ホスト側では `NormalizedPosition` で `rsshogi::board::Position` を正規化する。

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::{NormalizedPosition, PositionGraph};
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 4;
let builder = Builder::new("initial_legal_moves");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 16);
let pos_batch = graph.from_normalized(&board, &hand, &side, &game_ply);
let mlir = builder.build(&[pos_batch.legal_mask, pos_batch.is_in_check]);

let start = Position::from_sfen(STARTPOS_SFEN).unwrap();
let norm = NormalizedPosition::from_position(&start);
assert_eq!(norm.game_ply, 1);
assert!(mlir.contains("module @initial_legal_moves"));
```

生成した MLIR を PJRT プラグインでコンパイルして実行する手順、着手適用、複数デバイスでの並列実行は [クイックスタート](https://nyoki-mtl.github.io/rsshogi-xla/getting-started/quickstart.html) と [実践レシピ集](https://nyoki-mtl.github.io/rsshogi-xla/getting-started/examples.html) にまとめる。

## ドキュメント

- **[rsshogi-xla マニュアル（mdBook）](https://nyoki-mtl.github.io/rsshogi-xla/)**：導入ガイド、Rust API リファレンス、テンソル契約仕様、内部アルゴリズム、検証と TPU プロファイル解説。
- **[Rust API ドキュメント（docs.rs）](https://docs.rs/rsshogi-xla)**：クレート公開 API の rustdoc リファレンス。

## 構成要素

- **board**：正規化した局面のテンソル契約、利きテーブル（`attack_tables`）、合法手マスクと合法手数（`movegen`）、局面のバッチと着手、千日手と入玉宣言、rsshogi 互換の合法手整列キー（`position`）、乱数対局（`playout`）、perft（`perft`）。
- **labels**：行動ラベル（`rsshogi` の `MoveLabel`）と `rsshogi` の指し手の変換。
- **pjrt**：OpenXLA の PJRT C API を実行時に読み込む接続層。単一デバイス固定実行、複数デバイス向けのポータブル実行（`compile_portable` と `execute_on_device`）、およびスレッド安全な共有（`Send + Sync`）を提供する。
- **stablehlo**：StableHLO の MLIR generic テキストを組み立てる構築層。要素演算、ブロードキャスト、`reduce`、`dot_general`（精度指定含む）、`gather`、`scatter`、`sort`、`while` を型付きテンソル演算として記述できる。

## 開発と検証

Rust 1.95.0 と `make` を使う。
通常のテストの入口はローカルの `make check` である。
GitHub Actions は GitHub Pages への文書公開と、リリース用タグからの crates.io 公開を担う。
以下のローカルチェックは PJRT プラグインなしで実行できる。

```sh
make check
make reference
```

`make check` は Rust の整形検査、Clippy、単体テスト、doc-test、rustdoc、CPU 参照 example を実行する。
整形を書き換える場合は `make format` を使う。
`just` を導入した環境では `just check` も同じ入口になる。

任意の SFEN に対する参照合法手を表示する。

```sh
cargo run --locked -p rsshogi-xla --example reference_position -- "4k4/9/9/9/9/9/9/9/4K4 b - 1"
```

参照 example は固定した公開版 `rsshogi`（対象リリースでは 1.7.7）を使い、合法手を USI 表記でソートして出力する。
手の列挙順を比較条件に含めず、集合として照合するための入口であり、XLA 実行を検証するものではない。

PJRT プラグインを使う検査は、Linux または WSL2 で `RSSHOGI_XLA_PJRT_PLUGIN` にプラグインの共有ライブラリを指定して実行する。
CPU プラグインで複数デバイス向けの統合テストを通す場合は、`XLA_FLAGS` で仮想デバイス数を 2 以上に指定する。

```sh
RSSHOGI_XLA_PJRT_PLUGIN=/path/to/libpjrt_cpu.so \
XLA_FLAGS=--xla_force_host_platform_device_count=2 \
make check-xla
```

Colab の TPU で example を実行する手順は [scripts/README.md](scripts/README.md) にまとめる。

mdBook を導入した環境では `make docs` で利用者向け文書をビルドする。
生成した `docs/book/book/index.html` をブラウザーで開いて確認できる。

## 構成

```text
crates/rsshogi-xla/    将棋のルールのグラフ、PJRT 接続層、StableHLO 構築層、example
docs/book/             利用者向け文書の mdBook ソース
scripts/               バインディング生成と Colab TPU 実行のスクリプト
.github/workflows/     GitHub Pages 公開（docs.yml）と crates.io 公開（rust-release.yml）
```

## 設計の方針

- `rsshogi` と同じ責務の分け方にする。局面は合法手、王手、千日手の状態、宣言勝ちの可否を返し、終局の規則は利用側が持つ。
- 局面と履歴は、上限が明示された静的形状のテンソルとしてデバイス上に保持する。
- 探索中のホストへの callback を使わずに済むよう、ルールの処理をすべてグラフで行う。
- コンパイル時間、実行時間、メモリ使用量を分けて測定する。

## 参考資料

- [rsshogi](https://github.com/nyoki-mtl/rsshogi)
- [OpenXLA](https://openxla.org/)
- [StableHLO 仕様](https://openxla.org/stablehlo/spec)
- [PJRT](https://openxla.org/xla/pjrt)
- [mctx](https://github.com/google-deepmind/mctx)
- [PGX](https://github.com/sotetsuk/pgx)

本プロジェクトのコードは MIT ライセンスで配布する。
OpenXLA の PJRT C API から生成したバインディングには Apache License 2.0 を適用する。[ライセンス表示](crates/rsshogi-xla/NOTICE)
