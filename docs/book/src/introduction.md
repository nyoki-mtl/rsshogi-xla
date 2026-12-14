# rsshogi-xla

`rsshogi-xla` は、将棋の盤面表現、合法手生成、指し手の適用、千日手および連続王手の千日手判定、入玉宣言勝ち判定を Rust で StableHLO の計算グラフとして記述し、OpenXLA デバイス（CPU プラグインや Google Cloud TPU の `libtpu` など）上でバッチ実行するための MIT ライセンスのライブラリである。
`rsshogi` が CPU 上の単局面に対して提供するルール処理を、ホスト CPU へのコールバックを一切伴わない固定形状のテンソル演算へと写像し、デバイス完結型の自己対局や探索パイプラインの基盤として機能する。

## 主な機能

| カテゴリ | 提供する機能 |
|---|---|
| **正規化局面と指し手変換** | 手番側視点に統一した盤面 `S32 [B, 81]` と持ち駒 `S32 [B, 2, 7]` のテンソル契約、ホスト側 `rsshogi::board::Position` との相互変換（`NormalizedPosition`）、行動ラベル `MoveLabel`（2187 次元）と `rsshogi::types::Move` の変換（`labels::move_from_label`）。 |
| **テンソル合法手生成** | 飛び駒の遮り判定、王手検出、絶対ピン判定、王手回避、玉の自殺手除外、二歩、行き所のない駒、および打った歩の捕獲と相手玉の移動可否による打ち歩詰め判定を含む全合法手マスク `Pred [B, 2187]` と合法手の数 `S32 [B]` の生成（`board::movegen::generate_legal_all`、`count_legal_all`）。 |
| **バッチ局面管理と将棋規則** | `PositionGraph` と `PositionBatch`（15 テンソル）によるバッチ単位の着手適用（`apply_move`）、64-bit 盤面ハッシュと固定容量 `H` の履歴による千日手・連続王手・優等/劣等局面判定、探索木の深さを指定した反復検出（`repetition_state_with_distance`）、`rsshogi` と同じ順序の合法手整列キー（`native_legal_move_order`）、27 点法の入玉宣言判定。 |
| **デバイス完結の乱数対局と perft** | `stablehlo.while` ループ内で合法手の一様サンプリング（MurmurHash3 ベースの決定論的乱数）と局面更新を繰り返す `random_playout`、および段のバッファを深さ優先で受け渡して葉の数を数える `Perft`。CPU プラグインと TPU 実機の間で一致する結果を生成し、ルール照合とスループット計測の基準となる。 |
| **StableHLO グラフ構築層** | 外部の C++ バインディングに依存せず、Rust の型と演算子オーバーロードから MLIR generic 形式の StableHLO テキストを生成する `stablehlo::Builder` と `Tensor`（ブロードキャスト、精度指定可能な `dot_general`、高精度単項演算、`gather` / `scatter`、`sort`、`while_loop` / `fori_loop`）。 |
| **PJRT C API 接続層** | 実行時に共有ライブラリ（`libpjrt_cpu.so` や `libtpu.so`）を動的ロードし、単一デバイス固定または複数デバイス向けのポータブルコンパイル、ホストとデバイス間の行優先バッファ転送、非 donation 実行、実行時のクライアントおよび配置デバイス照合、スレッド安全な共有（`Send + Sync`）を担う軽量な FFI 接続層（`pjrt::Plugin`、`Client`、`Executable`、`Buffer`）。 |

## 最小コード例

`rsshogi-xla` では、`stablehlo::Builder` 上に `PositionGraph` を構築して MLIR テキストを出力し、`pjrt::Plugin` で読み込んだデバイスプラグインでコンパイルおよび実行する。

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::{NormalizedPosition, PositionGraph};
use rsshogi_xla::stablehlo::{Builder, ElementType};

// 1. バッチサイズ 4、履歴容量 16、27 点法で初期局面の合法手マスクを求めるグラフを構築
let batch = 4;
let builder = Builder::new("initial_legal_moves");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 16);
let pos_batch = graph.from_normalized(&board, &hand, &side, &game_ply);
let mlir_text = builder.build(&[pos_batch.legal_mask, pos_batch.is_in_check]);

// 2. ホスト側で rsshogi の平手初期局面を正規化表現へ変換
let start = Position::from_sfen(STARTPOS_SFEN).unwrap();
let norm = NormalizedPosition::from_position(&start);
assert_eq!(norm.game_ply, 1);
assert!(mlir_text.contains("module @initial_legal_moves"));
```

生成した `mlir_text` を PJRT プラグインでコンパイルして実行する完全な手順は [クイックスタート](getting-started/quickstart.md) を参照。

## 目的別の読み進め方

本マニュアルは対象読者の目的に合わせて 4 部構成をとる。

| 読者の目的 | 参照するパート | 主な内容 |
|---|---|---|
| **環境を整えて最初のグラフを動かす** | [はじめに](getting-started/installation.md) | ツールチェーンと PJRT プラグインの準備、[クイックスタート](getting-started/quickstart.md)、バッチ対局ループや探索統合の[実践レシピ集](getting-started/examples.md)。 |
| **Rust からグラフ構築やデバイス実行を組み込む** | [Rust API リファレンス](api/index.md) | [`PositionGraph` / `PositionBatch`](api/position.md)、[`generate_legal_all` / `AttackTables`](api/movegen.md)、[`random_playout`](api/playout.md)、[`stablehlo`](api/stablehlo.md)、[`pjrt`](api/pjrt.md) の全公開 API 仕様。 |
| **テンソル形状、駒コード、行動ラベルの契約を確認する** | [テンソル契約とデータ仕様](reference/normalized-position.md) | [正規化局面と座標系](reference/normalized-position.md)、[2187 行動ラベル仕様](reference/move-labels.md)、[`PositionBatch` の 15 テンソル契約](reference/position-batch.md)、[千日手・入玉宣言仕様](reference/rules.md)、[`rsshogi` との対応表](reference/compat.md)、[FAQ](reference/faq.md)。 |
| **テンソル演算アルゴリズムや TPU 最適化の仕組みを知る** | [内部設計とアルゴリズム](internals/index.md) | [`AttackTables` の表構造](internals/attack-tables.md)、[`bf16` 行列積による合法手生成と打ち歩詰め](internals/movegen.md)、[`source_rays` による着手適用](internals/position-update.md)、[千日手走査](internals/repetition-and-declaration.md)、[PJRT / StableHLO の内部設計](internals/stablehlo-and-pjrt.md)、[検証と TPU プロファイル](internals/verification.md)。 |

## 関連リポジトリと外部リンク

- **rsshogi-xla（GitHub）**：<https://github.com/nyoki-mtl/rsshogi-xla>
- **rsshogi-xla（crates.io / docs.rs）**：<https://crates.io/crates/rsshogi-xla> / <https://docs.rs/rsshogi-xla>
- **rsshogi**：<https://github.com/nyoki-mtl/rsshogi>（ホスト側の局面型、指し手型、参照実装として利用する将棋コアライブラリ。マニュアル：<https://nyoki-mtl.github.io/rsshogi/>）
- **OpenXLA / StableHLO / PJRT**：<https://openxla.org/>
