# Rust API リファレンス

`rsshogi_xla` クレートは、将棋の盤面表現とルールを計算グラフとして記述する `board` モジュール、行動ラベルをホスト側の指し手へ戻す `labels` モジュール、StableHLO の MLIR テキストを組み立てる `stablehlo` モジュール、および OpenXLA の PJRT C API を呼び出す `pjrt` モジュールを提供する。
各アイテムの rustdoc は [docs.rs/rsshogi-xla](https://docs.rs/rsshogi-xla) からも参照できる。

## このリファレンスの読み方

各ページは共通の記法規則で記述されている。

- **テンソル形状の表記**：各テンソルの型と形状は `ElementType [dim0, dim1, ...]`（スカラーは `ElementType []`）の形式で示す。たとえば `S32 [B, 81]` は要素型 `ElementType::S32`（32-bit 符号付き整数）、次元 `[B, 81]` の 2 次元テンソルを表す。`B` はバッチサイズ、`H` は千日手履歴の容量を表す。
- **ホスト側とデバイス側の区別**：`NormalizedPosition` や `labels::move_from_label` のようにホスト CPU 上で即座に値を計算する API と、`PositionGraph` や `Tensor` のように `Builder` に StableHLO 命令を追加して計算グラフを組み立てる API を明確に区別して記載する。
- **エラーと Panic の方針**：
  - **グラフ構築時（`stablehlo`、`board`）**：テンソル形状の不一致、ブロードキャスト不能な次元、未対応の `EnteringKingRule`、履歴容量 `H <= 0`、リージョンスコープ外の `Tensor` 参照などは、プログラム上の配線ミス（バグ）として構築時に即座に `panic!` する。
  - **PJRT ランタイム実行時（`pjrt`）**：共有ライブラリのロード失敗、API バージョン不一致、MLIR コンパイル失敗、ホスト配列長と次元数の不一致、デバイス転送や実行時のエラーはすべて `pjrt::Result<T>`（`Result<T, pjrt::Error>`）として返却する。

---

## モジュール構成と主要 API 一覧

`rsshogi_xla::board` は利便性のため、サブモジュール内の主要型と関数（`AttackTables`、`LegalMoves`、`count_legal_all`、`generate_legal_all`、`NormalizedPosition`、`PositionBatch`、`PositionGraph`、`flip`）を `board` 直下にも再エクスポートしている。

| モジュール | 主な型・トレイト・関数 | 説明 |
| :--- | :--- | :--- |
| [`board::position`](position.md) | `NormalizedPosition`, `PositionBatch`, `PositionGraph`, `flip()` | ホスト局面と正規化局面の変換、デバイス上の 15 テンソルからなるバッチ局面管理、着手の適用、千日手・連続王手・優劣局面判定、深さ指定反復検出、`rsshogi` 互換の合法手整列キー（`native_legal_move_order`）、27 点法入玉宣言判定を行う。 |
| [`board::movegen`](movegen.md) / [`board::attack_tables`](movegen.md) | `AttackTables`, `DIRECTION_CLASS_COUNT`, `direction_class()`, `LegalMoves`, `generate_legal_all()`, `count_legal_all()` | 利き・遮り・移動元逆引き用の定数テーブル配置、および王手・ピン・二歩・打ち歩詰めを考慮した全合法手マスク（`Pred [B, 2187]`）と合法手の数（`S32 [B]`）の生成を行う。 |
| [`board::playout`](playout.md) | `Playout`, `mix32()`, `sample_uniform()`, `is_stop_position()`, `random_playout()`, `random_playout_program()` | 決定論的な整数ハッシュによる合法手の一様サンプリングと、デバイス上の `while` ループによる乱数対局グラフを提供する。 |
| [`board::perft`](perft.md) | `Perft`, `PerftConfig`, `PerftRun`, `PerftReference`, `compact_legal_moves()`, `perft_root_program()`, `perft_expand_program()`, `perft_count_program()` | 段のバッファを深さ優先で受け渡し、指定した局面から depth 手で到達する葉の数をデバイス上で数える。 |
| [`labels`](labels.md) | `move_from_label()` | デバイス上の行動ラベル（`rsshogi::labels::policy::MoveLabel`）を、ホスト側の `rsshogi::board::Position` に照らして `rsshogi::types::Move` へ変換する。 |
| [`stablehlo`](stablehlo.md) | `Builder`, `Tensor`, `TensorType`, `ElementType`, `DotPrecision`, `Literal`, `ReduceOp`, `HostElement`, `IntoOperand` | 型付きテンソルハンドルと演算子オーバーロードから、MLIR generic 形式の StableHLO プログラムを構築する。 |
| [`pjrt`](pjrt.md) | `Plugin`, `Client`, `Executable`, `Buffer`, `Element`, `Error`, `Result` | PJRT プラグイン共有ライブラリを実行時に読み込み、StableHLO の単一デバイス固定またはポータブルコンパイル、デバイス指定バッファ転送、複数デバイス並列実行（`Send + Sync`）を行う。 |

---

## インポート例

```rust
// 将棋の局面グラフと合法手生成
use rsshogi_xla::board::{
    AttackTables, LegalMoves, NormalizedPosition, PositionBatch, PositionGraph, count_legal_all,
    flip, generate_legal_all,
};
use rsshogi_xla::board::playout::{
    Playout, is_stop_position, mix32, random_playout, random_playout_program, sample_uniform,
};
use rsshogi_xla::board::perft::{Perft, PerftConfig, PerftReference, PerftRun};
use rsshogi_xla::labels::move_from_label;

// StableHLO 構築層と PJRT 接続層
use rsshogi_xla::stablehlo::{
    Builder, DotPrecision, ElementType, Literal, ReduceOp, Tensor, TensorType,
};
use rsshogi_xla::pjrt::{Buffer, Client, Element, Error, Executable, Plugin, Result};

// ホスト側で併用する rsshogi の型
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::{MoveLabel, MoveLabelClass};
use rsshogi::types::{Color, EnteringKingRule, HandPiece, Move, Piece, PieceType, RepetitionState, Square};
```
