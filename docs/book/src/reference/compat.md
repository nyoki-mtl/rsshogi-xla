# rsshogi（CPU）との API・型対応表

`rsshogi-xla` は、CPU 向けの将棋ルールライブラリである `rsshogi`（`1.7.7`、`features = ["policy-labels"]`）をホスト側の型基盤および参照実装として使用している。このページでは、単一局面を CPU で扱う `rsshogi` と、バッチ局面を XLA デバイス上で扱う `rsshogi-xla` の API・データ構造の対応関係を整理する。

---

## `rsshogi` から共有して使う型

ホスト側のコードでは、`rsshogi` クレートの以下の型をそのままインポートして `rsshogi-xla` とやり取りする。

| 型名 (`rsshogi` 内のパス) | 用途 |
| :--- | :--- |
| `rsshogi::types::Color` | 先手（`Color::BLACK`, raw 値 `0`）/ 後手（`Color::WHITE`, raw 値 `1`）。 |
| `rsshogi::types::{File, Rank, Square}` | 筋（`0..9`）、段（`0..9`）、マス（`0..81` の筋優先インデックス、`Square::COUNT = 81`）。 |
| `rsshogi::types::{PieceType, Piece, HandPiece}` | 駒種、先後付き駒コード（`0, 1..=14, 17..=30`）、持ち駒種別（`0..7`、`HandPiece::COUNT = 7`）。 |
| `rsshogi::types::Move` | USI 互換の 16 bit 指し手表現。 |
| `rsshogi::board::{Position, MoveList, STARTPOS_SFEN}` | SFEN 解析・単一局面操作・CPU 参照実装。 |
| `rsshogi::labels::policy::{MoveLabel, MoveLabelClass}` | 2187 次元の行動ラベル（`MoveLabel::COUNT = 2187`）と 27 種の行動クラス。 |
| `rsshogi::types::RepetitionState` | 千日手・連続王手反則・優等/劣等局面の列挙型（判別値 `0..=5`）。 |
| `rsshogi::types::EnteringKingRule` | 入玉宣言ルール設定（`None`, `Point27`）。 |

---

## 機能・メソッドの対応表

| 操作・概念 | `rsshogi`（CPU・単一局面） | `rsshogi-xla`（ホスト変換 / XLA 計算グラフ） |
| :--- | :--- | :--- |
| **局面状態** | `rsshogi::board::Position` | ホスト：[`NormalizedPosition`](../api/position.md#normalizedpositionホスト側の正規化局面)<br>デバイス：[`PositionBatch`](../api/position.md#positionbatchデバイス上のバッチ局面状態)（15 テンソル） |
| **SFEN からの構築** | `Position::from_sfen(sfen)` | ホスト：`NormalizedPosition::from_position(&pos)`<br>グラフ：`PositionGraph::from_normalized(&board, &hand, &side_to_move, &game_ply)` |
| **指し手の表現** | `Move`（16 bit 構造体） | `MoveLabel` の raw 値（`0..2187` の `S32 [B]`） |
| **指し手 → ラベル変換** | `MoveLabel::from_move(mv, pos.turn())` | 同左（`rsshogi::labels::policy::MoveLabel::from_move` を使用） |
| **ラベル → 指し手変換** | — | [`rsshogi_xla::labels::move_from_label(&pos, label)`](../api/labels.md) |
| **全合法手生成** | `rsshogi::movegen::generate_legal_all(&pos, &mut list)` | [`rsshogi_xla::board::generate_legal_all(&tables, &board, &hand)`](../api/movegen.md)<br>（または `PositionBatch::legal_mask`） |
| **合法手の生成順再現** | `rsshogi::movegen::generate_legal_all` の出力順 | [`PositionGraph::native_legal_move_order(&position, &labels)`](../api/position.md#positiongraphnative_legal_move_order) |
| **王手判定** | `pos.in_check()` | `LegalMoves::is_in_check` / `PositionBatch::is_in_check`（`Pred [B]`） |
| **1 手進める** | `pos.do_move(mv)` | [`PositionGraph::apply_move(&position, &label)`](../api/position.md#positiongraphapply_move) |
| **千日手判定** | `pos.repetition_state()` | `PositionBatch::repetition_state`（`S32 [B]`） |
| **深さ制限付き千日手判定** | `pos.repetition_state_with_distance(depth)` | [`PositionGraph::repetition_state_with_distance(&position, &depth)`](../api/position.md#positiongraphrepetition_state_with_distance) |
| **入玉宣言判定** | `pos.declaration_win_move(rule).is_some()` | `PositionBatch::can_declare_win`（`Pred [B]`） |
| **perft** | `rsshogi::board::perft::compute_perft(&mut pos, depth)` | [`rsshogi_xla::board::perft::Perft::run(&client, &pos, depth)`](../api/perft.md) |
| **乱数対局** | CPU 乱数対局（`examples/reference_playout.rs`） | [`rsshogi_xla::board::playout::random_playout`](../api/playout.md) |

---

## ハッシュ値と履歴比較の違い

`rsshogi::board::Position` の Zobrist キーと `rsshogi-xla` の盤面・手番キー（`board_keys_low`、`board_keys_high`）は、千日手・優等/劣等局面を正しく検出するという **判定結果** は完全に一致するが、内部のハッシュ対象と用途が異なる。

| 項目 | `rsshogi`（CPU） | `rsshogi-xla`（XLA） |
| :--- | :--- | :--- |
| **ハッシュの算出元** | 絶対盤面 ＋ 手番の Zobrist キー（`u64`） | **手番正規化盤面 ＋ 手番** のキー（`U32 [B, 2]`） |
| **ハッシュ値の互換性** | `rsshogi` 独自の乱数テーブル | 乱数テーブルを持たず、マスと駒コードの番号を `mix32` で混合したデバイス上の履歴比較専用の値（`rsshogi` のキー値とは異なる） |
| **持ち駒の比較** | `board_key` 一致後に `Hand` の優劣を比較 | `board_keys_low` と `board_keys_high` の一致後に、`hand_history[b, h]`（7 駒種を 1 個の整数に詰めた値）の優劣をビット演算で比較 |

---

## CPU と XLA を組み合わせる典型的な役割分担

1. **対局開始前（ホスト CPU）**：
   `rsshogi::board::Position::from_sfen` で初期局面や開始局面集を読み込み、`NormalizedPosition::from_position` で正規化配列へ変換して `pjrt::Client::buffer_from_host` でデバイスへ転送する。
2. **自己対局・MCTS ループ中（XLA デバイス）**：
   デバイス上の `PositionBatch` に対して、`PositionGraph::apply_move` や上位のエンジン層によるニューラルネットワーク推論・MCTS 更新をホストへのコールバックなしで連続実行する。
3. **棋譜の復元・USI 出力（ホスト CPU）**：
   デバイスから読み出した行動ラベル列（`MoveLabel`）に対して、CPU 側の `rsshogi::board::Position` と [`labels::move_from_label`](../api/labels.md) を使って `Move`（USI 文字列）へ逆変換し、棋譜保存や検証を行う。
