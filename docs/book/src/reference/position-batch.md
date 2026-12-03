# PositionBatch と履歴テンソル契約

[`PositionBatch`](../api/position.md#positionbatchデバイス上のバッチ局面状態) は、バッチサイズ `B`、履歴容量 `H` の対局状態と現局面の合法手・規則判定結果を保持する構造体である。`PositionBatch::tensors()` および `PositionBatch::from_tensors()` は、以下の **15 個のテンソル（`PositionBatch::TENSOR_COUNT = 15`）** を固定順序・要素型・形状で受け渡す契約に従う。

---

## 15 テンソルの並び順と形状

`while_loop` の状態変数や StableHLO 関数の入出力として `PositionBatch` を展開するときは、常に以下のインデックス `0` から `14` の順序で並ぶ。

| 順序 | フィールド名 | `ElementType` | MLIR 型表記 | 形状 (`dims`) | 値域・意味 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `board` | `S32` | `tensor<Bx81xi32>` | `[B, 81]` | 手番正規化後の盤面駒コード（`0`, `1..=14`, `17..=30`）。 |
| `1` | `hand` | `S32` | `tensor<Bx2x7xi32>` | `[B, 2, 7]` | 手番正規化後の持ち駒枚数（`[手番側, 相手側] × 7 駒種`）。 |
| `2` | `side_to_move` | `S32` | `tensor<Bxi32>` | `[B]` | 絶対手番（`Color` の raw 値：`0` が先手 `BLACK`、`1` が後手 `WHITE`）。 |
| `3` | `game_ply` | `S32` | `tensor<Bxi32>` | `[B]` | SFEN 互換の通算手数カウンタ（初期局面は通常 `1`、1 手ごとに `+1`）。 |
| `4` | `ply` | `S32` | `tensor<Bxi32>` | `[B]` | `from_normalized` の初期局面（`0`）から適用した手の数。履歴配列への書き込み添字。 |
| `5` | `board_keys_low` | `U32` | `tensor<BxHxui32>` | `[B, H]` | 履歴各局面の盤面・手番キー 64 bit の下位 32 bit。 |
| `6` | `board_keys_high` | `U32` | `tensor<BxHxui32>` | `[B, H]` | 履歴各局面の盤面・手番キー 64 bit の上位 32 bit。 |
| `7` | `hand_history` | `S32` | `tensor<BxHxi32>` | `[B, H]` | 履歴各局面における **手番側** の持ち駒を 1 個の整数に詰めた値。歩、香、桂、銀、角、飛、金の枚数を下位から 5、3、3、3、2、2、3 bit の欄に置き、各欄の上に `0` の 1 bit を挟む（開始位置は 0、6、10、14、18、21、24 bit、計 28 bit）。 |
| `8` | `repetition_times` | `S32` | `tensor<BxHxi32>` | `[B, H]` | 履歴各局面における同一局面の出現回数（初出は `0`、4 回目到達時は `3`）。 |
| `9` | `repetition_types` | `S32` | `tensor<BxHxi32>` | `[B, H]` | 履歴各局面の完全一致の分類（`RepetitionState` の判別値 `0..=3`）。 |
| `10` | `continuous_check` | `S32` | `tensor<Bx2xi32>` | `[B, 2]` | `[先手, 後手]` の連続王手手数カウンタ（王手 1 回につき `+2`、非王手で `0` にリセット）。 |
| `11` | `legal_mask` | `Pred` | `tensor<Bx2187xi1>` | `[B, 2187]` | 現局面の合法手マスク（合法な `MoveLabel` の位置が `true`）。 |
| `12` | `is_in_check` | `Pred` | `tensor<Bxi1>` | `[B]` | 現局面で手番側の玉に王手がかかっているか。 |
| `13` | `repetition_state` | `S32` | `tensor<Bxi32>` | `[B]` | 現局面の千日手状態（`RepetitionState` の判別値 `0..=5`）。 |
| `14` | `can_declare_win` | `Pred` | `tensor<Bxi1>` | `[B]` | 現局面で手番側が入玉宣言勝ちできるか。 |

---

## `game_ply` と `ply` の違い

`PositionBatch` は用途の異なる 2 つの手数カウンタを保持する。

| フィールド | 初期値 (`from_normalized`) | 役割 |
| :--- | :---: | :--- |
| `game_ply` | 呼び出し側が渡した `game_ply`（標準平手なら `1`、途中局面 SFEN ならその手数） | SFEN の手数欄や対局棋譜の通算手数と整合させるためのカウンタ。 |
| `ply` | 常に `0` | `board_keys_low` / `board_keys_high` / `hand_history` / `repetition_times` / `repetition_types` の **書き込みスロット位置（`0..H`）** を指す添字。 |

`PositionGraph::apply_move` を 1 回呼ぶごとに、`game_ply` と `ply` の両方が `+1` される。

---

## 履歴容量 `H`（`history_capacity`）の契約

履歴テンソル（`board_keys_low`, `board_keys_high`, `hand_history`, `repetition_times`, `repetition_types`）はすべて `[B, H]` の形で、第 1 次元に固定長 `H`（`PositionGraph::new` に渡した `history_capacity`）を持つ。XLA ではすべてのテンソル形状をコンパイル時に静的に確定させる必要があるため、対局開始からの履歴をスロット `0..H` に順番に格納する。

### 初期スロット `0` の記録

`PositionGraph::from_normalized` でバッチを初期化すると、スロット `0`（`ply = 0`）には初期局面自身の情報が書き込まれる。

- `ply[b] = 0`
- `board_keys_low[b, 0]`、`board_keys_high[b, 0]` = `board_key(board[b], side_to_move[b])` の下位と上位の 32 bit
- `hand_history[b, 0]` = `hand[b, 0, :]` を詰めた値
- `repetition_times[b, :] = 0`
- `repetition_types[b, :] = 0`

### 着手時の履歴書き込み

局面が `ply` から 1 手進んで新しい `ply`（$= \text{旧 ply} + 1$）になるとき、`iota(S32, &[1, H], 1).eq(ply)` のマスク選択によってスロット `ply` に新局面の `board_keys_low`、`board_keys_high`、`hand_history`、`repetition_times`、`repetition_types` が書き込まれる。

### 履歴容量の上限契約

有効な履歴記録と千日手判定が行えるのは **`ply <= H - 1` まで** である。

- `ply` が `H` 以上になると、`iota(0..H).eq(ply)` がどのスロットにも一致しなくなるため履歴に書き込まれず、それ以降の千日手判定結果は使えない。
- 最大 `steps` 手まで対局を進める場合、初期局面（スロット `0`）を含めて **`H >= steps + 1`** を指定しなければならない。`random_playout` は `graph.history_capacity() > steps` を実行前にアサートする。
- `H <= 0` を `PositionGraph::new` に渡した場合は panic となる。

---

## 終了済みスロットと `PositionBatch::select`

バッチ内の複数の対局を並行して進める際、一部のスロットが先に終局条件（合法手なし・千日手状態成立・入玉宣言可能）に達しても、テンソル演算は全 `B` スロットに対して一括で実行される。

終局済みスロットの盤面や `ply` が進み続けるのを防ぐため、`apply_move` の直後に停止マスク `stopped`（形状 `Pred [B]`）を用いて `PositionBatch::select(&stopped, &current_batch, &next_batch)` を適用し、停止済みスロットの状態をそのまま保持するのが標準パターンである。[`board::playout::random_playout`](../api/playout.md) はループ本体でこの選択処理を行っている。
