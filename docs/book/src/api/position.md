# 局面グラフとバッチ状態（`board::position`）

`rsshogi_xla::board::position` モジュールは、ホスト側の `rsshogi::board::Position` とデバイス用の正規化表現を橋渡しする `NormalizedPosition`、デバイス上のバッチ局面状態を表す `PositionBatch`、および定数テーブルを保持して局面の初期化・着手適用・規則判定の計算グラフを組み立てる `PositionGraph` を提供する。
主要な型と関数はすべて `rsshogi_xla::board` 直下からもインポートできる。

```rust
use rsshogi_xla::board::{NormalizedPosition, PositionBatch, PositionGraph, flip};
```

---

## 型と関数の一覧

| 識別子 | 種別 | 役割 |
| :--- | :--- | :--- |
| [`NormalizedPosition`](#normalizedpositionホスト側の正規化局面) | `struct` | ホスト上で `rsshogi::board::Position` を手番側視点に正規化した盤面・持ち駒・手番・手数を保持するデータ構造。 |
| [`PositionBatch`](#positionbatchデバイス上のバッチ局面状態) | `struct` | デバイス上のバッチ局面（盤面、持ち駒、手番、手数、千日手履歴、合法手マスク、王手、千日手状態、入玉宣言可否）を表す 15 個の `Tensor` 群。 |
| [`PositionGraph`](#positiongraph局面構築と着手適用のグラフ) | `struct` | `AttackTables`、入玉ルール、履歴容量 `H` を保持し、`PositionBatch` の生成・更新・反復検索を行うグラフビルダー。 |
| [`flip`](#flip盤面と持ち駒の手番反転) | `fn` | 正規化盤面 `S32 [B, 81]` を 180 度回転して駒の色ビットを反転し、持ち駒 `S32 [B, 2, 7]` の手番側と相手側を入れ替える。 |

---

## `NormalizedPosition`（ホスト側の正規化局面）

ホスト CPU 上で `rsshogi::board::Position` をデバイス入力と同じ手番側視点の配列へ変換した構造体である。
デバイスへ転送する初期バッファの作成や、デバイスから読み出した盤面テンソルと `rsshogi` 参照局面のパリティ比較に用いる。

### フィールド一覧

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `board` | `[i32; 81]` | 手番側から見た盤面（インデックスは `file * 9 + rank`）。`0` が空きマス、`1..=14` が手番側の駒、`17..=30` が相手の駒。 |
| `hand` | `[[i32; 7]; 2]` | `[手番側, 相手側]` の持ち駒枚数。各 7 要素は `HandPiece` の順（歩、香、桂、銀、角、飛、金）。 |
| `side_to_move` | `rsshogi::types::Color` | 元の局面の手番（`Color::BLACK` または `Color::WHITE`）。 |
| `game_ply` | `i32` | SFEN の手数欄と同じ対局手数（平手初期局面では `1`）。 |

### メソッド一覧

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `from_position` | `pub fn from_position(position: &Position) -> Self` | `rsshogi::board::Position` を手番側から見た向きに正規化する。後手番（`Color::WHITE`）のときは盤面インデックスを `80 - index` で反転し、空でないマスの駒コードに `Piece::COLOR_BIT`（`16`）を XOR する。 |
| `hand_values` | `pub fn hand_values(&self) -> [i32; 14]` | `self.hand` を `[手番側の 7 種, 相手の 7 種]` のフラットな長さ 14 の配列に並べて返す。`S32 [B, 2, 7]` バッファへの転送にそのまま使える。 |

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::Color;
use rsshogi_xla::board::NormalizedPosition;

let pos = Position::from_sfen(STARTPOS_SFEN)?;
let norm = NormalizedPosition::from_position(&pos);

assert_eq!(norm.side_to_move, Color::BLACK);
assert_eq!(norm.game_ply, 1);
// 5 九（file 4, rank 8 -> index 44）に手番側の玉（PieceType::KING = 8）がある
assert_eq!(norm.board[4 * 9 + 8], 8);
// 5 一（file 4, rank 0 -> index 36）に相手の玉（16 + 8 = 24）がある
assert_eq!(norm.board[4 * 9], 24);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## `PositionBatch`（デバイス上のバッチ局面状態）

デバイス上の `B` 局面分の状態と履歴、および現局面の合法手・規則判定結果を束ねた構造体である。
全 15 フィールドはすべて同じ `Builder` とリージョンに属する `Tensor` である。

### フィールド一覧（`TENSOR_COUNT = 15`）

`PositionBatch::tensors` および `PositionBatch::from_tensors` は、以下の表のインデックス順（`0..15`）を厳密な契約として使用する。

| 順序 | フィールド | 要素型と形状 | 内容 |
| :--- | :--- | :--- | :--- |
| `0` | `board` | `S32 [B, 81]` | 手番側から見た正規化盤面。 |
| `1` | `hand` | `S32 [B, 2, 7]` | `[手番側, 相手]` の持ち駒枚数（歩、香、桂、銀、角、飛、金）。 |
| `2` | `side_to_move` | `S32 [B]` | 手番（`Color` の raw 値：`0` が先手、`1` が後手）。 |
| `3` | `game_ply` | `S32 [B]` | SFEN の手数欄と同じ手数。1 手進めるごとに `+1` される。 |
| `4` | `ply` | `S32 [B]` | `from_normalized` の初期局面（`0`）から適用した手の数。履歴配列への書き込み添字となる。 |
| `5` | `board_keys_low` | `U32 [B, H]` | 履歴各局面の盤面・手番キー（64 bit）の下位 32 bit。 |
| `6` | `board_keys_high` | `U32 [B, H]` | 履歴各局面の盤面・手番キー（64 bit）の上位 32 bit。 |
| `7` | `hand_history` | `S32 [B, H]` | 履歴各局面における手番側の持ち駒を 1 個の整数に詰めた値（歩香桂銀角飛金を下位から 5、3、3、3、2、2、3 bit の欄に置き、各欄の上に `0` の 1 bit を挟む）。 |
| `8` | `repetition_times` | `S32 [B, H]` | 履歴各局面における同一局面の出現回数（初出は `0`、4 回目成立時は `3`）。 |
| `9` | `repetition_types` | `S32 [B, H]` | 履歴各局面の完全一致の分類（`None`、`Win`、`Lose`、`Draw`）。 |
| `10` | `continuous_check` | `S32 [B, 2]` | `[先手, 後手]` の連続王手手数カウンタ（王手 1 回につき `+2`、非王手で `0` にリセット）。 |
| `11` | `legal_mask` | `Pred [B, 2187]` | 現局面の合法手マスク。合法な `MoveLabel` の位置が `true` になる。 |
| `12` | `is_in_check` | `Pred [B]` | 現局面で手番側の玉に王手がかかっているか。 |
| `13` | `repetition_state` | `S32 [B]` | 現局面の千日手状態（`RepetitionState` の判別値：`None = 0`, `Win = 1`, `Lose = 2`, `Draw = 3`, `Superior = 4`, `Inferior = 5`）。 |
| `14` | `can_declare_win` | `Pred [B]` | 現局面で手番側が入玉宣言勝ちできるか（`rsshogi::Position::declaration_win_move` が `Some` を返す条件と一致）。 |

### 定数とメソッド

| 項目 | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `TENSOR_COUNT` | `pub const TENSOR_COUNT: usize = 15` | `PositionBatch` を構成するテンソルの総数。 |
| `tensors` | `pub fn tensors(&self) -> Vec<Tensor>` | `while_loop` の状態や関数の戻り値に渡すため、15 個のテンソルをフィールド定義順の `Vec<Tensor>` として返す。 |
| `from_tensors` | `pub fn from_tensors(tensors: &[Tensor]) -> Self` | `tensors()` と同じ順序で並んだ長さ 15 のスライスから `PositionBatch` を復元する。スライス長が 15 でない場合は panic する。 |
| `select` | `pub fn select(condition: &Tensor, on_true: &Self, on_false: &Self) -> Self` | `condition`（`Pred [B]`）が真のバッチ要素には `on_true`、偽のバッチ要素には `on_false` の局面を全 15 テンソルにわたって選択する。 |

---

## `PositionGraph`（局面構築と着手適用のグラフ）

定数テーブル `AttackTables`、入玉宣言ルール、および千日手履歴の容量 `H` を保持し、`PositionBatch` を生成・更新する。

> [!IMPORTANT]
> `PositionGraph::new` は内部で `Builder::constant` を呼び出して定数テンソルを現在のリージョンに配置する。`while_loop` や `fori_loop` の内側からも定数を参照できるよう、**必ず最上位（トップレベル）のリージョンで `PositionGraph::new` を呼び出すこと**。

### メソッド一覧

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `new` | `pub fn new(builder: &Builder, entering_king_rule: EnteringKingRule, history_capacity: i64) -> Self` | トップレベルリージョンに定数テーブルを配置して `PositionGraph` を作成する。 |
| `history_capacity` | `pub fn history_capacity(&self) -> i64` | 設定された千日手履歴の容量 `H` を返す。 |
| `from_normalized` | `pub fn from_normalized(&self, board: &Tensor, hand: &Tensor, side_to_move: &Tensor, game_ply: &Tensor) -> PositionBatch` | 正規化された盤面・持ち駒・手番・手数テンソルから、`ply = 0` の初期 `PositionBatch` を作成する。 |
| `apply_move` | `pub fn apply_move(&self, position: &PositionBatch, label: &Tensor) -> PositionBatch` | 行動ラベル `label`（`S32 [B]`）を適用し、手番を反転して合法手と規則判定を更新した次の `PositionBatch` を返す。 |
| `repetition_state_with_distance` | `pub fn repetition_state_with_distance(&self, position: &PositionBatch, depth: &Tensor) -> (Tensor, Tensor)` | 各バッチ要素について `depth`（`S32 [B]`）手以内で最も近い同一盤面の反復分類（`S32 [B]`）と手数差（`S32 [B]`）を返す。 |
| `native_legal_move_order` | `pub fn native_legal_move_order(&self, position: &PositionBatch, labels: &Tensor) -> Tensor` | 合法手ラベル `labels`（`S32 [B, K]`）から、`rsshogi::movegen::generate_legal_all` と同じ昇順になる整列キー（`S32 [B, K]`）を返す。 |

### 各メソッドの詳細と契約

#### `PositionGraph::new`

```rust,ignore
pub fn new(
    builder: &Builder,
    entering_king_rule: EnteringKingRule,
    history_capacity: i64,
) -> Self
```

- **対応する入玉宣言ルール**：`EnteringKingRule::None`（入玉宣言なし）および `EnteringKingRule::Point27`（CSA 27 点法：先手 28 点・後手 27 点以上）に対応する。それ以外のバリアント（`Point24`、`Point27Handicap`、`TryRule`）を渡した場合は panic する。
- **履歴の容量 `history_capacity`（`H`）**：`history_capacity > 0` でなければならない（`0` 以下の場合は panic する）。`from_normalized` で作成した初期局面がスロット `0` となり、`apply_move` を呼ぶごとに `ply = 1, 2, ..., H - 1` のスロットへ盤面キーと持ち駒が記録される。したがって、最大 `steps` 手まで進める場合は `history_capacity >= steps + 1` を指定する。

#### `PositionGraph::apply_move`

```rust,ignore
pub fn apply_move(&self, position: &PositionBatch, label: &Tensor) -> PositionBatch
```

- **入力の前提条件**：`label` は `S32 [B]` の `MoveLabel` raw 値であり、進行中の各バッチ要素において `position.legal_mask` が `true` である合法手でなければならない。非合法なラベルを渡した場合や、合法手が 1 つもない局面（詰み等）に適用した結果のテンソル値は未規定となるため、終了済みスロットには [実践レシピ集](../getting-started/examples.md#1-終局済みスロットを保護しながらバッチを更新するpositionbatchselect) の通り `PositionBatch::select` を併用する。
- **履歴容量の上限**：`position.ply` が `H - 1` に達している局面に対してさらに `apply_move` を呼ぶと、`ply` が `H` 以上となり履歴配列の範囲外となるため記録されず、以降の千日手判定は有効な値を返さない。利用側は `ply` が `H - 1` を超える前に対局を打ち切る。

#### `PositionGraph::repetition_state_with_distance`

```rust,ignore
pub fn repetition_state_with_distance(
    &self,
    position: &PositionBatch,
    depth: &Tensor,
) -> (Tensor, Tensor)
```

`rsshogi::board::Position::repetition_state_with_distance` と同一の規則で、現局面（`position.ply`）から `4` 手以上の偶数手だけ過去に遡り、`min(depth, position.ply)` 手以内で最も近い同一盤面（または同一盤面で手番側の持ち駒に優劣がある局面）を探す。

- **戻り値 `(kind, distance)`**：
  - `kind`（`S32 [B]`）：一致が見つかった場合は、持ち駒が等しければ連続王手に応じた `Win`（`1`）/ `Lose`（`2`）/ `Draw`（`3`）、持ち駒に優劣があれば `Superior`（`4`）/ `Inferior`（`5`）を返す（出現回数が 4 回未満でも返す）。`depth` 以内に一致がなければ `RepetitionState::None`（`0`）を返す。
  - `distance`（`S32 [B]`）：一致した過去局面までの手数差（`4, 6, 8, ...`）。一致がなければ `0` を返す。

#### `PositionGraph::native_legal_move_order`

```rust,ignore
pub fn native_legal_move_order(&self, position: &PositionBatch, labels: &Tensor) -> Tensor
```

合法手ラベル `labels`（`S32 [B, K]`）に対し、ホスト側の `rsshogi::movegen::generate_legal_all` の生成順と同じ昇順を与える整列キー（`S32 [B, K]`）を返す。
上位の探索エンジンがデバイス上で合法手や方策確率を `Tensor::sort_unstable_by_key` などで並べ替え、CPU 側の探索と同順位のタイブレークを再現したいときに使用する。

- **順序の規則**：盤上の移動は「駒種（歩〜龍）→ 絶対座標の移動元マス → 絶対座標の移動先マス → 成り優先（成り → 不成）」の順に並び、駒打ちは盤上の手の後に「駒種（歩、香、桂、銀、金、角、飛）→ 絶対座標の移動先マス」の順で並ぶ。
- **パディング**：負の値（`-1` などの未設定スロット）には `i32::MAX` を返すため、昇順ソートの末尾に集まる。

---

## `flip`（盤面と持ち駒の手番反転）

```rust,ignore
pub fn flip(board: &Tensor, hand: &Tensor) -> (Tensor, Tensor)
```

手番側の視点で着手適用を終えた直後の盤面 `board`（`S32 [B, 81]`）と持ち駒 `hand`（`S32 [B, 2, 7]`）を、次の手番（相手番）の視点へ反転する。

1. `board.reverse(&[1])` で 81 マスの順序を逆順（`sq` と `80 - sq` の入れ替え、すなわち盤面の 180 度回転）にする。
2. 空きマス（`0`）以外のすべてのマスに対して `Piece::COLOR_BIT`（`16`）を XOR し、手番側の駒（`1..=14`）と相手の駒（`17..=30`）を入れ替える。
3. `hand.reverse(&[1])` で第 1 軸（サイズ 2）を逆順にし、手番側の持ち駒と相手の持ち駒を入れ替える。
