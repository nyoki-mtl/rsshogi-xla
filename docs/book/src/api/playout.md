# 乱数対局（`board::playout`）

`rsshogi_xla::board::playout` モジュールは、合法手マスクから一様かつ決定論的に 1 手をサンプリングし、デバイス上の `while` ループ内で対局を停止条件まで進める乱数対局グラフを提供する。
[`board::perft`](perft.md) と同様、将棋ルールの実装照合とデバイスのスループット計測の基準として用いられる。

```rust
use rsshogi_xla::board::playout::{
    Playout, is_stop_position, mix32, random_playout, random_playout_program, sample_uniform,
};
```

---

## 型と関数の一覧

| 識別子 | 種別 | 役割 |
| :--- | :--- | :--- |
| [`Playout`](#playout乱数対局グラフの出力構造体) | `struct` | `random_playout` が返す最終局面（`PositionBatch`）、各手の行動履歴テンソル、および実行ステップ数。 |
| [`mix32`](#mix3232-bit-整数ハッシュ攪拌) | `fn` | MurmurHash3 の 32-bit 最終化関数（fmix32）によって `U32` テンソルをビット攪拌する。 |
| [`sample_uniform`](#sample_uniform合法手の一様サンプリング) | `fn` | 合法手マスク `Pred [B, 2187]` の真の要素から、乱数シードとステップ番号に基づいて一様に 1 手を選んだ行動ラベル `S32 [B]` を返す。 |
| [`is_stop_position`](#is_stop_position対局停止条件の判定) | `fn` | 合法手がない、千日手状態が `None` 以外になった、または入玉宣言で勝てる局面に達したかを `Pred [B]` で返す。 |
| [`random_playout`](#random_playout乱数対局ループの構築) | `fn` | 全対局が停止するか指定ステップ数 `steps` に達するまで、乱数サンプリングと着手適用を繰り返す `while_loop` を構築する。 |
| [`random_playout_program`](#random_playout_program完結した乱数対局-mlir-モジュールの生成) | `fn` | 初期局面とシードを受け取って `random_playout` を実行し、行動列と最終状態を返す完全な StableHLO モジュール文字列を生成する。 |

---

## `Playout`（乱数対局グラフの出力構造体）

```rust
pub struct Playout {
    pub position: PositionBatch,
    pub actions: Tensor,
    pub steps: Tensor,
}
```

| フィールド | 要素型と形状 | 説明 |
| :--- | :--- | :--- |
| `position` | `PositionBatch`（15 テンソル） | ループ終了時点における各バッチ要素の最終局面。途中で停止したバッチ要素は、停止した時点の局面がそのまま保持される。 |
| `actions` | `S32 [B, steps]` | 各バッチ要素が各ステップで指した `MoveLabel` の raw 値（`0..2187`）。停止後のステップや未実行のステップには `-1` が入る。 |
| `steps` | `S32 []`（スカラー） | `while_loop` の本体が実際に実行された回数（`0..=steps`）。バッチ内の全対局が途中で停止した場合は `steps` 未満で終了する。 |

---

## 関数の詳細

### `mix32`（32-bit 整数ハッシュ攪拌）

```rust
pub fn mix32(x: &Tensor) -> Tensor
```

`ElementType::U32` の任意の形状のテンソル `x` に対して、MurmurHash3 の 32-bit 最終化関数（定数 `0x85eb_ca6b` と `0xc2b2_ae35` による乗算と右シフト XOR）を適用した同じ形状の `U32` テンソルを返す。
整数ビット演算のみで完結するため、CPU プラグインと TPU 実機で丸め誤差のない完全に同一の乱数キーを生成できる。

### `sample_uniform`（合法手の一様サンプリング）

```rust
pub fn sample_uniform(legal_mask: &Tensor, seed: &Tensor, step: &Tensor) -> Tensor
```

- **引数**：
  - `legal_mask`：`Pred [B, 2187]` の合法手マスク。
  - `seed`：`U32 []`（スカラー）の乱数シード。
  - `step`：`S32 []`（スカラー）の現在ステップ番号。
- **戻り値**：各バッチ要素で選ばれた行動ラベル `S32 [B]`。
- **アルゴリズム**：バッチ番号 `row`、行動ラベル番号 `column`、`step`、`seed` を `mix32` で混ぜて `1` 以上の擬似乱数キー `U32 [B, 2187]`（最下位ビットを `| 1u32` で立てて非ゼロを保証）を作り、`legal_mask` が偽の要素を `0` にマスクした上で `argmax(1)` をとる。合法手が 1 つ以上あれば必ず合法手の中から一様に選ばれる。

### `is_stop_position`（対局停止条件の判定）

```rust
pub fn is_stop_position(position: &PositionBatch) -> Tensor
```

各バッチ要素について、以下の 3 条件のいずれかが成り立つときに `true` となる `Pred [B]` を返す。

1. `!position.legal_mask.any(&[1])`：合法手が 1 つもない（詰み等）。
2. `position.repetition_state.ne(RepetitionState::None as i32)`：千日手状態（`Draw`、`Win`、`Lose`、`Superior`、`Inferior` のいずれか）が成立した。
3. `position.can_declare_win`：手番側が入玉宣言勝ちの条件を満たした。

どの停止理由を勝ち・負け・引き分けのどれに割り当てるかは、呼び出し側の方針に委ねられる。

### `random_playout`（乱数対局ループの構築）

```rust
pub fn random_playout(
    graph: &PositionGraph,
    initial: &PositionBatch,
    seed: &Tensor,
    steps: i32,
) -> Playout
```

- **履歴容量の契約（Panics）**：
  - `graph.history_capacity()` は `i64::from(steps)` より大きくなければならない（`H >= steps + 1`）。`H <= steps` の場合は構築時に panic する。
  - `initial` が `PositionGraph::from_normalized` 直後の局面（`ply == 0`）ではなく、すでに `p` 手進めた局面である場合は、全バッチ要素で `H - 1 - p >= steps` が成り立つことを呼び出し側が保証しなければならない。

### `random_playout_program`（完結した乱数対局 MLIR モジュールの生成）

```rust
pub fn random_playout_program(
    batch: i64,
    entering_king_rule: EnteringKingRule,
    steps: i32,
) -> String
```

`@random_playout` モジュールを構築し、MLIR テキストとして返す。生成される `@main` 関数の入出力契約は以下の通りである。

| 区分 | 順番 | 名前 / 内容 | 要素型と形状 |
| :--- | :--- | :--- | :--- |
| **入力引数** | `%arg0` | `board`（正規化盤面） | `S32 [B, 81]` |
| **入力引数** | `%arg1` | `hand`（正規化持ち駒） | `S32 [B, 2, 7]` |
| **入力引数** | `%arg2` | `side_to_move`（初期手番） | `S32 [B]` |
| **入力引数** | `%arg3` | `game_ply`（初期手数） | `S32 [B]` |
| **入力引数** | `%arg4` | `seed`（乱数シード） | `U32 []` |
| **戻り値** | `#0` | `actions`（指した行動ラベル列、未着手は `-1`） | `S32 [B, steps]` |
| **戻り値** | `#1` | `game_ply`（最終手数） | `S32 [B]` |
| **戻り値** | `#2` | `repetition_state`（最終局面の千日手状態） | `S32 [B]` |
| **戻り値** | `#3` | `can_declare_win`（最終局面の入玉宣言可否） | `Pred [B]` |
| **戻り値** | `#4` | `has_legal`（最終局面に合法手があるか） | `Pred [B]` |
| **戻り値** | `#5` | `steps`（ループを回した回数） | `S32 []` |
