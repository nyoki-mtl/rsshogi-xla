# 着手適用と盤面反転のアルゴリズム

[`PositionGraph::apply_move`](../api/position.md#positiongraphapply_move) およびその内部の `PositionGraph::apply`（`crates/rsshogi-xla/src/board/position/mod.rs`）は、手番正規化済みの盤面 `board`（`S32 [B, 81]`）と持ち駒 `hand`（`S32 [B, 2, 7]`）、および選択された行動ラベル `label`（`S32 [B]`）を受け取り、駒の移動・成り・駒打ち・相手駒の捕獲・手番反転（`board::flip`）をすべて分岐レスなテンソル演算で実行する。

---

## ステップ 1：行動ラベルの分解

2187 次元のラベル `label`（`0..2187`）を整数除算と剰余で行動クラス `class`（`0..27`）と移動先マス `to`（`0..81`）に分解する。

```rust,ignore
let classes_per_kind = DIRECTION_CLASS_COUNT as i32; // 10
let class = label / Square::COUNT as i32;            // label / 81
let to = label % Square::COUNT as i32;               // label % 81
let is_drop = class.ge(2 * classes_per_kind);        // class >= 20
let promote = class.ge(classes_per_kind) & !&is_drop;// 10 <= class < 20
let direction = &class % classes_per_kind;           // class % 10
```

- **駒打ちフラグ**：`is_drop = class.ge(20)`
- **成りフラグ**：`promote = class.ge(10) & !is_drop`
- **移動方向クラス（`0..10`）**：`direction = class % 10`

---

## ステップ 2：`source_rays` と `argmax` による移動元マス `from` の特定

`MoveLabel` には移動先 `to` と方向クラス `direction` しか含まれないため、盤上移動（`!is_drop`）のときには「移動先 `to` から方向 `direction` を逆向きに辿って最初にぶつかる駒のマス」として移動元 `from` を特定する必要がある。

```mermaid
flowchart LR
    Ray["AttackTables::source_rays\nS32[810, 8]"]
    Idx["direction * 81 + to\nS32[B]"]
    Sources["sources = source_rays.take(Idx, 0)\nS32[B, 8]"]
    OnRay["on_ray = (sources == square)\nPred[B, 8, 81]"]
    Occupied["board != 0\nPred[B, 81]"]
    FirstStep["first = any(on_ray & Occupied, 2).argmax(1)\nS32[B]"]
    From["from = sum(select(candidate == first, sources, 0))\nS32[B]"]

    Ray & Idx --> Sources --> OnRay
    OnRay & Occupied --> FirstStep --> From
```

```rust,ignore
let square = builder.iota(ElementType::S32, &[1, N], 1);
let sources = self.tables.source_rays.take(&(&direction * Square::COUNT as i32 + &to), 0);
let rays = sources.dims()[1];
let on_ray = sources.reshape(&[batch, rays, 1]).eq(square.reshape(&[1, 1, N]));
let first = (on_ray & board.ne(0).reshape(&[batch, 1, N]))
    .any(&[2])
    .convert(ElementType::S32)
    .argmax(1);
let candidate = builder.iota(ElementType::S32, &[1, rays], 1);
let from = candidate.eq(first.reshape(&[batch, 1])).select(&sources, 0).sum(&[1]);
let at = |sq: &Tensor| square.eq(sq.reshape(&[batch, 1])).select(board, 0).sum(&[1]);
```

1. **逆向きレイの取得**：
   `tables.source_rays`（`S32 [810, 8]`）から `direction * 81 + to` の行を `take` し、各バッチ要素の移動元候補マス列 `sources`（`S32 [B, 8]`）を取り出す。盤外の位置には番兵値 `81` が入っている。
2. **マスの one-hot との一致による盤面の参照**：
   `sources`（`[B, 8, 1]`）とマス番号 `square`（`[1, 1, 81]`）を比較した `on_ray`（`Pred [B, 8, 81]`）は、各候補がどのマスに当たるかを表す。これと占有マスク `board.ne(0)`（`[B, 1, 81]`）の論理積をマス軸で `any(&[2])` すると、逆向きレイ上の 8 マスそれぞれに駒があるか（`Pred [B, 8]`）が得られる。盤外の番兵 `81` はどのマスとも一致しないため、空マスと同じく `false` になる。TPU ではスカラーの gather が遅いため、盤面を添字で引かずにこの比較で参照する。
3. **最初の非ゼロ要素の選択（`argmax`）**：
   合法な盤上移動であれば、逆向きレイを移動先に近い順（`0..8`）に辿って **最初に駒が存在する（`.ne(0)`）位置** が必ず移動元の手番側駒である。
   `Tensor::argmax` は最大値をとる **最小の添字** を返す仕様であるため、`.any(&[2]).convert(S32).argmax(1)` を呼ぶだけで、最も近い非空ステップ `first`（`0..8`）が一意に求まる。
4. **移動元マスの確定**：
   候補の番号 `candidate`（`[1, 8]`）が `first` と一致する位置の `sources` だけを残して和をとる（`candidate.eq(first).select(&sources, 0).sum(&[1])`）ことで、移動元マス `from`（`S32 [B]`）が確定する。

---

## ステップ 3：移動後の駒コードの決定と盤面更新

1. **移動元と移動先の駒の取得**：
   - `piece = at(&from)`（移動元の駒コード）
   - `captured = at(&to)`（移動先にあった駒コード）
   - `at(sq)` は、マス `sq` の one-hot（`square.eq(sq)`）と一致する位置の盤上の値だけを残して和をとる（`select(board, 0).sum(&[1])`）。
2. **移動先に置く駒コード `placed` の算出**：
   - 成り移動（`promote`）のとき：`moved = piece + 8`（`Piece::PROMOTE_OFFSET`）、不成なら `piece`。
   - 駒打ち（`is_drop`）のとき：`dropped = class - 19`（`class 20..=26` が自駒コード `1..=7` に対応）。
   - `placed = is_drop.select(&dropped, &moved)`。
3. **全 81 マスの一括更新**：
   `square = builder.iota(ElementType::S32, &[1, 81], 1)` と `from`, `to` を比較して更新マスクを作る。
   - `vacated = square.eq(from) & !is_drop` のマスを `0`（空マス）にする。
   - `square.eq(to)` のマスを `placed` に置き換える。

---

## ステップ 4：捕獲駒の生駒還元と持ち駒更新

盤上移動によって移動先 `to` にあった相手駒 `captured`（`17..=30`）を捕獲した場合、色ビットと成りオフセットを取り除いて手番側の持ち駒に加算する。

```rust,ignore
let promote_offset = i32::from(Piece::PROMOTE_OFFSET); // 8
let captured_type = &captured - OPPONENT;              // captured - 16
let base = captured_type
    .gt(promote_offset)
    .select(&captured_type - promote_offset, &captured_type);
let kind = builder.iota(ElementType::S32, &[1, HAND], 1);
let gain = kind.eq((&base - 1).reshape(&[batch, 1])) & captured.ne(0).reshape(&[batch, 1]);
let spend = kind.eq((&class - 2 * classes_per_kind).reshape(&[batch, 1]))
    & is_drop.reshape(&[batch, 1]);
let own = own_hand(hand) + gain.convert(ElementType::S32) - spend.convert(ElementType::S32);
```

- **色ビットの除去**：`captured_type = captured - 16`（`1..=14`）。
- **成駒から生駒への還元**：`captured_type > 8` なら `8` を引き、と金（`9`）〜龍（`14`）を歩（`1`）〜飛（`6`）に戻した `base`（`1..=7`）を得る。
- **持ち駒配列の加減算**：`kind = [0, 1, ..., 6]` に対し、捕獲があれば `base - 1` の位置に `+1`（`gain`）、駒打ちであれば `class - 20` の位置に `-1`（`spend`）を反映する。

---

## ステップ 5：次手番への反転（`board::flip`）と状態更新

最後に、更新された `(moved_board, moved_hand)` に対して [`board::flip`](../api/position.md#flip盤面と持ち駒の手番反転) を適用し、次の手番（いま着手した側の相手）の視点へ正規化する。

```rust,ignore
pub fn flip(board: &Tensor, hand: &Tensor) -> (Tensor, Tensor) {
    let reversed = board.reverse(&[1]);
    let flipped = reversed.ne(0).select(&reversed ^ OPPONENT, 0);
    (flipped, hand.reverse(&[1]))
}
```

続いて `PositionGraph::apply_move` は：

1. `side_to_move = &position.side_to_move ^ 1`、`game_ply = &position.game_ply + 1`、`ply = &position.ply + 1` を更新する。
2. 反転後の `(board, hand)` に対して `generate_legal_all` を呼び出し、新局面の `legal_mask` と `is_in_check` を求める。
3. 新局面で相手玉に王手がかかっていれば（`legal.is_in_check`）、直前に指した側（`position.side_to_move`）の `continuous_check` カウンタを `+2` し、そうでなければ `0` にリセットする。
4. 新局面の盤面・手番キー `key`、千日手判定 `repetition`、入玉宣言可否 `can_declare_win` を計算し、履歴スロット `ply` に書き込んだ新しい `PositionBatch` を返す。
