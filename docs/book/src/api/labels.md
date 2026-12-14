# 行動ラベル変換（`labels`）

`rsshogi_xla::labels` モジュールは、デバイス上の行動表現である `MoveLabel`（2187 次元）と、ホスト側の指し手表現である `rsshogi::types::Move`（16-bit USI 互換指し手）を変換する機能を提供する。

```rust
use rsshogi_xla::labels::move_from_label;
```

---

## 双方向変換の役割分担

`Move`（移動元 + 移動先 + 成りフラグ + 駒打ちフラグ）と `MoveLabel`（方向クラス + 移動先）の間の双方向変換は、変換の向きによって必要な情報が異なる。

| 変換の向き | 使用する API | 局面（`Position`）の要否と理由 |
| :--- | :--- | :--- |
| **`Move` → `MoveLabel`** | `rsshogi::labels::policy::MoveLabel::from_move(mv, turn)` | **不要（手番 `Color` のみで可）**。`Move` は移動元と移動先の両方を保持しているため、筋と段の差分から方向クラスが一意に決まる。 |
| **`MoveLabel` → `Move`** | `rsshogi_xla::labels::move_from_label(position, label)` | **必要（`&rsshogi::board::Position` が必須）**。`MoveLabel` は飛び駒（飛・角・香・馬・龍）の移動距離を持たず「どの方向から移動先へ来たか」しか持たないため、現局面の盤面または合法手集合を参照しなければ移動元マス `from` を特定できない。 |

---

## `move_from_label`

```rust,ignore
pub fn move_from_label(position: &Position, label: MoveLabel) -> Option<Move>
```

指定した `position` の全合法手（`rsshogi::movegen::generate_legal_all`）の中から、`MoveLabel::from_move(mv, position.turn()) == Some(label)` を満たす指し手 `Move` を探して返す。

- **戻り値**：
  - 一致する合法手が存在する場合は `Some(mv)` を返す。将棋盤上では同一方向・同一移動先・同一成り有無の合法手が 2 つ以上同時に存在することはない（飛び駒の経路上に別の駒があれば奥の駒は遮られるため）ので、合法手であれば必ず一意に定まる。
  - 指定した `label` が現在の `position` において非合法手である場合は `None` を返す。

### コード例

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::movegen::generate_legal_all;
use rsshogi::board::MoveList;
use rsshogi_xla::labels::move_from_label;

let position = Position::from_sfen(STARTPOS_SFEN)?;
let mut moves = MoveList::new();
generate_legal_all(&position, &mut moves);

// 初期局面の全 30 手について Move -> MoveLabel -> Move が完全一致することを確認
for &mv in moves.iter() {
    let label = MoveLabel::from_move(mv, position.turn()).unwrap();
    assert_eq!(move_from_label(&position, label), Some(mv));
}

// 初期局面では持ち駒がないため、歩打ちラベル（class 20, sq 0）は None を返す
let invalid_drop = MoveLabel::from_raw(20 * 81).unwrap();
assert_eq!(move_from_label(&position, invalid_drop), None);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 関連項目

- [行動ラベル（MoveLabel）仕様](../reference/move-labels.md)：27 種類の `MoveLabelClass` と 2187 ラベル空間の算術定義。
- [着手適用と盤面反転のアルゴリズム](../internals/position-update.md)：デバイス上のグラフ内で `MoveLabel` から `source_rays` を用いて移動元を逆引きする仕組み。
