# 合法手生成と定数テーブル（`board::movegen` / `board::attack_tables`）

`rsshogi_xla::board::attack_tables` モジュールは、将棋の駒の移動規則、2 マス間の遮り関係、方向クラス、および移動元の逆引きレイを表す定数テーブル `AttackTables` を提供する。
`rsshogi_xla::board::movegen` モジュールは、`AttackTables` を用いて正規化局面から全合法手マスクと王手状態を計算する `generate_legal_all` と、局面ごとの合法手の数を計算する `count_legal_all` を提供する。

```rust
use rsshogi_xla::board::{AttackTables, LegalMoves, count_legal_all, generate_legal_all};
use rsshogi_xla::board::attack_tables::{DIRECTION_CLASS_COUNT, direction_class};
```

> [!NOTE]
> `PositionGraph` を使用する場合は、内部で `AttackTables` の生成と `generate_legal_all` の呼び出しが自動的に行われるため、これらを直接呼び出す必要はない。単一局面の合法手生成グラフを単独で構築したい場合や、カスタムの局面表現上で手生成を行う場合にこれらの API を直接使用する。

---

## `AttackTables`（定数テーブル）

合法手生成と着手の適用で共有される 6 個の定数テンソルをグラフの現在のリージョンへ配置した構造体である。
すべてのテーブルは **手番側から見た正規化座標**（`sq = file * 9 + rank`、手番側の駒は `rank` が減少する方向へ進む）で定義されている。

### 定数と関数・メソッド一覧

| 識別子 | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `DIRECTION_CLASS_COUNT` | `pub const DIRECTION_CLASS_COUNT: usize = 10` | 成りを含まない盤上移動方向のクラス数（8 方向の直線・斜め移動 + 桂馬の左右跳躍 2 方向 = 10）。`MoveLabelClass::UpPromote as usize` に等しい。 |
| `direction_class` | `pub fn direction_class(from: usize, to: usize) -> usize` | 移動元マス `from`（`0..81`）と移動先マス `to`（`0..81`、`from != to`）から、`MoveLabel` の方向クラス（`0..10`）を返す。`rsshogi` の `classify_normal_move` と同じ規則に従う。 |
| `AttackTables::new` | `pub fn new(builder: &Builder) -> Self` | `builder` の現在のリージョンに定数テンソル群を配置する。定数は作成したリージョンとその内側でのみ有効なため、最上位リージョンで呼び出す。 |

### 内部に配置される定数テンソル

`AttackTables::new` がグラフ内に生成する定数テンソルの構成は以下の通りである（詳細な表の構造とアルゴリズムは [定数テーブルと幾何表現](../internals/attack-tables.md) を参照）。

| 内部フィールド | 要素型と形状 | 内容 |
| :--- | :--- | :--- |
| `reach` | `Bf16 [32, 81, 81]` | 駒コード `code`（`0..32`）と移動元 `from`（`0..81`）から移動先 `to`（`0..81`）へ空盤面上で届く手の重み。届かなければ `0`、相手側の駒は `1`、手番側の駒は成らずに動けるなら `1`、成って動けるなら `16` を足した値。駒コードの one-hot との行列積で引く。 |
| `between_by_middle` | `Bf16 [81, 81 * 88]` | 同一縦・横・斜め線上にある 2 マス `a` と `b` の間（両端を除く）にあるマス `x` で `1` となる表を `[x, (a, b)]` に並べたもの。`dot_general` による遮り駒数の一括カウントに使用する。 |
| `lines` | `Bf16 [81, 81 * 88]` | 3 マス `a`、`b`、`x` の線上の位置関係。`x` が `a` と `b` の間なら `1`、`a` から見て `x` が `b` の先なら `2`、それ以外は `0`。自玉の行を引いて王手とピンを判定し、相手玉の行を引いて打ち歩詰めを判定する。 |
| `direction` | `Bf16 [81, 81, 10]` | 移動元 `from` と移動先 `to` の組に対応する方向クラス（`0..10`）の one-hot 表。 |
| `drop_allowed` | `Pred [7, 81]` | 持ち駒種 `HandPiece`（`0..7`：歩、香、桂、銀、角、飛、金）ごとに、行き所のない駒にならずに打てるマスで `true` となる表。 |
| `source_rays` | `S32 [10 * 81, 8]` | 方向クラス `class`（`0..10`）と移動先 `to`（`0..81`）から、移動元の候補マスを移動先に近い順に最大 8 マス並べた表（盤外は `81`）。 |

3 マスの表（`between_by_middle`、`lines`）は最後の軸を 81 から 88 に 0 で埋めて持つ。理由は [定数テーブルと幾何表現](../internals/attack-tables.md#3-マスの表の最後の軸を-88-に埋める理由) を参照。

---

## `LegalMoves` と `generate_legal_all`（合法手マスク生成）

### `LegalMoves` 構造体

```rust,ignore
pub struct LegalMoves {
    pub mask: Tensor,
    pub is_in_check: Tensor,
}
```

| フィールド | 要素型と形状 | 説明 |
| :--- | :--- | :--- |
| `mask` | `Pred [B, 2187]` | 各バッチ要素における全 2187 行動ラベル（`MoveLabel::COUNT = 2187`）の合法性マスク。合法な行動ラベルの位置が `true` になる。 |
| `is_in_check` | `Pred [B]` | 各バッチ要素において、現在手番側の玉に王手がかかっているか。 |

### `generate_legal_all` 関数

```rust,ignore
pub fn generate_legal_all(
    tables: &AttackTables,
    board: &Tensor,
    hand: &Tensor,
) -> LegalMoves
```

正規化された盤面 `board`（`S32 [B, 81]`）と持ち駒 `hand`（`S32 [B, 2, 7]`）から、合法手マスクと王手状態を計算する。

- **入力の前提条件**：
  - `board` と `hand` は手番側視点に正規化されており、先後双方の玉（手番側の玉 `8` と相手側の玉 `24`）が盤上にそれぞれ 1 枚ずつ存在することを前提とする。
- **生成される合法手の範囲**：
  - 行動ラベル空間（2187 次元）は成・不成を区別して持つため、本関数は不成を含むルール上の全合法手（ホスト側 `rsshogi::movegen::generate_legal_all` と完全に一致する集合）を生成する。
  - 成り・不成・強制成り、味方駒への移動禁止、飛び駒の遮り、絶対ピンされている駒の移動制限、王手回避（玉の移動・王手駒の捕獲・合駒、両王手時は玉の移動のみ）、玉の移動先への敵の利き（玉自身による遮りを除いた貫通利きを含む）、二歩、行き所のない駒打ち、および **打ち歩詰め** の除外をすべて含む。
- **バッチの埋め**：
  - `B` が 128 の倍数でなければ、先頭の局面を繰り返して 128 の倍数まで埋めて計算し、先頭の `B` 行を返す。TPU でバッチの軸をベクトルのレーンに揃えるためで、小さい `B` では計算量が最大で `128 / B` 倍になる。詳細は [合法手生成の内部解説](../internals/movegen.md#バッチの埋め) を参照。

### `count_legal_all` 関数（合法手の数）

```rust,ignore
pub fn count_legal_all(
    tables: &AttackTables,
    board: &Tensor,
    hand: &Tensor,
) -> Tensor
```

`generate_legal_all` と同じ入力から、局面ごとの合法手の数を `S32 [B]` で返す。値は `generate_legal_all` の `mask` の真の数（`rsshogi::movegen::generate_legal_all` の手の数）に一致する。

- 入力の前提条件とバッチの埋めは `generate_legal_all` と同じ。
- 行動ラベルへの並べ替えを行わず、盤上の移動の不成と成り、駒打ちの数を直接足す。合法手マスクが要らず数だけを使う処理（perft の葉の数え上げなど）で、マスクを作る費用を省ける。理由は [合法手生成の内部解説](../internals/movegen.md#合法手の数count_legal_all) を参照。

### コード例：合法手生成のみの単体グラフを構築する

千日手履歴や手数管理を持たず、純粋に盤面と持ち駒から合法手マスクと王手判定だけを行うグラフを構築する例を示す。

```rust
use rsshogi::types::{HandPiece, Square};
use rsshogi_xla::board::{AttackTables, generate_legal_all};
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 16i64;
let builder = Builder::new("standalone_movegen");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);

let tables = AttackTables::new(&builder);
let legal = generate_legal_all(&tables, &board, &hand);

assert_eq!(legal.mask.dims(), &[batch, 2187]);
assert_eq!(legal.is_in_check.dims(), &[batch]);
let mlir = builder.build(&[legal.mask, legal.is_in_check]);
assert!(mlir.contains("module @standalone_movegen"));
```
