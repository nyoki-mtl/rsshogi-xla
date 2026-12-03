# 盤面ハッシュと千日手・入玉宣言判定

この章では、`rsshogi-xla` がどのようにして盤面・手番キーを計算し、固定長の履歴テンソルから千日手・連続王手の反則・優等/劣等局面、および 27 点法の入玉宣言を判定しているかを解説する。実装は `crates/rsshogi-xla/src/board/position/hash.rs` および `crates/rsshogi-xla/src/board/position/rules.rs` にある。

---

## 1. 混合関数と `U32 [B, 2]` による盤面・手番キー

### なぜ 64 bit キーを `U32 [B, 2]` で表現するのか

OpenXLA デバイス（特に TPU）では 32 bit 整数演算器がネイティブの基本単位であるため、`rsshogi-xla` では 64 bit の盤面・手番キーを **2 個の 32 bit 符号なし整数からなる `U32 [B, 2]` テンソル** として計算する。履歴には下位と上位の 32 bit を `board_keys_low` と `board_keys_high` の 2 本の `U32 [B, H]` に分けて持つ。

### 混合関数と `ReduceOp::Xor`

`hash.rs` は乱数表を持たず、マスと駒コードの組ごとの 2 系列の値を整数の混合関数で作る。使う定数は以下の 2 つである。

- **`LANE_SEEDS`（`[u32; 2]`）**：2 系列の値を作るときに、マスと駒コードの番号へ XOR する値。`U32 [1, 1, 2]` の定数として配置する。
- **`SIDE_KEY`（`[u32; 2]`）**：後手番（`side_to_move == 1`）の局面のキーへ XOR する値。

`PositionGraph::board_key` は、以下で盤面と手番のキーを計算する。

```rust
let batch = board.dims()[0];
let square = self.builder.iota(ElementType::S32, &[1, N], 1);
let index = (square * Piece::COUNT as i32 + board)
    .convert(ElementType::U32)
    .reshape(&[batch, N, 1]);
let seeds = self.builder.constant(&LANE_SEEDS, &[1, 1, 2]);
let squares = mix32(&(index ^ seeds)).reduce(&[1], ReduceOp::Xor);
let side = self.builder.constant(&SIDE_KEY, &[1, 2]);
squares ^ side_to_move.eq(1).reshape(&[batch, 1]).select(side, 0)
```

各マスの番号 `index = square * 32 + code`（`U32 [B, 81, 1]`）を 2 つの `LANE_SEEDS` と XOR し、`crate::board::playout::mix32`（MurmurHash3 の最終化関数）で混合する。これを全 81 マスで `ReduceOp::Xor` によって畳み込み、後手番なら `SIDE_KEY` を XOR するだけで `U32 [B, 2]` のキーが得られる。空きマスも `square * 32` に対応する固定値を寄与するが、同じ盤面が同じキーになることは変わらないため、一致判定には影響しない。

TPU では表の gather が遅いため、表を引かずにキーを求める。異なる盤面のキーが一致する確率は、疑似乱数の表を使う Zobrist キーと同じく約 2^-64 である。キーの値は `rsshogi` の Zobrist キーとは異なり、デバイス上の比較だけに使う。なお、持ち駒はキーに含めず、履歴の `hand_history`（`S32 [B, H]`、7 駒種を 1 個の整数に詰めた値）と比較して同一・優等・劣等を判定する。

---

## 2. 固定長履歴テンソルによる千日手・優等/劣等判定

`PositionGraph::nearest_repetition` は、手数 `ply` の局面について、履歴スロット `index = 0 .. H` を一括走査して最も近い同一盤面の過去局面を探す。

### ステップ 1：候補スロット `candidate` の抽出

履歴添字 `index = builder.iota(ElementType::S32, &[1, H], 1)` に対し、現在手数からの距離 `distance = ply - index` を計算し、以下の条件をすべて満たす候補マスク `candidate`（`Pred [B, H]`）を作る。

```rust
let distance = ply.reshape(&[batch, 1]) - &index;
let mut valid = distance.ge(4) & (&distance % 2).eq(0);
if let Some(limit) = limit {
    valid = valid & distance.le(limit.reshape(&[batch, 1]));
}
let key_eq = position.board_keys_low.eq(key.slice_axis(1, 0, 1))
    & position.board_keys_high.eq(key.slice_axis(1, 1, 2));
// 各欄にガードビットを立ててから引くと、欄ごとの差は 1 以上になり上の欄から借りない。
// ガードビットが残るのは、その欄で more の枚数が less 以上のときに限る。
let covers = |more: &Tensor, less: &Tensor| {
    (((more | HAND_GUARDS) - less) & HAND_GUARDS).eq(HAND_GUARDS)
};
let current = hand.reshape(&[batch, 1]);
let superior = covers(&current, &position.hand_history);
let inferior = covers(&position.hand_history, &current);
let candidate = valid & key_eq & (&superior | &inferior);
```

1. **4 手以上前の偶数手**：`distance >= 4` かつ `distance % 2 == 0`（および深さ上限 `limit` が指定されていれば `distance <= limit`）。
2. **盤面・手番キーの一致**：`key_eq`（下位と上位の 32 bit がともに一致）。
3. **手番側の持ち駒が等しいか優劣がつくこと**：`superior | inferior`（全 7 駒種で現在が過去以上、または全 7 駒種で過去が現在以上）。

持ち駒は歩、香、桂、銀、角、飛、金の枚数を下位から 5、3、3、3、2、2、3 bit の欄に置き、各欄の上に 1 bit のガードを空けて 1 個の整数に詰めている。各駒種の最大枚数（歩 18、香桂銀金 4、角飛 2）は欄の幅に収まる。`more` の全欄のガードビットを立ててから `less` を引くと、各欄の差は 1 以上になって上の欄から借りないため、ガードビットが残るかどうかが欄ごとの大小比較になる。駒種の軸の縮約を使わずに、全 7 駒種の比較を 1 回の整数演算で行える。

### ステップ 2：直近一致スロット `found_index` の特定と値の取り出し

`candidate` を満たす過去スロットのうち、**最も新しい（`index` が最大の）スロット** を `reduce_max` で求める。

```rust
let found_index = candidate.select(&index, -1).reduce_max(&[1]);
let found = found_index.ge(0);
let at = index.eq(found_index.reshape(&[batch, 1]));
```

一致するスロットがなければ `found_index` は `-1`（`found == false`）となる。ワンホットマスク `at`（`Pred [B, H]`）を使って、そのスロットにおける `equal`、`superior`、`inferior`、および過去の出現回数 `previous_times` と過去の反復分類 `previous_kind` を取り出す。

### ステップ 3：連続王手の判定と過去の分類との整合確認

完全同一局面（`equal == true`）である場合、一致した過去スロットまでの距離 `distance = ply - found_index` と、先後それぞれの連続王手カウンタ `continuous_check`（`S32 [B, 2]`）を比較する。

```rust
let us = checks_of(side_to_move);
let them = checks_of(&(side_to_move ^ 1));
let base = distance.le(&us).select(LOSE, distance.le(&them).select(WIN, DRAW));
let repeated_kind = (previous_times.gt(0) & base.ne(&previous_kind)).select(DRAW, &base);
let kind = equal
    .select(&repeated_kind, superior.select(SUPERIOR, inferior.select(INFERIOR, NONE)));
```

- `distance <= us`（手番側が反復区間中ずっと王手をかけ続けていた）なら `LOSE`（`2`）。
- `distance <= them`（相手側が反復区間中ずっと王手をかけ続けていた）なら `WIN`（`1`）。
- どちらでもなければ `DRAW`（`3`）。
- さらに `previous_times > 0`（3 回目以降の出現）のとき、前回の反復分類 `previous_kind` と今回の `base` が異なっていれば（たとえば 1〜2 回目の間は通常手順で、2〜3 回目の間だけ連続王手だった場合など）、最初の出現から一貫した連続王手ではないため `DRAW` にする。

### ステップ 4：`repetition` と `repetition_state_with_distance` の違い

- **`PositionGraph::repetition`（通常の着手更新時）**：
  - 持ち駒に優劣がある（`found & !equal`）場合は、2 回目の出現であっても直ちに `Superior`（`4`）または `Inferior`（`5`）を `repetition_state` として返す。
  - 完全同一局面（`equal`）の場合は、`times = previous_times + 1` が `3`（初出を含めて **4 回目の同一局面**）に達したときにのみ `Win` / `Lose` / `Draw` を `repetition_state` として返し、3 回目までは `None`（`0`）を返す。
- **`PositionGraph::repetition_state_with_distance(&position, &depth)`（探索木の深さ指定時）**：
  - `limit = Some(depth)` として `nearest_repetition` を呼び出し、出現回数（`times`）が 3 に達しているかを問わず、`depth` 手以内に見つかった直近一致の分類 `kind` と手数差 `distance` をそのまま返す。これにより MCTS の探索木の根以降で閉じた 2 回目出現のループを即座に検出できる。

---

## 3. 入玉宣言（27 点法）のテンソル計算

`PositionGraph::can_declare_win` は、[`EnteringKingRule::Point27`](../reference/rules.md) の条件を以下のテンソル式で評価する。

```rust
let king = i32::from(PieceType::KING.raw());
let square = builder.iota(ElementType::S32, &[1, N], 1);
let camp = (&square % Rank::COUNT as i32).le(2);
let own = board.ge(1) & board.le(14);
let count = |mask: Tensor| (mask & &camp).convert(ElementType::S32).sum(&[1]);
let pieces = count(own);
let majors = count(board.eq(5) | board.eq(6) | board.eq(13) | board.eq(14));
let king_in_camp = (board.eq(king) & &camp).any(&[1]);
let weights = builder.constant(&[1, 1, 1, 1, 5, 5, 1], &[1, HAND]);
let hand_points = (own_hand(hand) * weights).sum(&[1]);
let points = hand_points + &pieces + majors * 4 - king_in_camp.convert(ElementType::S32);
let required = side_to_move.eq(0).select(28, 27);
!is_in_check & king_in_camp & pieces.ge(11) & points.ge(&required)
```

1. **敵陣三段目マスク `camp`**：`square % 9 <= 2`（一段目〜三段目の 27 マス）。
2. **敵陣内の自駒総数 `pieces`**：玉を含めて `11` 枚以上（`pieces.ge(11)`、すなわち玉を除いて 10 枚以上）であることを確認する。
3. **点数の算出 `points`**：
   - 敵陣内の全自駒 `pieces` をまず 1 枚 1 点として数え、大駒（角 `5`, 飛 `6`, 馬 `13`, 龍 `14`）の枚数 `majors` に **`+4` 点** を加算し、自玉の分 `king_in_camp`（1 点）を差し引くことで、敵陣内の玉以外の自駒点数が求まる。
   - 手番側の持ち駒 `own_hand(hand)`（`[B, 7]`）には重み定数 **`[1, 1, 1, 1, 5, 5, 1]`**（角と飛のみ 5 点、他は 1 点）を掛けて合計する。
4. **閾値判定**：先手番（`side_to_move == 0`）は `28` 点以上、後手番は `27` 点以上（`points.ge(&required)`）であり、かつ王手されておらず（`!is_in_check`）、自玉が敵陣にいる（`king_in_camp`）ときに `true` を返す。
