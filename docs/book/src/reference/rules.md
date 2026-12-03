# 千日手・連続王手・入玉宣言の仕様

`rsshogi-xla` は、将棋の対局終結や探索時の評価値分岐に必要な **千日手（同一局面反復）・連続王手の千日手・優等/劣等局面**、および **入玉宣言勝ち（27 点法）** をデバイス上のテンソル演算のみで判定する。判定仕様と判別値はすべてホスト側の `rsshogi` と一致する。

---

## 千日手・優等/劣等局面（`RepetitionState`）

`PositionGraph::apply_move` によって更新される `PositionBatch::repetition_state`（形状 `S32 [B]`）と、任意の深さ上限で評価する `PositionGraph::repetition_state_with_distance` の第 1 戻り値は、`rsshogi::types::RepetitionState` と同一の判別値（`0..=5`）を取る。

### 判別値と成立条件一覧

| 判別値 (`i32`) | 列挙子 (`rsshogi::types::RepetitionState`) | 意味 | `repetition_state` での成立条件 |
| :---: | :--- | :--- | :--- |
| `0` | `None` | 千日手なし | 以下のいずれにも該当しない。 |
| `1` | `Win` | 相手側の連続王手による反則勝ち | 同一盤面・同一手番・同一持ち駒の局面が通算 **4 回目**（`repetition_times == 3`）に達し、**相手側（直前に着手した側）** が反復の最初から連続王手をかけ続けていた。 |
| `2` | `Lose` | 手番側の連続王手による反則負け | 同一局面 4 回目（`repetition_times == 3`）に達し、**手番側（これから指す側）** が反復の最初から連続王手をかけ続けていた。 |
| `3` | `Draw` | 通常の千日手（引き分け） | 同一局面 4 回目（`repetition_times == 3`）に達し、両者とも反復全期間にわたる連続王手が成立していない。 |
| `4` | `Superior` | 優等局面 | 直近の同一手番・同一盤面キーの局面と比較して、手番側の持ち駒が **1 種類でも多く、かつ他がすべて同数以上**（真の上位集合）である（2 回目の出現時点で即座に成立）。 |
| `5` | `Inferior` | 劣等局面 | 直近の同一手番・同一盤面キーの局面と比較して、手番側の持ち駒が **1 種類でも少なく、かつ他がすべて同数以下**（真の下位集合）である（2 回目の出現時点で即座に成立）。 |

### 履歴遡及のルール

千日手および優等/劣等局面の比較対象となる過去履歴スロット `index`（$0 \le \text{index} < \text{ply}$）は、以下の条件をすべて満たすものに限られる。

1. **4 手以上前**：$\text{distance} = \text{ply} - \text{index} \ge 4$（最低 4 手かけなければ盤面が同一に戻り得ないため）。
2. **同一手番**：$\text{distance} \bmod 2 == 0$（偶数手前であること）。
3. **盤面・手番キーの一致**：`board_keys_low[b, index]` と `board_keys_high[b, index]` が現局面のキーの下位と上位の 32 bit に一致（正規化盤面と手番の 64 bit キーが完全一致）。
4. **持ち駒が等しいか優劣がつくこと**：
   - `superior`: すべての駒種で、現局面の手番側の枚数が `hand_history[b, index]` の枚数以上
   - `inferior`: すべての駒種で、`hand_history[b, index]` の枚数が現局面の手番側の枚数以上
   - 上記の少なくとも一方（両方成り立つ場合は `equal`、すなわち完全同一持ち駒）を満たすこと。持ち駒が互いに異なる種類を多く持つ（比較不能な）過去局面はスキップされる。
5. **探索深さ上限（`repetition_state_with_distance` 指定時のみ）**：$\text{distance} \le \text{depth}[b]$。

- `repetition_state` では最新の完全一致を探し、出現回数と完全一致の分類を履歴に保存する。4 回目以降の完全一致は千日手の分類を返す。成立前は、最も新しい比較対象に持ち駒の優劣があればその分類を返す。
- `repetition_state_with_distance` では、深さの範囲内で最も新しい比較対象を選ぶ。範囲内に新しい優等・劣等局面があれば、深さを指定しない `repetition_state` とは異なる分類を返すことがある。

### 連続王手カウンタ（`continuous_check`）と履歴分類の引き継ぎ

`PositionBatch::continuous_check`（形状 `S32 [B, 2]`）は、`[先手 (Color::BLACK = 0), 後手 (Color::WHITE = 1)]` の連続王手手数（半手単位）を管理する。

1. 手番 `mover = position.side_to_move` が着手し、移動後の新局面で相手玉に王手がかかっている（`legal.is_in_check == true`）場合：
   `continuous_check[b, mover]` に **`+2`** を加算する。
2. 王手がかかっていない（`legal.is_in_check == false`）場合：
   `continuous_check[b, mover]` を **`0`** にリセットする（もう一方の手番のカウンタは維持される）。

完全同一局面（`equal == true`）が見つかったとき、直近一致スロットまでの距離 $\text{distance} = \text{ply} - \text{found\_index}$ と現在の連続王手カウンタを比較して基本分類 `base` を決める。

- $\text{distance} \le \text{continuous\_check}[b, \text{side\_to\_move}]$ なら `Lose`（`2`）。
- $\text{distance} \le \text{continuous\_check}[b, \text{side\_to\_move} \oplus 1]$ なら `Win`（`1`）。
- どちらでもなければ `Draw`（`3`）。

さらに、その過去スロットがすでに 2 回目以降の出現（`previous_times > 0`）であった場合、過去スロットに保存した完全一致の分類 `previous_kind`（`repetition_types[b, found_index]`）と今回の `base` が一致しているかを確認する。途中で王手が途切れるなどして `base != previous_kind` となっていた場合は、反復全期間を通じた連続王手ではないため `Draw`（`3`）になる。

---

## 入玉宣言（`EnteringKingRule`）

`PositionGraph::new` に渡す [`EnteringKingRule`](https://docs.rs/rsshogi) に基づき、`PositionBatch::can_declare_win`（形状 `Pred [B]`）で手番側が入玉宣言勝ちを行えるかを判定する。

### ルール種別

| 列挙子 (`rsshogi::types::EnteringKingRule`) | 説明 |
| :--- | :--- |
| `EnteringKingRule::None` | 入玉宣言なし。`can_declare_win` は常に全スロット `false` を返す。 |
| `EnteringKingRule::Point27` | CSA 標準の **27 点法**（先手 28 点以上、後手 27 点以上で宣言勝ち）。 |

> [!NOTE]
> `EnteringKingRule::Point24`、`Point27Handicap`、`TryRule` を `PositionGraph::new` に渡した場合は panic する。

### 27 点法（`EnteringKingRule::Point27`）の成立条件

手番側が入玉宣言勝ちを行えるのは、以下の条件を **すべて同時に満たす** ときに限られる（`rsshogi::board::Position::declaration_win_move` が宣言手を返す条件と一致）。

1. **自玉の敵陣進入**：
   手番側の玉（駒コード `8`）が敵陣三段目以内（正規化座標で `rank = sq % 9 <= 2`）に存在する（`king_in_camp`）。
2. **敵陣内の自駒枚数が玉を含めて 11 枚以上（玉を除いて 10 枚以上）**：
   敵陣三段目以内にある手番側の駒（コード `1..=14`）の合計枚数 `pieces` が **11 枚以上** である。
3. **自玉に王手がかかっていない**：
   現局面で手番側の玉に王手がかかっていない（`!is_in_check`）。
4. **点数合計が閾値以上**：
   敵陣三段目以内にある自玉以外の自駒と、手番側の持ち駒（`hand[:, 0, :]`）の合計点数 `points` が以下の閾値以上である。
   - **大駒（角 `5`, 飛 `6`, 馬 `13`, 龍 `14`）**：**1 枚につき 5 点**。
   - **小駒（玉を除くその他の駒）**：**1 枚につき 1 点**。
   - **必要点数（`required`）**：
     - 先手番（`side_to_move == 0`）：**28 点以上**。
     - 後手番（`side_to_move == 1`）：**27 点以上**。
