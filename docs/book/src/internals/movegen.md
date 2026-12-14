# テンソル演算による合法手生成（movegen）

[`rsshogi_xla::board::movegen::generate_legal_all`](../api/movegen.md#legalmoves-と-generate_legal_all合法手マスク生成)（`crates/rsshogi-xla/src/board/movegen.rs`）は、手番正規化済みの盤面 `board`（`S32 [B, 81]`）と持ち駒 `hand`（`S32 [B, 2, 7]`）から、全 2187 ラベルの合法手マスク `mask`（`Pred [B, 2187]`）と王手フラグ `is_in_check`（`Pred [B]`）を持つ [`LegalMoves`](../api/movegen.md#legalmoves-と-generate_legal_all合法手マスク生成) を生成する。この章では、その全ステップを順を追って解説する。

---

## 処理パイプラインの全体像

```mermaid
flowchart TD
    Board["正規化局面\nboard: S32[B, 81], hand: S32[B, 2, 7]"]
    Flags["1. 到達表展開 & 遮り駒数カウント\nweights: Bf16[B, 81, 81], reach: Pred[B, 81, 81]\nblockers: S32[B, 81, 81]"]
    Check["2. 利き・王手検出\nattack: Pred[B, 81, 81]\ncheckers: Pred[B, 81], check_count: S32[B]"]
    Pin["3. 絶対ピンと王手回避マスク\npinned: Pred[B, 81]\ntarget_ok / drop_target_ok: Pred[B, 81]"]
    King["4. 玉の安全移動判定\nwithout_king での敵利き attacked: Pred[B, 81]"]
    BoardMoves["5. 合法な移動の重みと方向集約\nby_direction(moves)\n-> Pred[B, 20, 81]"]
    Drops["6. 駒打ち・二歩・打ち歩詰め除外\ndrops & !pawn_drop_mates -> Pred[B, 7, 81]"]
    Out["LegalMoves\nmask: Pred[B, 2187], is_in_check: Pred[B]"]

    Board --> Flags --> Check
    Check --> Pin & King
    Pin & King --> BoardMoves
    Check & Pin --> Drops
    BoardMoves & Drops --> Out
```

---

## バッチの埋め

`generate_legal_all` は、バッチ `B` が 128 の倍数でなければ、先頭の局面を繰り返して 128 の倍数まで埋めてから以下のステップを計算し、`mask` と `is_in_check` の先頭 `B` 行を返す。埋めた行も実在の局面なので、双方の玉が盤上にあるという前提は保たれる。

TPU のベクトルは 128 本のレーンを持つ。`B` が 128 の倍数なら XLA は `[B, 81, 81]` のバッチの軸をレーンに置くが、たとえば `B = 64` では移動先の軸をレーンに置く別の配置を選び、配置を揃える copy や遅い融合が入る。TPU v5e の乱数対局では、埋めない `B = 64` の 1 ステップが `B = 128` の約 2 倍かかった。埋めると合法手生成は常に 128 の倍数の配置で計算される。

代わりに、小さい `B` では合法手生成の計算量が最大で `128 / B` 倍になる。CPU で実行する小さなバッチのテストでは、その分だけ時間が増える。着手の適用、盤面キー、千日手の判定は `B` のまま計算する。

---

## ステップ 1：到達表の展開と遮り駒数のカウント

まず盤面 `board`（`[B, 81]`）から手番側の駒・相手側の駒・占有マスクを求める。

- **手番側の駒マスク**：`own = board.ge(1) & board.le(14)`（`Pred [B, 81]`）
- **相手側の駒マスク**：`opponent = board.ge(17)`（`Pred [B, 81]`）
- **占有マスク**：`occupied = board.ne(0)`（`Pred [B, 81]`）

次に、`piece_reach(tables, board)` で遮りを無視して届く手の重み `weights`（`Bf16 [B, 81, 81]`）を求める。各マスの駒コードの one-hot（`[B, 81, 32]`）と `tables.reach`（`Bf16 [32, 81, 81]`）を、移動元 `f` をバッチ次元、駒コードを縮約次元とする `dot_general` で掛ける。one-hot は 1 要素だけが `1` なので、和は表の値（不成に `1`、成りに `16` を足した手の重み、届かなければ `0`）そのものになる。`0` より大きい要素を真とした `reach`（`Pred [B, 81, 81]`）が、遮りを無視して届くかの表になる。表を `gather` で引くと結果が行優先の配置に固定され、TPU では後ろに配置変換が続くため、行列積で引いて出力の配置を XLA に選ばせる。

同時に、`blockers(tables, &occupied)` で占有マスクを `Bf16` に変換し、`tables.between_by_middle`（`Bf16 [81, 81 * 88]`）と第 0 軸で `dot_general` を計算して、2 マス `(f, s)` の間にある駒の数（`S32 [B, 81, 81]`）を一括で数える。

```rust,ignore
let weights = piece_reach(tables, board);
let reach = weights.gt(0.0f32);
let attack = &reach & blockers(tables, &occupied).eq(0);
```

これにより、経路上に遮り駒がなく実際に利きが届くペア `attack[b, f, s]`（`Pred [B, 81, 81]`）が求まる。

---

## ステップ 2：自玉位置の特定と王手検出

手番側の玉（駒コード `KING = 8`）のマスク `king_mask`（`Pred [B, 81]`）を玉のマスの one-hot としてそのまま使い、移動先が自玉であるマスク `to_king`（`Pred [B, 1, 81]`）を作る。双方の玉が盤上にある局面では、各バッチで 1 マスだけが真になる。

遮りを無視すれば自玉に届く相手駒 `reach_king`（`Pred [B, 81]`）のうち、自玉との間に駒がないものが王手駒になる。`between_king`（`Pred [B, 81, 81]`）は自玉と各マス `f` の間にあるマス `x` で、求め方は次のステップで説明する。自玉との間の駒の数 `blockers_to_king`（`S32 [B, 81]`）は、次のステップのピンの判定と共有する。

```rust,ignore
let king_mask = board.eq(KING);
let to_king = king_mask.reshape(&[batch, 1, N]);
let reach_king = &opponent & (&reach & &to_king).any(&[2]);
let blockers_to_king =
    (&between_king & occupied.reshape(&[batch, 1, N])).convert(ElementType::S32).sum(&[2]);
let checkers = &reach_king & blockers_to_king.eq(0);
let check_count = checkers.convert(ElementType::S32).sum(&[1]);
```

- `checkers[b, f]`（`Pred [B, 81]`）：自玉に王手をかけている相手駒の位置。
- `check_count[b]`（`S32 [B]`）：王手をかけている相手駒の枚数（`0`、`1`、または両王手の `2`）。
- `is_in_check = check_count.gt(0)`（`Pred [B]`）：手番側の玉が王手されているか。

---

## ステップ 3：絶対ピンの検出と王手回避マスク

### 絶対ピンの検出

自玉 `king` と相手の走り駒 `f` の間に、手番側の駒 `s` が **ちょうど 1 枚だけ** 挟まれているとき、その味方駒 `s` は絶対ピンされており、自玉とピン元の相手駒を結ぶ直線上から外れる移動はすべて違法となる。

<div class="shogi-board"
     data-sfen="4k4/9/4r4/9/4B4/9/9/4K4/9 b - 1"
     data-highlights="40:yellow,38:red,43:blue"
     data-arrows="38->40,40->43"
     data-caption="絶対ピンの例：5 五の角（sq=40, 黄）は 5 三の敵飛車（sq=38, 赤）と 5 八の自玉（sq=43, 青）の間に 1 枚だけ挟まれているため、5 筋から外れる斜め移動はすべて違法となる">
</div>

`rsshogi-xla` は `lines_from(tables, &king_mask)` で、自玉から見た各マス `f` と `x` の線上の位置関係 `king_lines`（`F32 [B, 81, 81]`）を取り出す。自玉のマスの one-hot（`[B, 81]`）と位置関係の表 `tables.lines`（`Bf16 [81, 81 * 88]`）の行列積で、`x` が自玉と `f` の間にあれば `1`、自玉から見て `f` の先にあれば `2`、それ以外は `0` になる。値が `1` の要素が「自玉と各マス `f` の間にあるマス `x`」を表す `between_king`（`Pred [B, 81, 81]`）で、以下のようにピンを判定する。

1. **ピン元の相手駒 `pinners`（`Pred [B, 81]`）の特定**：
   遮りを無視すれば自玉に届く相手駒（`reach_king`）のうち、自玉との間の駒の数が `1`（`blockers_to_king.eq(1)`）であるマス。間の 1 枚が相手駒なら、次の `pinned_by` で手番側の駒に限るため、ピンされる駒はない。
2. **ピン関係 `pinned_by[b, f, s]`（`Pred [B, 81, 81]`）の構築**：
   ピン元の相手駒 `f` と自玉の間に位置する手番側の駒 `s` を表す。`pinned = pinned_by.any(&[1])`（`Pred [B, 81]`）がピンされている味方駒のマスクとなる。
3. **ピンされた駒の移動先**：
   ピンされた駒 `s` は、自玉との間か、自玉から見て `s` の先の同じ線上（`king_lines[b, s, x] > 0`）へだけ動ける。ピン元より先のマスへは `attack` が届かず、自玉のマスへは味方駒のマスクで動けないため、線の全体を許してよい。この条件はステップ 5 で移動元と移動先の条件を組み合わせるときに使う。

### 王手回避マスク

玉以外の駒が移動または駒打ちで着手できる移動先マスは、`check_count` に応じて決まる。

- **盤上移動の移動先条件 `target_ok`（`Pred [B, 81]`）**：
  - `check_count == 0`：全マス許可。
  - `check_count == 1`：王手駒自身を取るか、王手駒と自玉の間に移動合いするマス（`capture_or_block = &block | &checkers`）のみ許可。
  - `check_count >= 2`（両王手）：玉以外の移動はすべて不許可（全マス `false`）。
- **駒打ちの打てるマス条件 `drop_target_ok`（`Pred [B, 81]`）**：
  - 駒打ちでは王手駒を取ることはできないため、`check_count == 1` のときは王手駒と自玉の間の合い駒マス（`block = (&checker_rows & &between_king).any(&[1])`）のみ許可される。

---

## ステップ 4：玉の安全移動（貫通利きの除外）

自玉が移動する先は、相手駒の利きがないマスでなければならない。このとき、**現局面の自玉自身が相手の走り駒（飛・角・香・馬・龍）の利きを遮っている場合、自玉がその直線上を後ろへ逃げると元の自玉マスを貫通して利きが届いてしまう**。

そのため、占有マスクから自玉を除いた `without_king = &occupied & !&king_mask` を作り、`blockers(tables, &without_king).eq(0)` で **玉を除いた盤面における相手駒の利き `attacked`（`Pred [B, 81]`）** を計算する。自玉は `!attacked` のマスにのみ移動できる。

---

## ステップ 5：合法な移動の重みと 20 方向クラスへの集約

盤上の移動の条件は、移動元と移動先の `[B, 81]` で先に組み合わせてから `[B, 81, 81]` に広げる。

- **玉以外の手番側の駒**：ピンされていない駒 `movers` は王手の回避先 `targets` へ、ピンされた駒 `pinned` は玉の線上（`on_line`）の回避先へ動ける。
- **玉**：相手の利きがないマス `king_targets` へ動ける。
- どの駒も手番側の駒があるマスへは動けない（`targets` と `king_targets` は `!own` を含む）。

これと実際に利きが届く `attack` の論理積が合法な移動で、その位置の手の重み `weights` を選んだものが `moves`（`Bf16 [B, 81, 81]`）になる。手の重みは到達の表 `reach` が持つ値で、成らずに動けるなら `1`、成って動けるなら `16` を足した値になる（[定数テーブル](attack-tables.md#1-reach空盤面での到達表)）。

```rust,ignore
let movers = &own & !&king_mask & !&pinned;
let targets = !&own & &target_ok;
let king_targets = !&own & !&attacked;
let on_line = king_lines.gt(0.0f32);
let other_ok = (movers.reshape(&[batch, N, 1]) | (pinned.reshape(&[batch, N, 1]) & on_line))
    & targets.reshape(&[batch, 1, N]);
let king_ok = king_mask.reshape(&[batch, N, 1]) & king_targets.reshape(&[batch, 1, N]);
let moves = (&attack & (other_ok | king_ok)).select(&weights, 0.0f32);
```

`moves` を `by_direction` に渡し、`tables.direction`（`Bf16 [81, 81, 10]`）との `dot_general` を 1 回だけ計算して、移動元軸を畳み込んだ和 `counts`（`F32 [B, 10, 81]`）を得る。同じ移動先と方向クラスに入る移動元は 1 本の線上（8 マス以下）か桂の 1 マスにあるため、不成の数は `16` 未満で成りの数と混ざらない。不成のマスクは `counts` を `S32` にした下位 4 ビットが `0` でないこと、成りのマスクは `counts >= 16` で取り出す。

```rust,ignore
let counts = by_direction(tables, &legal.moves);
let non_promote = (counts.convert(ElementType::S32) & (i32::from(PROMOTE_MOVE) - 1)).ne(0);
let promote = counts.ge(f32::from(PROMOTE_MOVE));
```

### 合法手の数（`count_legal_all`）

[`count_legal_all`](../api/movegen.md#count_legal_all-関数合法手の数) はステップ 1 から 6 までを `generate_legal_all` と共有し、`by_direction` と行動ラベルへの並べ替えを行わない。
1 つの方向クラスと移動先に入る合法な移動元は、移動先から最も近い駒の 1 つに限られる（それより遠い駒は、その駒に遮られる）。
そのため盤上の移動は、移動元、移動先、成りの組と行動ラベルが 1 対 1 に対応し、`moves` の不成のビット（`1`）と成りのビット（`16`）が立つ要素の数と、駒打ちの数の和が、合法手マスクの真の数に一致する。
perft の count はこの関数で葉を数える。

---

## ステップ 6：駒打ち・二歩・打ち歩詰め（`pawn_drop_mates`）

駒打ちの 7 クラス分（`Pred [B, 7, 81]`）は、以下の条件の論理積で求まる。

1. **空きマス**：`empty = board.eq(0)`
2. **持ち駒の所持**：`has_piece = hand.slice_axis(1, 0, 1).reshape(&[batch, 7]).gt(0)`
3. **段の制限（行き所のない駒の禁止）**：`tables.drop_allowed`
4. **王手回避（単一王手時の合い駒制限）**：`drop_target_ok`
5. **二歩の禁止（歩打ち `hand_index == 0` のみ）**：
   `board.eq(1).reshape(&[batch, 9, 9]).any(&[2])` で各筋に手番側の生歩（コード `1`）があるかを判定し、歩がある筋の 9 マスすべてで歩打ちを禁止する（`pawn_on_file`）。
6. **打ち歩詰めの禁止（`pawn_drop_mates`）**：
   歩を打って相手玉に王手をかけ、その結果として相手番に合法手が 1 手もない場合は「打ち歩詰め」の反則として除外する。

### 打ち歩詰めの直接判定アルゴリズム

<div class="shogi-board"
     data-sfen="7nk/8p/6BG1/9/9/9/9/9/4K4 b P 1"
     data-highlights="1:red,0:blue,20:yellow,11:yellow"
     data-caption="打ち歩詰めの例：1 一の敵玉（sq=0, 青）のすぐ下である 1 二（sq=1, 赤）に歩を打つと、2 三の金（sq=11）の支えがあり、かつ 1 一の玉は角・金の利きで逃げ場がなく、1 二の歩を取ることもできないため「打ち歩詰め（反則）」となる">
</div>

歩の利きは真上（$\Delta\text{file}=0, \Delta\text{rank}=-1$）の 1 マスしかないため、**ある局面で相手玉に王手をかける歩打ち候補マスは、相手玉の正面（`rank` が 1 大きいマス `enemy_king + 1`）の高々 1 マスしか存在しない**。さらに歩打ちの王手は接触王手なので合駒による回避はなく、相手の応手は **玉以外の相手駒によるその歩の捕獲** か **相手玉の隣接マスへの移動（捕獲または逃げ）** に限られる。

`pawn_drop_mates` は相手番の合法手生成を呼び直すのではなく、すでに求めた `reach` と `attack` を再利用して以下の手順で直接判定する。

1. 相手玉（駒コード `OPPONENT + KING = 24`）の位置 `enemy_king` を求め、九段目以外（`enemy_king % 9 != 8`）であれば正面のマス `front = square.eq(enemy_king + 1)` を作る。
2. `candidate = &front & pawn_drop` により、その正面マスに歩を打つ手が（打ち歩詰め以外の条件で）合法候補であるかを調べる。
3. 相手玉を除き、`front` に打った歩を加えた占有マスク `without_enemy_king = own | &opponent_other | &front` を作る。
4. **玉以外の相手駒による捕獲（`can_capture`）**：`lines_from(tables, &enemy_king_mask)` から相手玉と各マスの間のマス `between_enemy` を取り出し、`without_enemy_king` の占有で手番側の走り駒にピンされている相手駒 `pinned` を求める（正面の歩と同筋の後方にある相手駒は、打った歩自身が間に入るためピンにならない）。ピンされておらず `front` に利きが届く（`attacks_front`）相手駒があれば捕獲できる。
5. **相手玉の移動（`can_escape`）**：相手玉から筋・段の差がともに 1 以内で相手駒がない移動先 `king_targets` に対し、`without_enemy_king` の占有で手番側の駒の利き `attacked_by_own` が届かないマスがあれば逃げられる。
6. 捕獲も移動もできない（`mated = !(can_capture | can_escape)`）とき、`candidate & mated` のマスを歩打ちマスクから除外する。

最後に、ステップ 5 の不成のマスク（`[B, 10, 81]`）、成りのマスク（`[B, 10, 81]`）、および `drops`（`[B, 7, 81]`）を第 1 軸で連結し、`[B, 2187]` に `reshape` して `LegalMoves` を返す。

<script src="../assets/shogi-board.js"></script>
