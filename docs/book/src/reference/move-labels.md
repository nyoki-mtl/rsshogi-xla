# 行動ラベル（MoveLabel）仕様

`rsshogi-xla` では、方策（Policy）ネットワークの出力ロジットや合法手マスクと 1 対 1 に対応する **`rsshogi::labels::policy::MoveLabel` の 2187 次元行動ラベル空間** をそのまま採用している。すべての指し手は手番正規化後の視点（常に手番側が下から上へ進む座標系）における **移動先マス `to_sq`（81 通り）** と **行動クラス `MoveLabelClass`（27 通り）** の組として表現される。

---

## ラベル値の計算式

$$\text{label} = \text{class} \times 81 + \text{to\_sq} \quad (\text{label} \in \{0, \dots, 2186\})$$

- `class`：`rsshogi::labels::policy::MoveLabelClass` の判別値（`0..=26` の 27 通り）。
- `to_sq`：手番正規化後の移動先マス番号（`0..=80` の 81 通り、`to_file * 9 + to_rank`）。

関連定数：

| 定数 | 値 | 定義箇所 | 説明 |
| :--- | :---: | :--- | :--- |
| `Square::COUNT` | `81` | `rsshogi::types::Square` | 盤面のマス数（$9 \times 9$）。 |
| `DIRECTION_CLASS_COUNT` | `10` | `rsshogi_xla::board::attack_tables` | 成りを含まない盤上移動方向のクラス数。 |
| `HandPiece::COUNT` | `7` | `rsshogi::types::HandPiece` | 駒打ちの持ち駒種数（歩、香、桂、銀、角、飛、金）。 |
| `MoveLabelClass::COUNT` | `27` | `rsshogi::labels::policy::MoveLabelClass` | 行動クラスの総数（盤上不成 10 + 盤上成り 10 + 駒打ち 7）。 |
| `MoveLabel::COUNT` | `2187` | `rsshogi::labels::policy::MoveLabel` | 行動ラベルの総数（$27 \times 81$）。 |

---

## 方向クラス（10 方向）と `direction_class`

盤上の駒の移動は、手番正規化座標における移動元 `from` から移動先 `to` への変位 $(\Delta\text{file}, \Delta\text{rank}) = (\text{file}(\text{to}) - \text{file}(\text{from}),\ \text{rank}(\text{to}) - \text{rank}(\text{from}))$ に基づき、[`direction_class(from, to)`](../api/movegen.md#attacktables定数テーブル) によって以下の **10 方向（`0..10`）** に分類される。

将棋の駒（直進・斜め走り駒、1 マス移動駒、および桂馬）は、移動先マス `to` とこの 10 方向のいずれかを指定すれば、盤上の遮り駒配置のもとで移動元マス `from` が **一意に定まる** という性質を持つ。

| 方向クラス (`dir`) | `MoveLabelClass` 列挙子 | 筋の変位 $\Delta\text{file}$ | 段の変位 $\Delta\text{rank}$ | 該当する主な駒の動き（正規化視点） |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `Up`（上・前） | $0$ | $-1$ 以下 | 歩・香・銀・金・玉・飛・馬・龍の前進 |
| `1` | `UpLeft`（左上） | $+1$ 以上 | $-1$ 以下 ($-\Delta\text{file} = \Delta\text{rank}$) | 銀・金・玉・角・馬・龍の左斜め前 |
| `2` | `UpRight`（右上） | $-1$ 以下 | $-1$ 以下 ($\Delta\text{file} = \Delta\text{rank}$) | 銀・金・玉・角・馬・龍の右斜め前 |
| `3` | `Left`（左） | $+1$ 以上 | $0$ | 金・玉・飛・馬・龍の左横移動 |
| `4` | `Right`（右） | $-1$ 以下 | $0$ | 金・玉・飛・馬・龍の右横移動 |
| `5` | `Down`（下・後ろ） | $0$ | $+1$ 以上 | 金・玉・飛・馬・龍の後退 |
| `6` | `DownLeft`（左下） | $+1$ 以上 | $+1$ 以上 ($\Delta\text{file} = \Delta\text{rank}$) | 銀・玉・角・馬・龍の左斜め後ろ |
| `7` | `DownRight`（右下） | $-1$ 以下 | $+1$ 以上 ($-\Delta\text{file} = \Delta\text{rank}$) | 銀・玉・角・馬・龍の右斜め後ろ |
| `8` | `Up2Left`（桂馬左上） | $+1$ | $-2$ | 桂馬の左跳躍 |
| `9` | `Up2Right`（桂馬右上） | $-1$ | $-2$ | 桂馬の右跳躍 |

> [!NOTE]
> 将棋盤は右端が 1 筋（`file = 0`）、左端が 9 筋（`file = 8`）であるため、手番側から見て **左方向は `file` が増加する方向（$\Delta\text{file} > 0$）**、**右方向は `file` が減少する方向（$\Delta\text{file} < 0$）**、**前（上）方向は `rank` が減少する方向（$\Delta\text{rank} < 0$）** である。

---

## 全 27 行動クラス（`MoveLabelClass`）一覧

| クラス値 (`class`) | 列挙子 (`MoveLabelClass`) | ラベル範囲 (`class * 81 ..`) | 種別 | 説明 |
| :---: | :--- | :---: | :--- | :--- |
| `0` | `Up` | `0..=80` | 盤上不成 | 上（前）方向からの不成移動。 |
| `1` | `UpLeft` | `81..=161` | 盤上不成 | 左上方向からの不成移動。 |
| `2` | `UpRight` | `162..=242` | 盤上不成 | 右上方向からの不成移動。 |
| `3` | `Left` | `243..=323` | 盤上不成 | 左方向からの不成移動。 |
| `4` | `Right` | `324..=404` | 盤上不成 | 右方向からの不成移動。 |
| `5` | `Down` | `405..=485` | 盤上不成 | 下（後ろ）方向からの不成移動。 |
| `6` | `DownLeft` | `486..=566` | 盤上不成 | 左下方向からの不成移動。 |
| `7` | `DownRight` | `567..=647` | 盤上不成 | 右下方向からの不成移動。 |
| `8` | `Up2Left` | `648..=728` | 盤上不成 | 桂馬の左上跳躍（不成）。 |
| `9` | `Up2Right` | `729..=809` | 盤上不成 | 桂馬の右上跳躍（不成）。 |
| `10` | `UpPromote` | `810..=890` | 盤上成り | 上（前）方向からの成り移動（`dir + 10`）。 |
| `11` | `UpLeftPromote` | `891..=971` | 盤上成り | 左上方向からの成り移動。 |
| `12` | `UpRightPromote` | `972..=1052` | 盤上成り | 右上方向からの成り移動。 |
| `13` | `LeftPromote` | `1053..=1133` | 盤上成り | 左方向からの成り移動。 |
| `14` | `RightPromote` | `1134..=1214` | 盤上成り | 右方向からの成り移動。 |
| `15` | `DownPromote` | `1215..=1295` | 盤上成り | 下（後ろ）方向からの成り移動。 |
| `16` | `DownLeftPromote` | `1296..=1376` | 盤上成り | 左下方向からの成り移動。 |
| `17` | `DownRightPromote` | `1377..=1457` | 盤上成り | 右下方向からの成り移動。 |
| `18` | `Up2LeftPromote` | `1458..=1538` | 盤上成り | 桂馬の左上跳躍（成り）。 |
| `19` | `Up2RightPromote` | `1539..=1619` | 盤上成り | 桂馬の右上跳躍（成り）。 |
| `20` | `PawnDrop` | `1620..=1700` | 駒打ち | 歩打ち（`20 + HandPiece::Pawn`）。 |
| `21` | `LanceDrop` | `1701..=1781` | 駒打ち | 香打ち（`20 + HandPiece::Lance`）。 |
| `22` | `KnightDrop` | `1862` まで (`1782..=1862`) | 駒打ち | 桂打ち（`20 + HandPiece::Knight`）。 |
| `23` | `SilverDrop` | `1863..=1943` | 駒打ち | 銀打ち（`20 + HandPiece::Silver`）。 |
| `24` | `BishopDrop` | `1944..=2024` | 駒打ち | 角打ち（`20 + HandPiece::Bishop`）。 |
| `25` | `RookDrop` | `2025..=2105` | 駒打ち | 飛打ち（`20 + HandPiece::Rook`）。 |
| `26` | `GoldDrop` | `2106..=2186` | 駒打ち | 金打ち（`20 + HandPiece::Gold`）。 |

---

## 具体例：USI 指し手から `MoveLabel` への変換

### 例 1：先手番での `7g7f`（▲７六歩）

1. 先手番（`Color::BLACK`）なので座標はそのまま：
   - `from_sq`：7 七（`file = 6, rank = 6`）$\rightarrow 6 \times 9 + 6 = 60$
   - `to_sq`：7 六（`file = 6, rank = 5`）$\rightarrow 6 \times 9 + 5 = 59$
2. 変位は $(\Delta\text{file}, \Delta\text{rank}) = (0, -1)$ で不成のため、クラスは `MoveLabelClass::Up`（`class = 0`）。
3. ラベル値は $0 \times 81 + 59 = 59$。

### 例 2：後手番での `3c3d`（△３四歩）

1. 後手番（`Color::WHITE`）なので、まずマス番号を `80 - sq` で 180 度回転する：
   - 実座標の `from`：3 三（`sq = 20`）$\rightarrow \text{norm\_from} = 80 - 20 = 60$（正規化視点の 7 七）
   - 実座標の `to`：3 四（`sq = 21`）$\rightarrow \text{norm\_to} = 80 - 21 = 59$（正規化視点の 7 六）
2. 正規化視点では例 1 とまったく同じ $(\Delta\text{file}, \Delta\text{rank}) = (0, -1)$ の不成移動となり、クラスは `MoveLabelClass::Up`（`class = 0`）。
3. ラベル値は $0 \times 81 + 59 = 59$。

このように、先手の `7g7f` と後手の `3c3d` は手番正規化によって同一のラベル `59` に写像される。
