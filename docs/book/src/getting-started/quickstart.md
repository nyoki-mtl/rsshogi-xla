# クイックスタート

`rsshogi-xla` の基本的な操作（PJRT クライアントの初期化、ホスト局面の正規化、合法手マスクの計算、指し手の適用、ホスト指し手への復元、およびデバイス上での乱数対局）を順に示す。
プラグインの準備手順は [セットアップとプラグイン準備](installation.md) を参照。

---

## 1. PJRT プラグインを読み込んでクライアントを作成する

実行時に PJRT プラグインの共有ライブラリを読み込み、`Client` を作成する。
デバイス指定のない `compile` や `buffer_from_host` は最初のアドレス可能デバイス（0 番）を対象とし、複数デバイスを使う場合は `compile_portable` と `execute_on_device` を用いる（詳細は [実践レシピ集](examples.md) と [PJRT 接続層](../api/pjrt.md) を参照）。

```rust,no_run
use rsshogi_xla::pjrt::Plugin;

let plugin_path = std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?;
let plugin = Plugin::load(&plugin_path)?;
let client = plugin.create_client()?;

println!("platform: {}", client.platform_name()?);
println!("device_count: {}", client.device_count());
println!("devices: {:?}", client.device_kinds()?);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 2. ホストの `rsshogi::Position` を正規化局面へ変換する

デバイス上の計算グラフは、常に **手番側から見た相対座標（先手視点）** に正規化された局面を受け取る。
ホスト側では `rsshogi::board::Position` から `NormalizedPosition::from_position` を呼ぶことで、盤面（81 マス）、持ち駒（手番側 7 種 + 相手側 7 種）、手番、手数を取得できる。

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::Color;
use rsshogi_xla::board::NormalizedPosition;

let pos = Position::from_sfen(STARTPOS_SFEN)?;
let norm = NormalizedPosition::from_position(&pos);

assert_eq!(norm.side_to_move, Color::BLACK);
assert_eq!(norm.game_ply, 1);
assert_eq!(norm.board.len(), 81);
assert_eq!(norm.hand_values().len(), 14);
# Ok::<(), Box<dyn std::error::Error>>(())
```

バッチサイズ `B` の入力バッファを作る際は、`B` 局面分の `norm.board`（各 81 要素）と `norm.hand_values()`（各 14 要素）を連続した `Vec<i32>` に並べて `client.buffer_from_host` へ渡す。

---

## 3. 合法手マスクと初期バッチを組み立てて実行する

`stablehlo::Builder` で計算グラフの入力パラメータを定義し、`PositionGraph` で初期局面のバッチ状態（`PositionBatch`）を構築する。
`PositionGraph::from_normalized` は初期局面の履歴スロット（0 手目）を初期化すると同時に、現局面の合法手マスク（`legal_mask: Pred [B, 2187]`）、王手状態（`is_in_check: Pred [B]`）、入玉宣言可否（`can_declare_win: Pred [B]`）を計算する。

```rust,no_run
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::{NormalizedPosition, PositionGraph};
use rsshogi_xla::pjrt::Plugin;
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 2i64;
let builder = Builder::new("legal_moves_demo");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);

// 27 点法の入玉宣言ルール、履歴容量 8 で PositionGraph を作成
let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 8);
let state = graph.from_normalized(&board, &hand, &side, &game_ply);
let mlir = builder.build(&[state.legal_mask, state.is_in_check]);

// コンパイルとホストからの入力転送
let plugin = Plugin::load(std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?)?;
let client = plugin.create_client()?;
let executable = client.compile(&mlir)?;

let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN)?);
let b = batch as usize;
let board_buf = client.buffer_from_host(&start.board.repeat(b), &[batch, 81])?;
let hand_buf = client.buffer_from_host(&start.hand_values().repeat(b), &[batch, 2, 7])?;
let side_buf = client.buffer_from_host(&vec![0i32; b], &[batch])?;
let ply_buf = client.buffer_from_host(&vec![1i32; b], &[batch])?;

let outputs = executable.execute(&[&board_buf, &hand_buf, &side_buf, &ply_buf])?;
let mask = outputs[0].to_host::<bool>()?;
let in_check = outputs[1].to_host::<bool>()?;

// 1 局目の合法手数を確認（平手初期局面は 30 手）
let legal_count = mask[..MoveLabel::COUNT].iter().filter(|&&ok| ok).count();
assert_eq!(legal_count, 30);
assert!(!in_check[0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 4. 指し手（`MoveLabel`）を適用して局面を進める

デバイス上で手を適用するには、`PositionGraph::apply_move(&position, &label)` を使う。
`label` は各バッチ要素で選ばれた合法手の `MoveLabel` raw 値（`S32 [B]`）である。

`apply_move` は以下の処理をすべて計算グラフ内で一括実行し、次の手番の視点に正規化された新しい `PositionBatch` を返す。

1. `label` の方向クラスと移動先マスから移動元マスを特定し、盤面と持ち駒を更新する（成りと駒取りの反映を含む）。
2. `board::flip` によって盤面を 180 度回転・色反転し、持ち駒の手番側と相手側を入れ替える。
3. 新しい手番での合法手マスクと王手状態を計算し、連続王手カウンタを更新する。
4. 盤面ハッシュを計算して履歴スロット `ply` に書き込み、千日手・連続王手・優等/劣等局面の状態（`repetition_state`）および入玉宣言可否（`can_declare_win`）を更新する。

```rust
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::PositionGraph;
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 1i64;
let builder = Builder::new("step_once");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);
let action = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 8);
let initial = graph.from_normalized(&board, &hand, &side, &game_ply);
let next = graph.apply_move(&initial, &action);

let mlir = builder.build(&next.tensors());
assert!(mlir.contains("module @step_once"));
```

---

## 5. 行動ラベルとホストの指し手（`Move`）を相互変換する

ホスト側で `rsshogi::types::Move` をデバイス用の行動ラベル（`MoveLabel`）に変換するときは `MoveLabel::from_move(mv, pos.turn())` を使う。
逆に、デバイスが出力した `MoveLabel` をホストの `Move`（USI 表記など）に戻すときは、`rsshogi_xla::labels::move_from_label(&pos, label)` を使う。

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::Move;
use rsshogi_xla::labels::move_from_label;

let pos = Position::from_sfen(STARTPOS_SFEN)?;
let mv = Move::from_usi("7g7f").unwrap();

// Move -> MoveLabel（デバイスへ渡す整数値）
let label = MoveLabel::from_move(mv, pos.turn()).unwrap();
let action_id: i32 = i32::from(label.raw());

// MoveLabel -> Move（デバイスから受け取った行動をホスト局面で復元）
let restored = move_from_label(&pos, MoveLabel::from_raw(action_id as u16).unwrap());
assert_eq!(restored, Some(mv));
# Ok::<(), Box<dyn std::error::Error>>(())
```

---

## 6. デバイス完結の乱数対局を実行する

`board::playout::random_playout_program` を使うと、指定したバッチサイズと最大手数で、終局条件（合法手なし・千日手状態成立・入玉宣言可能）に達するまでデバイス上の `while` ループ内で乱数対局を繰り返す MLIR モジュールを即座に生成できる。

```rust,no_run
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::NormalizedPosition;
use rsshogi_xla::board::playout::random_playout_program;
use rsshogi_xla::pjrt::Plugin;

let batch = 64usize;
let steps = 320i32;
let seed = 1u32;

let mlir = random_playout_program(batch as i64, EnteringKingRule::Point27, steps);
let plugin = Plugin::load(std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?)?;
let client = plugin.create_client()?;
let executable = client.compile(&mlir)?;

let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN)?);
let b = batch as i64;
let inputs = [
    client.buffer_from_host(&start.board.repeat(batch), &[b, Square::COUNT as i64])?,
    client.buffer_from_host(&start.hand_values().repeat(batch), &[b, 2, HandPiece::COUNT as i64])?,
    client.buffer_from_host(&vec![0i32; batch], &[b])?,
    client.buffer_from_host(&vec![1i32; batch], &[b])?,
    client.buffer_from_host(&[seed], &[])?,
];
let refs = inputs.iter().collect::<Vec<_>>();
let outputs = executable.execute(&refs)?;

// outputs[5] は while ループが実際に回ったステップ数（S32 スカラー）
let loop_steps = outputs[5].to_host::<i32>()?[0];
println!("completed in {loop_steps} steps");
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 次のステップ

- [実践レシピ集](examples.md)：バッチ内の終局済み要素の保持、カスタム `while_loop` の構築、深さ指定の反復検出。
- [Rust API リファレンス](../api/index.md)：各モジュールと型の詳細なシグネチャと契約。
- [テンソル契約とデータ仕様](../reference/normalized-position.md)：正規化局面と `PositionBatch` の全テンソル仕様。
