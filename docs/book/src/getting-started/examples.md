# 実践レシピ集

バッチ対局における終局済みスロットの保護、`stablehlo::Builder::while_loop` を用いたデバイス内対局ループの構築、探索木での深さ指定反復判定、および生成された MLIR の検査・プロファイル出力の実践的なパターンを示す。
基本的な使い方は [クイックスタート](quickstart.md) を参照。

---

## 1. 終局済みスロットを保護しながらバッチを更新する（`PositionBatch::select`）

バッチ内の複数の対局を並行して進めると、詰みや千日手で先に終わった対局と、まだ進行中の対局が同一バッチ内に混在する。
合法手が存在しない局面に対して `PositionGraph::apply_move` を適用した結果は有効な局面にならないため、呼び出し側は **`PositionBatch::select(&stopped, &position, &next)`（または進行中マスク `active` による選択）を用いて、終局済みのバッチ要素を元の局面のまま保持する**。

```rust
use rsshogi::types::{EnteringKingRule, HandPiece, RepetitionState, Square};
use rsshogi_xla::board::{PositionBatch, PositionGraph};
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 32i64;
let capacity = 161i64;
let builder = Builder::new("masked_step");

// 現在の PositionBatch（15 テンソル）と行動ラベルを入力パラメータとして受け取る
let params = vec![
    builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]),
    builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]),
    builder.parameter(ElementType::S32, &[batch]),
    builder.parameter(ElementType::S32, &[batch]),
    builder.parameter(ElementType::S32, &[batch]),
    builder.parameter(ElementType::U32, &[batch, capacity]), // board_keys_low
    builder.parameter(ElementType::U32, &[batch, capacity]), // board_keys_high
    builder.parameter(ElementType::S32, &[batch, capacity]), // hand_history
    builder.parameter(ElementType::S32, &[batch, capacity]),
    builder.parameter(ElementType::S32, &[batch, capacity]),
    builder.parameter(ElementType::S32, &[batch, 2]),
    builder.parameter(ElementType::Pred, &[batch, 2187]),
    builder.parameter(ElementType::Pred, &[batch]),
    builder.parameter(ElementType::S32, &[batch]),
    builder.parameter(ElementType::Pred, &[batch]),
];
let position = PositionBatch::from_tensors(&params);
let label = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, capacity);

// 停止条件：合法手なし、千日手状態成立、または入玉宣言可能
let no_legal = !position.legal_mask.any(&[1]);
let has_rep = position.repetition_state.ne(RepetitionState::None as i32);
let stopped = no_legal | has_rep | &position.can_declare_win;

// 全スロットに一括で apply_move を計算し、stopped が真のスロットは元の position を選ぶ
let stepped = graph.apply_move(&position, &label);
let next = PositionBatch::select(&stopped, &position, &stepped);

let mlir = builder.build(&next.tensors());
assert!(mlir.contains("stablehlo.select"));
```

- **履歴容量の保護**：`PositionBatch::select` で停止済みスロットを元の `position` に戻すことで、そのスロットの `ply` も増加しなくなる。これにより、他の対局が進行している間に停止済みスロットの `ply` が履歴容量 `H` を超えてしまうことも防げる。
- **連続バッチ方式（オートリセット）への応用**：自己対局で終局したスロットを待機させず即座に新しい対局へ入れ替える場合は、`PositionBatch::select(&stopped, &initial_position, &stepped)` のように `on_true` 側へ初期局面の `PositionBatch` を渡せばよい。

---

## 2. `while_loop` でデバイス完結の対局ループを組む

`Builder::while_loop` は、ループ状態として `Vec<Tensor>` を受け取り、条件リージョン（`cond`）と本体リージョン（`body`）を構築する。
`PositionBatch` は `tensors()` と `from_tensors()` によって 15 個の `Tensor` のスライスと相互変換できるため、任意のループ変数（ステップカウンタや行動履歴テンソルなど）と連結して `while_loop` の状態に載せられる。

```rust
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::playout::{is_stop_position, sample_uniform};
use rsshogi_xla::board::{PositionBatch, PositionGraph};
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 16i64;
let max_steps = 80i32;
let builder = Builder::new("custom_loop");

let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);
let seed = builder.parameter(ElementType::U32, &[]);

// 履歴容量 H は必ず max_steps + 1 以上にする
let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, i64::from(max_steps) + 1);
let initial = graph.from_normalized(&board, &hand, &side, &game_ply);

// ループ状態: [step (S32 []), PositionBatch の 15 テンソル...]
let mut init_carry = vec![builder.scalar(ElementType::S32, 0)];
init_carry.extend(initial.tensors());

let final_carry = builder.while_loop(
    &init_carry,
    |carry| {
        let step = &carry[0];
        let pos = PositionBatch::from_tensors(&carry[1..]);
        // 全対局が停止したか、step が max_steps に達したらループ終了
        step.lt(max_steps) & !is_stop_position(&pos).all(&[0])
    },
    |carry| {
        let step = &carry[0];
        let pos = PositionBatch::from_tensors(&carry[1..]);
        let action = sample_uniform(&pos.legal_mask, &seed, step);
        let stopped = is_stop_position(&pos);
        let next = PositionBatch::select(&stopped, &pos, &graph.apply_move(&pos, &action));

        let mut next_carry = vec![step + 1];
        next_carry.extend(next.tensors());
        next_carry
    },
);

let final_steps = final_carry[0].clone();
let final_pos = PositionBatch::from_tensors(&final_carry[1..]);
let mlir = builder.build(&[final_steps, final_pos.game_ply, final_pos.repetition_state]);
assert!(mlir.contains("stablehlo.while"));
```

> [!IMPORTANT]
> `while_loop` や `fori_loop` のクロージャ（リージョン）内で生成した `Tensor` を、そのリージョンの外側の演算で直接使うことはできない（スコープ違反として構築時に panic する）。ループ外で使いたい値は必ずリージョンの戻り値に含め、`while_loop` の返り値から受け取る。また、`AttackTables` や `PositionGraph` の定数テーブルはループに入る前の最上位リージョンで生成しておくことで、内側リージョンからもそのまま参照できる。

---

## 3. 探索木における深さ指定の反復検出（`repetition_state_with_distance`）

MCTS などの木探索では、対局開始からの全履歴で 4 回目の千日手（`PositionBatch::repetition_state`）を見るだけでなく、「**探索の根（Root）から現在の葉ノードへ至る探索経路（深さ `depth` 以内）で同一盤面の反復（2 回目の出現や優劣局面）が閉じたか**」をその周期（手数差 `distance`）とともに判定したい場合がある。

`PositionGraph::repetition_state_with_distance(&position, &depth)` は、ホスト側の `rsshogi::board::Position::repetition_state_with_distance` と完全に同じ判定をテンソル演算で行う。

```rust
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::PositionGraph;
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 8i64;
let builder = Builder::new("search_repetition");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);
let search_depth = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 64);
let pos = graph.from_normalized(&board, &hand, &side, &game_ply);

// 各バッチの search_depth 手以内で最も近い同一盤面の分類と手数差を取得
let (rep_kind, rep_distance) = graph.repetition_state_with_distance(&pos, &search_depth);
let mlir = builder.build(&[rep_kind, rep_distance]);
assert!(mlir.contains("module @search_repetition"));
```

- **戻り値の契約**：
  - `rep_kind`（`S32 [B]`）：`rsshogi::types::RepetitionState` の判別値（`None = 0`、`Win = 1`、`Lose = 2`、`Draw = 3`、`Superior = 4`、`Inferior = 5`）。`PositionBatch::repetition_state` とは異なり、同一局面が 4 回目に達していなくても（2 回目であっても）、`depth` 以内に一致があれば `Draw` / `Win` / `Lose` / `Superior` / `Inferior` を返す。
  - `rep_distance`（`S32 [B]`）：一致した過去局面までの手数差（4 以上の偶数）。一致がない場合は `0` となる。

---

## 4. 複数デバイスでポータブル実行可能体を並列実行する（`compile_portable`）

複数チップ構成の TPU や、複数仮想デバイスを有効にした CPU PJRT（`XLA_FLAGS=--xla_force_host_platform_device_count=2`）では、`Client::compile_portable` でポータブル実行可能体を 1 回だけコンパイルし、`std::thread::scope` などから各デバイスへ入力を配置して並列に `execute_on_device` を呼び出せる。
`Client`、`Executable`、`Buffer` はいずれも `Send + Sync` を実装しているため、スレッド間で安全に共有できる。

```rust,no_run
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::NormalizedPosition;
use rsshogi_xla::board::playout::random_playout_program;
use rsshogi_xla::pjrt::Plugin;

let batch = 32usize;
let steps = 160i32;
let mlir = random_playout_program(batch as i64, EnteringKingRule::Point27, steps);

let plugin = Plugin::load(std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?)?;
let client = plugin.create_client()?;
let executable = client.compile_portable(&mlir)?;
assert!(executable.is_portable());

let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN)?);
let b = batch as i64;
let device_count = client.device_count();

std::thread::scope(|scope| -> rsshogi_xla::pjrt::Result<()> {
    let mut handles = Vec::with_capacity(device_count);
    for device_index in 0..device_count {
        let client = &client;
        let executable = &executable;
        let start = &start;
        handles.push(scope.spawn(move || -> rsshogi_xla::pjrt::Result<i32> {
            let inputs = [
                client.buffer_from_host_on_device(
                    device_index,
                    &start.board.repeat(batch),
                    &[b, Square::COUNT as i64],
                )?,
                client.buffer_from_host_on_device(
                    device_index,
                    &start.hand_values().repeat(batch),
                    &[b, 2, HandPiece::COUNT as i64],
                )?,
                client.buffer_from_host_on_device(device_index, &vec![0i32; batch], &[b])?,
                client.buffer_from_host_on_device(device_index, &vec![1i32; batch], &[b])?,
                client.buffer_from_host_on_device(device_index, &[device_index as u32 + 1], &[])?,
            ];
            let refs = inputs.iter().collect::<Vec<_>>();
            let outputs = executable.execute_on_device(device_index, &refs)?;
            Ok(outputs[5].to_host::<i32>()?[0])
        }));
    }
    for (device_index, handle) in handles.into_iter().enumerate() {
        let loop_steps = handle.join().expect("worker thread panicked")?;
        println!("device {device_index}: completed in {loop_steps} steps");
    }
    Ok(())
})?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

> [!NOTE]
> `execute_on_device` は実行前に、すべての引数バッファが同一の `Client` に属し、かつ指定した `device_index` のデバイス上に配置されていることを検証する。別クライアントまたは別デバイス上のバッファを渡した場合は実行前にエラーを返す。

---

## 5. 生成した StableHLO の書き出しとプロファイル用データ出力

`random_playout` サンプルでは、環境変数 `RSSHOGI_XLA_MLIR_OUT` にファイルパスを指定すると、コンパイル前の StableHLO MLIR テキストと、プロファイラへそのまま入力できる JSON 形式の入力データ（`<path>.inputs.json`）を書き出す。

```console
RSSHOGI_XLA_PJRT_PLUGIN=/path/to/libpjrt_cpu.so \
RSSHOGI_XLA_MLIR_OUT=/tmp/random_playout.mlir \
cargo run --locked --release -p rsshogi-xla --example random_playout -- 64 160 1 1
```

この仕組みを利用して、自分のグラフでも `builder.build(&outputs)` が返した文字列をファイルに保存すれば、XLA コンパイラの最適化パスや `scripts/colab/profile_mlir.py` による演算別プロファイルにそのままかけることができる。

---

## 6. リポジトリ同梱のサンプルプログラム一覧

`crates/rsshogi-xla/examples/` には、目的別の 6 つのサンプルプログラムが同梱されている。

| サンプル名 | 実行コマンド例 | 役割と出力内容 |
| :--- | :--- | :--- |
| `reference_position` | `cargo run --locked -p rsshogi-xla --example reference_position -- "<SFEN>"` | PJRT プラグイン不要。ホスト側の `rsshogi` を用いて、指定した SFEN（省略時は平手初期局面）の合法手数とソート済み USI 指し手一覧を出力する。 |
| `reference_playout` | `cargo run --locked --release -p rsshogi-xla --example reference_playout -- 256 320 1 3` | PJRT プラグイン不要。通常の `rsshogi`（CPU）で `random_playout` と同じ条件の乱数対局を実行し、比較用のスループットを計測する。 |
| `reference_perft` | `cargo run --locked --release -p rsshogi-xla --example reference_perft -- startpos 5 10 1` | PJRT プラグイン不要。通常の `rsshogi` の `compute_perft` で指定局面と深さの葉の数と CPU 速度を計測する。 |
| `pjrt_connection` | `cargo run --locked --release -p rsshogi-xla --example pjrt_connection -- /path/to/plugin.so` | `examples/pjrt_connection.mlir` を指定プラグインでコンパイル・実行し、6 種類の基本演算の結果を Rust の期待値と照合する。 |
| `random_playout` | `RSSHOGI_XLA_PJRT_PLUGIN=/path/to/plugin.so cargo run --locked --release -p rsshogi-xla --example random_playout -- 256 320 1 3` | バッチサイズ（既定 `256`）、最大手数（既定 `320`）、シード（既定 `1`）、計測反復回数（既定 `3`）を指定してデバイス上で乱数対局を実行し、コンパイル時間、毎秒手数（`moves_per_second`）、停止理由の内訳（`stop_counts`）、および行動列の 64-bit FNV-1a ダイジェスト（`digest`）を出力する。 |
| `perft` | `RSSHOGI_XLA_PJRT_PLUGIN=/path/to/plugin.so cargo run --locked --release -p rsshogi-xla --example perft -- 128 1024 262144 startpos:5:3` | 親の数、子の数、段の容量と `局面名:depth:反復回数` を指定してデバイス上で perft を実行し、コンパイル時間、実行時間、葉の数を出力する（参照値がある深さは一致を検証する）。 |
