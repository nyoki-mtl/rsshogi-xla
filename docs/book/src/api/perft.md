# perft（`board::perft`）

`rsshogi_xla::board::perft` モジュールは、指定した局面から depth 手で到達する葉の数（perft）をデバイス上で数えるグラフと、そのグラフをホストから呼ぶ駆動部 `Perft` を提供する。
`rsshogi::board::perft` と同じく手順前後を区別し、depth 1 では合法手の数をそのまま足す（bulk counting）。
合法手生成と着手の実装を `rsshogi` の参照値と照合し、デバイスの処理速度を測るために使う。

```rust
use rsshogi_xla::board::perft::{
    CompactedMoves, PERFT_REFERENCES, Perft, PerftConfig, PerftReference, PerftRun,
    compact_legal_moves, perft_count_program, perft_expand_program, perft_root_program,
};
```

---

## 型と関数の一覧

| 識別子 | 種別 | 役割 |
| :--- | :--- | :--- |
| `PerftConfig` | `struct` | 1 回に読む親の数 B、1 回に作る子の数 C、段のバッファの容量 F。 |
| `Perft` | `struct` | 3 つの module をコンパイルして持ち、`run` で葉を数える駆動部。 |
| `PerftRun` | `struct` | 葉の数 `nodes` と、グラフを実行した回数 `executions`。 |
| `PerftReference` / `PERFT_REFERENCES` | `struct` / `const` | `rsshogi` 1.3.0 と同じ参照局面（startpos、bench_opening、bench_tactical）と参照値。 |
| `compact_legal_moves` | `fn` | 親の合法手マスクを、子の局面の (親, 行動) の列に詰める。 |
| `perft_root_program` | `fn` | 1 局面から段のバッファを作る module。 |
| `perft_expand_program` | `fn` | 段のバッファの子を、新しい段のバッファへ書き込む module。 |
| `perft_count_program` | `fn` | 段のバッファの全局面の子の合法手の数を足す module。 |

---

## 使い方

```rust,no_run
use rsshogi::board::Position;
use rsshogi_xla::board::perft::{Perft, PerftConfig, PerftReference};
use rsshogi_xla::pjrt::Plugin;

let client = Plugin::load(std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?)?.create_client()?;
let config = PerftConfig { parents: 128, children: 1024, capacity: 262_144 };
let perft = Perft::new(&client, &config)?;
let startpos = PerftReference::find("startpos").unwrap();
let run = perft.run(&client, &Position::from_sfen(startpos.sfen)?, 5)?;
assert_eq!(Some(run.nodes), startpos.nodes_at(5));
# Ok::<(), Box<dyn std::error::Error>>(())
```

`examples/perft.rs` は、同じ駆動部で複数の局面と depth を数え、時間と葉の数を表示する。
`examples/reference_perft.rs` は、通常の `rsshogi` の `compute_perft` で同じ局面を数える。

---

## 段のバッファと展開

同じ深さの局面を、正規化した `board`（`S32 [R, 81]`）、`hand`（`S32 [R, 2, 7]`）、合法手マスク（`Pred [R, 2187]`）の組で段のバッファに並べ、先頭の count 行を有効とする。
行数 R は F + B で、`dynamic_slice` が開始位置を範囲内へ丸めても、末尾近くの親を読み直さないための余白を持つ。

`perft_expand_program` は親の段の offset 行目から B 行を読み、子の合計が C 以下に収まる先頭の親だけを展開する。
1 つの親の子を 2 回に分けないため、子の段に C 行の空きがあれば必ず書き込める。
子の段に空きがなくなるか親を読み終えると止まり、子の段、その行数、次に読む親の行を返す。

`perft_count_program` は段の全局面の子を同じ手順で作り、子の合法手の数を `S64` で足す。
子の合法手は [`count_legal_all`](movegen.md#count_legal_all-関数合法手の数) で数え、合法手マスクを作らない。
`rsshogi` の bulk counting も合法手のリストの長さを数えるだけで、行動ラベルは作らない。
depth d の perft では、depth d − 2 の段に対してこの module を使い、depth d − 1 の局面を保存しない。

`Perft::run` は、段のバッファをデバイス上に置いたまま深さ優先で受け渡す。
ホストが読むのは各実行の件数だけで、葉の数は `u64` で足す。
同時に生きる段のバッファは d − 1 本で、深さによらず 1 本の大きさは F で決まる。

### 展開の大きさ

Colab TPU v5e1（`libtpu 0.0.21.1`）での実測では、C を大きくすると合法手生成の `[C, 81, 81]` の中間値が高速なメモリに収まらず、子 1 局面あたりの時間が長くなった。
startpos の d6 は、C = 1,024（B 128）で 4.79 秒、C = 4,096（B 512）で 5.30 秒、C = 16,384（B 2,048）で 7.75 秒だった（F はいずれも 262,144、count が子の合法手マスクを作って数えていた版での測定）。
`count_legal_all` で数える現行方式では、同じ v5e1 環境・C = 1,024 で 3.95 秒（約 138.6 M nodes/s）だった。

### 制約

- `children` は 1 局面の合法手の最大数 593 以上、`capacity` は `children` 以上とする。満たさない場合は module の構築時に panic する。
- 局面は双方の玉が盤上にあることを前提にする（`generate_legal_all` と同じ）。
- 盤面キー、千日手、連続王手、入玉宣言は葉の数に関係しないため計算しない。

---

## `compact_legal_moves`

```rust,ignore
pub fn compact_legal_moves(mask: &Tensor, capacity: i64) -> CompactedMoves
```

`Pred [B, 2187]` の真の位置を、親の順、ラベルの昇順に `capacity` 個の列へ詰める。
手の数の累積が `capacity` 以下の先頭の親だけを詰め、`consumed`（`S32 []`）にその数、`total`（`S32 []`）に詰めた手の数を返す。
`parent` と `label` は `S32 [capacity]`、`valid` は `Pred [capacity]` で、`total` 以降の位置は先頭の手と同じ親と行動を指す。

累積和は整数のシフトと加算で求める。
TPU の行列積は f32 の被演算子を bf16 で扱い、256 を超える整数を丸めるため使わない。
