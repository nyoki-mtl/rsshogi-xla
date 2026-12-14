# StableHLO コード生成と PJRT ランタイム

`rsshogi-xla` は、外部の巨大な C++ ライブラリ（LLVM / MLIR / XLA C++ 本体）へのビルド時リンクを一切必要としない。[`stablehlo`](../api/stablehlo.md) モジュール（`crates/rsshogi-xla/src/stablehlo.rs`）が純粋な Rust コードで MLIR テキストを生成し、[`pjrt`](../api/pjrt.md) モジュール（`crates/rsshogi-xla/src/pjrt/mod.rs`）が実行時に C API プラグインを動的ロードしてコンパイル・実行を行う。

---

## 1. StableHLO MLIR generic 形式によるコード生成

### なぜ MLIR generic 形式なのか

MLIR / StableHLO には、人間向けのカスタム構文（pretty form）と、すべての命令を `"dialect.op"(%operands) <{attributes}> : (types) -> result_types` の統一構文で記述する **generic 形式** がある。

PJRT プラグインによって同梱の MLIR パーサの版が異なり、演算ごとの独自構文が変わる場合がある。
`Builder::build()` は独自構文の差を避けるため、命令を MLIR の generic 形式で出力する。
演算と属性をコンパイルできるかどうかは、プラグインに含まれる StableHLO とバックエンドの実装に依存する。

```mlir
module @add_one {
  func.func public @main(%arg0: tensor<4xi32>) -> (tensor<4xi32>) {
    %0 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
    %1 = "stablehlo.broadcast_in_dim"(%0) <{broadcast_dimensions = array<i64>}> : (tensor<i32>) -> tensor<4xi32>
    %2 = "stablehlo.add"(%arg0, %1) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    "func.return"(%2) : (tensor<4xi32>) -> ()
  }
}
```

### 定数のリトルエンディアン hex エンコーディング

`AttackTables` のような大きな定数配列を 10 進数のテキスト配列として出力すると、MLIR テキストが数メガバイトに膨れ上がり、PJRT のパース時間も増大する。

そこで `Builder::constant` は、`HostElement::push_le_bytes` によってホスト配列をリトルエンディアンのバイト列に変換し、MLIR 標準の **16 進バイト列リテラル（`dense<"0x...">`）** としてコンパクトに出力する。

### リージョンと SSA スコープの検査

`Tensor::reduce`、`Tensor::sort_by_key`、`Builder::while_loop` のように内部でネストした MLIR リージョンを作る演算では、`Builder` がリージョンスタックを管理している。別リージョンに属する `Tensor` を誤って参照したり、トップレベル以外のリージョンで `parameter` や `build` を呼んだり、形状や要素型が一致しない二項演算を行ったりした場合は、PJRT に渡す前の Rust 側のグラフ構築段階で即座に panic によって検出される。

---

## 2. TPU レイアウトに最適化した Gather / Scatter ヘルパ

TPU 上の実機プロファイリング（`scripts/colab/profile_example.sh`）により、高次元テンソルに対する Gather / Scatter の書き方が実行速度に大きく影響することが確認されている。`stablehlo::Tensor` は用途に応じて最適化された 4 つのメソッドを使い分けている。

| メソッド | 対象パターン | 内部の StableHLO 変換と TPU 上の利点 |
| :--- | :--- | :--- |
| **`take(&indices, axis)`** | 定数テーブルの特定軸 lookup（着手の適用の `source_rays.take(..., 0)`） | `axis` 番目の次元を `collapsed_slice_dims` に指定した標準の `stablehlo.gather`。合法手生成の表は、結果の配置を固定しないよう one-hot との `dot_general` で引く。 |
| **`take_along_last(&indices)`** | `[..., n]` の末尾次元から先頭次元ごとに異なる位置 `[..., k]` を引く | 配列を 1 次元に平坦化して掛け算・足し算するのではなく、先行次元のバッチ添字と `indices` を連結した多次元 `start_indices` を作って `stablehlo.gather` を発行する。 |
| **`take_rows(&index)`** | `[B, N, ...]` からバッチ要素ごとに第 1 軸の `index`（`[B]`）行目を取り出す | バッチ番号 `[B, 1]` と `index` `[B, 1]` を連結した `[B, 2]` の座標で `[0, 1]` 軸を同時にスライスする行単位 `stablehlo.gather`。 |
| **`scatter_rows(&index, &rows)`** | `[B, N, ...]` のバッチ要素ごとの `index`（`[B]`）行目へ `rows`（`[B, ...]`）を上書きする | 要素単位の Scatter では TPU コンパイラがバッチ軸を最内にしたメモリ配置を選び、直後の行 Gather で配列全体のレイアウト変換コピーが発生する。`scatter_rows` は **`indices_are_sorted = true, unique_indices = true` を付与した行単位の `stablehlo.scatter`** を発行することで、この配置変換コピーを解消している。 |

---

## 3. PJRT C API ランタイムの設計

`crates/rsshogi-xla/src/pjrt/mod.rs` は、`openxla/xla` の `pjrt_c_api.h`（PJRT API 0.116）から `bindgen` で生成した `sys.rs` を用いて共有ライブラリを駆動する。

### `api_entry!` マクロと `struct_size` による前方・後方互換性

PJRT C API の関数テーブル `PJRT_Api` は、版を追うごとに構造体の末尾へ新しい関数ポインタが追加される設計になっており、ヘッダ（0.116）より古い版のプラグインでは `sys::PJRT_Api` より短い表（小さい `struct_size`）が返される場合がある。

もしプラグインが返した `*const sys::PJRT_Api` をそのまま `&sys::PJRT_Api` の Rust 参照に変換してしまうと、バインディングの構造体全体のサイズ分のメモリ有効性を仮定することになり、短い表を返すプラグインでは未定義動作の条件に該当する。そこで `rsshogi-xla` では **`PJRT_Api` への参照を作らず、`api_entry!` マクロ内で `offset_of!(sys::PJRT_Api, $name) + size_of::<...>()` とプラグイン自身の `api_size`（`struct_size`）を比較し、範囲内に収まるフィールドだけを `ptr::read` で生ポインタから読み出す**。これにより、ヘッダより古い版のプラグインとも安全に互換性を保てる。

### プラグインの永続保持（`ManuallyDrop<Library>`）

PJRT プラグイン（特に `libtpu.so` や CPU プラグインのワーカースレッドプール）は内部にバックグラウンドスレッドやグローバル状態を持つため、プロセス実行中に `dlclose` でアンロードするとクラッシュを引き起こすことがある。そのため `Plugin` は `ManuallyDrop<Library>` として共有ライブラリを保持し、プロセス終了まで解放しない設計としている。

### `non_donatable_input_indices` による入力バッファの保護

XLA コンパイラは、入力と出力の形状・型が一致する場合にバッファのインプレース再利用（Buffer Donation）を試みることがある。`Executable::execute` および `Executable::execute_on_device` では、すべての入力引数インデックス `0..num_args` を `PJRT_ExecuteOptions::non_donatable_input_indices` に渡すことで、実行後も呼び出し元の `Buffer` を破棄せず繰り返し参照・再利用できるようにしている。

### ポータブルコンパイル、スレッド安全性、および実行時照合

- **ポータブルコンパイル（`compile_portable`）**：`COMPILE_OPTIONS`（`num_replicas = 1, num_partitions = 1`）に `compile_portable_executable = true` を加えた `PORTABLE_COMPILE_OPTIONS` を `PJRT_Client_Compile` へ渡すことで、特定のデバイスに縛られない実行可能体を生成する。`execute_on_device` は `PJRT_LoadedExecutable_Execute_Args::execute_device` に指定デバイスを設定して実行する。
- **所有権の共有と `Send + Sync`**：`Plugin`、`Client`、`Executable`、`Buffer` は内部で `Arc` を使って解放順序を保証し、OpenXLA PJRT C API のスレッド安全性契約のもとで `Send + Sync` を実装する。これにより、複数デバイス分のワーカースレッドから単一の `Client` とポータブル `Executable` を同時に呼び出せる。
- **実行時のクライアント・配置デバイス照合**：`Buffer` は作成時の `Arc<ClientInner>` と配置先 `*mut PJRT_Device` を保持し、`execute_on_device` の呼び出し直前に全引数の所属クライアント一致と配置デバイス一致を検査する。これにより、別クライアントや別デバイスのバッファを誤って FFI 境界へ渡す事故を防止している。

### ホスト読み出し時の行優先（Row-major）レイアウト指定

TPU 上のバッファはハードウェア固有のタイル配置で保持されているため、`Buffer::to_host` では `PJRT_Buffer_MemoryLayout_Type_Tiled` に `minor_to_major = [R-1, R-2, ..., 0]`（最後の次元が最も連続する C 行優先配置）を明示的に設定して `PJRT_Buffer_ToHostBuffer` を呼び出す。これにより、CPU でも TPU でも常に同一のフラット配列順序で結果を読み出せる。
