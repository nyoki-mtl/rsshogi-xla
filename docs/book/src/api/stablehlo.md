# StableHLO 構築層（`stablehlo`）

`rsshogi_xla::stablehlo` モジュールは、Rust コードから型付きテンソル演算と制御フローを記述し、MLIR generic 形式の StableHLO テキストを出力する構築層である。
将棋ルールグラフ（`board`）だけでなく、上位のエンジン層における MCTS 探索木やニューラルネットワーク評価器の構築基盤としてもそのまま使用できる。

```rust
use rsshogi_xla::stablehlo::{
    Builder, DotPrecision, ElementType, HostElement, IntoOperand, Literal, ReduceOp, Tensor,
    TensorType,
};
```

---

## 型とトレイトの一覧

| 識別子 | 種別 | 役割 |
| :--- | :--- | :--- |
| [`ElementType`](#elementtype要素型) | `enum` | テンソル要素のプリミティブ型（`Pred`, `S8`, `S32`, `S64`, `U8`, `U32`, `U64`, `Bf16`, `F32`）。 |
| [`DotPrecision`](#dotprecision行列積の精度設定) | `enum` | `Tensor::dot_general_with_precision` で両入力に指定する StableHLO の精度設定（`Default`, `High`, `Highest`）。 |
| [`TensorType`](#tensortype要素型と静的形状) | `struct` | `ElementType` と静的な次元配列 `Vec<i64>` の組。`Display` で `tensor<2x3xi32>` 形式を出力する。 |
| [`Literal`](#literalスカラー定数値) / [`IntoOperand`](#literalスカラー定数値) | `enum` / `trait` | 二項演算や `select` のオペランドに `Tensor` と Rust スカラー値（`i32`, `u32`, `i64`, `bool`, `f32`）を混在させるための型変換機構。 |
| [`HostElement`](#hostelementホスト配列からの定数生成) | `trait` | `Builder::constant` でリトルエンディアンの 16 進バイト列定数へ変換できる Rust 型（`i8`, `i32`, `i64`, `u8`, `u32`, `u64`, `f32`）。 |
| [`ReduceOp`](#reduceop縮約演算子) | `enum` | `Tensor::reduce` で使用する二項縮約演算（`Add`, `Max`, `Min`, `And`, `Or`, `Xor`）。 |
| [`Builder`](#builderモジュールの構築) | `struct` | 単一の MLIR `module` と `@main` 関数を管理し、引数・定数・ループリージョンを追加してテキストを出力するビルダー。 |
| [`Tensor`](#tensorグラフ上のテンソル値と演算) | `struct` | グラフ上の SSA 値ハンドル。算術・ビット・比較演算、ブロードキャスト、スライス、行列積、`gather` / `scatter`、ソートを提供する。 |

---

## `ElementType`（要素型）

| バリアント | MLIR 表記 | 比較属性（`compare_type`） | ビット幅（`bit_width()`） | `is_float()` | 対応するホスト型 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ElementType::Pred` | `i1` | `UNSIGNED` | `1` | `false` | `bool` |
| `ElementType::S8` | `i8` | `SIGNED` | `8` | `false` | `i8` |
| `ElementType::S32` | `i32` | `SIGNED` | `32` | `false` | `i32` |
| `ElementType::S64` | `i64` | `SIGNED` | `64` | `false` | `i64` |
| `ElementType::U8` | `ui8` | `UNSIGNED` | `8` | `false` | `u8` |
| `ElementType::U32` | `ui32` | `UNSIGNED` | `32` | `false` | `u32` |
| `ElementType::U64` | `ui64` | `UNSIGNED` | `64` | `false` | `u64` |
| `ElementType::Bf16` | `bf16` | `FLOAT` | `16` | `true` | （グラフ内で `convert` して使用） |
| `ElementType::F32` | `f32` | `FLOAT` | `32` | `true` | `f32` |

---

## `DotPrecision`（行列積の精度設定）

`Tensor::dot_general_with_precision` で `precision_config` 属性として両入力に指定する精度レベルである。実際の計算方法（たとえば TPU の MXU での分割積和回数）はバックエンドが決定する。

| バリアント | MLIR 表記 | 説明 |
| :--- | :---: | :--- |
| `DotPrecision::Default`（既定） | `DEFAULT` | バックエンド既定の精度。`Tensor::dot_general` と同等。 |
| `DotPrecision::High` | `HIGH` | 高精度を要求する。 |
| `DotPrecision::Highest` | `HIGHEST` | バックエンドが提供する最高精度を要求する（F32 推論での CPU / CUDA との数値パリティ確認などに使用）。 |

---

## `TensorType`（要素型と静的形状）

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `new` | `pub fn new(element: ElementType, dims: &[i64]) -> Self` | 要素型と形状から `TensorType` を作る。負の次元が含まれる場合は panic する。 |
| `element` | `pub fn element(&self) -> ElementType` | 要素型を返す。 |
| `dims` | `pub fn dims(&self) -> &[i64]` | 形状スライスを返す（スカラーは空スライス `&[]`）。 |
| `element_count` | `pub fn element_count(&self) -> i64` | 全次元の積（要素総数）を返す（スカラーは `1`）。 |

---

## `Literal`、`IntoOperand`、`HostElement`、`ReduceOp`

### `Literal` と `IntoOperand`

`Tensor` の二項演算子（`+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`）、比較メソッド（`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `max`, `min`）、シフト（`shl`, `shr`）、および `select` の引数には `impl IntoOperand` を渡せる。
`&Tensor`、`Tensor` に加えて、プリミティブ型 `i32`、`u32`、`i64`、`bool`、`f32` が `IntoOperand` を実装しているため、`&x + 1` や `mask.select(&y, 0)` のようにスカラー定数を直接記述できる（左辺または他方の `Tensor` の要素型に合わせて自動的にスカラー定数テンソルが生成される）。

### `HostElement`（ホスト配列からの定数生成）

`Builder::constant` でホストスライス `&[T]` をリトルエンディアンの 16 進バイト列（`dense<"0x...">`）として埋め込むためのトレイトであり、`i8`, `i32`, `i64`, `u8`, `u32`, `u64`, `f32` に実装されている。真偽値スライス `&[bool]` から `Pred` 定数を作る場合は `Builder::constant_pred` を使う。

### `ReduceOp`（縮約演算子）

`Tensor::reduce` に渡す縮約演算の種類と、各演算で自動的に選択される単位元（初期値）は以下の通りである。

| バリアント | 発行される StableHLO 命令 | 自動設定される初期値（単位元） |
| :--- | :--- | :--- |
| `ReduceOp::Add` | `stablehlo.add` | `0`（整数・浮動小数点とも） |
| `ReduceOp::Or` | `stablehlo.or` | `0`（`Pred` では `false`） |
| `ReduceOp::Xor` | `stablehlo.xor` | `0` |
| `ReduceOp::And` | `stablehlo.and` | `Pred` は `true`（`1`）、符号なし整数は最大値、符号付き整数は `-1`（全ビット 1） |
| `ReduceOp::Max` | `stablehlo.maximum` | 浮動小数点は `-∞`（`f32::NEG_INFINITY`）、整数は最小値（`MIN`） |
| `ReduceOp::Min` | `stablehlo.minimum` | 浮動小数点は `+∞`（`f32::INFINITY`）、整数は最大値（`MAX`） |

---

## `Builder`（モジュールの構築）

`Builder` は内部状態を `Rc<RefCell<State>>` で保持しており、`Clone` したハンドルはすべて同一のモジュールとリージョンスタックを共有する。

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `new` | `pub fn new(name: &str) -> Self` | 指定したモジュール名（ASCII 英数字と `_` のみ）で空の `@main` 関数を持つ `Builder` を作成する。 |
| `parameter` | `pub fn parameter(&self, element: ElementType, dims: &[i64]) -> Tensor` | `@main` 関数の入力引数（`%arg0`, `%arg1`, ...）を追加する。トップレベルリージョン以外（`while_loop` の内部など）で呼ぶと panic する。 |
| `fill` | `pub fn fill(&self, element: ElementType, dims: &[i64], value: impl Into<Literal>) -> Tensor` | 指定したスカラー値で埋めた定数テンソル `stablehlo.constant` を作る。 |
| `scalar` | `pub fn scalar(&self, element: ElementType, value: impl Into<Literal>) -> Tensor` | 形状 `&[]` のスカラー定数テンソルを作る（`self.fill(element, &[], value)` と同等）。 |
| `constant` | `pub fn constant<T: HostElement>(&self, data: &[T], dims: &[i64]) -> Tensor` | ホストの行優先スライス `data` から定数テンソルを作る。`data.len()` が要素数と一致しない場合は panic する。 |
| `constant_pred` | `pub fn constant_pred(&self, data: &[bool], dims: &[i64]) -> Tensor` | `&[bool]` から `U8` 定数を作り、`.ne(0)` で `Pred` テンソルへ変換して返す。 |
| `iota` | `pub fn iota(&self, element: ElementType, dims: &[i64], dimension: usize) -> Tensor` | `dimension` 軸に沿って `0, 1, 2, ...` を並べた `stablehlo.iota` テンソルを作る。 |
| `while_loop` | `pub fn while_loop(&self, init: &[Tensor], cond: impl FnOnce(&[Tensor]) -> Tensor, body: impl FnOnce(&[Tensor]) -> Vec<Tensor>) -> Vec<Tensor>` | `cond` がスカラー `Pred` の `true` を返す間、`body` で状態を更新する `stablehlo.while` を構築し、最終状態のテンソル列を返す。 |
| `fori_loop` | `pub fn fori_loop(&self, count: i32, init: &[Tensor], body: impl FnOnce(&Tensor, &[Tensor]) -> Vec<Tensor>) -> Vec<Tensor>` | ループ変数 `0..count`（`S32 []`）と状態スライスを `body` に渡して `count` 回反復する `while_loop` の糖衣構文。 |
| `build` | `pub fn build(&self, outputs: &[Tensor]) -> String` | `@main` 関数の戻り値テンソル列を指定し、完成した MLIR テキストを返す。トップレベル以外で呼んだ場合や、別リージョンのテンソルが含まれる場合は panic する。 |

---

## `Tensor`（グラフ上のテンソル値と演算）

### メソッド早見表

| カテゴリ | メソッド・演算子 |
| :--- | :--- |
| [基本属性](#基本属性と型変換) | `ty()`, `dims()`, `element()`, `builder()`, `convert()`, `bitcast_convert()` |
| [算術・ビット・単項演算](#算術ビット単項演算) | `+`, `-`, `*`, `/`, `%`, `&`, `\|`, `^`, `!` (`Not`), `-` (`Neg`), `shl()`, `shr()`, `abs()`, `log()`, `log_plus_one()`, `log_plus_one_highest_accuracy()`, `exp()`, `exp_highest_accuracy()`, `sqrt()`, `rsqrt()`, `tanh()`, `tanh_highest_accuracy()`, `logistic()` |
| [比較と条件選択](#比較と条件選択) | `eq()`, `ne()`, `lt()`, `le()`, `gt()`, `ge()`, `max()`, `min()`, `select()` |
| [ブロードキャストと形状操作](#ブロードキャストと形状操作) | `broadcast_to()`, `broadcast_in_dim()`, `reshape()`, `transpose()`, `reverse()`, `slice()`, `slice_axis()`, `dynamic_slice()`, `dynamic_update_slice()`, `Tensor::concat()` |
| [縮約と行列積](#縮約と行列積) | `reduce()`, `sum()`, `any()`, `all()`, `reduce_max()`, `reduce_min()`, `argmax()`, `dot_general()`, `dot_general_with_precision()` |
| [Gather / Scatter / Sort](#gather--scatter--sort) | `take()`, `take_along_last()`, `take_rows()`, `scatter_rows()`, `Tensor::sort_by_key()`, `Tensor::sort_unstable_by_key()` |

### 基本属性と型変換

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `ty` | `pub fn ty(&self) -> &TensorType` | テンソル型への参照を返す。 |
| `dims` | `pub fn dims(&self) -> &[i64]` | 形状スライスを返す。 |
| `element` | `pub fn element(&self) -> ElementType` | 要素型を返す。 |
| `builder` | `pub fn builder(&self) -> &Builder` | 所属する `Builder` を返す。 |
| `convert` | `pub fn convert(&self, element: ElementType) -> Tensor` | 要素型を `element` へ変換する（`stablehlo.convert`）。すでに同じ型なら自身のクローンを返す。 |
| `bitcast_convert` | `pub fn bitcast_convert(&self, element: ElementType) -> Tensor` | ビット列をそのまま `element` 型として再解釈する（`stablehlo.bitcast_convert`）。ビット幅が異なる場合は panic する。 |

### 算術・ビット・単項演算

`Tensor` および `&Tensor` は Rust の標準演算子トレイト（`Add`, `Sub`, `Mul`, `Div`, `Rem`, `BitAnd`, `BitOr`, `BitXor`, `Not`, `Neg`）を実装している。
二項演算では、左右のオペランドの形状が異なる場合、**NumPy のブロードキャスト規則に従って自動的に共通形状へ `broadcast_in_dim` してから演算を発行する**（要素型は一致している必要がある）。

| メソッド / 演算子 | 発行される StableHLO 命令 | 説明 |
| :--- | :--- | :--- |
| `+`, `-`, `*`, `/`, `%` | `add`, `subtract`, `multiply`, `divide`, `remainder` | 要素ごとの四則演算と剰余。 |
| `&`, `\|`, `^`, `!` | `and`, `or`, `xor`, `not` | `Pred` では論理演算、整数型ではビット論理演算。 |
| `-x`（単項マイナス） | `negate` | 符号反転。 |
| `shl(rhs)` / `shr(rhs)` | `shift_left` / `shift_right_logical` | 左シフトおよび論理右シフト。 |
| `abs()` | `abs` | 絶対値。 |
| `log()` / `log_plus_one()` | `log` / `log_plus_one` | 自然対数 $\ln(x)$ および $\ln(1 + x)$。 |
| `log_plus_one_highest_accuracy()` | `log_plus_one`（`HIGHEST`） | バックエンドに最高の結果精度（`result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>`）を要求する $\ln(1 + x)$。 |
| `exp()` / `exp_highest_accuracy()` | `exponential` | 指数関数 $e^x$（`_highest_accuracy` は最高精度を要求）。 |
| `sqrt()` / `rsqrt()` | `sqrt` / `rsqrt` | 平方根 $\sqrt{x}$ および逆平方根 $1/\sqrt{x}$。 |
| `tanh()` / `tanh_highest_accuracy()` | `tanh` | 双曲線正接 $\tanh(x)$（`_highest_accuracy` は最高精度を要求）。 |
| `logistic()` | `logistic` | シグモイド関数 $1/(1 + e^{-x})$。 |

### 比較と条件選択

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge` | `pub fn eq(&self, rhs: impl IntoOperand) -> Tensor`（他も同様） | 要素ごとに比較し、ブロードキャスト後の形状を持つ `ElementType::Pred` テンソルを返す（`stablehlo.compare`）。 |
| `max`, `min` | `pub fn max(&self, rhs: impl IntoOperand) -> Tensor` | 要素ごとの最大値・最小値を返す（`stablehlo.maximum` / `minimum`）。 |
| `select` | `pub fn select(&self, on_true: impl IntoOperand, on_false: impl IntoOperand) -> Tensor` | `self`（`ElementType::Pred`）を条件とし、真の要素に `on_true`、偽の要素に `on_false` を選ぶ（`stablehlo.select`）。3 引数の形状は NumPy 規則で共通形状へ自動ブロードキャストされる。 |

### ブロードキャストと形状操作

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `broadcast_to` | `pub fn broadcast_to(&self, target: &[i64]) -> Tensor` | NumPy の規則（末尾次元揃え）で `target` 形状へブロードキャストする。 |
| `broadcast_in_dim` | `pub fn broadcast_in_dim(&self, target: &[i64], dims: &[i64]) -> Tensor` | 自身の各次元を結果の `dims` 番目の次元へ明示的に対応させて `target` 形状へブロードキャストする。 |
| `reshape` | `pub fn reshape(&self, dims: &[i64]) -> Tensor` | 要素数を保ったまま形状を `dims` に変更する。要素総数が変わる場合は panic する。 |
| `transpose` | `pub fn transpose(&self, permutation: &[i64]) -> Tensor` | 軸の順序を `permutation` に従って並べ替える。 |
| `reverse` | `pub fn reverse(&self, dimensions: &[i64]) -> Tensor` | 指定した軸の要素の並びを逆順にする（盤面の 180 度回転 `board.reverse(&[1])` などで使用）。 |
| `slice` | `pub fn slice(&self, start: &[i64], limit: &[i64]) -> Tensor` | 全軸の静的な範囲 `[start, limit)`（ストライド 1）を切り出す。 |
| `slice_axis` | `pub fn slice_axis(&self, axis: usize, start: i64, limit: i64) -> Tensor` | `axis` 番目の次元について `[start, limit)` を切り出す。 |
| `dynamic_slice` | `pub fn dynamic_slice(&self, start: &[Tensor], sizes: &[i64]) -> Tensor` | 各軸の動的な開始位置 `start`（スカラーテンソル列）から固定サイズ `sizes` を切り出す。 |
| `dynamic_update_slice` | `pub fn dynamic_update_slice(&self, update: &Tensor, start: &[Tensor]) -> Tensor` | 各軸の動的な開始位置 `start` へ `update` テンソルを上書きした新しいテンソルを返す。 |
| `Tensor::concat` | `pub fn concat(tensors: &[Tensor], axis: usize) -> Tensor` | 複数のテンソルを `axis` 番目の次元に沿って連結する（`stablehlo.concatenate`）。 |

### 縮約と行列積

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `reduce` | `pub fn reduce(&self, dimensions: &[i64], op: ReduceOp) -> Tensor` | 指定した次元群を `op` で畳み込み、それらの次元を取り除いたテンソルを返す。 |
| `sum`, `any`, `all`, `reduce_max`, `reduce_min` | `pub fn sum(&self, dimensions: &[i64]) -> Tensor`（他も同様） | それぞれ `ReduceOp::Add`, `Or`, `And`, `Max`, `Min` による `reduce` の短縮メソッド。 |
| `argmax` | `pub fn argmax(&self, axis: usize) -> Tensor` | `axis` に沿って最大値をとる最小の添字を `S32` で返す。浮動小数点では `-0.0` と `+0.0` を同値とし、それ以外は NaN を含む IEEE 754 の全順序で比較する。 |
| `dot_general` | `pub fn dot_general(&self, rhs: &Tensor, batch: (&[i64], &[i64]), contract: (&[i64], &[i64]), result_element: ElementType) -> Tensor` | 一般化行列積（`stablehlo.dot_general`、精度は `DotPrecision::Default`）。出力の次元は `[バッチ次元..., self の自由次元..., rhs の自由次元...]` の順に並ぶ。`bf16` 入力・`f32` 出力（`ElementType::F32`）を指定することで TPU の MXU（Matrix Multiply Unit）を活用した高速積和演算を行える。 |
| `dot_general_with_precision` | `pub fn dot_general_with_precision(&self, rhs: &Tensor, batch: (&[i64], &[i64]), contract: (&[i64], &[i64]), result_element: ElementType, precision: DotPrecision) -> Tensor` | `DotPrecision` で両入力の `precision_config` を明示した一般化行列積。`DotPrecision::Default` 以外のときに `precision_config` 属性を出力する。 |

### Gather / Scatter / Sort

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `take` | `pub fn take(&self, indices: &Tensor, axis: usize) -> Tensor` | NumPy の `np.take` 相当。`axis` 番目の次元から `indices` の位置を取り出し、形状 `self.dims[..axis] + indices.dims + self.dims[axis + 1..]` のテンソルを返す。 |
| `take_along_last` | `pub fn take_along_last(&self, indices: &Tensor) -> Tensor` | `self`（`[..., n]`）の最後の次元から、先頭次元ごとに異なる位置 `indices`（`[..., k]`）を取り出し、形状 `[..., k]` を返す。配列を 1 次元に平坦化せず多次元座標で `stablehlo.gather` を発行する。 |
| `take_rows` | `pub fn take_rows(&self, index: &Tensor) -> Tensor` | `[B, N, ...]` からバッチごとに整数添字 `index`（`[B]`）の行を取り出し、`[B, ...]` を返す。範囲外の添字は端の行へ丸める。 |
| `scatter_rows` | `pub fn scatter_rows(&self, index: &Tensor, rows: &Tensor) -> Tensor` | `[B, N, ...]` のバッチごとに整数添字 `index`（`[B]`）の行を `rows`（`[B, ...]`）で上書きする。範囲外の添字では更新を行わない。 |
| `Tensor::sort_by_key` | `pub fn sort_by_key(keys: &Tensor, values: &[&Tensor], axis: usize) -> Vec<Tensor>` | `keys` の `axis` 番目の次元を昇順に安定ソート（`is_stable = true`）し、`values` も同じ並び順で並べ替えた `[sorted_keys, sorted_values...]` を返す。 |
| `Tensor::sort_unstable_by_key` | `pub fn sort_unstable_by_key(keys: &Tensor, values: &[&Tensor], axis: usize) -> Vec<Tensor>` | `keys` の `axis` 番目の次元を昇順に不安定ソート（`is_stable = false`）し、`values` も同じ並び順で並べ替えた `[sorted_keys, sorted_values...]` を返す。キーが一意である場合（`native_legal_move_order` の整列キーなど）に高速化できる。 |
