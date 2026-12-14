# PJRT 接続層（`pjrt`）

`rsshogi_xla::pjrt` モジュールは、OpenXLA の PJRT C API を実行時に動的ロードして呼び出す接続層である。
StableHLO の MLIR テキストを受け取って単一デバイス固定またはポータブル実行可能体としてコンパイルし、ホストとデバイス間の行優先（Row-major）バッファ転送、およびデバイス指定実行を担う。

```rust
use rsshogi_xla::pjrt::{Buffer, Client, Element, Error, Executable, Plugin, Result};
```

---

## 型とトレイトの一覧

| 識別子 | 種別 | 役割 |
| :--- | :--- | :--- |
| [`Plugin`](#pluginプラグインのロードとバージョン確認) | `struct` | 動的ロードされた PJRT プラグイン共有ライブラリと `PJRT_Api` 関数テーブル。 |
| [`Client`](#clientクライアント情報コンパイルホストからの転送) | `struct` | デバイスを管理し、MLIR のコンパイルとホストからのバッファ転送を行う PJRT クライアント（`Clone` 可）。 |
| [`Executable`](#executableコンパイル済み実行可能体) | `struct` | デバイス向けにコンパイル・ロードされた実行可能プログラム（`PJRT_LoadedExecutable`）。 |
| [`Buffer`](#bufferデバイスバッファとホストへの読み出し) | `struct` | デバイスメモリ上のテンソルバッファ（`PJRT_Buffer`）。 |
| [`Element`](#element転送可能な要素型トレイト) | `trait` | `Client::buffer_from_host`、`buffer_from_host_on_device`、`Buffer::to_host` で転送できるプリミティブ型を表す Sealed トレイト。 |
| [`Error`](#error-と-result) / [`Result<T>`](#error-と-result) | `struct` / `type` | PJRT 呼び出しやライブラリロード時のエラー型と結果型エイリアス。 |

---

## スレッド安全性とライフタイムの契約

`pjrt` モジュールの各型は、以下の所有権・寿命・スレッド契約に基づいて安全性を保証している。

1. **複数スレッドからの共有（`Send + Sync`）**：`Plugin`、`Client`、`Executable`、`Buffer` は内部で `Arc` を用いて親子関係（`Buffer` / `Executable` → `ClientInner` → `Plugin`）を保持し、いずれも `Send + Sync` を実装する。読み込む PJRT プラグイン（OpenXLA CPU / TPU / CUDA プラグイン等）は、OpenXLA PJRT C API のスレッド安全性契約（複数スレッドからの同時クライアント操作、同時実行、および作成スレッド以外でのオブジェクト破棄）を満たすことを前提とする。
2. **解放順序の自動保証**：`Buffer` と `Executable` が内部で `Arc<ClientInner>` を保持するため、呼び出し側がどの順序で変数を Drop しても、必ずすべての `Buffer` と `Executable` が解放された後にのみ `PJRT_Client_Destroy` が呼ばれる。
3. **プラグインのプロセス常駐（`ManuallyDrop<Library>`）**：PJRT プラグイン（特に `libtpu.so` や XLA CPU ランタイム）は内部でバックグラウンドワーカースレッドを生成するため、実行中に `dlclose` でアンロードすると未定義動作を起こす。そのため `Plugin` は読み込んだ `Library` をプロセス終了まで解放しない。

---

## `Plugin`（プラグインのロードとバージョン確認）

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `load` | `pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>>` | 共有ライブラリを開き、PJRT API のメジャーバージョンと必須の関数を確認して初期化する。同じ `GetPjrtApi` シンボルを持つライブラリには初回の初期化結果を再利用する。 |
| `api_version` | `pub fn api_version(&self) -> (i32, i32)` | 読み込んだプラグインが実装する PJRT C API のバージョン `(major, minor)` を返す。 |
| `header_version` | `pub fn header_version() -> (i32, i32)` | バインディング（`sys.rs`）の生成に使用した `pjrt_c_api.h` ヘッダのバージョン `(major, minor)` を返す（現在は `(0, 116)`）。 |
| `create_client` | `pub fn create_client(self: &Arc<Self>) -> Result<Client>` | 既定オプションで `PJRT_Client` を生成し、アドレス可能なデバイスが 1 つ以上存在することを確認して `Client` を返す。 |

---

## `Client`（クライアント情報、コンパイル、ホストからの転送）

`Client` は `Clone` を実装しており、複製したハンドルは同一の `PJRT_Client` を共有する。
デバイス番号を指定しない `compile` と `buffer_from_host` は最初のアドレス可能デバイス（0 番）を対象とし、複数デバイスを使う場合は `compile_portable` と `buffer_from_host_on_device` を用いる。

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `device_count` | `pub fn device_count(&self) -> usize` | アドレス可能なデバイスの数を返す。 |
| `platform_name` | `pub fn platform_name(&self) -> Result<String>` | プラットフォーム名を返す（CPU プラグインは `"cpu"`、TPU プラグインは `"tpu"`）。 |
| `platform_version` | `pub fn platform_version(&self) -> Result<String>` | プラットフォームのバージョン文字列を返す。 |
| `device_kinds` | `pub fn device_kinds(&self) -> Result<Vec<String>>` | アドレス可能な全デバイスの種類名（`"cpu"`、`"TPU v6 lite"` など）を列挙して返す。 |
| `compile` | `pub fn compile(&self, mlir: &str) -> Result<Executable>` | StableHLO の MLIR テキストを単一レプリカ・単一パーティション（`num_replicas = 1, num_partitions = 1`）の設定で最初のデバイス向けにコンパイルし、`Executable` を返す。 |
| `compile_portable` | `pub fn compile_portable(&self, mlir: &str) -> Result<Executable>` | StableHLO の MLIR テキストをポータブル実行可能体（`compile_portable_executable = true`）としてコンパイルし、`Executable::execute_on_device` で任意のアドレス可能デバイス上で実行できる `Executable` を返す。 |
| `buffer_from_host` | `pub fn buffer_from_host<T: Element>(&self, data: &[T], dims: &[i64]) -> Result<Buffer>` | ホストの行優先スライス `data` を最初のデバイス（0 番）へ転送し、転送完了イベントを待ってから `Buffer` を返す。`dims` の要素総数と `data.len()` が一致しない場合はエラーを返す。 |
| `buffer_from_host_on_device` | `pub fn buffer_from_host_on_device<T: Element>(&self, device_index: usize, data: &[T], dims: &[i64]) -> Result<Buffer>` | ホストの行優先スライス `data` を `device_index` 番目のアドレス可能デバイスへ転送し、転送完了イベントを待ってから `Buffer` を返す。`device_index` が範囲外、または `dims` の要素総数と `data.len()` が一致しない場合はエラーを返す。 |

---

## `Executable`（コンパイル済み実行可能体）

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `num_outputs` | `pub fn num_outputs(&self) -> usize` | 1 回の実行で返される出力バッファの個数を返す。 |
| `is_portable` | `pub fn is_portable(&self) -> bool` | 実行時にデバイスを指定できるポータブル実行可能体であれば `true` を返す。 |
| `execute` | `pub fn execute(&self, arguments: &[&Buffer]) -> Result<Vec<Buffer>>` | 0 番のデバイスで引数バッファ列を渡して実行し、デバイス完了イベント（`device_complete_events`）を待ってから出力バッファの `Vec<Buffer>` を返す（`self.execute_on_device(0, arguments)` と同等）。 |
| `execute_on_device` | `pub fn execute_on_device(&self, device_index: usize, arguments: &[&Buffer]) -> Result<Vec<Buffer>>` | `device_index` 番目のデバイスで引数バッファ列を渡して実行し、完了を待って出力バッファの `Vec<Buffer>` を返す。 |

### 複数デバイス実行と実行時照合の契約

`execute` および `execute_on_device` は、PJRT プラグインへ実行を渡す前に以下の契約を検証し、違反があれば即座に `Err` を返す。

- **ポータブル性とデバイス番号**：ポータブル実行可能体（`compile_portable`）では `0..client.device_count()` の任意のデバイスを指定できる。非ポータブル実行可能体（`compile`）では `device_index == 0` のみを受け付ける。
- **クライアント所属の一致**：すべての引数バッファが、`Executable` と同一の `Client` から作成されていることを検証する。別クライアントのバッファを渡すとエラーを返す。
- **配置デバイスの一致**：すべての引数バッファが、今回の実行対象デバイス（ポータブルでは `devices[device_index]`、非ポータブルではコンパイル時に割り当てられた固定デバイス）上に配置されていることを検証する。別デバイス上のバッファを渡すとエラーを返す。

引数の要素型と形状は、呼び出し側でコンパイル時の MLIR シグネチャに揃える。

### 引数バッファの非消費（Non-donation）保証

`Executable::execute` および `Executable::execute_on_device` は引数を借用（`&[&Buffer]`）で受け取るため、`PJRT_ExecuteOptions` の `non_donatable_input_indices` に全引数のインデックスを指定して実行する。
これにより、たとえコンパイル対象の MLIR に `tf.aliasing_output` などの入力・出力エイリアス属性が含まれていたとしても、**引数として渡した `Buffer` が実行によって破壊（donate）されることはなく、実行後も同じ `Buffer` をホストへ読み出したり次の実行に繰り返し渡したりできる**。

---

## `Buffer`（デバイスバッファとホストへの読み出し）

| メソッド | シグネチャ | 説明 |
| :--- | :--- | :--- |
| `dims` | `pub fn dims(&self) -> Result<Vec<i64>>` | デバイスバッファの形状（次元配列）を返す（スカラーは空の `Vec`）。 |
| `to_host` | `pub fn to_host<T: Element>(&self) -> Result<Vec<T>>` | デバイスバッファを行優先でホストの `Vec<T>` へ読み出す。要素型が `T::BUFFER_TYPE` と異なる場合や、動的形状の実転送サイズが `dims()` の形状から求めたサイズと異なる場合はエラーを返す。 |

> [!NOTE]
> TPU などのアクセラレータはデバイスメモリ上で独自のタイル配置（Tiled Layout）を用いることがある。`Buffer::to_host` は `PJRT_Buffer_ToHostBuffer` を呼ぶ際に `minor_to_major = [rank - 1, ..., 1, 0]` の行優先レイアウトを明示的に要求するため、ホスト側ではデバイス種別にかかわらず常に標準的な行優先配列として値を受け取れる。

---

## `Element`（転送可能な要素型トレイト）

`Client::buffer_from_host`、`Client::buffer_from_host_on_device`、`Buffer::to_host` で使用できるホスト側の型は、`pjrt::Element` トレイト（Sealed）を実装する以下の 10 型である。

| Rust 型 | 対応する PJRT バッファ型定数 | `stablehlo::ElementType` との対応 |
| :--- | :--- | :--- |
| `bool` | `PJRT_Buffer_Type_PRED` | `ElementType::Pred` |
| `i8` | `PJRT_Buffer_Type_S8` | `ElementType::S8` |
| `i16` | `PJRT_Buffer_Type_S16` | なし |
| `i32` | `PJRT_Buffer_Type_S32` | `ElementType::S32` |
| `i64` | `PJRT_Buffer_Type_S64` | `ElementType::S64` |
| `u8` | `PJRT_Buffer_Type_U8` | `ElementType::U8` |
| `u16` | `PJRT_Buffer_Type_U16` | なし |
| `u32` | `PJRT_Buffer_Type_U32` | `ElementType::U32` |
| `u64` | `PJRT_Buffer_Type_U64` | `ElementType::U64` |
| `f32` | `PJRT_Buffer_Type_F32` | `ElementType::F32` |

---

## `Error` と `Result`

`pjrt::Error` は `std::error::Error`、`Display`、`Debug`、`Clone`、`PartialEq`、`Eq` を実装する。
エラーメッセージ本文は `error.message(&self) -> &str`（または `to_string()`）で取得できる。
PJRT プラグイン側が返した `PJRT_Error` は、メッセージ文字列を抽出した直後に内部で自動的に `PJRT_Error_Destroy` によって解放される。
