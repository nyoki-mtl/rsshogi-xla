# セットアップとプラグイン準備

`rsshogi-xla` は、グラフ構築層（`stablehlo`）とホスト側の局面変換（`NormalizedPosition`、`labels`）だけであれば、ネイティブの XLA ライブラリがインストールされていない環境（Windows、macOS、Linux）でもそのままコンパイルおよび単体テストを実行できる。
生成した StableHLO グラフを実際にコンパイルしてデバイス上で実行する際には、実行時に OpenXLA の **PJRT プラグイン共有ライブラリ**（CPU 用の `libpjrt_cpu.so` や TPU 用の `libtpu.so` など）を指定する。

---

## 1. Rust ツールチェーンとクレートの導入

Rust 1.95 以降（Edition 2024）が必要である。
リポジトリには `rust-toolchain.toml` が同梱されており、`rustup` 環境では自動的に `1.95.0`（`rustfmt`、`clippy` 含む）が選択される。

### crates.io から導入する

利用側の `Cargo.toml` に `rsshogi-xla` とホスト側型定義用の `rsshogi`（`1.7.7`、`policy-labels` feature 有効）を追加する。
既存のプロジェクトで `rsshogi` を別の版に固定している場合は、固定版を `1.7.7` に揃えてロックファイルも更新する。

```toml
[dependencies]
rsshogi = { version = "1.7.7", features = ["policy-labels"] }
rsshogi-xla = "0.1.0"
```

公開 API の rustdoc は [docs.rs/rsshogi-xla](https://docs.rs/rsshogi-xla)、パッケージ情報は [crates.io/crates/rsshogi-xla](https://crates.io/crates/rsshogi-xla) から確認できる。

### ソースから導入する

開発中の変更やリポジトリ同梱の example を直接使う場合は、Git リポジトリまたはローカルパスから参照する。

```toml
[dependencies]
rsshogi = { version = "1.7.7", features = ["policy-labels"] }
rsshogi-xla = { git = "https://github.com/nyoki-mtl/rsshogi-xla" }
```

ローカルのチェックアウトを参照する場合は `path = "../rsshogi-xla/crates/rsshogi-xla"` を指定する。

### PJRT プラグイン不要の基本チェック

クローン直後の動作確認や、グラフ構築ロジック、定数テーブル、正規化変換の検証は PJRT プラグインなしで実行できる。
通常のテストと品質検査の入口はローカルの `make check` であり、GitHub Actions では mdBook のビルドと GitHub Pages への公開（`.github/workflows/docs.yml`）のみを実行する。

```console
make check
```

`make check` は以下の項目を順番に実行する（追跡中のファイルを書き換えない）。

1. `cargo fmt --all -- --check`：Rust コードのフォーマット検査。
2. `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings`：静的解析。
3. `cargo test --workspace --all-targets --all-features --locked`：単体テスト（定数テーブル、正規化変換、MLIR テキスト出力、領域スコープ検査など）。
4. `cargo test --workspace --doc --all-features --locked`：doc-test の実行。
5. `cargo doc --workspace --no-deps --all-features --locked`：rustdoc のビルド検査。
6. `cargo run --locked -p rsshogi-xla --example reference_position`：CPU 参照実装（`rsshogi`）による初期局面の合法手出力。

---

## 2. PJRT プラグインの準備

グラフのコンパイルとデバイス実行を行うには、OpenXLA の PJRT C API（`GetPjrtApi` シンボル）を公開する共有ライブラリを用意し、環境変数 `RSSHOGI_XLA_PJRT_PLUGIN` またはプログラム引数でパスを渡す。

| 実行ターゲット | 共有ライブラリ例 | 主な用途 |
| :--- | :--- | :--- |
| **XLA CPU プラグイン** | `libpjrt_cpu.so`（Linux / WSL2 x86_64） | ローカル開発環境における計算グラフのコンパイル検証、および `rsshogi` 参照実装との全手パリティ照合（`make check-xla`）。 |
| **Cloud TPU プラグイン** | `libtpu.so`（Cloud TPU VM / Colab TPU） | TPU v5e / v6e 等の実機デバイス上での高速バッチ実行とプロファイリング。 |

### CPU プラグイン（Linux / WSL2 Ubuntu 24.04）

Linux または Windows Subsystem for Linux（WSL2 の Ubuntu 24.04）上に `libpjrt_cpu.so` を配置し、`RSSHOGI_XLA_PJRT_PLUGIN` に絶対パスを設定する。
複数デバイス向けのポータブル実行テストを含めて `make check-xla` を通すには、`XLA_FLAGS` で仮想デバイス数を 2 以上に指定する。

```console
export RSSHOGI_XLA_PJRT_PLUGIN=/path/to/libpjrt_cpu.so
export XLA_FLAGS=--xla_force_host_platform_device_count=2
make check-xla
```

`make check-xla` は `--ignored` が付与された全デバイス統合テスト（合法手生成、局面更新、千日手・連続王手・優劣局面、入玉宣言、乱数対局、perft、StableHLO 各演算、PJRT バッファ非消費および複数デバイスポータブル実行）と `pjrt_connection` サンプルをリリースビルドで実行する。

### Cloud TPU / Colab TPU（`libtpu.so`）

Cloud TPU VM や Google Colab の TPU ランタイムには、Python 環境内に `libtpu.so` が標準で含まれている。
そのパスを `RSSHOGI_XLA_PJRT_PLUGIN` に指定することで、Python を介さず Rust バイナリから直接 TPU を駆動できる。

> [!NOTE]
> PJRT C API 0.116 のヘッダからバインディングを生成している。ロード時には API のメジャーバージョン、構造体の `struct_size`、必須の関数を確認する。PJRT API 0.114 の CPU プラグインなど、バインディングより古いプラグインでも、これらの条件を満たせば使える。導入するプラグインで下の接続確認を実行する。

WSL から Colab TPU セッションを確保してサンプルを実行・プロファイルする自動化スクリプトについては、[検証体系と実機プロファイリング](../internals/verification.md) およびリポジトリの `scripts/README.md` を参照。

---

## 3. 接続確認プログラムの実行

プラグインが正しく読み込まれ、基本的な StableHLO 演算（要素演算、`while` ループ、`dynamic_update_slice`、`gather`、`scatter`、`reduce`）がデバイス上で期待通りに動作するかは、`pjrt_connection` サンプルで確認できる。

```console
cargo run --locked --release -p rsshogi-xla --example pjrt_connection -- /path/to/libpjrt_cpu.so
```

正常に完了すると、プラグインの API バージョン、プラットフォーム名、デバイス種別、コンパイル時間、実行時間、および 6 項目の演算照合結果（すべて `PASS`）が出力される。

```text
plugin: /path/to/libpjrt_cpu.so
pjrt_api_version: plugin 0.114, header 0.116
platform_name: cpu
platform_version: cpu
device_kinds: ["cpu", "cpu", "cpu", "cpu"]
compile_seconds: 0.038
num_outputs: 6
...
result: PASS
```

## 次のステップ

- [クイックスタート](quickstart.md)：初期局面の正規化、合法手マスク生成、指し手の適用、乱数対局までの基本フロー。
- [実践レシピ集](examples.md)：バッチ対局での終局マスク処理、`while_loop` の構築、探索木の深さ指定反復判定のコード例。
