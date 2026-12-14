# 検証体系と実機プロファイリング

`rsshogi-xla` では、**「PJRT プラグインを使わない静的検査・単体テスト」「CPU PJRT プラグインでの実行と `rsshogi` とのパリティ照合」「実機 TPU でのコンパイル・実行」「実機 TPU でのプロファイリングと性能測定」** を明確に区別して検証している。

---

## 4 段階の検証分離

通常の品質チェックの入口はローカルの `make check` であり、GitHub Actions では mdBook のビルドと GitHub Pages への公開（`.github/workflows/docs.yml`）のみを実行する。

| 段階 | 実行コマンド / スクリプト | 検証対象 | PJRT プラグインの要否 |
| :---: | :--- | :--- | :---: |
| **1. 静的検査と単体テスト** | `make check` | 整形、Clippy、単体テスト、doc-test、rustdoc、`reference_position` の実行。 | 不要 |
| **2. CPU PJRT パリティ検証** | `RSSHOGI_XLA_PJRT_PLUGIN=... XLA_FLAGS=--xla_force_host_platform_device_count=2 make check-xla` | CPU PJRT でグラフを実行し、合法手、局面更新、千日手、入玉宣言、乱数対局、perft を参照実装と照合する。ポータブル実行と `pjrt_connection` も確認する。 | CPU PJRT（`libpjrt_cpu.so`） |
| **3. 実機 TPU 検証** | `scripts/colab/run_example.sh` | Colab TPU（`libtpu.so`）上でサンプルと検証バイナリを実行し、TPU コンパイラでのビルド・実行と CPU ダイジェストとの一致を確認。 | TPU PJRT（`libtpu.so`） |
| **4. 実機プロファイリング** | `scripts/colab/profile_example.sh` | サンプルが出力した StableHLO MLIR と入力 JSON を TPU 上の JAX プロファイラにかけ、演算ごとの実行時間と最適化後の HLO を分析。 | TPU PJRT + JAX |

---

## PJRT 統合テスト（`crates/rsshogi-xla/tests/`）

PJRT プラグインで実行する統合テストは `crates/rsshogi-xla/tests/` にあり、`make check-xla` で実行できる。

| テストファイル | テスト件数 | 検証内容 |
| :--- | :---: | :--- |
| `movegen.rs` | 6 件（うち PJRT 4 件） | 特殊局面（打ち歩詰め、玉で歩を取れる非打ち歩詰め、絶対ピン、両王手、合駒、二歩、行き所のない駒）、乱数対局の途中局面、および `count_legal_all` について、合法手ラベル集合・合法手数・`is_in_check` が `rsshogi` と完全一致することを検証。 |
| `position.rs` | 7 件 | 平手からの乱数対局、千日手が起きやすい対局、入玉宣言の局面（`Point27` および `None`）、連続王手・優等局面・劣等局面の指定手順、`repetition_state_with_distance` の深さ制限、および `native_legal_move_order` の生成順について、毎手の状態を `rsshogi` と照合。 |
| `playout.rs` | 2 件 | `random_playout` による乱数対局をデバイス上で実行し、全手の合法性と停止した局面の状態（合法手なし・千日手・入玉宣言・手数上限）をホスト側の `rsshogi` で再生して完全一致することを検証。 |
| `perft.rs` | 2 件 | `compact_legal_moves` と `Perft::run` をデバイス上で実行し、参照局面の葉の数が `rsshogi` の参照値と一致することを検証。 |
| `stablehlo_ops.rs` | 12 件 | 算術、比較、縮約、広い整数添字の `gather` / `scatter`、NaN を含む `sort` / `argmax`、ループ、行列積、高精度単項演算、ビット再解釈を検証。 |
| `pjrt.rs` | 4 件 | 転送、実行後のバッファ再利用、単一デバイスと複数デバイスでの実行、別クライアントや別デバイスの拒否、CPU での動的形状の拒否を検証。 |

---

## Colab TPU での実機実行・プロファイリング手順

WSL（Ubuntu 24.04）から `colab` CLI を用いて Google Colab の TPU セッションを操作するためのスクリプトが `scripts/colab/`（詳細は `scripts/README.md`）に用意されている。

### 1. セッションの開始・サンプル実行・停止

```bash
scripts/colab/session.sh start v6e1
scripts/colab/run_example.sh pjrt_connection
scripts/colab/run_example.sh random_playout 256 320 1 3
scripts/colab/session.sh stop
```

- `run_example.sh` は WSL 上でサンプルを `--release` ビルドしてリモート VM へ転送し、VM 上の `libtpu.so` を `RSSHOGI_XLA_PJRT_PLUGIN` に指定して実行する。
- 課金を止めるため、測定後は必ず `scripts/colab/session.sh stop` を実行する。

### 2. TPU 上での演算別プロファイルと最適化後 HLO の確認

```bash
scripts/colab/profile_example.sh random_playout 256 320 1 1
PROFILE_SHOW=fusion.3 scripts/colab/profile_example.sh random_playout 256 320 1 1
```

- `random_playout` は環境変数 `RSSHOGI_XLA_MLIR_OUT` が指定されると、コンパイル対象の StableHLO MLIR テキストと入力データ JSON（`<path>.inputs.json`）を書き出す。
- `profile_example.sh` はそれを受け取って VM 上の JAX プロファイラで実行し、演算ごとの所要時間を表示する。さらに `PROFILE_SHOW` に演算名を指定すると、TPU コンパイラが融合・最適化した後の HLO を表示できる。

---

## TPU v6e1 における乱数対局の測定結果（初期実証時の参考値）

初期実証（2026-10-10）において、Colab TPU v6e1（`libtpu 0.0.21.1`）と WSL2 の CPU プラグイン（`libpjrt_cpu.so`）上で、平手初期局面から手数上限 320 手・27 点法入玉宣言の乱数対局ループを実行した際の実測値は以下の通りである（コンパイルと初回実行を除いた平均。その後のルールグラフ最適化や `perft` の TPU v5e1 実測については [`board::perft`](../api/perft.md) を参照）。

### CPU と TPU の行動列ダイジェストの一致

乱数対局はシード・手数・バッチ番号・行動ラベル番号を `mix32`（MurmurHash3 最終化関数）で攪拌して一様選択するため、同じ引数であれば **CPU プラグインと実機 TPU v6e1 で全対局の全手・全終局状態が完全に一致する**。

### スループット特性

| 実行先 | バッチサイズ (`B`) | コンパイル時間 | 1 回の実行時間（全局終了まで） | 毎秒の手数 (`moves / sec`) | 毎秒の対局数 (`games / sec`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CPU PJRT** | `64` | 0.64 秒 | 2.15 秒 | 約 8,450 | 約 29.7 |
| **CPU PJRT** | `256` | 0.80 秒 | 7.42 秒 | 約 10,000 | 約 34.5 |
| **TPU v6e1** | `64` | 1.62 秒 | 0.057 秒 | 約 320,000 | 約 1,125 |
| **TPU v6e1** | `256` | 4.51 秒 | 0.231 秒 | 約 321,000 | 約 1,108 |
| **TPU v6e1** | `1,024` | 3.30 秒 | 1.003 秒 | 約 294,000 | 約 1,021 |
| **TPU v6e1** | `4,096` | 9.80 秒 | 4.245 秒 | 約 279,000 | 約 965 |

- TPU v6e1 上では、合法手生成（打ち歩詰め検査の 2 段目手生成を含む）・着手適用・千日手履歴走査・27 点法入玉宣言判定のすべてをデバイス内の `while` ループで完結させながら、**毎秒約 30 万手（毎秒約 1,000〜1,100 対局）** の速度で処理できる。
- なお、この数値は評価器（ニューラルネットワーク）や MCTS を含まないルール処理単体の乱数対局速度であり、探索や評価器を組み合わせた自己対局の性能は利用側のエンジン層で評価する。
