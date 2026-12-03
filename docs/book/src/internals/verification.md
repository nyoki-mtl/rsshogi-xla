# 検証体系と実機プロファイリング

`rsshogi-xla` では、**「PJRT プラグインを使わない静的検査・単体テスト」「CPU PJRT プラグインでの実行と `rsshogi` とのパリティ照合」「実機 TPU でのコンパイル・実行」「実機 TPU でのプロファイリングと性能測定」** を明確に区別して検証している。

---

## 4 段階の検証分離

| 段階 | 実行コマンド / スクリプト | 検証対象 | PJRT プラグインの要否 |
| :---: | :--- | :--- | :---: |
| **1. 静的検査・単体テスト** | `make check` | `cargo fmt`、`cargo clippy`、`cargo test`（単体テスト 16 件・doc-test）、`cargo doc`、および CPU 参照実装 `reference_position` の実行。 | 不要 |
| **2. CPU PJRT パリティ検証** | `RSSHOGI_XLA_PJRT_PLUGIN=... make check-xla` | CPU PJRT プラグイン（`libpjrt_cpu.so`）上で計算グラフをコンパイル・実行し、ホスト側の `rsshogi` と合法手・局面更新・千日手・入玉宣言・乱数対局が完全一致するかを照合（統合テスト 16 件 + `pjrt_connection`）。 | CPU PJRT（`libpjrt_cpu.so`） |
| **3. 実機 TPU 検証** | `scripts/colab/run_example.sh` | Colab TPU（`libtpu.so`）上でサンプルと検証バイナリを実行し、TPU コンパイラでのビルド・実行と CPU ダイジェストとの一致を確認。 | TPU PJRT（`libtpu.so`） |
| **4. 実機プロファイリング** | `scripts/colab/profile_example.sh` | サンプルが出力した StableHLO MLIR と入力 JSON を TPU 上の JAX プロファイラにかけ、演算ごとの実行時間と最適化後の HLO を分析。 | TPU PJRT + JAX |

---

## PJRT 統合テスト（`crates/rsshogi-xla/tests/`）

`crates/rsshogi-xla/tests/` には、`make check-xla` で実行されるデバイス統合テスト群が配置されている。

| テストファイル | テスト件数 | 検証内容 |
| :--- | :---: | :--- |
| `movegen.rs` | 2 件 | 特殊局面（打ち歩詰め 2 例、玉で歩を取れる非打ち歩詰め、絶対ピン、両王手、合駒、二歩、行き所のない駒）および乱数対局 64 局の途中局面すべてにおいて、`generate_legal_all` の合法手ラベル集合と `is_in_check` が `rsshogi` と完全一致することを検証。 |
| `position.rs` | 5 件 | 平手からの乱数対局、千日手が起きやすい対局、入玉宣言の局面（`Point27` および `None`）、連続王手・優等局面・劣等局面の指定手順、および `repetition_state_with_distance` の深さ制限について、毎手の盤面・持ち駒・手番・合法手・王手・千日手状態・入玉宣言可否を `rsshogi` と照合。 |
| `playout.rs` | 1 件 | `random_playout` による 64 局の乱数対局をデバイス上で実行し、全手の合法性と停止した局面の状態（合法手なし・千日手・入玉宣言・手数上限）をホスト側の `rsshogi` で再生して完全一致することを検証。 |
| `stablehlo_ops.rs` | 7 件 | `stablehlo` 構築層の算術・比較・縮約・スライス・`gather` / `scatter`・`sort_by_key`・`while_loop` / `fori_loop`・`bf16` 行列積・`bitcast_convert` のデバイス実行結果を検証。 |
| `pjrt.rs` | 1 件 | PJRT のバッファ転送、実行後の入力バッファ非消費（non-donatable 再利用）などを検証。 |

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

## TPU v6e1 における乱数対局の測定結果

Colab TPU v6e1（`libtpu 0.0.21.1`）と WSL の CPU プラグイン（`libpjrt_cpu.so`）において、平手初期局面から手数上限 320 手・27 点法入玉宣言で乱数対局ループを実行した際の実測値は以下の通りである（コンパイルと初回実行を除いた平均）。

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
