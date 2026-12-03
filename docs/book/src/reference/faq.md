# よくある質問（FAQ）

`rsshogi-xla` を利用・統合する際によくある疑問と設計上の理由をまとめる。

---

## 環境構築・PJRT プラグイン

### Q. PJRT プラグイン（`.so`）はどう指定するのか？

環境変数 `RSSHOGI_XLA_PJRT_PLUGIN` に共有ライブラリのパスを設定するか、プログラムから `rsshogi_xla::pjrt::Plugin::load(path)` にパスを渡す。

- **CPU プラグイン**：Linux / WSL Ubuntu 24.04 環境で `libpjrt_cpu.so` を指定して `make check-xla` を実行できる。
- **TPU プラグイン**：Cloud TPU VM や Google Colab TPU ランタイムに標準配置されている `libtpu.so` をそのまま指定できる。

具体的な手順は [セットアップとプラグイン準備](../getting-started/installation.md) を参照。

### Q. PJRT プラグインがない環境でもビルドやテストはできるか？

可能である。`rsshogi-xla` はビルド時に XLA や LLVM の C++ ライブラリをリンクしない。`make check` で実行されるフォーマット検査、Clippy、単体テスト（定数テーブル、正規化変換、StableHLO MLIR 生成）、doc-test、rustdoc、および `reference_position` サンプルはすべて PJRT プラグインなしで動作する。

---

## テンソル契約とバッチ操作

### Q. `history_capacity`（`H`）はいくつに設定すべきか？

1 局で指し得る最大手数 `steps` に初期局面分の `1` を足した **`H = steps + 1` 以上** に設定する。

たとえば最大 320 手まで進める乱数対局や自己対局では `H = 321` とする。`PositionBatch::ply` が `H - 1` を超えると履歴配列の範囲外となって記録されず、以降の千日手判定の正確性が失われるため、必ず `ply` が `H - 1` を超える前に対局を終えること。

### Q. なぜ `PositionGraph::apply_move` の後に `PositionBatch::select` が必要なのか？

バッチ内の `B` 対局を並列に進めると、一部の対局スロットが先に終局条件（合法手なし・千日手成立・入玉宣言可能）に達する。しかし XLA のバッチ演算は全 `B` スロットに対して一括で `apply_move` を実行するため、そのままにすると **すでに終わったスロットに非合法な手が適用されたり、`ply` が進み続けて履歴を壊したりしてしまう**。

`PositionBatch::select(&stopped, &current_batch, &next_batch)` で停止済みスロットの状態をそのまま保持し、進行中のスロットだけを更新することで、バッチ全体の対局が終わるまで各スロットの最終局面・手数・千日手状態を正確に維持できる。

### Q. なぜ `PositionBatch` は「勝敗結果（先手勝ち・後手勝ち）」や「終局理由」を持たないのか？

`rsshogi::board::Position` と同じく、局面オブジェクトの責務を「合法手、王手、千日手状態、入玉宣言可否という客観的な事実を返すこと」に限定し、**対局をいつ・どの優先順位で終局とし、どう勝敗をつけるかという対局規則は利用側のエンジン層が持つ** 設計としているためである。

- **手数上限（Max moves）と入玉宣言・千日手が同じ手で同時に成立したときの優先順位**：利用するエンジンや対局の規約によって決まる。
- **優等局面（`Superior`）/ 劣等局面（`Inferior`）の扱い**：MCTS の探索木内部では即座に勝敗として扱う一方、実戦の手順進行では終局としない場合がある。

このように責務を分離することで、`PositionGraph` の千日手履歴容量 `H` も手数上限と独立に指定できるようになっている。

---

## 精度と互換性

### Q. グラフ内部で `Bf16`（bfloat16）を使っている箇所があるが、丸め誤差で合法手が変わることはないか？

ない。`ElementType::Bf16` の `dot_general` を使用しているのは、2 マス間の遮り駒数カウント（`blockers`、最大でも 7 枚）、駒コードやマスの one-hot による到達表・経路表・位置関係の表の行の取り出し、および移動元・移動先の重みから 10 方向クラスへの集約（`by_direction`）である。入力はいずれも `0`、`1`、`2`、`16`、`17` のような小さな整数で、積和は最大でも `136`（8 マス × `17`）に収まる。

`bf16` は仮数部 7 bit（暗黙の 1 bit を含めて 8 bit 精度）を持ち、`0` から `256` までのすべての整数を **丸め誤差ゼロで厳密に表現できる**。さらに `dot_general` の出力アキュムレータ型には `ElementType::F32` を指定し、直ちに整数変換（`.convert(S32)`）や閾値比較（`.gt(0.0f32)`）へ戻すため、TPU の行列演算器（MXU）の速度を活かしつつ、CPU の `rsshogi` と 1 bit の違いもなく同一の合法手マスクを生成する。

### Q. デバイスが出力した `MoveLabel` から `rsshogi::types::Move` に戻すにはどうすればよいか？

ホスト側の現局面 `position: &rsshogi::board::Position` と合わせて、[`rsshogi_xla::labels::move_from_label(position, label)`](../api/labels.md) を呼び出す。`position` の合法手の中から同じ `MoveLabel` に写像される唯一の `Move` が `Some(mv)` として返される。
