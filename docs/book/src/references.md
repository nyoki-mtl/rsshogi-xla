# 参考資料

`rsshogi-xla` の設計および背景技術に関連するリポジトリ・仕様書・文献の一覧。

---

## 関連プロジェクト

- **[rsshogi](https://github.com/nyoki-mtl/rsshogi)**（マニュアル：<https://nyoki-mtl.github.io/rsshogi/>）
  `rsshogi-xla` のホスト側参照実装であり、共通の型（`Square`, `Piece`, `Move`, `Position`, `MoveLabel`, `RepetitionState`, `EnteringKingRule`）を提供する Rust 製将棋コアライブラリ。CPU 上でのビットボードアルゴリズムや棋譜・定跡仕様の詳細については `rsshogi` のドキュメントを参照。

---

## OpenXLA / StableHLO / PJRT

- **[StableHLO Specification](https://openxla.org/stablehlo/spec)**
  `rsshogi-xla` の `stablehlo` モジュールが出力する高水準テンソル演算セットの公式仕様書。`dot_general`, `gather`, `scatter`, `reduce` などのセマンティクスと型規則が定義されている。
- **[PJRT: Uniform Device API for OpenXLA](https://openxla.org/xla/pjrt)**
  OpenXLA が採用しているデバイスプラグイン C API（`pjrt_c_api.h`）のアーキテクチャ解説。
- **[openxla/xla (`pjrt_c_api.h`)](https://github.com/openxla/xla/blob/main/xla/pjrt/c/pjrt_c_api.h)**
  `rsshogi-xla` の `src/pjrt/sys.rs` を `scripts/generate_pjrt_bindings.sh`（`bindgen`）で生成する際の入力となる公式 PJRT C API ヘッダ。

---

## アクセラレータ上のボードゲーム実装・MCTS・方策表現

- **[PGX: Hardware-Accelerated Parallel Game Simulators for Reinforcement Learning (Koyamada et al., NeurIPS 2023)](https://github.com/sotetsuk/pgx)**
  将棋を含むボードゲーム環境を JAX（XLA）上のバッチテンソル演算として実装する先駆的なフレームワーク。手番正規化盤面や 2187 次元の行動ラベル空間、固定長テンソルによるバッチ実行の考え方において重要な先行事例である。
- **[Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (Silver et al., 2017 / AlphaZero)](https://arxiv.org/abs/1712.01815)**
  将棋の方策ネットワークにおける移動先マス × 移動方向・駒打ちクラスの出力表現の基礎となった論文。
- **[mctx: Monte Carlo Tree Search in JAX](https://github.com/google-deepmind/mctx)**
  デバイス上の環境ステップ関数とニューラルネットワーク推論を組み合わせて、アクセラレータ上でバッチ MCTS を実行するための設計リファレンス。

---

## 将棋のルール仕様・プロトコル

- **[コンピュータ将棋協会（CSA）対局ルール](http://www2.computer-shogi.org/protocol/)**
  千日手（同一局面 4 回）、連続王手の千日手、および入玉宣言法（27 点法・28 点 / 27 点閾値）の基準となる公式ルール。
- **[USI (Universal Shogi Interface) プロトコル](http://shogidokoro.starfree.jp/usi.html)**
  SFEN 文字列および指し手表記（`7g7f`, `P*5e` 等）の標準仕様。
