# 目次

- [イントロダクション](introduction.md)
- [全体アーキテクチャ](architecture.md)

---

# はじめに

- [セットアップとプラグイン準備](getting-started/installation.md)
- [クイックスタート](getting-started/quickstart.md)
- [実践レシピ集](getting-started/examples.md)

---

# Rust API リファレンス

- [クレート概要](api/index.md)
  - [局面グラフとバッチ状態（board::position）](api/position.md)
  - [合法手生成と定数テーブル（board::movegen / attack_tables）](api/movegen.md)
  - [乱数対局（board::playout）](api/playout.md)
  - [perft（board::perft）](api/perft.md)
  - [行動ラベル変換（labels）](api/labels.md)
  - [StableHLO 構築層（stablehlo）](api/stablehlo.md)
  - [PJRT 接続層（pjrt）](api/pjrt.md)

---

# テンソル契約とデータ仕様

- [正規化局面と座標系](reference/normalized-position.md)
- [行動ラベル（MoveLabel）仕様](reference/move-labels.md)
- [PositionBatch と履歴テンソル契約](reference/position-batch.md)
- [千日手・連続王手・入玉宣言の仕様](reference/rules.md)
- [rsshogi（CPU）との API・型対応表](reference/compat.md)
- [FAQ](reference/faq.md)

---

# 内部設計とアルゴリズム

- [内部設計の全体像](internals/index.md)
- [定数テーブルと幾何表現（AttackTables）](internals/attack-tables.md)
- [テンソル演算による合法手生成](internals/movegen.md)
- [着手適用と盤面反転のアルゴリズム](internals/position-update.md)
- [盤面ハッシュと千日手・入玉宣言判定](internals/repetition-and-declaration.md)
- [StableHLO コード生成と PJRT ランタイム](internals/stablehlo-and-pjrt.md)
- [検証体系と実機プロファイリング](internals/verification.md)
- [参考資料](references.md)
