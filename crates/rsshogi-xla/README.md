# rsshogi-xla

将棋のルールを Rust で組み立てた StableHLO の計算グラフとして持ち、OpenXLA のデバイス上でバッチ実行するライブラリ。
`rsshogi` の局面処理に対応するものを、ホストへの callback なしにテンソル演算として提供する。

## モジュール構成

- **board**：手番側から見た正規化局面と `MoveLabel` の契約、利きテーブル（`attack_tables`）、合法手マスクと合法手数（`movegen`）、局面のバッチと着手、千日手の状態、入玉宣言、rsshogi 互換の合法手整列キー（`position`）、乱数対局（`playout`）、perft（`perft`）。
- **labels**：行動ラベル（`rsshogi::labels::policy::MoveLabel`）と `rsshogi::types::Move` の変換。
- **pjrt**：OpenXLA の PJRT C API を呼び出す接続層。StableHLO の MLIR テキストを、実行時に読み込んだ PJRT プラグイン（CPU プラグインや `libtpu`）でコンパイルし、単一デバイス固定実行および複数デバイス向けのポータブル実行を行う。クライアント、実行可能体、バッファはスレッド安全（`Send + Sync`）に共有できる。
- **stablehlo**：StableHLO の MLIR generic テキストを組み立てる構築層。要素演算、ブロードキャスト、`reduce`、`dot_general`（精度指定含む）、`gather`、`scatter`、`sort`、`while` をテンソル演算として記述できる。

局面は `rsshogi` の `Position` と同じく、合法手、王手、千日手の状態、宣言勝ちの可否を返すが、終局を決めない。
終局の規則、探索、評価器は利用側が持つ。

## 最小例

```rust
use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::{NormalizedPosition, PositionGraph};
use rsshogi_xla::stablehlo::{Builder, ElementType};

let batch = 2;
let builder = Builder::new("quickstart");
let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
let side = builder.parameter(ElementType::S32, &[batch]);
let game_ply = builder.parameter(ElementType::S32, &[batch]);

let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, 16);
let state = graph.from_normalized(&board, &hand, &side, &game_ply);
let mlir = builder.build(&[state.legal_mask, state.is_in_check]);

let start = Position::from_sfen(STARTPOS_SFEN).unwrap();
let norm = NormalizedPosition::from_position(&start);
assert_eq!(norm.game_ply, 1);
assert!(mlir.contains("module @quickstart"));
```

## サンプルとドキュメント

開発用 example は、参照局面の表示（`reference_position`）、PJRT の接続確認（`pjrt_connection`）、乱数対局（`random_playout`）、perft（`perft`）と、通常の `rsshogi` で同じ処理を測る `reference_playout` と `reference_perft` を含む。
PJRT プラグインを使う example とテストは環境変数 `RSSHOGI_XLA_PJRT_PLUGIN` でプラグインの共有ライブラリを指定する。

詳しい導入手順、テンソル契約仕様、内部アルゴリズムは [rsshogi-xla マニュアル（mdBook）](https://nyoki-mtl.github.io/rsshogi-xla/) を参照する。
