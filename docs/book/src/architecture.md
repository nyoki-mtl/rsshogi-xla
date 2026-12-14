# 全体アーキテクチャ

`rsshogi-xla` は、将棋のルールを表すテンソル計算グラフと、それを記述・実行するための StableHLO 構築層および PJRT 接続層を単一のコアクレート `rsshogi-xla`（Rust import 名 `rsshogi_xla`）にまとめた Cargo workspace である。

## ワークスペースとエコシステム構成

| リポジトリ / クレート | パス | 役割 |
|---|---|---|
| `rsshogi` | 外部依存（`1.7.7`） | ホスト側の盤面型（`Position`、`Square`、`Piece`、`HandPiece`、`Move`、`MoveLabel`、`RepetitionState`、`EnteringKingRule`）およびテスト照合用の CPU 参照実装。 |
| `rsshogi-xla` | `crates/rsshogi-xla/` | 将棋ルールのテンソル計算グラフ（`board`）、行動ラベル変換（`labels`）、StableHLO 構築層（`stablehlo`）、PJRT C API 接続層（`pjrt`）。 |
| 上位のエンジン層（利用側） | 外部クレート | `rsshogi-xla` の上に MCTS 探索、ニューラルネットワーク評価器、入力特徴量エンコーダ、自己対局ランナーを構築する層。 |

## クレート内のモジュール階層

`rsshogi_xla` クレートは、下位のグラフ構築・ランタイム層と、上位の将棋ドメイン層に明確に分かれている。
モジュール名とメソッド名は、対応する `rsshogi` の構成（`board::attack_tables`、`board::movegen`、`board::position`、`labels`）に揃えている。

```mermaid
flowchart TB
    ENGINE["上位のエンジン層（MCTS 探索 / 評価器 / 自己対局）"]
    subgraph XLA["rsshogi-xla クレート"]
        PLAYOUT["対局・検証層：board::playout / board::perft"]
        BOARD["将棋ルール層：board::position / board::movegen / board::attack_tables / labels"]
        BASE["グラフ構築・実行基盤層：stablehlo / pjrt"]
        PLAYOUT --> BOARD
        BOARD --> BASE
    end
    RS["rsshogi 1.7.7（ホスト側の型定義・SFEN 解析・CPU 参照実装）"]
    ENGINE --> XLA
    XLA --> RS
```

```text
crates/rsshogi-xla/src/
├── lib.rs                      クレートエントリポイント（board, labels, pjrt, stablehlo を公開）
├── board/                      正規化した局面のテンソル契約と、将棋ルールを扱う計算グラフ
│   ├── mod.rs                  モジュール定義と主要型の再エクスポート
│   ├── attack_tables.rs        利きフラグ、2 マス間マスク、方向クラス、逆引きレイの定数テーブル（AttackTables）
│   ├── movegen.rs              合法手マスク生成と王手・ピン・二歩・打ち歩詰め判定（LegalMoves, generate_legal_all）
│   ├── perft.rs                段のバッファを深さ優先で受け渡すデバイス上の perft（Perft, compact_legal_moves）
│   ├── playout.rs              合法手の一様サンプリングによるデバイス上乱数対局（Playout, random_playout）
│   └── position/               局面のバッチ状態、着手適用、盤面ハッシュ、千日手、入玉宣言
│       ├── mod.rs              PositionBatch（15 テンソル）、PositionGraph、盤面反転 flip
│       ├── normalized.rs       ホスト側の正規化局面 NormalizedPosition（rsshogi::Position との変換）
│       ├── hash.rs             混合関数による盤面・手番の 64-bit（U32 [2]）キー計算
│       ├── move_order.rs       rsshogi の generate_legal_all と同じ昇順を与える合法手整列キー
│       └── rules.rs            千日手・連続王手・優劣局面の履歴走査、深さ指定反復判定、27 点法入玉宣言判定
├── labels.rs                   MoveLabel（2187 次元）からホスト側 rsshogi::types::Move への逆変換
├── stablehlo.rs                StableHLO の MLIR generic テキストを生成する Builder と Tensor 演算定義
└── pjrt/                       OpenXLA PJRT C API の動的ロード接続層
    ├── mod.rs                  Plugin, Client, Executable, Buffer, Element トレイト、エラーとイベント管理
    └── sys.rs                  openxla/xla の pjrt_c_api.h から bindgen で生成した C ABI バインディング
```

- **グラフ構築・実行基盤層（`stablehlo`、`pjrt`）**：将棋ドメインの知識を持たない。`stablehlo` は静的形状の型検査と NumPy 互換ブロードキャストを行いながら MLIR の generic 形式テキストを生成し、`pjrt` は `libloading` で読み込んだ PJRT プラグイン（CPU / TPU）を介してコンパイルとデバイス実行を行う。
- **将棋ルール層（`board::attack_tables`、`board::movegen`、`board::position`、`labels`）**：`stablehlo::Builder` の上に将棋の定数テーブルを配置し、正規化局面テンソルに対する合法手生成、指し手適用、千日手・入玉宣言判定の計算グラフを組み立てる。またホスト側での初期局面作成や結果照合のために `NormalizedPosition` と `labels::move_from_label` を提供する。
- **対局・検証層（`board::playout`、`board::perft`）**：`PositionGraph` と `stablehlo::Builder::while_loop` を組み合わせ、デバイスから一度もホストへ戻らずに複数対局を終局条件まで進める乱数対局グラフを提供する。`board::perft` は合法手生成と着手を繰り返して葉の数を数え、段の件数だけをホストで受け渡す。

## 外部依存と Feature 構成

`rsshogi-xla` の実行時依存は最小限の 2 クレートのみで構成されており、C++ ツールチェーンや Python 環境をビルド時に要求しない。

| 依存クレート | バージョンと設定 | 用途 |
|---|---|---|
| `rsshogi` | `1.7.7`, `features = ["policy-labels"]` | ホスト側の `Position`、SFEN 解析、プリミティブ型（`Square`、`Piece`、`Color`、`HandPiece`、`MoveLabel`、`RepetitionState`、`EnteringKingRule`）の定義と、テストでの参照実行。 |
| `libloading` | `0.9.0` | 実行時における PJRT プラグイン共有ライブラリ（`.so`）の動的ロードと `GetPjrtApi` シンボルの解決。 |

## 責務境界と設計原則

`rsshogi-xla` は `rsshogi` と同じ責務分割を XLA デバイス向けにそのまま引き継いでおり、以下の 5 つの設計原則に従っている。

1. **探索アルゴリズム、評価器、終局規則を本体に含めない**：MCTS の探索木、ニューラルネットワークの重みと推論、評価器入力用の直近局面フレーム履歴、および「最大手数引き分け・千日手・入玉宣言・詰みのどれをどの優先順で勝敗とするか」という対局規則は、上位のエンジン層が持つ。`PositionBatch` は `rsshogi::board::Position` と同じく、合法手マスク（`legal_mask`）、王手状態（`is_in_check`）、千日手状態（`repetition_state`）、入玉宣言可否（`can_declare_win`）を事実として返すだけに徹する。
2. **ルールの処理をすべてデバイス上のグラフ内で完結させる**：探索中や自己対局中にホスト CPU の `rsshogi` をコールバック呼び出しする構成は採らない。打ち歩詰め、絶対ピン、連続王手の千日手、優等/劣等局面、27 点法入玉宣言に至るまで、すべての将棋規則を純粋な StableHLO テンソル演算として表現する。
3. **固定上限の静的形状テンソルを契約とする**：XLA コンパイラがメモリ配置と融合ループを静的に最適化できるよう、バッチサイズ `B` と千日手履歴の容量 `H`（`history_capacity`）はグラフ構築時に確定させる。容量超過を暗黙に切り捨てることはせず、`ply` が `H - 1` を超える前に対局を終了することを呼び出し側との明示的な契約とする。
4. **`rsshogi` の公開 raw 値と判別値をデバイス上でもそのまま使う**：盤上の駒コード（`Piece` の raw 値 `0..=30`）、マス番号（`Square` の File-major 値 `0..=80`）、持ち駒の並び（`HandPiece` の `0..=6`）、行動ラベル（`MoveLabel` の `0..=2186`）、手番（`Color` の `0..=1`）、千日手状態（`RepetitionState` の判別値 `0..=5`）はすべて `rsshogi` の定義と一致させ、独自の符号化を持ち込まない。
5. **汎用 ML フレームワークへ拡張しない**：`stablehlo` と `pjrt` は、将棋ルールグラフおよび上位の探索・評価器グラフが必要とする演算と、単一デバイス固定または複数デバイス向けのポータブル実行に限定し、不要な抽象化層を作らずシンプルに保つ。

各モジュールの API 仕様は [Rust API リファレンス](api/index.md) を、テンソルレイアウトの厳密な定義は [テンソル契約とデータ仕様](reference/normalized-position.md) を、内部のテンソル演算アルゴリズムは [内部設計とアルゴリズム](internals/index.md) を参照。
