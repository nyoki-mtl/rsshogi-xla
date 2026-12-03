# rsshogi-xla crate

将棋のルールを Rust で組み立てた StableHLO のグラフとして持ち、OpenXLA のデバイス上で実行するライブラリ。
rsshogi の局面処理に対応するものを、バッチのテンソル演算として提供する。

- board：手番側から見た正規化局面と MoveLabel の契約、利きテーブル（attack_tables）、
  合法手マスク（movegen）、局面のバッチと着手、千日手の状態、入玉宣言（position）、乱数対局（playout）、perft（perft）。
- labels：行動ラベルと rsshogi の指し手の変換。
- pjrt：OpenXLA の PJRT C API を呼び出す接続層。StableHLO の MLIR テキストを、実行時に読み込んだ
  PJRT プラグイン（CPU プラグインや libtpu）でコンパイルし、単一デバイスで実行する。
- stablehlo：StableHLO の MLIR テキストを組み立てる構築層。演算子、ブロードキャスト、reduce、
  dot_general、gather、scatter、while をテンソルの演算として書ける。

局面は rsshogi の Position と同じく、合法手、王手、千日手の状態、宣言勝ちの可否を返すが、終局を決めない。
終局の規則、探索、評価器は利用側が持つ。

開発用 example は、参照局面の表示（reference_position）、PJRT の接続確認（pjrt_connection）、
乱数対局（random_playout）、perft（perft）と、通常の rsshogi で同じ処理を測る reference_playout と reference_perft を含む。
PJRT プラグインを使う example とテストは RSSHOGI_XLA_PJRT_PLUGIN でプラグインを指定する。
