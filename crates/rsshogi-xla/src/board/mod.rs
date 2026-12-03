//! 正規化した局面のテンソル契約と、局面を扱うグラフ。
//!
//! # 正規化した局面
//!
//! デバイス上の局面は、手番側から見た向きに正規化する。
//! 後手番では盤を 180 度回転し、駒の色を入れ替える。
//!
//! - board：`S32 [B, 81]`。マスは rsshogi の Square と同じ file * 9 + rank で、file 0 が 1 筋、rank 0 が一段目。
//!   値は rsshogi の Piece の raw 値で、手番側の駒を先手の駒、相手の駒を後手の駒として表す。
//!   0 が空き、1 から 14 が手番側の駒、17 から 30 が相手の駒（`Piece::COLOR_BIT` + 駒種）。
//! - hand：`S32 [B, 2, 7]`。[手番側, 相手] の持ち駒数を rsshogi の HandPiece の順（歩、香、桂、銀、角、飛、金）に持つ。
//!
//! ホストの rsshogi の局面との変換は [`NormalizedPosition`] が担当する。
//!
//! # 行動
//!
//! 行動は rsshogi の MoveLabel の raw 値を `S32` で持ち、手番側から見た移動先と方向で手を表す。
//! クラスは MoveLabelClass で、0 から 9 は成らない盤上の移動、10 から 19 は成る移動、20 から 26 は駒打ち。
//! 行動から rsshogi の指し手への変換は [`crate::labels`] が担当する。
//!
//! # 構成
//!
//! - [`attack_tables`]：駒の利き、2 マスの間、移動方向の定数テーブル。
//! - [`movegen`]：合法手マスクと合法手の数の生成。
//! - [`position`]：局面のバッチ、着手、千日手の状態、入玉宣言。
//! - [`playout`]：合法手から一様に選ぶ乱数対局。
//! - [`perft`]：指定した深さで到達する葉の数。

pub mod attack_tables;
pub mod movegen;
pub mod perft;
pub mod playout;
pub mod position;

pub use attack_tables::AttackTables;
pub use movegen::{LegalMoves, count_legal_all, generate_legal_all};
pub use position::{NormalizedPosition, PositionBatch, PositionGraph, flip};
