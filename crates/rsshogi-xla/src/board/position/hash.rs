//! 千日手の判定に使う盤面と手番のキー。
//!
//! キーは持ち駒を含まない。持ち駒は履歴に別に持ち、等しいか優劣があるかを比べる。
//! 値は rsshogi の Zobrist キーとは異なり、デバイス上の比較だけに使う。
//!
//! マスと駒コードの組ごとの 2 系列の値を整数の混合関数で作り、全マスで XOR する。
//! TPU で遅い表の gather を避けるため、表を引かずに求める。
//! 異なる盤面のキーが一致する確率は、疑似乱数の表を使う Zobrist キーと同じく約 2^-64 になる。

use rsshogi::types::Piece;

use crate::board::playout::mix32;
use crate::stablehlo::{ElementType, ReduceOp, Tensor};

use super::{N, PositionGraph};

/// 2 系列のキーを作るときに、マスと駒コードの番号へ XOR する値。
const LANE_SEEDS: [u32; 2] = [0x5851_f42d, 0xd1b5_4a32];
/// 後手番の局面のキーへ XOR する値。
const SIDE_KEY: [u32; 2] = [0x9e37_79b9, 0x7f4a_7c15];

impl PositionGraph {
    /// 正規化盤面と手番のキーを `U32 [B, 2]` で返す。
    ///
    /// 列 0 を 64 bit のキーの下位 32 bit、列 1 を上位 32 bit として履歴に書く。
    pub(super) fn board_key(&self, board: &Tensor, side_to_move: &Tensor) -> Tensor {
        let batch = board.dims()[0];
        let square = self.builder.iota(ElementType::S32, &[1, N], 1);
        let index = (square * Piece::COUNT as i32 + board)
            .convert(ElementType::U32)
            .reshape(&[batch, N, 1]);
        let seeds = self.builder.constant(&LANE_SEEDS, &[1, 1, 2]);
        let squares = mix32(&(index ^ seeds)).reduce(&[1], ReduceOp::Xor);
        let side = self.builder.constant(&SIDE_KEY, &[1, 2]);
        squares ^ side_to_move.eq(1).reshape(&[batch, 1]).select(side, 0)
    }
}
