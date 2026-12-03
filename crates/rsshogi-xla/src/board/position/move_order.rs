//! rsshogi の合法手生成順を、合法な行動ラベルから求める。

use rsshogi::labels::policy::MoveLabelClass;
use rsshogi::types::{Color, PieceType};

use crate::stablehlo::{ElementType, Tensor};

use super::{DIRECTION_CLASS_COUNT, N, PositionBatch, PositionGraph};

const PIECE_ORDER: [PieceType; 14] = [
    PieceType::PAWN,
    PieceType::LANCE,
    PieceType::KNIGHT,
    PieceType::SILVER,
    PieceType::BISHOP,
    PieceType::ROOK,
    PieceType::GOLD,
    PieceType::KING,
    PieceType::PRO_PAWN,
    PieceType::PRO_LANCE,
    PieceType::PRO_KNIGHT,
    PieceType::PRO_SILVER,
    PieceType::HORSE,
    PieceType::DRAGON,
];
const PIECE_RANKS: [i32; 15] = {
    let mut ranks = [0; 15];
    let mut i = 0;
    while i < PIECE_ORDER.len() {
        ranks[PIECE_ORDER[i].raw() as usize] = i as i32;
        i += 1;
    }
    ranks
};
// ラベルの順は歩香桂銀角飛金、生成の順は歩香桂銀金角飛。
const DROP_RANKS: [i32; 7] = [0, 1, 2, 3, 5, 6, 4];

impl PositionGraph {
    /// 合法手ラベル `S32 [B, K]` から rsshogi の `generate_legal_all` と
    /// 同じ昇順になる整列キーを返す。負のパディングには `i32::MAX` を返す。
    ///
    /// 駒種、反転前の移動元と移動先、成りの順に並べ、駒打ちは盤上の手の後に並べる。
    pub fn native_legal_move_order(&self, position: &PositionBatch, labels: &Tensor) -> Tensor {
        let builder = position.board.builder();
        let (batch, width) = (labels.dims()[0], labels.dims()[1]);
        let squares = N as i32;
        let directions = DIRECTION_CLASS_COUNT as i32;
        let label = labels.max(0);
        let class = &label / squares;
        let to = &label % squares;
        let drop = class.ge(MoveLabelClass::DropPawn as i32);
        let direction = &class % directions;

        // 合法な盤上の手では、移動先から逆にたどって最初に見える駒が移動元。
        let candidates = self.tables.source_rays.take(&(direction * squares + &to), 0);
        let ray = candidates.dims()[2];
        let pieces = position.board.take_along_last(&candidates.reshape(&[batch, width * ray]));
        let occupied = candidates.lt(squares) & pieces.reshape(&[batch, width, ray]).ne(0);
        let first = occupied.convert(ElementType::S32).argmax(2).reshape(&[batch, width, 1]);
        let from = candidates.take_along_last(&first).reshape(&[batch, width]);
        let piece = position.board.take_along_last(&from);
        let kind = builder.constant(&PIECE_RANKS, &[15]).take(&piece, 0);
        let white = position.side_to_move.eq(i32::from(Color::WHITE.raw())).reshape(&[batch, 1]);
        let absolute = |square: &Tensor| white.select(-square + (squares - 1), square);
        let to = absolute(&to);
        let from = absolute(&from);
        let without_promotion = class.lt(directions).convert(ElementType::S32);
        let board_key = ((kind * squares + from) * squares + &to) * 2 + without_promotion;
        let drop_kind =
            builder.constant(&DROP_RANKS, &[7]).take(&(class - MoveLabelClass::DropPawn as i32), 0);
        let drop_key =
            (drop_kind * squares + to) + (PIECE_ORDER.len() as i32 * squares * squares * 2);
        labels.ge(0).select(drop.select(drop_key, board_key), i32::MAX)
    }
}
