//! rsshogi の局面と正規化した局面の変換。

use rsshogi::board::Position;
use rsshogi::types::{Color, HandPiece, Piece, Square};

/// ホストで持つ正規化した局面。
///
/// 値の形式は [`crate::board`] の正規化した局面と同じで、デバイスへ渡す入力や、
/// デバイスから読み出した局面と rsshogi の局面の比較に使う。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedPosition {
    /// 手番側から見た盤面。
    pub board: [i32; Square::COUNT],
    /// [手番側, 相手] の持ち駒数。
    pub hand: [[i32; HandPiece::COUNT]; 2],
    /// 手番。
    pub side_to_move: Color,
    /// 手数。
    pub game_ply: i32,
}

impl NormalizedPosition {
    /// rsshogi の局面を手番側から見た向きに正規化する。
    pub fn from_position(position: &Position) -> Self {
        let side_to_move = position.turn();
        let white = side_to_move == Color::WHITE;
        let mut board = [0i32; Square::COUNT];
        for (index, value) in board.iter_mut().enumerate() {
            let source = if white { Square::COUNT - 1 - index } else { index };
            let piece = i32::from(position.piece_on(Square::from_index(source)).raw());
            *value = if piece == 0 || !white { piece } else { piece ^ i32::from(Piece::COLOR_BIT) };
        }
        let hands = position.hands_array();
        let count = |color: Color| {
            let hand = hands[color.to_index()];
            HandPiece::iter()
                .map(|piece| hand.count(piece) as i32)
                .collect::<Vec<_>>()
                .try_into()
                .expect("hand has seven piece kinds")
        };
        Self {
            board,
            hand: [count(side_to_move), count(side_to_move.flip())],
            side_to_move,
            game_ply: i32::from(position.game_ply()),
        }
    }

    /// 持ち駒を `[手番側の 7 種, 相手の 7 種]` の順に並べて返す。
    pub fn hand_values(&self) -> [i32; 2 * HandPiece::COUNT] {
        let mut values = [0; 2 * HandPiece::COUNT];
        values[..HandPiece::COUNT].copy_from_slice(&self.hand[0]);
        values[HandPiece::COUNT..].copy_from_slice(&self.hand[1]);
        values
    }
}

#[cfg(test)]
mod tests {
    use rsshogi::board::STARTPOS_SFEN;
    use rsshogi::types::PieceType;

    use super::*;

    fn normalized(sfen: &str) -> NormalizedPosition {
        NormalizedPosition::from_position(&Position::from_sfen(sfen).expect("valid sfen"))
    }

    #[test]
    fn startpos_keeps_black_orientation() {
        let position = normalized(STARTPOS_SFEN);
        let king = i32::from(PieceType::KING.raw());
        // 5 九の先手玉は file 4、rank 8。
        assert_eq!(position.board[4 * 9 + 8], king);
        // 5 一の後手玉は相手の玉。
        assert_eq!(position.board[4 * 9], i32::from(Piece::COLOR_BIT) + king);
        assert_eq!(position.side_to_move, Color::BLACK);
        assert_eq!(position.game_ply, 1);
    }

    #[test]
    fn white_to_move_rotates_board_and_swaps_hands() {
        let position = normalized("4k4/9/9/9/4+P4/9/9/2r6/4K4 w 2Pb3n 10");
        let king = i32::from(PieceType::KING.raw());
        // 後手番では後手玉が手番側の玉として 5 九に来る。
        assert_eq!(position.board[4 * 9 + 8], king);
        // 先手の 5 五と金は、手番側から見ると相手の駒で、180 度回転しても 5 五にある。
        assert_eq!(position.board[4 * 9 + 4], i32::from(Piece::COLOR_BIT) + 9);
        // 手番側（後手）の持ち駒は角 1 枚と桂 3 枚、相手（先手）は歩 2 枚。
        assert_eq!(position.hand[0], [0, 0, 3, 0, 1, 0, 0]);
        assert_eq!(position.hand[1], [2, 0, 0, 0, 0, 0, 0]);
        assert_eq!(position.game_ply, 10);
    }
}
