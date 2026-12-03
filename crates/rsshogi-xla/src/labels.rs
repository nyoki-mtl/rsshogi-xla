//! 行動ラベルと rsshogi の指し手の変換。
//!
//! デバイス上の行動は rsshogi の MoveLabel の raw 値で表す。
//! 指し手から行動ラベルへの変換は rsshogi の `MoveLabel::from_move` を使う。
//! 行動ラベルは移動元を持たないため、指し手への変換には局面が必要になる。

use rsshogi::board::{MoveList, Position};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::movegen::generate_legal_all;
use rsshogi::types::Move;

/// 局面の合法手のうち、行動ラベルが label に一致する手を返す。
///
/// 一致する合法手がない場合は None を返す。
pub fn move_from_label(position: &Position, label: MoveLabel) -> Option<Move> {
    let mut moves = MoveList::new();
    generate_legal_all(position, &mut moves);
    let side_to_move = position.turn();
    moves.iter().copied().find(|&mv| MoveLabel::from_move(mv, side_to_move) == Some(label))
}

#[cfg(test)]
mod tests {
    use rsshogi::board::STARTPOS_SFEN;

    use super::*;

    #[test]
    fn labels_of_legal_moves_round_trip() {
        let position = Position::from_sfen(STARTPOS_SFEN).expect("startpos");
        let mut moves = MoveList::new();
        generate_legal_all(&position, &mut moves);
        for &mv in moves.iter() {
            let label = MoveLabel::from_move(mv, position.turn()).expect("label");
            assert_eq!(move_from_label(&position, label), Some(mv));
        }
    }

    #[test]
    fn unknown_label_returns_none() {
        let position = Position::from_sfen(STARTPOS_SFEN).expect("startpos");
        // 初期局面では駒打ちができない。
        let drop = MoveLabel::from_raw(20 * 81).expect("label");
        assert_eq!(move_from_label(&position, drop), None);
    }
}
