//! ルール照合に使う CPU 参照局面と合法手集合を表示する。

use std::error::Error;

use rsshogi::board::{MoveList, Position, STARTPOS_SFEN};
use rsshogi::movegen::generate_legal_all;

fn main() -> Result<(), Box<dyn Error>> {
    let sfen = std::env::args().nth(1).unwrap_or_else(|| STARTPOS_SFEN.to_owned());
    let position = Position::from_sfen(&sfen)?;
    let mut moves = MoveList::new();
    generate_legal_all(&position, &mut moves);
    let mut legal_moves = moves.iter().map(|mv| mv.to_usi()).collect::<Vec<_>>();
    legal_moves.sort_unstable();

    println!("sfen: {}", position.to_sfen(None));
    println!("legal_move_count: {}", legal_moves.len());
    println!("legal_moves: {}", legal_moves.join(" "));
    Ok(())
}
