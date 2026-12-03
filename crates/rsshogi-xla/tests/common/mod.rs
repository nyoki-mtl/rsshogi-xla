//! PJRT プラグインを使う統合テストの共通処理。

#![allow(dead_code)]

use std::collections::BTreeSet;

use rsshogi::board::{MoveList, Position};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::movegen::generate_legal_all;
use rsshogi::types::{Move, Move32};
use rsshogi_xla::pjrt::{Client, Executable, Plugin};

/// RSSHOGI_XLA_PJRT_PLUGIN のプラグインでクライアントを作る。
pub fn client() -> Client {
    let path = std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")
        .expect("set RSSHOGI_XLA_PJRT_PLUGIN to a PJRT plugin shared library");
    Plugin::load(&path).expect("load PJRT plugin").create_client().expect("create PJRT client")
}

/// MLIR をコンパイルする。失敗した場合は MLIR を一時ディレクトリへ保存して panic する。
pub fn compile(client: &Client, name: &str, text: &str) -> Executable {
    client.compile(text).unwrap_or_else(|error| {
        let path = std::env::temp_dir().join(format!("rsshogi-xla-{name}.mlir"));
        std::fs::write(&path, text).expect("write failed MLIR");
        panic!("compile {name} failed ({}): {error}", path.display())
    })
}

/// rsshogi の合法手を返す。
pub fn legal_moves(position: &Position) -> Vec<Move> {
    let mut moves = MoveList::new();
    generate_legal_all(position, &mut moves);
    moves.iter().copied().collect()
}

/// rsshogi の合法手の行動ラベルの集合を返す。
pub fn legal_labels(position: &Position) -> BTreeSet<usize> {
    legal_moves(position)
        .into_iter()
        .map(|mv| MoveLabel::from_move(mv, position.turn()).expect("label").raw() as usize)
        .collect()
}

/// rsshogi で入玉宣言の手があるか。
pub fn can_declare_win(position: &Position) -> bool {
    position.declaration_win_move() != Move32::MOVE_NONE
}
