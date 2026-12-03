//! デバイス上の乱数対局を rsshogi で再生し、行動の合法性と止まった局面の状態を照合する。
//!
//! 条件は random_playout example の引数 64 320 1 と同じ。

mod common;

use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, RepetitionState, Square};
use rsshogi_xla::board::NormalizedPosition;
use rsshogi_xla::board::playout::{random_playout, random_playout_program};
use rsshogi_xla::board::position::PositionGraph;
use rsshogi_xla::labels::move_from_label;
use rsshogi_xla::stablehlo::{Builder, ElementType};

const BATCH: usize = 64;
const STEPS: usize = 320;

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn initial_stop_flags_preserve_positions() {
    const B: usize = 4;
    const T: usize = 2;
    let builder = Builder::new("initial_stop_flags");
    let board = builder.parameter(ElementType::S32, &[B as i64, Square::COUNT as i64]);
    let hand = builder.parameter(ElementType::S32, &[B as i64, 2, HandPiece::COUNT as i64]);
    let stop_all = builder.parameter(ElementType::Pred, &[]);
    let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, T as i64 + 1);
    let mut initial = graph.from_normalized(
        &board,
        &hand,
        &builder.fill(ElementType::S32, &[B as i64], 0),
        &builder.fill(ElementType::S32, &[B as i64], 1),
    );
    // 局面の停止フラグを入力条件として設定し、3 種の停止理由と継続中の局を混在させる。
    initial.repetition_state =
        builder.constant(&[RepetitionState::Draw as i32, 0, 0, 0], &[B as i64]);
    initial.can_declare_win = builder.constant(&[0, 1, 0, 0], &[B as i64]).ne(0);
    let row = builder.iota(ElementType::S32, &[B as i64, 1], 0);
    initial.legal_mask =
        (row.eq(2) | (row.eq(3) & stop_all.clone())).select(false, &initial.legal_mask);
    let playout =
        random_playout(&graph, &initial, &builder.scalar(ElementType::U32, 1u32), T as i32);
    let text = builder.build(&[
        playout.steps,
        playout.actions,
        playout.position.board,
        playout.position.hand,
        playout.position.game_ply,
        playout.position.ply,
        playout.position.repetition_state,
        playout.position.can_declare_win,
    ]);
    let client = common::client();
    let executable = common::compile(&client, "initial_stop_flags", &text);
    let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN).unwrap());
    let board =
        client.buffer_from_host(&start.board.repeat(B), &[B as i64, Square::COUNT as i64]).unwrap();
    let hand = client
        .buffer_from_host(&start.hand_values().repeat(B), &[B as i64, 2, HandPiece::COUNT as i64])
        .unwrap();
    for all in [false, true] {
        let all_buffer = client.buffer_from_host(&[all], &[]).unwrap();
        let outputs = executable.execute(&[&board, &hand, &all_buffer]).unwrap();
        assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![if all { 0 } else { T as i32 }]);
        let actions = outputs[1].to_host::<i32>().unwrap();
        let boards = outputs[2].to_host::<i32>().unwrap();
        let hands = outputs[3].to_host::<i32>().unwrap();
        let game_plies = outputs[4].to_host::<i32>().unwrap();
        let plies = outputs[5].to_host::<i32>().unwrap();
        assert_eq!(
            outputs[6].to_host::<i32>().unwrap(),
            vec![RepetitionState::Draw as i32, 0, 0, 0]
        );
        assert_eq!(outputs[7].to_host::<bool>().unwrap(), vec![false, true, false, false]);
        for game in 0..B {
            let row = &actions[game * T..(game + 1) * T];
            if all || game < 3 {
                assert_eq!(row, &[-1; T]);
                assert_eq!(&boards[game * Square::COUNT..(game + 1) * Square::COUNT], &start.board);
                assert_eq!(
                    &hands[game * 2 * HandPiece::COUNT..(game + 1) * 2 * HandPiece::COUNT],
                    &start.hand_values()
                );
                assert_eq!((game_plies[game], plies[game]), (1, 0));
            } else {
                let mut reference = Position::from_sfen(STARTPOS_SFEN).unwrap();
                for &action in row {
                    let label = MoveLabel::from_raw(action as u16).unwrap();
                    let mv = move_from_label(&reference, label).expect("legal action");
                    reference.apply_move(mv);
                }
                let expected = NormalizedPosition::from_position(&reference);
                assert_eq!(
                    &boards[game * Square::COUNT..(game + 1) * Square::COUNT],
                    &expected.board
                );
                assert_eq!(
                    &hands[game * 2 * HandPiece::COUNT..(game + 1) * 2 * HandPiece::COUNT],
                    &expected.hand_values()
                );
                assert_eq!((game_plies[game], plies[game]), (T as i32 + 1, T as i32));
            }
        }
    }
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn random_playout_replays_in_reference() {
    let text = random_playout_program(BATCH as i64, EnteringKingRule::Point27, STEPS as i32);
    let client = common::client();
    let executable = common::compile(&client, "random_playout", &text);

    let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN).unwrap());
    let b = BATCH as i64;
    let inputs = [
        client.buffer_from_host(&start.board.repeat(BATCH), &[b, Square::COUNT as i64]).unwrap(),
        client
            .buffer_from_host(&start.hand_values().repeat(BATCH), &[b, 2, HandPiece::COUNT as i64])
            .unwrap(),
        client.buffer_from_host(&vec![0i32; BATCH], &[b]).unwrap(),
        client.buffer_from_host(&vec![1i32; BATCH], &[b]).unwrap(),
        client.buffer_from_host(&[1u32], &[]).unwrap(),
    ];
    let outputs = executable.execute(&inputs.iter().collect::<Vec<_>>()).unwrap();
    let actions = outputs[0].to_host::<i32>().unwrap();
    let game_plies = outputs[1].to_host::<i32>().unwrap();
    let repetition_states = outputs[2].to_host::<i32>().unwrap();
    let declarations = outputs[3].to_host::<bool>().unwrap();
    let has_legal = outputs[4].to_host::<bool>().unwrap();

    // [合法手なし, 千日手の状態 1 から 5, 入玉宣言, 手数の上限] の局数。
    let mut stop_counts = [0usize; 8];
    for game in 0..BATCH {
        let mut position = Position::from_sfen(STARTPOS_SFEN).unwrap();
        position.set_entering_king_rule(EnteringKingRule::Point27);
        let row = &actions[game * STEPS..(game + 1) * STEPS];
        let played = row.iter().take_while(|&&a| a >= 0).count();
        for (ply, &action) in row[..played].iter().enumerate() {
            let label = MoveLabel::from_raw(action as u16).expect("label in range");
            let mv = move_from_label(&position, label)
                .unwrap_or_else(|| panic!("game {game} ply {ply}: action {action} is not legal"));
            position.apply_move(mv);
        }
        assert_eq!(game_plies[game], i32::from(position.game_ply()), "game {game} ply");
        let state = position.repetition_state();
        assert_eq!(repetition_states[game], state as i32, "game {game} repetition state");
        assert_eq!(declarations[game], common::can_declare_win(&position), "game {game}");
        let legal = !common::legal_moves(&position).is_empty();
        assert_eq!(has_legal[game], legal, "game {game} legal moves");
        // 止まる局面に達していない局は、手数の上限まで指している。
        let stopped = !legal || state != RepetitionState::None || declarations[game];
        assert!(stopped || played == STEPS, "game {game} stopped early after {played} moves");
        let index = if !legal {
            0
        } else if state != RepetitionState::None {
            state as usize
        } else if declarations[game] {
            6
        } else {
            7
        };
        stop_counts[index] += 1;
    }
    println!("stop counts: {stop_counts:?}");
}
