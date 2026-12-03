//! 局面のグラフを PJRT で実行し、rsshogi の局面更新、合法手、千日手の状態、深さを指定した反復、
//! 入玉宣言と照合する。

mod common;

use std::collections::BTreeSet;

use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, Move, RepetitionState, Square};
use rsshogi_xla::board::{NormalizedPosition, PositionBatch, PositionGraph};
use rsshogi_xla::pjrt::{Buffer, Client, Executable};
use rsshogi_xla::stablehlo::{Builder, ElementType};

use common::{can_declare_win, legal_labels, legal_moves};

const BATCH: usize = 32;
/// 1 局で適用する手の上限。履歴の容量は 1 だけ大きくする。
const MAX_MOVES: usize = 160;
const SQUARES: usize = Square::COUNT;
const KINDS: usize = HandPiece::COUNT;
const LABEL_COUNT: usize = MoveLabel::COUNT;
/// 入玉宣言で止まった局の添字。
const DECLARATION: usize = 6;
/// 手数の上限で止まった局の添字。
const MOVE_LIMIT: usize = 7;

/// 持ち駒履歴の各欄の開始位置（歩、香、桂、銀、角、飛、金）。rustdoc の配置をテスト側で表す。
const HAND_SHIFTS: [i32; KINDS] = [0, 6, 10, 14, 18, 21, 24];
/// 駒種ごとの持ち駒の最大枚数。
const HAND_MAX: [i32; KINDS] = [18, 4, 4, 4, 2, 2, 4];

/// 深さを指定した反復の照合に使う深さ。局と手ごとに順に割り当てる。
const DEPTHS: [i32; 13] = [0, 2, 3, 4, 5, 6, 7, 8, 10, 13, 16, 24, 1000];

/// 局が止まった理由ごとの局数。添字は 0 が合法手なし、1 から 5 が千日手の状態
/// （RepetitionState の判別値）、DECLARATION、MOVE_LIMIT。
type StopCounts = [usize; 8];

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Graphs {
    client: Client,
    start: Executable,
    apply: Executable,
    distance: Executable,
}

fn position_parameters(builder: &Builder, capacity: i64) -> PositionBatch {
    let b = BATCH as i64;
    let n = SQUARES as i64;
    let h = KINDS as i64;
    PositionBatch {
        board: builder.parameter(ElementType::S32, &[b, n]),
        hand: builder.parameter(ElementType::S32, &[b, 2, h]),
        side_to_move: builder.parameter(ElementType::S32, &[b]),
        game_ply: builder.parameter(ElementType::S32, &[b]),
        ply: builder.parameter(ElementType::S32, &[b]),
        board_keys_low: builder.parameter(ElementType::U32, &[b, capacity]),
        board_keys_high: builder.parameter(ElementType::U32, &[b, capacity]),
        hand_history: builder.parameter(ElementType::S32, &[b, capacity]),
        repetition_times: builder.parameter(ElementType::S32, &[b, capacity]),
        repetition_types: builder.parameter(ElementType::S32, &[b, capacity]),
        continuous_check: builder.parameter(ElementType::S32, &[b, 2]),
        legal_mask: builder.parameter(ElementType::Pred, &[b, LABEL_COUNT as i64]),
        is_in_check: builder.parameter(ElementType::Pred, &[b]),
        repetition_state: builder.parameter(ElementType::S32, &[b]),
        can_declare_win: builder.parameter(ElementType::Pred, &[b]),
    }
}

fn compile_graphs(rule: EnteringKingRule) -> Graphs {
    let capacity = MAX_MOVES as i64 + 1;
    let b = BATCH as i64;

    let builder = Builder::new("position_start");
    let board = builder.parameter(ElementType::S32, &[b, SQUARES as i64]);
    let hand = builder.parameter(ElementType::S32, &[b, 2, KINDS as i64]);
    let side_to_move = builder.parameter(ElementType::S32, &[b]);
    let game_ply = builder.parameter(ElementType::S32, &[b]);
    let graph = PositionGraph::new(&builder, rule, capacity);
    let start_text =
        builder.build(&graph.from_normalized(&board, &hand, &side_to_move, &game_ply).tensors());

    // active が偽の局は手を適用せず、そのままの局面を返す。
    let builder = Builder::new("position_apply");
    let graph = PositionGraph::new(&builder, rule, capacity);
    let position = position_parameters(&builder, capacity);
    let label = builder.parameter(ElementType::S32, &[b]);
    let active = builder.parameter(ElementType::Pred, &[b]);
    let next = graph.apply_move(&position, &label);
    let apply_text = builder.build(&PositionBatch::select(&active, &next, &position).tensors());

    let builder = Builder::new("position_distance");
    let graph = PositionGraph::new(&builder, rule, capacity);
    let position = position_parameters(&builder, capacity);
    let depth = builder.parameter(ElementType::S32, &[b]);
    let (state, distance) = graph.repetition_state_with_distance(&position, &depth);
    let distance_text = builder.build(&[state, distance]);

    let client = common::client();
    let start = common::compile(&client, "position_start", &start_text);
    let apply = common::compile(&client, "position_apply", &apply_text);
    let distance = common::compile(&client, "position_distance", &distance_text);
    Graphs { client, start, apply, distance }
}

fn start_positions(graphs: &Graphs, positions: &[Position]) -> Vec<Buffer> {
    let mut boards = Vec::<i32>::new();
    let mut hands = Vec::<i32>::new();
    let mut sides = Vec::<i32>::new();
    let mut plies = Vec::<i32>::new();
    for position in positions {
        let normalized = NormalizedPosition::from_position(position);
        boards.extend(normalized.board);
        hands.extend(normalized.hand_values());
        sides.push(i32::from(normalized.side_to_move.raw()));
        plies.push(normalized.game_ply);
    }
    let b = BATCH as i64;
    let client = &graphs.client;
    let inputs = [
        client.buffer_from_host(&boards, &[b, SQUARES as i64]).unwrap(),
        client.buffer_from_host(&hands, &[b, 2, KINDS as i64]).unwrap(),
        client.buffer_from_host(&sides, &[b]).unwrap(),
        client.buffer_from_host(&plies, &[b]).unwrap(),
    ];
    graphs.start.execute(&inputs.iter().collect::<Vec<_>>()).unwrap()
}

/// 局が止まる局面なら [StopCounts] の添字を返す。
fn stop_reason(position: &Position) -> Option<usize> {
    if legal_moves(position).is_empty() {
        return Some(0);
    }
    match position.repetition_state() {
        RepetitionState::None => {}
        state => return Some(state as usize),
    }
    can_declare_win(position).then_some(DECLARATION)
}

/// デバイスの局面を rsshogi の局面と比べ、不一致の説明を返す。
fn compare(state: &[Buffer], positions: &[Position], done: &[bool]) -> Vec<String> {
    let boards = state[0].to_host::<i32>().unwrap();
    let hands = state[1].to_host::<i32>().unwrap();
    let sides = state[2].to_host::<i32>().unwrap();
    let plies = state[3].to_host::<i32>().unwrap();
    let legal = state[11].to_host::<bool>().unwrap();
    let in_check = state[12].to_host::<bool>().unwrap();
    let repetition_states = state[13].to_host::<i32>().unwrap();
    let declarations = state[14].to_host::<bool>().unwrap();
    let mut errors = Vec::new();
    for (index, position) in positions.iter().enumerate() {
        if done[index] {
            continue;
        }
        let sfen = position.to_sfen(None);
        let expected = NormalizedPosition::from_position(position);
        let h = 2 * KINDS;
        let same_position = boards[index * SQUARES..(index + 1) * SQUARES] == expected.board
            && hands[index * h..(index + 1) * h] == expected.hand_values()
            && sides[index] == i32::from(expected.side_to_move.raw())
            && plies[index] == expected.game_ply;
        if !same_position {
            errors.push(format!("game {index}: position differs from {sfen}"));
            continue;
        }
        let actual_legal = (0..LABEL_COUNT)
            .filter(|&label| legal[index * LABEL_COUNT + label])
            .collect::<BTreeSet<_>>();
        if legal_labels(position) != actual_legal {
            errors.push(format!("game {index}: legal moves differ at {sfen}"));
        }
        if in_check[index] == position.checkers().is_empty() {
            errors.push(format!("game {index}: check differs at {sfen}"));
        }
        let expected_state = position.repetition_state() as i32;
        if repetition_states[index] != expected_state {
            errors.push(format!(
                "game {index}: repetition state expected {expected_state} actual {} at {sfen}",
                repetition_states[index]
            ));
        }
        if declarations[index] != can_declare_win(position) {
            errors.push(format!("game {index}: declaration differs at {sfen}"));
        }
    }
    errors
}

/// 局ごとに深さを変えて反復を判定し、rsshogi の `repetition_state_with_distance` と比べる。
fn compare_distances(
    graphs: &Graphs,
    state: &[Buffer],
    positions: &[Position],
    done: &[bool],
    step: usize,
) -> Vec<String> {
    let depths = (0..BATCH).map(|index| DEPTHS[(index + step) % DEPTHS.len()]).collect::<Vec<_>>();
    let depth = graphs.client.buffer_from_host(&depths, &[BATCH as i64]).unwrap();
    let mut inputs = state.iter().collect::<Vec<_>>();
    inputs.push(&depth);
    let outputs = graphs.distance.execute(&inputs).unwrap();
    let states = outputs[0].to_host::<i32>().unwrap();
    let distances = outputs[1].to_host::<i32>().unwrap();
    let mut errors = Vec::new();
    for (index, position) in positions.iter().enumerate() {
        if done[index] {
            continue;
        }
        let expected = position
            .repetition_state_with_distance(depths[index] as usize)
            .map_or((RepetitionState::None as i32, 0), |(state, distance)| {
                (state as i32, distance as i32)
            });
        if (states[index], distances[index]) != expected {
            errors.push(format!(
                "game {index}: depth {} expected {expected:?} actual {:?} at {}",
                depths[index],
                (states[index], distances[index]),
                position.to_sfen(None)
            ));
        }
    }
    errors
}

/// 直前の自分の手を戻す手を優先して選び、千日手と連続王手を起こしやすくする。
fn choose_move(
    position: &Position,
    previous_own: Option<Move>,
    rng: &mut XorShift,
    reverse_percent: u64,
) -> Move {
    let moves = legal_moves(position);
    if let Some(previous) = previous_own.filter(|mv| !mv.is_drop() && !mv.is_promotion()) {
        let usi = previous.to_usi();
        let reverse = format!("{}{}", &usi[2..4], &usi[0..2]);
        if let Some(&mv) = moves.iter().find(|mv| mv.to_usi() == reverse)
            && rng.next() % 100 < reverse_percent
        {
            return mv;
        }
    }
    moves[(rng.next() % moves.len() as u64) as usize]
}

/// 各対局を乱数か手順の指定で進め、毎手デバイスと rsshogi を比べる。
///
/// scripts が空でなければ、対局 i は scripts[i % len] の手順を指し、尽きたら乱数で指す。
fn play_and_compare(
    rule: EnteringKingRule,
    start_sfens: &[&str],
    scripts: &[&[&str]],
    seed: u64,
    reverse_percent: u64,
) -> StopCounts {
    let graphs = compile_graphs(rule);
    let mut positions = (0..BATCH)
        .map(|index| {
            let mut position =
                Position::from_sfen(start_sfens[index % start_sfens.len()]).expect("start sfen");
            position.set_entering_king_rule(rule);
            position
        })
        .collect::<Vec<_>>();
    let mut state = start_positions(&graphs, &positions);
    let mut done = vec![false; BATCH];
    let mut history: Vec<Vec<Move>> = vec![Vec::new(); BATCH];
    let mut counts = StopCounts::default();
    let mut rng = XorShift(seed);
    let mut repeats = 0usize;
    let mut cut = 0usize;
    for step in 0..=MAX_MOVES {
        let errors = compare(&state, &positions, &done);
        assert!(errors.is_empty(), "step {step}:\n{}", errors.join("\n"));
        let errors = compare_distances(&graphs, &state, &positions, &done, step);
        assert!(errors.is_empty(), "step {step}:\n{}", errors.join("\n"));
        for (index, position) in positions.iter().enumerate() {
            if done[index] || position.repetition_state_with_distance(usize::MAX).is_none() {
                continue;
            }
            repeats += 1;
            let depth = DEPTHS[(index + step) % DEPTHS.len()] as usize;
            if position.repetition_state_with_distance(depth).is_none() {
                cut += 1;
            }
        }
        let mut labels = vec![0i32; BATCH];
        let mut active = vec![false; BATCH];
        for index in 0..BATCH {
            if done[index] {
                continue;
            }
            let reason =
                stop_reason(&positions[index]).or((step == MAX_MOVES).then_some(MOVE_LIMIT));
            if let Some(reason) = reason {
                done[index] = true;
                counts[reason] += 1;
                continue;
            }
            let position = &mut positions[index];
            let moves = &history[index];
            let previous_own = moves.len().checked_sub(2).map(|i| moves[i]);
            let scripted = (!scripts.is_empty())
                .then(|| scripts[index % scripts.len()].get(moves.len()))
                .flatten()
                .map(|usi| {
                    *legal_moves(position)
                        .iter()
                        .find(|mv| mv.to_usi() == *usi)
                        .unwrap_or_else(|| panic!("scripted move {usi} is not legal"))
                });
            let mv = scripted
                .unwrap_or_else(|| choose_move(position, previous_own, &mut rng, reverse_percent));
            labels[index] = i32::from(MoveLabel::from_move(mv, position.turn()).unwrap().raw());
            active[index] = true;
            position.apply_move(mv);
            history[index].push(mv);
        }
        if done.iter().all(|&d| d) {
            break;
        }
        let label = graphs.client.buffer_from_host(&labels, &[BATCH as i64]).unwrap();
        let active = graphs.client.buffer_from_host(&active, &[BATCH as i64]).unwrap();
        let mut inputs = state.iter().collect::<Vec<_>>();
        inputs.push(&label);
        inputs.push(&active);
        state = graphs.apply.execute(&inputs).unwrap();
    }
    assert!(done.iter().all(|&d| d), "some games did not stop");
    println!("positions with a repetition in history: {repeats}, outside the depth: {cut}");
    counts
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn random_games_match_reference() {
    let counts = play_and_compare(
        EnteringKingRule::Point27,
        &[STARTPOS_SFEN],
        &[],
        0x2545_f491_4f6c_dd1d,
        0,
    );
    println!("stop counts: {counts:?}");
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn repetitive_games_match_reference() {
    let starts = [
        STARTPOS_SFEN,
        // 飛車で王手を続けられる局面。
        "4k4/9/9/9/9/9/9/9/R3K4 b - 1",
        "3gk4/9/4P4/9/9/9/9/9/4K4 b R 1",
    ];
    let counts =
        play_and_compare(EnteringKingRule::Point27, &starts, &[], 0x9e37_79b9_7f4a_7c15, 85);
    println!("stop counts: {counts:?}");
    assert!(counts[RepetitionState::Draw as usize] > 0, "no repetition draw: {counts:?}");
}

/// 入玉宣言の条件を満たすか、満たしうる局面。
const DECLARATION_SFENS: [&str; 4] = [
    // 先手は宣言の条件を満たす（33 点、敵陣に 16 枚）。
    "K+R+BGGSS2/PPPPPPPPP/9/9/9/9/9/9/4k4 b RB2g2s4n4l9p 1",
    // 28 点あるが王手されているので宣言できない。
    "K+R+BGGSS2/1PPPPPPPP/9/9/r8/9/9/9/4k4 b BP2g2s4n4l9p 1",
    // 玉が敵陣に入れば宣言できる局面。
    "1+R+BGGSS2/PPPPPPPPP/9/K8/9/9/9/9/4k4 b RB2g2s4n4l9p 1",
    // 後手は 27 点以上で宣言できる。
    "4K4/9/9/9/9/9/9/ppppppppp/2ssgg+b+rk w rb2G2S4N4L9P 1",
];

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn declaration_positions_match_reference() {
    let counts = play_and_compare(
        EnteringKingRule::Point27,
        &DECLARATION_SFENS,
        &[],
        0x1234_5678_9abc_def1,
        0,
    );
    println!("stop counts: {counts:?}");
    assert!(counts[DECLARATION] > 0, "no declaration: {counts:?}");
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn declaration_is_disabled_without_entering_king_rule() {
    let counts =
        play_and_compare(EnteringKingRule::None, &DECLARATION_SFENS, &[], 0x1234_5678_9abc_def1, 0);
    println!("stop counts: {counts:?}");
    assert_eq!(counts[DECLARATION], 0, "declaration without a rule: {counts:?}");
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn scripted_repetitions_match_reference() {
    let starts = [
        // 先手が飛車で王手を続け、4 回目の同一局面で先手の負けになる。
        "8k/9/9/9/7R1/9/9/9/K8 b - 1",
        // 後手が王手を続ける同じ形。
        "8k/9/9/9/1r7/9/9/9/K8 w - 1",
        // 先手が歩を取り、後手が打ち直して同じ盤面に戻ると先手の持ち駒が多い（優等局面）。
        "8k/9/9/9/4p4/9/9/4R4/K8 b p 1",
        // 後手が歩を取り、先手が打ち直して同じ盤面に戻ると先手の持ち駒が少ない（劣等局面）。
        "8k/4r4/9/9/4P4/9/9/9/K8 b P 1",
    ];
    let black_checks: &[&str] = &[
        "2e1e", "1a2a", "1e2e", "2a1a", "2e1e", "1a2a", "1e2e", "2a1a", "2e1e", "1a2a", "1e2e",
        "2a1a", "2e1e", "1a2a",
    ];
    let white_checks: &[&str] = &[
        "8e9e", "9i8i", "9e8e", "8i9i", "8e9e", "9i8i", "9e8e", "8i9i", "8e9e", "9i8i", "9e8e",
        "8i9i", "8e9e", "9i8i",
    ];
    let superior: &[&str] =
        &["5h5e", "1a2a", "5e5h", "P*5e", "9i9h", "2a1a", "9h8i", "1a2a", "8i9i", "2a1a"];
    let inferior: &[&str] = &["9i9h", "5b5e", "9h8i", "5e5b", "P*5e", "1a2a", "8i9i", "2a1a"];
    let counts = play_and_compare(
        EnteringKingRule::Point27,
        &starts,
        &[black_checks, white_checks, superior, inferior],
        0x0bad_5eed_1234_5678,
        0,
    );
    println!("stop counts: {counts:?}");
    let perpetual = counts[RepetitionState::Win as usize] + counts[RepetitionState::Lose as usize];
    let superiority =
        counts[RepetitionState::Superior as usize] + counts[RepetitionState::Inferior as usize];
    assert_eq!(perpetual, 16, "{counts:?}");
    assert_eq!(superiority, 16, "{counts:?}");
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn fourfold_repetition_takes_precedence_over_nearer_hand_dominance() {
    let gain = ["8h8i", "P*8g", "8i9i", "8g8h+", "9i8h", "2b1b", "8h7h", "1b1a", "7h8h", "1a2b"];
    let lose = ["P*2c", "2b2a", "2c2b+", "2a2b"];
    let cases = [
        ("2Pp", [gain.as_slice(), lose.as_slice()].concat(), RepetitionState::Inferior),
        ("3P", [lose.as_slice(), gain.as_slice()].concat(), RepetitionState::Superior),
    ];
    let graphs = compile_graphs(EnteringKingRule::Point27);
    let mut positions = (0..BATCH)
        .map(|i| {
            let (hand, _, _) = &cases[i % cases.len()];
            Position::from_sfen(&format!("9/7k1/9/9/9/9/9/1K7/9 b {hand} 1")).unwrap()
        })
        .collect::<Vec<_>>();
    let mut state = start_positions(&graphs, &positions);
    let active = graphs.client.buffer_from_host(&[true; BATCH], &[BATCH as i64]).unwrap();
    let done = [false; BATCH];
    let cycle_len = gain.len() + lose.len();
    for step in 0..cycle_len * 3 {
        let labels = positions
            .iter_mut()
            .enumerate()
            .map(|(i, position)| {
                let (_, cycle, _) = &cases[i % cases.len()];
                let usi = cycle[step % cycle_len];
                let mv = legal_moves(position).into_iter().find(|mv| mv.to_usi() == usi).unwrap();
                let label = MoveLabel::from_move(mv, position.turn()).unwrap();
                position.apply_move(mv);
                i32::from(label.raw())
            })
            .collect::<Vec<_>>();
        let label = graphs.client.buffer_from_host(&labels, &[BATCH as i64]).unwrap();
        let mut inputs = state.iter().collect::<Vec<_>>();
        inputs.extend([&label, &active]);
        state = graphs.apply.execute(&inputs).unwrap();
        let errors = compare(&state, &positions, &done);
        assert!(errors.is_empty(), "step {step}:\n{}", errors.join("\n"));
        let errors = compare_distances(&graphs, &state, &positions, &done, step);
        assert!(errors.is_empty(), "step {step}:\n{}", errors.join("\n"));
        if (step + 1) % cycle_len == 0 {
            let expected_times = (step + 1) / cycle_len;
            let times = state[8].to_host::<i32>().unwrap();
            for (i, position) in positions.iter().enumerate() {
                let (_, _, dominance) = &cases[i % cases.len()];
                assert_eq!(position.repetition_times(), expected_times as i32);
                assert_eq!(times[i * (MAX_MOVES + 1) + step + 1], expected_times as i32);
                let expected = if expected_times == 3 { RepetitionState::Draw } else { *dominance };
                assert_eq!(position.repetition_state(), expected);
            }
        }
    }
}

fn pack_hand(counts: &[i32; KINDS]) -> i32 {
    counts.iter().zip(HAND_SHIFTS).map(|(count, shift)| count << shift).sum()
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn packed_hand_comparison_matches_counts() {
    // (4 手前の持ち駒, 現局面の持ち駒)。盤面と手番のキーはすべて一致させる。
    let zero = [0; KINDS];
    let mut cases = vec![(zero, HAND_MAX), (HAND_MAX, zero), (HAND_MAX, HAND_MAX), (zero, zero)];
    for kind in 0..KINDS {
        let mut fewer = HAND_MAX;
        fewer[kind] -= 1;
        cases.push((fewer, HAND_MAX));
        cases.push((HAND_MAX, fewer));
        // 1 種だけ多く、別の 1 種だけ少ない持ち駒には優劣がない。
        let mut other = HAND_MAX;
        other[(kind + 1) % KINDS] -= 1;
        cases.push((other, fewer));
    }

    let (b, n, h, capacity) = (cases.len() as i64, SQUARES as i64, KINDS as i64, 5);
    let builder = Builder::new("packed_hand");
    let graph = PositionGraph::new(&builder, EnteringKingRule::Point27, capacity);
    let s32 = |dims: &[i64], value: i32| builder.fill(ElementType::S32, dims, value);
    let position = PositionBatch {
        board: s32(&[b, n], 0),
        hand: s32(&[b, 2, h], 0),
        side_to_move: s32(&[b], 0),
        game_ply: s32(&[b], 5),
        ply: s32(&[b], 4),
        board_keys_low: builder.fill(ElementType::U32, &[b, capacity], 0),
        board_keys_high: builder.fill(ElementType::U32, &[b, capacity], 0),
        hand_history: builder.parameter(ElementType::S32, &[b, capacity]),
        repetition_times: s32(&[b, capacity], 0),
        repetition_types: s32(&[b, capacity], 0),
        continuous_check: s32(&[b, 2], 0),
        legal_mask: builder.fill(ElementType::Pred, &[b, LABEL_COUNT as i64], 1),
        is_in_check: builder.fill(ElementType::Pred, &[b], 0),
        repetition_state: s32(&[b], RepetitionState::None as i32),
        can_declare_win: builder.fill(ElementType::Pred, &[b], 0),
    };
    let (state, distance) = graph.repetition_state_with_distance(&position, &s32(&[b], 1000));
    let text = builder.build(&[state, distance]);
    let client = common::client();
    let executable = common::compile(&client, "packed_hand", &text);

    // 0 手目と 4 手目だけが比べられる。2 手目は 4 手未満、奇数手は手番が違う。
    let history = cases
        .iter()
        .flat_map(|(past, now)| [pack_hand(past), 0, 0, 0, pack_hand(now)])
        .collect::<Vec<_>>();
    let input = client.buffer_from_host(&history, &[b, capacity]).unwrap();
    let outputs = executable.execute(&[&input]).unwrap();
    let states = outputs[0].to_host::<i32>().unwrap();
    let distances = outputs[1].to_host::<i32>().unwrap();
    for (index, (past, now)) in cases.iter().enumerate() {
        let superior = now.iter().zip(past).all(|(now, past)| now >= past);
        let inferior = now.iter().zip(past).all(|(now, past)| now <= past);
        let expected = match (superior, inferior) {
            (true, true) => (RepetitionState::Draw as i32, 4),
            (true, false) => (RepetitionState::Superior as i32, 4),
            (false, true) => (RepetitionState::Inferior as i32, 4),
            (false, false) => (RepetitionState::None as i32, 0),
        };
        assert_eq!((states[index], distances[index]), expected, "past {past:?}, now {now:?}");
    }
}
