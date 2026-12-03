//! 合法手マスクと合法手の数のグラフを PJRT で実行し、rsshogi の合法手集合と照合する。

mod common;

use std::collections::BTreeSet;

use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::{
    AttackTables, NormalizedPosition, PositionGraph, count_legal_all, generate_legal_all,
};
use rsshogi_xla::stablehlo::{Builder, ElementType};

const LABEL_COUNT: usize = MoveLabel::COUNT;
const SQUARES: usize = Square::COUNT;
const KINDS: usize = HandPiece::COUNT;

const BATCH: usize = 128;

/// 打ち歩詰め、ピン、二歩、行き所のない駒を含む局面。
const SPECIAL_SFENS: &[&str] = &[
    // 1 二歩打は打ち歩詰め。
    "7nk/7s1/9/7N1/9/9/9/9/4K4 b P 1",
    // 1 二の歩を玉で取れるので打ち歩詰めではない。
    "7nk/7s1/9/9/9/9/9/9/4K4 b P 1",
    // 1 二歩打に対し、玉が 2 二へ逃げられるので打ち歩詰めではない。
    "7nk/9/9/7N1/9/9/9/9/4K4 b P 1",
    // 1 二の歩を 2 二の金で取れるので打ち歩詰めではない。
    "7nk/7g1/9/7N1/9/9/9/9/4K4 b P 1",
    // 2 二の金が 4 四の角にピンされて 1 二の歩を取れないため、1 二歩打は打ち歩詰め。
    "7nk/7g1/9/5B1N1/9/9/9/9/4K4 b P 1",
    // 1 三の飛車は 1 五の香と向かい合っているが、同筋の 1 二の歩は取れるため打ち歩詰めではない。
    "7nk/7s1/8r/7N1/8L/9/9/9/4K4 b P 1",
    // 自玉が 2 二の飛車に王手されており、合駒の 3 二歩打は 2 二の飛車がピンされているため打ち歩詰め。
    "5nkn1/4K2r1/5G2B/9/9/9/9/9/9 b GP 1",
    // 上の局面から 1 三の角を除くと、2 二の飛車が 3 二の歩を取れるため 3 二歩打の合駒が合法になる。
    "5nkn1/4K2r1/5G3/9/9/9/9/9/9 b GP 1",
    // 5 五の銀は飛車に縦にピンされている。
    "4r4/9/9/9/4S4/9/9/9/4K4 b - 1",
    // 角のピンと二歩、桂香の打ち場所。
    "8k/9/9/9/9/2b6/9/4P4/K8 b PLNb 1",
    // 両王手。
    "4k4/9/9/9/9/9/6b2/9/r3K4 b G 1",
    // 後手番の打ち歩詰め。
    "4k4/9/9/9/9/1n7/9/1S7/KN7 w p 1",
    // 王手中の合駒。
    "4k4/9/9/9/4r4/9/9/9/4K4 b GSNLP 1",
];

/// 縦、横、斜めのピンと、玉やピン元を越える移動を含む境界局面。
const PIN_SFENS: &[&str] = &[
    "8k/9/4r4/9/9/4R4/9/9/4K4 b - 1",
    "8k/9/9/9/r3R3K/9/9/9/9 b - 1",
    "b7k/9/9/9/4B4/9/9/9/8K b - 1",
    "8k/9/4r4/9/9/9/4N4/9/4K4 b - 1",
    "8k/9/4l4/9/9/4L4/9/9/4K4 b - 1",
];

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

use common::{legal_labels, legal_moves};

/// 初期局面から乱数で合法手を指し、途中の局面を SFEN で集める。
fn random_positions(games: usize, max_plies: usize, seed: u64) -> Vec<String> {
    let mut rng = XorShift(seed);
    let mut sfens = Vec::new();
    for _ in 0..games {
        let mut position = Position::from_sfen(STARTPOS_SFEN).expect("startpos");
        for _ in 0..max_plies {
            sfens.push(position.to_sfen(None));
            let moves = legal_moves(&position);
            if moves.is_empty() {
                break;
            }
            let mv = moves[(rng.next() % moves.len() as u64) as usize];
            position.apply_move(mv);
        }
    }
    sfens
}

fn reference_labels(sfen: &str) -> (BTreeSet<usize>, bool) {
    let position = Position::from_sfen(sfen).expect("reference sfen");
    (legal_labels(&position), !position.checkers().is_empty())
}

fn describe(label: usize) -> String {
    let class = label / SQUARES;
    let square = label % SQUARES;
    format!("class {class} to file {} rank {}", square / 9 + 1, square % 9 + 1)
}

/// 照合した局面に含まれる手の種類の数。
#[derive(Default, Debug)]
struct Coverage {
    in_check: usize,
    white_to_move: usize,
    promotions: usize,
    drops: usize,
}

fn check_positions(sfens: &[String]) -> Coverage {
    let builder = Builder::new("legal_moves");
    let board = builder.parameter(ElementType::S32, &[BATCH as i64, SQUARES as i64]);
    let hand = builder.parameter(ElementType::S32, &[BATCH as i64, 2, KINDS as i64]);
    let tables = AttackTables::new(&builder);
    let legal = generate_legal_all(&tables, &board, &hand);
    let counts = count_legal_all(&tables, &board, &hand);
    let text = builder.build(&[legal.mask, legal.is_in_check, counts]);

    let client = common::client();
    let executable = common::compile(&client, "legal_moves", &text);
    let mut mismatches = Vec::new();
    let mut coverage = Coverage::default();
    for chunk in sfens.chunks(BATCH) {
        let mut boards: Vec<i32> = Vec::with_capacity(BATCH * SQUARES);
        let mut hands: Vec<i32> = Vec::with_capacity(BATCH * 2 * KINDS);
        for index in 0..BATCH {
            let sfen = &chunk[index.min(chunk.len() - 1)];
            let position =
                NormalizedPosition::from_position(&Position::from_sfen(sfen).expect("sfen"));
            boards.extend(position.board);
            hands.extend(position.hand_values());
        }
        let board_buffer =
            client.buffer_from_host(&boards, &[BATCH as i64, SQUARES as i64]).unwrap();
        let hand_buffer =
            client.buffer_from_host(&hands, &[BATCH as i64, 2, KINDS as i64]).unwrap();
        let outputs = executable.execute(&[&board_buffer, &hand_buffer]).unwrap();
        let mask = outputs[0].to_host::<bool>().unwrap();
        let in_check = outputs[1].to_host::<bool>().unwrap();
        let counts = outputs[2].to_host::<i32>().unwrap();
        for (index, sfen) in chunk.iter().enumerate() {
            let actual = mask[index * LABEL_COUNT..(index + 1) * LABEL_COUNT]
                .iter()
                .enumerate()
                .filter(|(_, legal)| **legal)
                .map(|(label, _)| label)
                .collect::<BTreeSet<_>>();
            let (expected, expected_check) = reference_labels(sfen);
            let expected_count = legal_moves(&Position::from_sfen(sfen).expect("sfen")).len();
            coverage.in_check += usize::from(expected_check);
            coverage.white_to_move += usize::from(sfen.contains(" w "));
            coverage.promotions +=
                expected.iter().filter(|&&l| (10..20).contains(&(l / SQUARES))).count();
            coverage.drops += expected.iter().filter(|&&l| l / SQUARES >= 20).count();
            if actual != expected
                || in_check[index] != expected_check
                || counts[index] as usize != expected_count
            {
                let missing =
                    expected.difference(&actual).map(|&l| describe(l)).collect::<Vec<_>>();
                let extra = actual.difference(&expected).map(|&l| describe(l)).collect::<Vec<_>>();
                mismatches.push(format!(
                    "{sfen}\n  check expected {expected_check} actual {}\n  count expected {expected_count} actual {}\n  missing {missing:?}\n  extra {extra:?}",
                    in_check[index], counts[index]
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} of {} positions differ:\n{}",
        mismatches.len(),
        sfens.len(),
        mismatches.iter().take(10).cloned().collect::<Vec<_>>().join("\n")
    );
    coverage
}

#[test]
fn special_positions_have_expected_pawn_drop_legality() {
    let pawn_drop_12 = 20 * SQUARES + 1;
    let pawn_drop_32 = 20 * SQUARES + 2 * 9 + 1;
    let gold_drop_32 = 26 * SQUARES + 2 * 9 + 1;
    // 1 二歩打の合法性（詰み・玉の捕獲・玉の逃げ・金の捕獲・ピンされた金・同筋の飛車）。
    assert!(!reference_labels(SPECIAL_SFENS[0]).0.contains(&pawn_drop_12));
    assert!(reference_labels(SPECIAL_SFENS[1]).0.contains(&pawn_drop_12));
    assert!(reference_labels(SPECIAL_SFENS[2]).0.contains(&pawn_drop_12));
    assert!(reference_labels(SPECIAL_SFENS[3]).0.contains(&pawn_drop_12));
    assert!(!reference_labels(SPECIAL_SFENS[4]).0.contains(&pawn_drop_12));
    assert!(reference_labels(SPECIAL_SFENS[5]).0.contains(&pawn_drop_12));
    // 自玉への王手に対する 3 二への合駒（金打は両方で合法、歩打は飛車のピンの有無で分かれる）。
    let (pinned_reply, in_check_6) = reference_labels(SPECIAL_SFENS[6]);
    let (unpinned_reply, in_check_7) = reference_labels(SPECIAL_SFENS[7]);
    assert!(in_check_6 && in_check_7);
    assert!(pinned_reply.contains(&gold_drop_32) && !pinned_reply.contains(&pawn_drop_32));
    assert!(unpinned_reply.contains(&gold_drop_32) && unpinned_reply.contains(&pawn_drop_32));
}

#[test]
fn pin_positions_have_expected_moves() {
    let cases: &[(&str, &[&str], &[&str])] = &[
        (PIN_SFENS[0], &["5f5c", "5f5h"], &["5f5a", "5f4f"]),
        (PIN_SFENS[1], &["5e9e", "5e2e"], &["5e5d"]),
        (PIN_SFENS[2], &["5e9a", "5e2h"], &["5e3c", "5e7g"]),
        (PIN_SFENS[3], &[], &["5g4e", "5g6e"]),
        (PIN_SFENS[4], &["5f5c", "5f5e"], &["5f5a"]),
    ];
    for &(sfen, allowed, forbidden) in cases {
        let position = Position::from_sfen(sfen).unwrap();
        let moves = legal_moves(&position).iter().map(|mv| mv.to_usi()).collect::<BTreeSet<_>>();
        for &usi in allowed {
            assert!(moves.contains(usi), "{sfen}: missing {usi}");
        }
        for &usi in forbidden {
            assert!(!moves.contains(usi), "{sfen}: unexpected {usi}");
        }
    }
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn pin_positions_match_reference() {
    pin_positions_have_expected_moves();
    let sfens = PIN_SFENS.iter().map(|sfen| (*sfen).to_owned()).collect::<Vec<_>>();
    check_positions(&sfens);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn special_positions_match_reference() {
    special_positions_have_expected_pawn_drop_legality();
    let sfens = SPECIAL_SFENS.iter().map(|sfen| (*sfen).to_owned()).collect::<Vec<_>>();
    check_positions(&sfens);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn random_game_positions_match_reference() {
    let sfens = random_positions(64, 200, 0x9e37_79b9_7f4a_7c15);
    let coverage = check_positions(&sfens);
    println!("positions: {}, coverage: {coverage:?}", sfens.len());
    assert!(coverage.in_check > 0 && coverage.white_to_move > 0);
    assert!(coverage.promotions > 0 && coverage.drops > 0);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn legal_move_order_matches_reference() {
    let mut sfens = random_positions(8, 80, 0x84e2_4ab7_2195_3c5d);
    sfens.extend(SPECIAL_SFENS.iter().chain(PIN_SFENS).map(|&sfen| sfen.to_owned()));
    let positions = sfens.iter().map(|sfen| Position::from_sfen(sfen).unwrap()).collect::<Vec<_>>();
    let expected = positions
        .iter()
        .map(|position| {
            legal_moves(position)
                .into_iter()
                .map(|mv| i32::from(MoveLabel::from_move(mv, position.turn()).unwrap().raw()))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let width = expected.iter().map(Vec::len).max().unwrap() + 1;
    let input_dims = [BATCH as i64, width as i64];
    let builder = Builder::new("native_legal_order");
    let batch = BATCH as i64;
    let board = builder.parameter(ElementType::S32, &[batch, SQUARES as i64]);
    let hand = builder.parameter(ElementType::S32, &[batch, 2, KINDS as i64]);
    let side = builder.parameter(ElementType::S32, &[batch]);
    let labels = builder.parameter(ElementType::S32, &input_dims);
    let ply = builder.fill(ElementType::S32, &[batch], 1);
    let graph = PositionGraph::new(&builder, EnteringKingRule::None, 1);
    let position = graph.from_normalized(&board, &hand, &side, &ply);
    let order = graph.native_legal_move_order(&position, &labels);
    let client = common::client();
    let executable = common::compile(&client, "native_legal_order", &builder.build(&[order]));

    for offset in (0..positions.len()).step_by(BATCH) {
        let remaining = (positions.len() - offset).min(BATCH);
        let mut boards = Vec::new();
        let mut hands = Vec::new();
        let mut sides = Vec::new();
        let mut labels = vec![-1; BATCH * width];
        for lane in 0..BATCH {
            let index = offset + lane.min(remaining - 1);
            let state = NormalizedPosition::from_position(&positions[index]);
            boards.extend(state.board);
            hands.extend(state.hand_values());
            sides.push(i32::from(state.side_to_move.raw()));
            let start = lane * width;
            let count = expected[index].len();
            for (output, &label) in
                labels[start..start + count].iter_mut().zip(expected[index].iter().rev())
            {
                *output = label;
            }
        }
        let board_buffer = client.buffer_from_host(&boards, &[batch, SQUARES as i64]).unwrap();
        let hand_buffer = client.buffer_from_host(&hands, &[batch, 2, KINDS as i64]).unwrap();
        let side_buffer = client.buffer_from_host(&sides, &[batch]).unwrap();
        let label_buffer = client.buffer_from_host(&labels, &input_dims).unwrap();
        let ranks = executable
            .execute(&[&board_buffer, &hand_buffer, &side_buffer, &label_buffer])
            .unwrap()[0]
            .to_host::<i32>()
            .unwrap();
        for lane in 0..remaining {
            let index = offset + lane;
            let start = lane * width;
            let count = expected[index].len();
            let mut keyed = ranks[start..start + count]
                .iter()
                .copied()
                .zip(labels[start..start + count].iter().copied())
                .collect::<Vec<_>>();
            keyed.sort_unstable_by_key(|&(key, _)| key);
            assert!(
                keyed.windows(2).all(|pair| pair[0].0 < pair[1].0),
                "duplicate order rank at {}",
                sfens[index]
            );
            assert_eq!(
                keyed.into_iter().map(|(_, label)| label).collect::<Vec<_>>(),
                expected[index],
                "{}",
                sfens[index]
            );
            assert!(ranks[start + count..start + width].iter().all(|&key| key == i32::MAX));
        }
    }
}
