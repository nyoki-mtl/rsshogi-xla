//! 合法手の詰め方と、デバイス上の perft の葉の数を参照値と照合する。

mod common;

use rsshogi::board::Position;
use rsshogi::labels::policy::MoveLabel;
use rsshogi_xla::board::perft::{
    PERFT_REFERENCES, Perft, PerftConfig, PerftReference, compact_legal_moves,
};
use rsshogi_xla::stablehlo::{Builder, ElementType};

const LABELS: usize = MoveLabel::COUNT;

/// 段が 1 回の展開で収まらず、親を途中まで展開して止まる大きさ。
const SMALL: PerftConfig = PerftConfig { parents: 128, children: 600, capacity: 640 };

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn compaction_matches_host_order() {
    const B: usize = 6;
    const C: usize = 640;
    let builder = Builder::new("compact_legal_moves");
    let mask = builder.parameter(ElementType::Pred, &[B as i64, LABELS as i64]);
    let moves = compact_legal_moves(&mask, C as i64);
    let text =
        builder.build(&[moves.consumed, moves.total, moves.parent, moves.label, moves.valid]);
    let client = common::client();
    let executable = common::compile(&client, "compact_legal_moves", &text);

    // 手のない親、1 手の親、クラスをまたぐ多数の手の親を混ぜ、累積が C を超える親で止める。
    let rows: [Vec<usize>; B] = [
        vec![5],
        vec![],
        (0..LABELS).step_by(7).take(300).collect(),
        vec![0, 80, 81, LABELS - 1],
        (0..LABELS).step_by(3).take(400).collect(),
        vec![12],
    ];
    for skip_last in [false, true] {
        let mut host = vec![false; B * LABELS];
        let mut expected = Vec::new();
        let mut consumed = 0;
        for (row, labels) in rows.iter().enumerate() {
            let labels = if skip_last && row >= 4 { &[][..] } else { &labels[..] };
            for &label in labels {
                host[row * LABELS + label] = true;
            }
            if expected.len() + labels.len() <= C && consumed == row {
                expected.extend(labels.iter().map(|&label| (row as i32, label as i32)));
                consumed += 1;
            }
        }
        let buffer = client.buffer_from_host(&host, &[B as i64, LABELS as i64]).unwrap();
        let outputs = executable.execute(&[&buffer]).unwrap();
        assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![consumed as i32]);
        assert_eq!(outputs[1].to_host::<i32>().unwrap(), vec![expected.len() as i32]);
        let parent = outputs[2].to_host::<i32>().unwrap();
        let label = outputs[3].to_host::<i32>().unwrap();
        let valid = outputs[4].to_host::<bool>().unwrap();
        let actual = parent
            .iter()
            .zip(&label)
            .take(expected.len())
            .map(|(&p, &l)| (p, l))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        assert!(valid[..expected.len()].iter().all(|&v| v));
        assert!(valid[expected.len()..].iter().all(|&v| !v));
        assert!(parent[expected.len()..].iter().all(|&p| p == expected[0].0));
        assert!(label[expected.len()..].iter().all(|&l| l == expected[0].1));
    }

    // 全行が合法手ゼロでも無効スロットの parent / label は範囲内に収まる。
    let empty = vec![false; B * LABELS];
    let buffer = client.buffer_from_host(&empty, &[B as i64, LABELS as i64]).unwrap();
    let outputs = executable.execute(&[&buffer]).unwrap();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![B as i32]);
    assert_eq!(outputs[1].to_host::<i32>().unwrap(), vec![0]);
    assert!(outputs[2].to_host::<i32>().unwrap().iter().all(|&p| p == 0));
    assert!(outputs[3].to_host::<i32>().unwrap().iter().all(|&l| l == 0));
    assert!(outputs[4].to_host::<bool>().unwrap().iter().all(|&v| !v));
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn nodes_match_references() {
    let client = common::client();
    let perft = Perft::new(&client, &SMALL).expect("compile perft");
    let startpos = PerftReference::find("startpos").unwrap();
    let cases = (1..=4)
        .map(|depth| (startpos, depth))
        .chain(PERFT_REFERENCES[1..].iter().map(|reference| (reference, reference.nodes[0].0)));
    for (reference, depth) in cases {
        let position = Position::from_sfen(reference.sfen).unwrap();
        let run = perft.run(&client, &position, depth).expect("run perft");
        assert_eq!(Some(run.nodes), reference.nodes_at(depth), "{} depth {depth}", reference.name);
    }
}
