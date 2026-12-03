//! random_playout と同じ行動列を通常の rsshogi で生成し、CPU の処理速度を測る。
//!
//! 引数は batch、手数の上限、seed、計測の反復回数、worker 数で、既定値は 64、320、1、20、1。
//! 平手から 27 点法で開始し、合法手なし、千日手の状態、入玉宣言、手数上限で止める。
//! 初回をウォームアップとし、局面の初期化、乱数選択、行動列の保存、最終局面の判定を計測に含む。
//! worker 数が 2 以上なら対局を分担し、スレッドの作成と終了待ちも計測に含む。

use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

use rsshogi::board::{MoveList, Position, STARTPOS_SFEN};
use rsshogi::labels::policy::MoveLabel;
use rsshogi::movegen::generate_legal_all;
use rsshogi::types::{EnteringKingRule, Move32, RepetitionState};

#[derive(Debug, PartialEq)]
struct Game {
    actions: Vec<i32>,
    game_ply: i32,
    repetition_state: i32,
    can_declare_win: bool,
    has_legal: bool,
}

fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

fn play_game(game: usize, steps: usize, seed: u32) -> Game {
    let mut position = Position::from_sfen(STARTPOS_SFEN).expect("valid start position");
    position.set_entering_king_rule(EnteringKingRule::Point27);
    let mut actions = vec![-1; steps];
    let mut legal = MoveList::new();
    let row = (game as u32).wrapping_mul(0x9e37_79b9);
    for step in 0..=steps {
        generate_legal_all(&position, &mut legal);
        let repetition_state = position.repetition_state();
        let can_declare_win = position.declaration_win_move() != Move32::MOVE_NONE;
        if step == steps
            || legal.is_empty()
            || repetition_state != RepetitionState::None
            || can_declare_win
        {
            return Game {
                actions,
                game_ply: i32::from(position.game_ply()),
                repetition_state: repetition_state as i32,
                can_declare_win,
                has_legal: !legal.is_empty(),
            };
        }
        let step_key = mix32(step as u32 ^ seed);
        // 非合法ラベルのキーは 0 なので、合法手だけを調べても同じ argmax になる。
        // キーが同じときは XLA の argmax と同じく最小のラベルを選ぶ。
        let (_, label, mv) = legal
            .iter()
            .map(|&mv| {
                let label =
                    MoveLabel::from_move(mv, position.turn()).expect("legal move label").raw();
                let key = mix32(row ^ u32::from(label).wrapping_mul(0x7f4a_7c15) ^ step_key) | 1;
                (key, label, mv)
            })
            .max_by_key(|&(key, label, _)| (key, std::cmp::Reverse(label)))
            .expect("nonempty legal moves");
        actions[step] = i32::from(label);
        position.apply_move(mv);
    }
    unreachable!()
}

fn play_batch(batch: usize, steps: usize, seed: u32, workers: usize) -> Vec<Game> {
    if workers == 1 {
        return (0..batch).map(|game| play_game(game, steps, seed)).collect();
    }
    std::thread::scope(|scope| {
        let chunk = batch.div_ceil(workers);
        let handles: Vec<_> = (0..batch)
            .step_by(chunk)
            .map(|start| {
                scope.spawn(move || {
                    (start..(start + chunk).min(batch))
                        .map(|game| play_game(game, steps, seed))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().expect("playout worker")).collect()
    })
}

fn digest(games: &[Game]) -> u64 {
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for value in games
        .iter()
        .flat_map(|game| game.actions.iter().copied())
        .chain(games.iter().map(|game| game.game_ply))
        .chain(games.iter().map(|game| game.repetition_state))
    {
        for byte in value.to_le_bytes() {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    digest
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = |index: usize, default: usize| -> Result<usize, Box<dyn Error>> {
        Ok(args.get(index).map(|value| value.parse()).transpose()?.unwrap_or(default))
    };
    let batch = arg(0, 64)?;
    let steps = arg(1, 320)?;
    let seed = u32::try_from(arg(2, 1)?)?;
    let repeats = arg(3, 20)?;
    let workers = arg(4, 1)?;
    if batch == 0 || repeats == 0 || workers == 0 || steps > 32_000 {
        return Err(
            "batch, repeats and workers must be positive; steps must not exceed 32000".into()
        );
    }
    println!("batch: {batch}, steps: {steps}, seed: {seed}, workers: {workers}");
    println!("available_parallelism: {}", std::thread::available_parallelism()?);
    let started = Instant::now();
    let expected = black_box(play_batch(batch, steps, seed, workers));
    println!("first_run_seconds: {:.9}", started.elapsed().as_secs_f64());
    let mut seconds = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let started = Instant::now();
        let games = black_box(play_batch(batch, steps, seed, workers));
        seconds.push(started.elapsed().as_secs_f64());
        // 結果の照合と破棄は計測の外に置く。
        assert_eq!(games, expected, "repeated playout must match");
    }
    let moves: i64 = expected.iter().map(|game| i64::from(game.game_ply - 1)).sum();
    let mut stop_counts = [0usize; 8];
    for game in &expected {
        let index = if !game.has_legal {
            0
        } else if game.repetition_state != 0 {
            game.repetition_state as usize
        } else if game.can_declare_win {
            6
        } else {
            7
        };
        stop_counts[index] += 1;
    }
    let mean = seconds.iter().sum::<f64>() / repeats as f64;
    println!("run_seconds: {seconds:?}");
    println!("mean_run_seconds: {mean:.9} over {repeats} runs");
    println!("moves: {moves}");
    println!("moves_per_second: {:.0}", moves as f64 / mean);
    println!("games_per_second: {:.1}", batch as f64 / mean);
    println!("stop_counts: {stop_counts:?}");
    println!("digest: {:016x}", digest(&expected));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsshogi_xla::board::NormalizedPosition;
    use rsshogi_xla::board::playout::random_playout_program;
    use rsshogi_xla::pjrt::Plugin;

    #[test]
    fn workers_preserve_games() {
        assert_eq!(play_batch(7, 40, 1, 1), play_batch(7, 40, 1, 3));
    }

    #[test]
    fn matches_recorded_tpu_playouts() {
        // 0002 の TPU 測定は actions、result、reason の順でハッシュしていた。
        // 当時の終局規則を適用し、保存済みのダイジェストと行動列を照合する。
        for (batch, expected) in [(64, 0x44e9_a133_119f_206c), (256, 0x3797_350f_f545_7361)] {
            let games = play_batch(batch, 320, 1, 1);
            let outcomes: Vec<_> = games
                .iter()
                .map(|game| {
                    let side = (game.game_ply - 1) % 2;
                    let win = 1 + side;
                    let lose = 2 - side;
                    if game.game_ply > 320 {
                        (3, 6)
                    } else {
                        match game.repetition_state {
                            1 => (win, 3),
                            2 => (lose, 3),
                            3 => (3, 2),
                            4 => (win, 4),
                            5 => (lose, 4),
                            0 if game.can_declare_win => (win, 5),
                            0 if !game.has_legal => (lose, 1),
                            _ => panic!("expected terminal position"),
                        }
                    }
                })
                .collect();
            let mut digest = 0xcbf2_9ce4_8422_2325_u64;
            for value in games
                .iter()
                .flat_map(|game| game.actions.iter().copied())
                .chain(outcomes.iter().map(|&(result, _)| result))
                .chain(outcomes.iter().map(|&(_, reason)| reason))
            {
                for byte in value.to_le_bytes() {
                    digest ^= u64::from(byte);
                    digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            assert_eq!(digest, expected, "batch {batch}: historical TPU digest");
        }
    }

    #[test]
    #[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
    fn reference_matches_xla() {
        let plugin = Plugin::load(&std::env::var("RSSHOGI_XLA_PJRT_PLUGIN").unwrap()).unwrap();
        let client = plugin.create_client().unwrap();
        for batch in [64, 256] {
            let steps = 320;
            let games = play_batch(batch, steps, 1, 1);
            let start =
                NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN).unwrap());
            let b = batch as i64;
            let inputs = [
                client.buffer_from_host(&start.board.repeat(batch), &[b, 81]).unwrap(),
                client.buffer_from_host(&start.hand_values().repeat(batch), &[b, 2, 7]).unwrap(),
                client.buffer_from_host(&vec![0i32; batch], &[b]).unwrap(),
                client.buffer_from_host(&vec![1i32; batch], &[b]).unwrap(),
                client.buffer_from_host(&[1u32], &[]).unwrap(),
            ];
            let executable = client
                .compile(&random_playout_program(b, EnteringKingRule::Point27, steps as i32))
                .unwrap();
            let outputs = executable.execute(&inputs.iter().collect::<Vec<_>>()).unwrap();
            assert_eq!(
                outputs[0].to_host::<i32>().unwrap(),
                games.iter().flat_map(|g| g.actions.iter().copied()).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[1].to_host::<i32>().unwrap(),
                games.iter().map(|g| g.game_ply).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[2].to_host::<i32>().unwrap(),
                games.iter().map(|g| g.repetition_state).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[3].to_host::<bool>().unwrap(),
                games.iter().map(|g| g.can_declare_win).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[4].to_host::<bool>().unwrap(),
                games.iter().map(|g| g.has_legal).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[5].to_host::<i32>().unwrap(),
                [games.iter().map(|g| g.game_ply - 1).max().unwrap()]
            );
            println!("batch: {batch}, digest: {:016x}, parity: PASS", digest(&games));
        }
    }
}
