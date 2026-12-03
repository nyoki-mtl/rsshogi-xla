//! 乱数対局をデバイス上で実行し、コンパイル時間、実行時間、行動列のダイジェストを表示する。
//!
//! RSSHOGI_XLA_PJRT_PLUGIN に PJRT プラグインを指定する。
//! RSSHOGI_XLA_MLIR_OUT を指定すると、コンパイルする MLIR をそのパスへ書き出す。
//! 引数は batch、手数の上限、seed、計測の反復回数で、省略時は 256、320、1、3 になる。
//! 対局は合法手がない、千日手の状態が成立した、入玉宣言で勝てる局面で止まる（27 点法）。
//! ダイジェストは行動列、最後の手数、千日手の状態から作り、同じ引数なら CPU と TPU で一致する。

use std::error::Error;
use std::time::Instant;

use rsshogi::board::{Position, STARTPOS_SFEN};
use rsshogi::types::{EnteringKingRule, HandPiece, Square};
use rsshogi_xla::board::NormalizedPosition;
use rsshogi_xla::board::playout::random_playout_program;
use rsshogi_xla::pjrt::Plugin;

fn fnv1a(digest: &mut u64, values: &[i32]) {
    for value in values {
        for byte in value.to_le_bytes() {
            *digest ^= u64::from(byte);
            *digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = |index: usize, default: u64| -> Result<u64, Box<dyn Error>> {
        Ok(args.get(index).map(|value| value.parse()).transpose()?.unwrap_or(default))
    };
    let batch = arg(0, 256)? as usize;
    let steps = arg(1, 320)? as i32;
    let seed = arg(2, 1)? as u32;
    let repeats = arg(3, 3)? as usize;
    let plugin_path = std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?;

    let plugin = Plugin::load(&plugin_path)?;
    let client = plugin.create_client()?;
    println!("platform: {} ({:?})", client.platform_name()?, client.device_kinds()?);
    println!("batch: {batch}, steps: {steps}, seed: {seed}");

    let start = NormalizedPosition::from_position(&Position::from_sfen(STARTPOS_SFEN)?);
    let board = start.board.repeat(batch);
    let hand = start.hand_values().repeat(batch);
    let started = Instant::now();
    let text = random_playout_program(batch as i64, EnteringKingRule::Point27, steps);
    println!("build_seconds: {:.3}", started.elapsed().as_secs_f64());
    println!("mlir_bytes: {}", text.len());
    if let Ok(path) = std::env::var("RSSHOGI_XLA_MLIR_OUT") {
        std::fs::write(&path, &text)?;
        // プロファイル用に入力も JSON で書き出す。
        let squares = Square::COUNT;
        let kinds = HandPiece::COUNT;
        let inputs = format!(
            "[{{\"dtype\": \"int32\", \"shape\": [{batch}, {squares}], \"data\": {board:?}}}, {{\"dtype\": \"int32\", \"shape\": [{batch}, 2, {kinds}], \"data\": {hand:?}}}, {{\"dtype\": \"int32\", \"shape\": [{batch}], \"data\": {:?}}}, {{\"dtype\": \"int32\", \"shape\": [{batch}], \"data\": {:?}}}, {{\"dtype\": \"uint32\", \"shape\": [], \"data\": {seed}}}]",
            vec![0; batch],
            vec![1; batch]
        );
        std::fs::write(format!("{path}.inputs.json"), inputs)?;
        println!("mlir_out: {path}");
    }
    let started = Instant::now();
    let executable = client.compile(&text)?;
    println!("compile_seconds: {:.3}", started.elapsed().as_secs_f64());

    let b = batch as i64;
    let inputs = [
        client.buffer_from_host(&board, &[b, Square::COUNT as i64])?,
        client.buffer_from_host(&hand, &[b, 2, HandPiece::COUNT as i64])?,
        client.buffer_from_host(&vec![0i32; batch], &[b])?,
        client.buffer_from_host(&vec![1i32; batch], &[b])?,
        client.buffer_from_host(&[seed], &[])?,
    ];
    let inputs = inputs.iter().collect::<Vec<_>>();

    let mut seconds = Vec::with_capacity(repeats + 1);
    let mut outputs = Vec::new();
    for _ in 0..=repeats {
        let started = Instant::now();
        outputs = executable.execute(&inputs)?;
        // 結果を読み出して完了を確実にする。
        let _ = outputs[5].to_host::<i32>()?;
        seconds.push(started.elapsed().as_secs_f64());
    }
    let actions = outputs[0].to_host::<i32>()?;
    let game_plies = outputs[1].to_host::<i32>()?;
    let repetition_states = outputs[2].to_host::<i32>()?;
    let can_declare_win = outputs[3].to_host::<bool>()?;
    let has_legal = outputs[4].to_host::<bool>()?;
    let loop_steps = outputs[5].to_host::<i32>()?[0];

    let moves: i64 = game_plies.iter().map(|&ply| i64::from(ply - 1)).sum();
    // [合法手なし, 千日手の状態 1 から 5, 入玉宣言, 手数の上限] の局数。
    let mut stop_counts = [0usize; 8];
    for game in 0..batch {
        let index = if !has_legal[game] {
            0
        } else if repetition_states[game] != 0 {
            repetition_states[game] as usize
        } else if can_declare_win[game] {
            6
        } else {
            7
        };
        stop_counts[index] += 1;
    }
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    fnv1a(&mut digest, &actions);
    fnv1a(&mut digest, &game_plies);
    fnv1a(&mut digest, &repetition_states);
    let measured = &seconds[1..];
    let mean = measured.iter().sum::<f64>() / measured.len().max(1) as f64;
    println!("first_run_seconds: {:.9}", seconds[0]);
    println!("mean_run_seconds: {mean:.9} over {} runs", measured.len());
    println!("measured_run_seconds: {measured:?}");
    println!("loop_steps: {loop_steps}");
    println!("moves: {moves}");
    println!("moves_per_second: {:.0}", moves as f64 / mean);
    println!("games_per_second: {:.1}", batch as f64 / mean);
    println!("stop_counts: {stop_counts:?}");
    println!("digest: {digest:016x}");
    Ok(())
}
