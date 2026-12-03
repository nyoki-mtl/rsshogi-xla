//! 通常の rsshogi で perft を数え、CPU の処理速度を測る。
//!
//! 引数は局面名（startpos、bench_opening、bench_tactical）、depth、計測の反復回数、worker 数で、
//! 既定値は startpos、5、10、1。反復回数が 0 ならウォームアップをせずに 1 回だけ数える。
//! 1 worker は rsshogi の `compute_perft` をそのまま呼ぶ。
//! 2 以上なら、depth が 5 以上で depth 2、4 以下で depth 1 の局面を作業の単位とし、
//! 各 worker が未処理の局面を順に取って数える。
//! 局面の解析を計測に含めず、作業の単位の局面の生成、スレッドの作成と終了待ちを含める。

use std::error::Error;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rsshogi::board::perft::compute_perft;
use rsshogi::board::{MoveList, Position};
use rsshogi::movegen::generate_legal_all;
use rsshogi_xla::board::perft::PerftReference;

fn perft(root: &Position, depth: u8, workers: usize) -> u64 {
    if workers == 1 || depth < 2 {
        return compute_perft(&mut root.clone(), depth);
    }
    // compute_perft は呼び出しごとに環境変数を読むため、作業の単位を細かくしすぎない。
    let split = if depth >= 5 { 2 } else { 1 };
    let mut frontier = vec![root.clone()];
    let mut moves = MoveList::new();
    for _ in 0..split {
        let mut next = Vec::new();
        for position in &frontier {
            generate_legal_all(position, &mut moves);
            for &mv in moves.iter() {
                let mut child = position.clone();
                child.apply_move(mv);
                next.push(child);
            }
        }
        frontier = next;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut nodes = 0;
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(position) = frontier.get(index) else { break nodes };
                        nodes += compute_perft(&mut position.clone(), depth - split);
                    }
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().expect("perft worker")).sum()
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let name = args.first().map_or("startpos", String::as_str);
    let number = |index: usize, default: usize| -> Result<usize, Box<dyn Error>> {
        Ok(args.get(index).map(|value| value.parse()).transpose()?.unwrap_or(default))
    };
    let depth = u8::try_from(number(1, 5)?)?;
    let repeats = number(2, 10)?;
    let workers = number(3, 1)?;
    let reference =
        PerftReference::find(name).ok_or_else(|| format!("unknown position: {name}"))?;
    if depth == 0 || workers == 0 {
        return Err("depth and workers must be positive".into());
    }
    let root = Position::from_sfen(reference.sfen)?;
    println!("position: {name}, depth: {depth}, workers: {workers}");
    println!("available_parallelism: {}", std::thread::available_parallelism()?);
    let started = Instant::now();
    let nodes = black_box(perft(&root, depth, workers));
    let first = started.elapsed().as_secs_f64();
    println!("first_run_seconds: {first:.9}");
    let mut seconds = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let started = Instant::now();
        let repeated = black_box(perft(&root, depth, workers));
        seconds.push(started.elapsed().as_secs_f64());
        assert_eq!(repeated, nodes, "repeated perft must match");
    }
    if seconds.is_empty() {
        seconds.push(first);
    }
    let mean = seconds.iter().sum::<f64>() / seconds.len() as f64;
    println!("run_seconds: {seconds:?}");
    println!("mean_run_seconds: {mean:.9} over {} runs", seconds.len());
    println!("nodes: {nodes}");
    println!("nodes_per_second: {:.0}", nodes as f64 / mean);
    match reference.nodes_at(depth) {
        Some(expected) if expected == nodes => println!("reference: match"),
        Some(expected) => return Err(format!("expected {expected} nodes").into()),
        None => println!("reference: none"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_match_reference() {
        let root = Position::from_sfen(PerftReference::find("startpos").unwrap().sfen)
            .expect("valid start position");
        assert_eq!(perft(&root, 4, 1), 719_731);
        assert_eq!(perft(&root, 4, 3), 719_731);
    }
}
