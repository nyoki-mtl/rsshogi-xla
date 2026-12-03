//! デバイス上で perft を数え、コンパイル時間、実行時間、葉の数を表示する。
//!
//! RSSHOGI_XLA_PJRT_PLUGIN に PJRT プラグインを指定する。
//! 引数は 1 回に読む親の数、1 回に作る子の数、段の容量と、`局面名:depth:反復回数` の並び。
//! 局面名は startpos、bench_opening、bench_tactical。
//! 反復回数が 0 ならウォームアップをせずに 1 回だけ数え、正なら初回をウォームアップとして除く。
//! 参照値がある depth で葉の数が一致しなければ、その場で失敗する。
//!
//! RSSHOGI_XLA_MLIR_OUT を指定すると、数えずに、最初の `局面名:depth` で count が受け取る depth − 2 の段を作り、
//! RSSHOGI_XLA_PERFT_MODULE（count または expand、既定 count）の MLIR と入力をそのパスへ書き出す。
//! expand の入力は同じ段の offset 0 になる。段のバッファは有効な行だけを `<パス>.in<番号>.bin` に書く。

use std::error::Error;
use std::time::Instant;

use rsshogi::board::Position;
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{HandPiece, Square};
use rsshogi_xla::board::NormalizedPosition;
use rsshogi_xla::board::perft::{
    Perft, PerftConfig, PerftReference, perft_count_program, perft_expand_program,
    perft_root_program,
};
use rsshogi_xla::pjrt::{Client, Plugin};

/// 段のバッファと、その MLIR の入力を書き出す。
fn write_profile_inputs(
    client: &Client,
    config: &PerftConfig,
    item: &str,
    path: &str,
) -> Result<(), Box<dyn Error>> {
    let (squares, kinds, labels) =
        (Square::COUNT as i64, HandPiece::COUNT as i64, MoveLabel::COUNT);
    let fields = item.split(':').collect::<Vec<_>>();
    let reference = PerftReference::find(fields[0])
        .ok_or_else(|| format!("unknown position: {}", fields[0]))?;
    let depth: u8 = fields.get(1).ok_or("expected name:depth")?.parse()?;
    let module = std::env::var("RSSHOGI_XLA_PERFT_MODULE").unwrap_or_else(|_| "count".into());
    let text = match module.as_str() {
        "count" => perft_count_program(config),
        "expand" => perft_expand_program(config),
        _ => return Err(format!("unknown module: {module}").into()),
    };

    let normalized = NormalizedPosition::from_position(&Position::from_sfen(reference.sfen)?);
    let root = client.compile(&perft_root_program(config))?;
    let expand = client.compile(&perft_expand_program(config))?;
    let board = client.buffer_from_host(&normalized.board, &[1, squares])?;
    let hand = client.buffer_from_host(&normalized.hand_values(), &[1, 2, kinds])?;
    let mut level = root.execute(&[&board, &hand])?;
    let mut rows = 1i32;
    for _ in 2..depth {
        let count = client.buffer_from_host(&[rows], &[])?;
        let offset = client.buffer_from_host(&[0i32], &[])?;
        let children = expand.execute(&[&level[0], &level[1], &level[2], &count, &offset])?;
        assert!(children[4].to_host::<i32>()?[0] >= rows, "the level must fit in one expansion");
        rows = children[3].to_host::<i32>()?[0];
        level = children.into_iter().take(3).collect();
    }

    let valid = rows as usize;
    let name = std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned();
    let board = level[0].to_host::<i32>()?;
    let hand = level[1].to_host::<i32>()?;
    let mask = level[2].to_host::<bool>()?;
    let bytes = |values: &[i32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    std::fs::write(format!("{path}.in0.bin"), bytes(&board[..valid * Square::COUNT]))?;
    std::fs::write(format!("{path}.in1.bin"), bytes(&hand[..valid * 2 * HandPiece::COUNT]))?;
    std::fs::write(
        format!("{path}.in2.bin"),
        mask[..valid * labels].iter().map(|&v| u8::from(v)).collect::<Vec<_>>(),
    )?;
    let r = config.rows();
    let mut inputs = vec![
        format!(
            "{{\"dtype\": \"int32\", \"shape\": [{r}, {squares}], \"file\": \"{name}.in0.bin\", \"rows\": {rows}}}"
        ),
        format!(
            "{{\"dtype\": \"int32\", \"shape\": [{r}, 2, {kinds}], \"file\": \"{name}.in1.bin\", \"rows\": {rows}}}"
        ),
        format!(
            "{{\"dtype\": \"bool\", \"shape\": [{r}, {labels}], \"file\": \"{name}.in2.bin\", \"rows\": {rows}}}"
        ),
        format!("{{\"dtype\": \"int32\", \"shape\": [], \"data\": {rows}}}"),
    ];
    if module == "expand" {
        inputs.push("{\"dtype\": \"int32\", \"shape\": [], \"data\": 0}".into());
    }
    std::fs::write(path, text)?;
    std::fs::write(format!("{path}.inputs.json"), format!("[{}]", inputs.join(", ")))?;
    println!("mlir_out: {path} module {module} level_depth {} rows {rows}", depth - 2);
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 4 {
        return Err("usage: perft <parents> <children> <capacity> <name:depth:repeats>...".into());
    }
    let config = PerftConfig {
        parents: args[0].parse()?,
        children: args[1].parse()?,
        capacity: args[2].parse()?,
    };
    let plugin = Plugin::load(std::env::var("RSSHOGI_XLA_PJRT_PLUGIN")?)?;
    let client = plugin.create_client()?;
    println!("platform: {} ({:?})", client.platform_name()?, client.device_kinds()?);
    println!("config: {config:?}");
    if let Ok(path) = std::env::var("RSSHOGI_XLA_MLIR_OUT") {
        return write_profile_inputs(&client, &config, &args[3], &path);
    }
    let started = Instant::now();
    let perft = Perft::new(&client, &config)?;
    println!("compile_seconds: {:.3}", started.elapsed().as_secs_f64());

    for item in &args[3..] {
        let fields = item.split(':').collect::<Vec<_>>();
        let [name, depth, repeats] = fields[..] else {
            return Err(format!("expected name:depth:repeats, got {item}").into());
        };
        let reference =
            PerftReference::find(name).ok_or_else(|| format!("unknown position: {name}"))?;
        let depth: u8 = depth.parse()?;
        let repeats: usize = repeats.parse()?;
        let position = Position::from_sfen(reference.sfen)?;
        let started = Instant::now();
        let first = perft.run(&client, &position, depth)?;
        let first_seconds = started.elapsed().as_secs_f64();
        let mut seconds = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let started = Instant::now();
            let run = perft.run(&client, &position, depth)?;
            seconds.push(started.elapsed().as_secs_f64());
            assert_eq!(run, first, "repeated perft must match");
        }
        if seconds.is_empty() {
            seconds.push(first_seconds);
        }
        let mean = seconds.iter().sum::<f64>() / seconds.len() as f64;
        let matched = match reference.nodes_at(depth) {
            Some(expected) if expected == first.nodes => "match",
            Some(expected) => {
                return Err(format!(
                    "{name} depth {depth}: expected {expected}, got {}",
                    first.nodes
                )
                .into());
            }
            None => "none",
        };
        println!(
            "result: {name} depth {depth} nodes {} executions {} first_run_seconds {first_seconds:.6} mean_run_seconds {mean:.6} runs {} nodes_per_second {:.0} reference {matched}",
            first.nodes,
            first.executions,
            seconds.len(),
            first.nodes as f64 / mean
        );
        println!("run_seconds: {name} depth {depth} {seconds:?}");
    }
    Ok(())
}
