//! PJRT プラグインで接続実証の StableHLO を実行し、CPU の Rust 実装と照合する。
//!
//! 最初の引数か RSSHOGI_XLA_PJRT_PLUGIN に PJRT プラグインの共有ライブラリを指定する。

use std::error::Error;
use std::time::Instant;

use rsshogi_xla::pjrt::{Plugin, Result};

const PROGRAM: &str = include_str!("pjrt_connection.mlir");

/// pjrt_connection.mlir と同じ計算を Rust で行った期待値。
struct Expected {
    acc: Vec<i32>,
    sum: i32,
    gathered: Vec<i32>,
    counts: Vec<i32>,
    either_count: i32,
    any_mask: bool,
}

fn expected(x: &[i32], m: &[bool]) -> Expected {
    let y = x.iter().map(|value| value + 3).collect::<Vec<_>>();
    let mask = y.iter().zip(m).map(|(&value, &flag)| value > 3 && flag).collect::<Vec<_>>();
    let either = mask.iter().zip(m).map(|(&a, &flag)| a || !flag).collect::<Vec<_>>();
    let sel = (0..x.len()).map(|i| if mask[i] { y[i] } else { x[i] }).collect::<Vec<_>>();
    let acc = (0..x.len()).map(|i| (i * i) as i32 + sel[i]).collect::<Vec<_>>();
    let indices = [7, 0, 3, 3];
    let mut counts = vec![0; x.len()];
    for &index in &indices {
        counts[index] += 1;
    }
    Expected {
        gathered: indices.iter().map(|&index| acc[index]).collect(),
        acc,
        sum: sel.iter().sum(),
        counts,
        either_count: either.iter().filter(|&&flag| flag).count() as i32,
        any_mask: mask.iter().any(|&flag| flag),
    }
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let plugin_path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("RSSHOGI_XLA_PJRT_PLUGIN").ok())
        .ok_or("pass a PJRT plugin path or set RSSHOGI_XLA_PJRT_PLUGIN")?;
    run(&plugin_path)?;
    Ok(())
}

fn run(plugin_path: &str) -> Result<()> {
    let plugin = Plugin::load(plugin_path)?;
    let (major, minor) = plugin.api_version();
    let (header_major, header_minor) = Plugin::header_version();
    println!("plugin: {plugin_path}");
    println!("pjrt_api_version: plugin {major}.{minor}, header {header_major}.{header_minor}");
    let client = plugin.create_client()?;
    println!("platform_name: {}", client.platform_name()?);
    println!("platform_version: {}", client.platform_version()?);
    println!("device_kinds: {:?}", client.device_kinds()?);

    let started = Instant::now();
    let executable = client.compile(PROGRAM)?;
    println!("compile_seconds: {:.3}", started.elapsed().as_secs_f64());
    println!("num_outputs: {}", executable.num_outputs());

    let x = [-5, -3, -1, 0, 1, 2, 4, 7];
    let m = [true, false, true, true, false, true, true, false];
    let x_buffer = client.buffer_from_host(&x, &[8])?;
    let m_buffer = client.buffer_from_host(&m, &[8])?;

    let started = Instant::now();
    let outputs = executable.execute(&[&x_buffer, &m_buffer])?;
    println!("first_execute_seconds: {:.6}", started.elapsed().as_secs_f64());
    let started = Instant::now();
    let repeat = 100;
    for _ in 0..repeat {
        executable.execute(&[&x_buffer, &m_buffer])?;
    }
    println!("mean_execute_seconds: {:.6}", started.elapsed().as_secs_f64() / f64::from(repeat));

    let actual_acc = outputs[0].to_host::<i32>()?;
    let actual_sum = outputs[1].to_host::<i32>()?[0];
    let actual_gathered = outputs[2].to_host::<i32>()?;
    let actual_counts = outputs[3].to_host::<i32>()?;
    let actual_either_count = outputs[4].to_host::<i32>()?[0];
    let actual_any_mask = outputs[5].to_host::<bool>()?[0];
    let expected = expected(&x, &m);
    let checks = [
        ("while_dynamic_update_slice", actual_acc == expected.acc),
        ("while_implicit_capture_sum", actual_sum == expected.sum),
        ("gather", actual_gathered == expected.gathered),
        ("scatter_add", actual_counts == expected.counts),
        ("reduce_add_convert", actual_either_count == expected.either_count),
        ("reduce_or_pred", actual_any_mask == expected.any_mask),
    ];
    println!("acc: {actual_acc:?}");
    println!("sum: {actual_sum}");
    println!("gathered: {actual_gathered:?}");
    println!("counts: {actual_counts:?}");
    println!("either_count: {actual_either_count}");
    println!("any_mask: {actual_any_mask}");
    for (name, passed) in checks {
        println!("check {name}: {}", if passed { "PASS" } else { "FAIL" });
    }
    let all_passed = checks.iter().all(|(_, passed)| *passed);
    println!("result: {}", if all_passed { "PASS" } else { "FAIL" });
    if !all_passed {
        std::process::exit(1);
    }
    Ok(())
}
