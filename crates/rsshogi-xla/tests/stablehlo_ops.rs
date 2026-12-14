//! 構築層が出力する StableHLO を PJRT プラグインで実行し、Rust の計算と照合する。

mod common;

use rsshogi_xla::stablehlo::{Builder, ElementType, Tensor};

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn highest_unary_accuracy_runs_on_pjrt() {
    let builder = Builder::new("highest_unary_accuracy");
    let x = builder.parameter(ElementType::F32, &[2]);
    let outputs =
        [x.exp_highest_accuracy(), x.log_plus_one_highest_accuracy(), x.tanh_highest_accuracy()];
    let client = common::client();
    let executable = client.compile(&builder.build(&outputs)).expect("compile");
    let values = [1.0_f32, 2.0];
    let input = client.buffer_from_host(&values, &[2]).unwrap();
    let results = executable.execute(&[&input]).unwrap();
    let expected = [values.map(f32::exp), values.map(f32::ln_1p), values.map(f32::tanh)];
    for (result, expected) in results.iter().zip(expected) {
        for (actual, expected) in result.to_host::<f32>().unwrap().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
    }
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn elementwise_ops_broadcast_and_select() {
    let builder = Builder::new("elementwise");
    let x = builder.parameter(ElementType::S32, &[2, 3]);
    let row = builder.parameter(ElementType::S32, &[3]);
    let sum = &x + &row;
    let scaled = (&sum * 3 - 1) % 5;
    let mask = x.gt(1) & !row.eq(20);
    let chosen = mask.select(&scaled, -7);
    let bits = (x.shl(2) | 1) ^ 3;
    let text = builder.build(&[sum, scaled, chosen, bits]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let x_values = [0, 1, 2, 3, 4, 5];
    let row_values = [10, 20, 30];
    let x_buffer = client.buffer_from_host(&x_values, &[2, 3]).unwrap();
    let row_buffer = client.buffer_from_host(&row_values, &[3]).unwrap();
    let outputs = executable.execute(&[&x_buffer, &row_buffer]).unwrap();

    let expected_sum = (0..6).map(|i| x_values[i] + row_values[i % 3]).collect::<Vec<_>>();
    let expected_scaled = expected_sum.iter().map(|v| (v * 3 - 1) % 5).collect::<Vec<_>>();
    let expected_chosen = (0..6)
        .map(|i| if x_values[i] > 1 && row_values[i % 3] != 20 { expected_scaled[i] } else { -7 })
        .collect::<Vec<_>>();
    let expected_bits = x_values.iter().map(|v| ((v << 2) | 1) ^ 3).collect::<Vec<_>>();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), expected_sum);
    assert_eq!(outputs[1].to_host::<i32>().unwrap(), expected_scaled);
    assert_eq!(outputs[2].to_host::<i32>().unwrap(), expected_chosen);
    assert_eq!(outputs[3].to_host::<i32>().unwrap(), expected_bits);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn reductions_and_argmax() {
    let builder = Builder::new("reductions");
    let x = builder.parameter(ElementType::S32, &[2, 4]);
    let f = builder.parameter(ElementType::F32, &[4]);
    let outputs = vec![
        x.sum(&[1]),
        x.reduce_max(&[0]),
        x.reduce_min(&[0, 1]),
        x.gt(2).any(&[1]),
        x.gt(-1).all(&[1]),
        x.argmax(1),
        f.reduce_max(&[0]),
    ];
    let text = builder.build(&outputs);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let x_buffer = client.buffer_from_host(&[3, -1, 7, 7, 0, 2, -5, 1], &[2, 4]).unwrap();
    let f_buffer = client.buffer_from_host(&[-3.0f32, -1.5, -2.0, -9.0], &[4]).unwrap();
    let outputs = executable.execute(&[&x_buffer, &f_buffer]).unwrap();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![16, -2]);
    assert_eq!(outputs[1].to_host::<i32>().unwrap(), vec![3, 2, 7, 7]);
    assert_eq!(outputs[2].to_host::<i32>().unwrap(), vec![-5]);
    assert_eq!(outputs[3].to_host::<bool>().unwrap(), vec![true, false]);
    assert_eq!(outputs[4].to_host::<bool>().unwrap(), vec![false, false]);
    assert_eq!(outputs[5].to_host::<i32>().unwrap(), vec![2, 1]);
    assert_eq!(outputs[6].to_host::<f32>().unwrap(), vec![-1.5]);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn bf16_dot_counts_exactly() {
    // 0/1 の行列積を bf16 入力と f32 累積で計算し、個数が正確に得られることを確認する。
    let builder = Builder::new("dot_counts");
    let lhs = builder.parameter(ElementType::Pred, &[3, 81]);
    let rhs = builder.parameter(ElementType::Pred, &[81, 5]);
    let counts = lhs
        .convert(ElementType::Bf16)
        .dot_general(&rhs.convert(ElementType::Bf16), (&[], &[]), (&[1], &[0]), ElementType::F32)
        .convert(ElementType::S32);
    let text = builder.build(&[counts]);

    let lhs_values = (0..3 * 81).map(|i| (i * 7 + i / 81) % 3 != 0).collect::<Vec<_>>();
    let rhs_values = (0..81 * 5).map(|i| (i * 5 + 1) % 4 != 0).collect::<Vec<_>>();
    let mut expected = vec![0; 15];
    for row in 0..3 {
        for col in 0..5 {
            expected[row * 5 + col] = (0..81)
                .filter(|&k| lhs_values[row * 81 + k] && rhs_values[k * 5 + col])
                .count() as i32;
        }
    }

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let lhs_buffer = client.buffer_from_host(&lhs_values, &[3, 81]).unwrap();
    let rhs_buffer = client.buffer_from_host(&rhs_values, &[81, 5]).unwrap();
    let outputs = executable.execute(&[&lhs_buffer, &rhs_buffer]).unwrap();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), expected);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn gathers_take_table_rows_and_per_row_positions() {
    let builder = Builder::new("gathers");
    let table = builder.constant(&(0..12).map(|v| v * 10).collect::<Vec<i32>>(), &[4, 3]);
    let index = builder.parameter(ElementType::S32, &[2, 2]);
    let rows = table.take(&index, 0);
    let columns = table.take(&index, 1);
    let values = builder.parameter(ElementType::S32, &[2, 5]);
    let picked = values.take_along_last(&index);
    let text = builder.build(&[rows, columns, picked]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let index_buffer = client.buffer_from_host(&[3, 0, 1, 2], &[2, 2]).unwrap();
    let values_buffer =
        client.buffer_from_host(&[5, 6, 7, 8, 9, 50, 60, 70, 80, 90], &[2, 5]).unwrap();
    let outputs = executable.execute(&[&index_buffer, &values_buffer]).unwrap();
    assert_eq!(outputs[0].dims().unwrap(), vec![2, 2, 3]);
    assert_eq!(
        outputs[0].to_host::<i32>().unwrap(),
        vec![90, 100, 110, 0, 10, 20, 30, 40, 50, 60, 70, 80]
    );
    assert_eq!(outputs[1].dims().unwrap(), vec![4, 2, 2]);
    // 列数 3 を超える添字 3 は 2 に丸められる。
    assert_eq!(
        outputs[1].to_host::<i32>().unwrap(),
        vec![20, 0, 10, 20, 50, 30, 40, 50, 80, 60, 70, 80, 110, 90, 100, 110]
    );
    assert_eq!(outputs[2].to_host::<i32>().unwrap(), vec![8, 5, 60, 70]);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn loops_and_layout_ops() {
    let builder = Builder::new("loops_layout");
    let x = builder.parameter(ElementType::S32, &[2, 3]);
    let looped =
        builder.fori_loop(4, std::slice::from_ref(&x), |i, state| vec![&state[0] + i])[0].clone();
    let reversed = x.reverse(&[1]);
    let transposed = x.transpose(&[1, 0]);
    let sliced = x.slice_axis(1, 1, 3);
    let joined = Tensor::concat(&[x.clone(), sliced.clone()], 1);
    let update = builder.fill(ElementType::S32, &[1, 2], -1);
    let one = builder.scalar(ElementType::S32, 1);
    let updated = x.dynamic_update_slice(&update, &[one.clone(), one]);
    let text = builder.build(&[looped, reversed, transposed, sliced, joined, updated]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let x_buffer = client.buffer_from_host(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let outputs = executable.execute(&[&x_buffer]).unwrap();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![7, 8, 9, 10, 11, 12]);
    assert_eq!(outputs[1].to_host::<i32>().unwrap(), vec![3, 2, 1, 6, 5, 4]);
    assert_eq!(outputs[2].to_host::<i32>().unwrap(), vec![1, 4, 2, 5, 3, 6]);
    assert_eq!(outputs[3].to_host::<i32>().unwrap(), vec![2, 3, 5, 6]);
    assert_eq!(outputs[4].to_host::<i32>().unwrap(), vec![1, 2, 3, 2, 3, 4, 5, 6, 5, 6]);
    assert_eq!(outputs[5].to_host::<i32>().unwrap(), vec![1, 2, 3, 4, -1, -1]);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn sort_by_key_orders_values_with_keys() {
    let builder = Builder::new("sort");
    let keys = builder.parameter(ElementType::S32, &[2, 5]);
    let values = builder.parameter(ElementType::F32, &[2, 5]);
    let sorted = Tensor::sort_by_key(&keys, &[&values], 1);
    let text = builder.build(&sorted);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let key_data = [3, 1, 4, 1, 5, 9, -2, 6, 5, 0];
    let value_data = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let keys = client.buffer_from_host(&key_data, &[2, 5]).unwrap();
    let values = client.buffer_from_host(&value_data, &[2, 5]).unwrap();
    let outputs = executable.execute(&[&keys, &values]).unwrap();
    // 等しいキー（1 行目の 1）は元の順を保つ。
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![1, 1, 3, 4, 5, -2, 0, 5, 6, 9]);
    assert_eq!(
        outputs[1].to_host::<f32>().unwrap(),
        vec![1.0, 3.0, 0.0, 2.0, 4.0, 6.0, 9.0, 8.0, 7.0, 5.0]
    );
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn unstable_sort_matches_stable_for_unique_keys() {
    let builder = Builder::new("sort_unique");
    let keys = builder.parameter(ElementType::S32, &[2, 5]);
    let values = builder.parameter(ElementType::F32, &[2, 5]);
    let mut sorted = Tensor::sort_by_key(&keys, &[&values], 1);
    sorted.extend(Tensor::sort_unstable_by_key(&keys, &[&values], 1));
    let text = builder.build(&sorted);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let keys = client.buffer_from_host(&[3, 1, 4, 2, 5, 9, -2, 6, 5, 0], &[2, 5]).unwrap();
    let values = client
        .buffer_from_host(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[2, 5])
        .unwrap();
    let outputs = executable.execute(&[&keys, &values]).unwrap();
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), outputs[2].to_host::<i32>().unwrap());
    assert_eq!(outputs[1].to_host::<f32>().unwrap(), outputs[3].to_host::<f32>().unwrap());
    assert_eq!(outputs[2].to_host::<i32>().unwrap(), vec![1, 2, 3, 4, 5, -2, 0, 5, 6, 9]);
    assert_eq!(
        outputs[3].to_host::<f32>().unwrap(),
        vec![1.0, 3.0, 0.0, 2.0, 4.0, 6.0, 9.0, 8.0, 7.0, 5.0]
    );
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn bitcast_convert_reinterprets_bits() {
    let builder = Builder::new("bitcast");
    let x = builder.parameter(ElementType::F32, &[4]);
    let bits = x.bitcast_convert(ElementType::U32);
    let back = (&bits ^ 0x8000_0000u32).bitcast_convert(ElementType::F32);
    let text = builder.build(&[bits, back]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let values = [0.0f32, 1.0, -2.5, 1.0e-8];
    let buffer = client.buffer_from_host(&values, &[4]).unwrap();
    let outputs = executable.execute(&[&buffer]).unwrap();
    let expected_bits = values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let expected_back = values.iter().map(|v| -v).collect::<Vec<_>>();
    assert_eq!(outputs[0].to_host::<u32>().unwrap(), expected_bits);
    let back = outputs[1].to_host::<f32>().unwrap();
    assert_eq!(
        back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected_back.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn wide_integer_indices_clamp_gather_and_ignore_oob_scatter() {
    let builder = Builder::new("wide_indices");
    let rows = builder.parameter(ElementType::S32, &[2, 3, 2]);
    let idx = builder.parameter(ElementType::S64, &[2]);
    let update = builder.parameter(ElementType::S32, &[2, 2]);
    let gathered = rows.take_rows(&idx);
    let scattered = rows.scatter_rows(&idx, &update);
    let empty_src = builder.parameter(ElementType::S32, &[0, 2]);
    let empty_idx = builder.parameter(ElementType::S32, &[0]);
    let empty_taken = empty_src.take(&empty_idx, 0);
    let empty_rows = empty_src.take_rows(&empty_idx);
    let text = builder.build(&[gathered, scattered, empty_taken, empty_rows]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let row_data = [10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61];
    // 2^32 は S32 に切り詰めると 0 に化けるが、範囲外として扱う。
    let idx_data = [1i64 << 32, -(1i64 << 32)];
    let update_data = [99, 98, 97, 96];
    let rows_buf = client.buffer_from_host(&row_data, &[2, 3, 2]).unwrap();
    let idx_buf = client.buffer_from_host(&idx_data, &[2]).unwrap();
    let upd_buf = client.buffer_from_host(&update_data, &[2, 2]).unwrap();
    let empty_src_buf = client.buffer_from_host::<i32>(&[], &[0, 2]).unwrap();
    let empty_idx_buf = client.buffer_from_host::<i32>(&[], &[0]).unwrap();
    let outputs = executable
        .execute(&[&rows_buf, &idx_buf, &upd_buf, &empty_src_buf, &empty_idx_buf])
        .unwrap();
    // take_rows は上限側を末尾 (2)、下限側を先頭 (0) へ丸める。
    assert_eq!(outputs[0].to_host::<i32>().unwrap(), vec![30, 31, 40, 41]);
    // scatter_rows は範囲外への書き込みを無視し、元の行を保つ。
    assert_eq!(outputs[1].to_host::<i32>().unwrap(), row_data);
    assert!(outputs[2].to_host::<i32>().unwrap().is_empty());
    assert!(outputs[3].to_host::<i32>().unwrap().is_empty());
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn u64_and_min_reductions_use_u64_max_identity() {
    let builder = Builder::new("u64_reduce");
    let x = builder.parameter(ElementType::U64, &[3]);
    let bit_and = x.reduce(&[0], rsshogi_xla::stablehlo::ReduceOp::And);
    let min_val = x.reduce_min(&[0]);
    let text = builder.build(&[bit_and, min_val]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let data = [u64::MAX, 0xFFFF_0000_0000_000Fu64, 0x00FF_0000_0000_00FFu64];
    let buf = client.buffer_from_host(&data, &[3]).unwrap();
    let outputs = executable.execute(&[&buf]).unwrap();
    assert_eq!(outputs[0].to_host::<u64>().unwrap(), vec![0x00FF_0000_0000_000Fu64]);
    assert_eq!(outputs[1].to_host::<u64>().unwrap(), vec![0x00FF_0000_0000_00FFu64]);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn float_sort_and_argmax_handle_nan_and_neg_inf() {
    let builder = Builder::new("nan_ops");
    let x = builder.parameter(ElementType::F32, &[7, 3]);
    let stable = Tensor::sort_by_key(&x, &[], 1).remove(0);
    let unstable = Tensor::sort_unstable_by_key(&x, &[], 1).remove(0);
    let idx = x.argmax(1);
    let text = builder.build(&[stable, unstable, idx]);

    let client = common::client();
    let executable = client.compile(&text).expect("compile");
    let neg_nan = -f32::NAN;
    let data = [
        2.0f32,
        f32::NAN,
        1.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        neg_nan,
        neg_nan,
        neg_nan,
        f32::from_bits(0xffc0_0002),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0xffc0_0001),
        -0.0,
        0.0,
        -1.0,
        0.0,
        -0.0,
        -1.0,
    ];
    let buf = client.buffer_from_host(&data, &[7, 3]).unwrap();
    let outputs = executable.execute(&[&buf]).unwrap();
    let stable_out = outputs[0].to_host::<f32>().unwrap();
    let unstable_out = outputs[1].to_host::<f32>().unwrap();
    let idx_out = outputs[2].to_host::<i32>().unwrap();
    // 1 行目 [2, +NaN, 1] は全順序で [1, 2, +NaN] になる。
    assert_eq!(stable_out[0], 1.0);
    assert_eq!(stable_out[1], 2.0);
    assert!(stable_out[2].is_nan());
    assert_eq!(unstable_out[0], 1.0);
    assert_eq!(unstable_out[1], 2.0);
    assert!(unstable_out[2].is_nan());
    // 全行とも範囲内 (0..3) の添字を返し、同値は最小添字になる。
    assert_eq!(idx_out, vec![1, 0, 0, 0, 1, 0, 0]);
}
