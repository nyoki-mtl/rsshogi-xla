//! PJRT 接続層の契約を PJRT プラグインで確認する。

mod common;

/// 入力と出力の alias を指定し、入力に 1 を足して返すプログラム。
const ALIASED_INCREMENT: &str = r#"
module @aliased_increment {
  func.func public @main(%x: tensor<2xi32> {tf.aliasing_output = 0 : i32}) -> tensor<2xi32> {
    %one = "stablehlo.constant"() {value = dense<1> : tensor<2xi32>} : () -> tensor<2xi32>
    %y = "stablehlo.add"(%x, %one) : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
    "func.return"(%y) : (tensor<2xi32>) -> ()
  }
}
"#;

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn execute_keeps_aliased_arguments() {
    let client = common::client();
    let executable = common::compile(&client, "aliased_increment", ALIASED_INCREMENT);
    let input = client.buffer_from_host(&[7i32, 8], &[2]).unwrap();
    // alias を指定した入力も donation されず、実行後に読み出して再実行できる。
    for _ in 0..2 {
        let outputs = executable.execute(&[&input]).unwrap();
        assert_eq!(outputs[0].to_host::<i32>().unwrap(), [8, 9]);
        assert_eq!(input.to_host::<i32>().unwrap(), [7, 8]);
    }
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn portable_executable_runs_across_addressable_devices_in_parallel() {
    let client = common::client();
    let device_count = client.device_count();
    assert!(device_count >= 1, "client must have at least 1 addressable device");

    let portable = client.compile_portable(ALIASED_INCREMENT).expect("compile_portable");
    assert!(portable.is_portable());
    let non_portable = common::compile(&client, "aliased_increment", ALIASED_INCREMENT);
    assert!(!non_portable.is_portable());

    // 1 デバイス環境でも成り立つ境界検査（範囲外 index、非ポータブルへの index!=0、別クライアント拒否）。
    assert!(client.buffer_from_host_on_device(device_count, &[1i32, 2], &[2]).is_err());
    let dev0_input = client.buffer_from_host_on_device(0, &[1i32, 2], &[2]).unwrap();
    assert!(portable.execute_on_device(device_count, &[&dev0_input]).is_err());
    assert!(non_portable.execute_on_device(1, &[&dev0_input]).is_err());

    let dev0_out = portable.execute_on_device(0, &[&dev0_input]).expect("portable on device 0");
    assert_eq!(dev0_out[0].to_host::<i32>().unwrap(), [2, 3]);
    assert_eq!(dev0_input.to_host::<i32>().unwrap(), [1, 2]);

    let other_client = common::client();
    let foreign_input = other_client.buffer_from_host_on_device(0, &[1i32, 2], &[2]).unwrap();
    assert!(portable.execute_on_device(0, &[&foreign_input]).is_err());
    assert!(non_portable.execute(&[&foreign_input]).is_err());

    if device_count < 2 {
        eprintln!(
            "skipping multi-device parallel portion of portable_executable test (device_count = {device_count})"
        );
        return;
    }

    // 2 デバイス以上ある環境では、配置先不一致の拒否と全デバイス同時実行を検証する。
    let dev1_input = client.buffer_from_host_on_device(1, &[3i32, 4], &[2]).unwrap();
    assert!(non_portable.execute_on_device(1, &[&dev1_input]).is_err());
    assert!(non_portable.execute_on_device(0, &[&dev1_input]).is_err());
    assert!(portable.execute_on_device(1, &[&dev0_input]).is_err());
    assert!(portable.execute_on_device(0, &[&dev1_input]).is_err());

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(device_count);
        for device_index in 0..device_count {
            let client = &client;
            let portable = &portable;
            handles.push(scope.spawn(move || {
                let base = (device_index as i32 + 1) * 10;
                let input = client
                    .buffer_from_host_on_device(device_index, &[base, base + 1], &[2])
                    .expect("buffer_from_host_on_device");
                for _ in 0..4 {
                    let outputs = portable
                        .execute_on_device(device_index, &[&input])
                        .expect("execute_on_device");
                    assert_eq!(outputs[0].to_host::<i32>().unwrap(), [base + 1, base + 2]);
                    assert_eq!(input.to_host::<i32>().unwrap(), [base, base + 1]);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    });
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN"]
fn buffers_survive_client_and_executable_drop_and_round_trip_edge_shapes() {
    let output_buffer = {
        let client = common::client();
        let executable = common::compile(&client, "aliased_increment", ALIASED_INCREMENT);
        let input = client.buffer_from_host(&[10i32, 20], &[2]).unwrap();
        let mut outputs = executable.execute(&[&input]).unwrap();
        outputs.remove(0)
    };
    // Client と Executable を解放した後でも Buffer は安全に読み出せる。
    assert_eq!(output_buffer.to_host::<i32>().unwrap(), [11, 21]);

    // スカラー・0 要素・数値型・bool の直接/変換転送往復。
    let client = common::client();
    let scalar_i32 = client.buffer_from_host(&[42i32], &[]).unwrap();
    assert_eq!(scalar_i32.to_host::<i32>().unwrap(), [42]);
    let scalar_bool = client.buffer_from_host(&[true], &[]).unwrap();
    assert_eq!(scalar_bool.to_host::<bool>().unwrap(), [true]);
    let empty_f32 = client.buffer_from_host::<f32>(&[], &[0, 4]).unwrap();
    assert!(empty_f32.to_host::<f32>().unwrap().is_empty());
    let f32_vals = [1.5f32, -2.25, 0.0, f32::INFINITY];
    let f32_buf = client.buffer_from_host(&f32_vals, &[2, 2]).unwrap();
    assert_eq!(f32_buf.to_host::<f32>().unwrap(), f32_vals);
    let bool_vals = [false, true, true, false, true];
    let bool_buf = client.buffer_from_host(&bool_vals, &[5]).unwrap();
    assert_eq!(bool_buf.to_host::<bool>().unwrap(), bool_vals);
}

#[test]
#[ignore = "requires RSSHOGI_XLA_PJRT_PLUGIN (CPU dynamic-shape coverage)"]
fn cpu_host_transfer_rejects_padded_dynamic_shape() {
    let client = common::client();
    if client.platform_name().unwrap() != "cpu" {
        return;
    }
    let program = r#"
module @bounded_dynamic {
  func.func public @main(%x: tensor<4xi32>, %length: tensor<i32>) -> tensor<?xi32, #stablehlo.bounds<4>> {
    %y = "stablehlo.set_dimension_size"(%x, %length) {dimension = 0 : i64} : (tensor<4xi32>, tensor<i32>) -> tensor<?xi32, #stablehlo.bounds<4>>
    "func.return"(%y) : (tensor<?xi32, #stablehlo.bounds<4>>) -> ()
  }
}
"#;
    let executable = common::compile(&client, "bounded_dynamic", program);
    let input = client.buffer_from_host(&[11, 22, 33, 44], &[4]).unwrap();
    let length = client.buffer_from_host(&[1], &[]).unwrap();
    let outputs = executable.execute(&[&input, &length]).unwrap();
    assert!(outputs[0].to_host::<i32>().unwrap_err().message().contains("static shape size"));
}
