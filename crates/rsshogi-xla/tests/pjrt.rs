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
