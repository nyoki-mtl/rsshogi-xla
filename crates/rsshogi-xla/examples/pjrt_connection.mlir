// 接続実証の StableHLO。
// 整数と真偽値の要素演算、暗黙の値の捕捉を含む while、dynamic_slice、
// dynamic_update_slice、gather、scatter、reduce を一つのプログラムで確認する。
module @pjrt_connection {
  func.func public @main(%x: tensor<8xi32>, %m: tensor<8xi1>) -> (tensor<8xi32>, tensor<i32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>, tensor<i1>) {
    %c3 = "stablehlo.constant"() {value = dense<3> : tensor<8xi32>} : () -> tensor<8xi32>
    %y = "stablehlo.add"(%x, %c3) : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
    %gt = "stablehlo.compare"(%y, %c3) {comparison_direction = #stablehlo<comparison_direction GT>, compare_type = #stablehlo<comparison_type SIGNED>} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
    %mask = "stablehlo.and"(%gt, %m) : (tensor<8xi1>, tensor<8xi1>) -> tensor<8xi1>
    %not_m = "stablehlo.not"(%m) : (tensor<8xi1>) -> tensor<8xi1>
    %either = "stablehlo.or"(%mask, %not_m) : (tensor<8xi1>, tensor<8xi1>) -> tensor<8xi1>
    %sel = "stablehlo.select"(%mask, %y, %x) : (tensor<8xi1>, tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
    %zero = "stablehlo.constant"() {value = dense<0> : tensor<i32>} : () -> tensor<i32>
    %acc0 = "stablehlo.constant"() {value = dense<0> : tensor<8xi32>} : () -> tensor<8xi32>
    %loop:3 = "stablehlo.while"(%zero, %acc0, %zero) ({
    ^bb0(%ci: tensor<i32>, %cacc: tensor<8xi32>, %csum: tensor<i32>):
      %n = "stablehlo.constant"() {value = dense<8> : tensor<i32>} : () -> tensor<i32>
      %lt = "stablehlo.compare"(%ci, %n) {comparison_direction = #stablehlo<comparison_direction LT>, compare_type = #stablehlo<comparison_type SIGNED>} : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%lt) : (tensor<i1>) -> ()
    }, {
    ^bb0(%bi: tensor<i32>, %bacc: tensor<8xi32>, %bsum: tensor<i32>):
      %e1 = "stablehlo.dynamic_slice"(%sel, %bi) {slice_sizes = array<i64: 1>} : (tensor<8xi32>, tensor<i32>) -> tensor<1xi32>
      %e = "stablehlo.reshape"(%e1) : (tensor<1xi32>) -> tensor<i32>
      %sq = "stablehlo.multiply"(%bi, %bi) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %v = "stablehlo.add"(%sq, %e) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %v1 = "stablehlo.reshape"(%v) : (tensor<i32>) -> tensor<1xi32>
      %nacc = "stablehlo.dynamic_update_slice"(%bacc, %v1, %bi) : (tensor<8xi32>, tensor<1xi32>, tensor<i32>) -> tensor<8xi32>
      %nsum = "stablehlo.add"(%bsum, %e) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      %one = "stablehlo.constant"() {value = dense<1> : tensor<i32>} : () -> tensor<i32>
      %ni = "stablehlo.add"(%bi, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%ni, %nacc, %nsum) : (tensor<i32>, tensor<8xi32>, tensor<i32>) -> ()
    }) : (tensor<i32>, tensor<8xi32>, tensor<i32>) -> (tensor<i32>, tensor<8xi32>, tensor<i32>)
    %idx = "stablehlo.constant"() {value = dense<[[7], [0], [3], [3]]> : tensor<4x1xi32>} : () -> tensor<4x1xi32>
    %g = "stablehlo.gather"(%loop#1, %idx) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>} : (tensor<8xi32>, tensor<4x1xi32>) -> tensor<4xi32>
    %ones = "stablehlo.constant"() {value = dense<1> : tensor<4xi32>} : () -> tensor<4xi32>
    %counts = "stablehlo.scatter"(%acc0, %idx, %ones) ({
    ^bb0(%sa: tensor<i32>, %sb: tensor<i32>):
      %st = "stablehlo.add"(%sa, %sb) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%st) : (tensor<i32>) -> ()
    }) {indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false} : (tensor<8xi32>, tensor<4x1xi32>, tensor<4xi32>) -> tensor<8xi32>
    %either_i = "stablehlo.convert"(%either) : (tensor<8xi1>) -> tensor<8xi32>
    %count = "stablehlo.reduce"(%either_i, %zero) ({
    ^bb0(%ra: tensor<i32>, %rb: tensor<i32>):
      %rt = "stablehlo.add"(%ra, %rb) : (tensor<i32>, tensor<i32>) -> tensor<i32>
      "stablehlo.return"(%rt) : (tensor<i32>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<8xi32>, tensor<i32>) -> tensor<i32>
    %false = "stablehlo.constant"() {value = dense<false> : tensor<i1>} : () -> tensor<i1>
    %any = "stablehlo.reduce"(%mask, %false) ({
    ^bb0(%oa: tensor<i1>, %ob: tensor<i1>):
      %ot = "stablehlo.or"(%oa, %ob) : (tensor<i1>, tensor<i1>) -> tensor<i1>
      "stablehlo.return"(%ot) : (tensor<i1>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<8xi1>, tensor<i1>) -> tensor<i1>
    "func.return"(%loop#1, %loop#2, %g, %counts, %count, %any) : (tensor<8xi32>, tensor<i32>, tensor<4xi32>, tensor<8xi32>, tensor<i32>, tensor<i1>) -> ()
  }
}
