//! 合法手から一様に選ぶ乱数対局をデバイス上で繰り返すグラフ。
//!
//! [`super::perft`] と同じく、規則の実装の照合と処理速度の測定に使う。
//! 乱数は seed、手数、バッチ、行動の番号を整数ハッシュで混ぜて作り、
//! CPU と TPU で同じ行動列になるようにする。
//!
//! 対局は、合法手がない、千日手の状態が成立した、入玉宣言で勝てる、のいずれかの局面で止める。
//! どの理由を終局とし、勝敗をどう決めるかは利用側の規則に任せる。

use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, RepetitionState, Square};

use crate::stablehlo::{Builder, ElementType, Tensor};

use super::position::{PositionBatch, PositionGraph};

/// 乱数対局の結果。
pub struct Playout {
    /// 最後の局面。
    pub position: PositionBatch,
    /// `S32 [B, T]` の各手の行動。指していない手は -1。
    pub actions: Tensor,
    /// `S32` のスカラーで、ループを回した回数。
    pub steps: Tensor,
}

/// murmur3 の最終化関数で U32 の値を攪拌する。
pub fn mix32(x: &Tensor) -> Tensor {
    let x = x ^ x.shr(16);
    let x = x * 0x85eb_ca6b_u32;
    let x = &x ^ x.shr(13);
    let x = x * 0xc2b2_ae35_u32;
    &x ^ x.shr(16)
}

/// legal_mask の真の位置から一様に 1 つ選んだ行動を `S32 [B]` で返す。
///
/// legal_mask は `Pred [B, MoveLabel::COUNT]`、seed は U32 のスカラー、step は S32 のスカラー。
pub fn sample_uniform(legal_mask: &Tensor, seed: &Tensor, step: &Tensor) -> Tensor {
    let builder = legal_mask.builder();
    let batch = legal_mask.dims()[0];
    let dims = [batch, MoveLabel::COUNT as i64];
    let row = builder.iota(ElementType::U32, &dims, 0) * 0x9e37_79b9_u32;
    let column = builder.iota(ElementType::U32, &dims, 1) * 0x7f4a_7c15_u32;
    let step = mix32(&(step.convert(ElementType::U32) ^ seed));
    let keys = mix32(&(row ^ column ^ step)) | 1u32;
    legal_mask.select(&keys, 0u32).argmax(1)
}

/// 合法手がない、千日手の状態が成立した、入玉宣言で勝てる局面かを `Pred [B]` で返す。
pub fn is_stop_position(position: &PositionBatch) -> Tensor {
    !position.legal_mask.any(&[1])
        | position.repetition_state.ne(RepetitionState::None as i32)
        | &position.can_declare_win
}

/// 全対局が止まるか steps 手に達するまで乱数で指す。
///
/// initial は [`PositionGraph::from_normalized`] で作った `ply` が 0 の局面とし、
/// graph の履歴の容量 H は steps + 1 以上でなければならない。
/// 着手を適用した後の局面から続ける場合は、全バッチの `ply` を p として H - 1 - p が steps 以上であることを
/// 利用側が保証する。`ply` はデバイス上の値のため、この関数は検査できない。
/// 容量を超えた手は履歴に残らず、その後の千日手の状態は使えない（[履歴の容量](super::position#履歴の容量)）。
///
/// # Panics
///
/// 履歴の容量が steps + 1 より小さい場合に panic する。
pub fn random_playout(
    graph: &PositionGraph,
    initial: &PositionBatch,
    seed: &Tensor,
    steps: i32,
) -> Playout {
    assert!(
        graph.history_capacity() > i64::from(steps),
        "history capacity must exceed the number of steps"
    );
    let builder: &Builder = initial.board.builder();
    let batch = initial.board.dims()[0];
    let actions = builder.fill(ElementType::S32, &[batch, i64::from(steps)], -1);
    let mut init = vec![builder.scalar(ElementType::S32, 0), actions, is_stop_position(initial)];
    init.extend(initial.tensors());
    let result = builder.while_loop(
        &init,
        |carry| carry[0].lt(steps) & !carry[2].all(&[0]),
        |carry| {
            let step = &carry[0];
            let position = PositionBatch::from_tensors(&carry[3..]);
            let action = sample_uniform(&position.legal_mask, seed, step);
            let stopped = &carry[2];
            let column = builder.iota(ElementType::S32, &[1, i64::from(steps)], 1).eq(step);
            let written = (column & !stopped.reshape(&[batch, 1]))
                .select(action.reshape(&[batch, 1]), &carry[1]);
            let next = graph.apply_move(&position, &action);
            let next = PositionBatch::select(stopped, &position, &next);
            let mut out = vec![step + 1, written, is_stop_position(&next)];
            out.extend(next.tensors());
            out
        },
    );
    Playout {
        steps: result[0].clone(),
        actions: result[1].clone(),
        position: PositionBatch::from_tensors(&result[3..]),
    }
}

/// 乱数対局の module を組み立て、MLIR テキストを返す。
///
/// 引数は board `S32 [B, 81]`、hand `S32 [B, 2, 7]`、side_to_move `S32 [B]`、game_ply `S32 [B]`、
/// seed `U32 []` の順で、正規化した初期局面と乱数の種を受け取る。
/// 戻り値は actions `S32 [B, steps]`、game_ply `S32 [B]`、repetition_state `S32 [B]`、
/// can_declare_win `Pred [B]`、合法手があるか `Pred [B]`、ループ回数 `S32 []` の順に並ぶ。
pub fn random_playout_program(
    batch: i64,
    entering_king_rule: EnteringKingRule,
    steps: i32,
) -> String {
    let builder = Builder::new("random_playout");
    let board = builder.parameter(ElementType::S32, &[batch, Square::COUNT as i64]);
    let hand = builder.parameter(ElementType::S32, &[batch, 2, HandPiece::COUNT as i64]);
    let side_to_move = builder.parameter(ElementType::S32, &[batch]);
    let game_ply = builder.parameter(ElementType::S32, &[batch]);
    let seed = builder.parameter(ElementType::U32, &[]);
    let graph = PositionGraph::new(&builder, entering_king_rule, i64::from(steps) + 1);
    let initial = graph.from_normalized(&board, &hand, &side_to_move, &game_ply);
    let playout = random_playout(&graph, &initial, &seed, steps);
    let has_legal = playout.position.legal_mask.any(&[1]);
    builder.build(&[
        playout.actions,
        playout.position.game_ply,
        playout.position.repetition_state,
        playout.position.can_declare_win,
        has_legal,
        playout.steps,
    ])
}
