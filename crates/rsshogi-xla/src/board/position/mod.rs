//! 局面のバッチと、着手の適用、千日手、入玉宣言のグラフ。
//!
//! [`PositionGraph`] が定数テーブルと規則の設定を持ち、[`PositionBatch`] を作って更新する。
//! rsshogi の Position と同じく、局面は合法手、王手、千日手の状態、宣言勝ちの可否を返すが、
//! 対局を終えるかどうかは決めない。終局の規則は利用側が持つ。
//!
//! # 履歴の容量
//!
//! 千日手の判定に使う履歴は、作成時に指定した容量 H だけ持つ。
//! [`PositionGraph::from_normalized`] の局面を 0 手目として、`ply` が H - 1 の局面までを記録できる。
//! それ以上の手を適用すると履歴に残らず、その後の千日手を判定できないため、
//! 利用側は `ply` が H - 1 を超える前に対局を終える。

mod hash;
mod move_order;
mod normalized;
mod rules;

use rsshogi::types::{EnteringKingRule, HandPiece, Piece, RepetitionState, Square};

use crate::stablehlo::{Builder, ElementType, Tensor};

use super::attack_tables::{AttackTables, DIRECTION_CLASS_COUNT};
use super::movegen::generate_legal_all;

pub use normalized::NormalizedPosition;

const N: i64 = Square::COUNT as i64;
const HAND: i64 = HandPiece::COUNT as i64;
const OPPONENT: i32 = Piece::COLOR_BIT as i32;

/// 持ち駒履歴の各欄の幅。歩、香、桂、銀、角、飛、金の順で、各駒種の最大枚数が収まる。
const HAND_FIELD_BITS: [i32; HandPiece::COUNT] = [5, 3, 3, 3, 2, 2, 3];
/// 持ち駒履歴の各欄の開始位置。各欄の上に 1 bit のガードを空けて並べる。
const HAND_FIELD_SHIFTS: [i32; HandPiece::COUNT] = hand_field_shifts();
/// 持ち駒履歴の全欄のガードビット。
const HAND_GUARDS: i32 = hand_guards();

const fn hand_field_shifts() -> [i32; HandPiece::COUNT] {
    let mut shifts = [0; HandPiece::COUNT];
    let mut kind = 1;
    while kind < HandPiece::COUNT {
        shifts[kind] = shifts[kind - 1] + HAND_FIELD_BITS[kind - 1] + 1;
        kind += 1;
    }
    shifts
}

const fn hand_guards() -> i32 {
    let mut guards = 0;
    let mut kind = 0;
    while kind < HandPiece::COUNT {
        guards |= 1 << (HAND_FIELD_SHIFTS[kind] + HAND_FIELD_BITS[kind]);
        kind += 1;
    }
    guards
}

/// デバイス上の局面のバッチ。
///
/// 履歴の容量 H は [`PositionGraph::history_capacity`] で決まる。
#[derive(Clone, Debug)]
pub struct PositionBatch {
    /// `S32 [B, 81]` の正規化盤面。
    pub board: Tensor,
    /// `S32 [B, 2, 7]` の正規化持ち駒。
    pub hand: Tensor,
    /// `S32 [B]` の手番。rsshogi の Color の raw 値で、0 が先手。
    pub side_to_move: Tensor,
    /// `S32 [B]` の手数（SFEN の手数欄と同じ数え方）。
    pub game_ply: Tensor,
    /// `S32 [B]` の、[`PositionGraph::from_normalized`] の局面から適用した手の数。履歴の添字になる。
    pub ply: Tensor,
    /// `U32 [B, H]` の、盤面と手番の 64 bit のキーの下位 32 bit。
    pub board_keys_low: Tensor,
    /// `U32 [B, H]` の、盤面と手番の 64 bit のキーの上位 32 bit。
    pub board_keys_high: Tensor,
    /// `S32 [B, H]` の手番側の持ち駒を 1 個の整数に詰めた値。
    ///
    /// 歩、香、桂、銀、角、飛、金の枚数を、下位から 5、3、3、3、2、2、3 bit の欄に置く。
    /// 各欄の上に 0 の 1 bit を挟むため、各欄の開始位置は 0、6、10、14、18、21、24 bit になる。
    pub hand_history: Tensor,
    /// `S32 [B, H]` の同一局面の出現回数（rsshogi の StateInfo の repetition_times）。
    pub repetition_times: Tensor,
    /// `S32 [B, H]` の完全一致の分類（Win、Lose、Draw、または None）。
    pub repetition_types: Tensor,
    /// `S32 [B, 2]` の先手と後手の連続王手の手数（王手 1 回で 2 増える）。
    pub continuous_check: Tensor,
    /// `Pred [B, MoveLabel::COUNT]` の現局面の合法手。
    pub legal_mask: Tensor,
    /// `Pred [B]` の、手番側が王手されているか。
    pub is_in_check: Tensor,
    /// `S32 [B]` の現局面の千日手の状態。rsshogi の `Position::repetition_state` と同じ値を
    /// RepetitionState の判別値で持つ。
    pub repetition_state: Tensor,
    /// `Pred [B]` の、手番側が入玉宣言で勝てるか。rsshogi の `Position::declaration_win_move` が
    /// 宣言の手を返すときに真になる。
    pub can_declare_win: Tensor,
}

impl PositionBatch {
    /// テンソルの数。
    pub const TENSOR_COUNT: usize = 15;

    /// while ループの状態として渡す順にテンソルを並べる。
    pub fn tensors(&self) -> Vec<Tensor> {
        vec![
            self.board.clone(),
            self.hand.clone(),
            self.side_to_move.clone(),
            self.game_ply.clone(),
            self.ply.clone(),
            self.board_keys_low.clone(),
            self.board_keys_high.clone(),
            self.hand_history.clone(),
            self.repetition_times.clone(),
            self.repetition_types.clone(),
            self.continuous_check.clone(),
            self.legal_mask.clone(),
            self.is_in_check.clone(),
            self.repetition_state.clone(),
            self.can_declare_win.clone(),
        ]
    }

    /// [`PositionBatch::tensors`] の順に並んだテンソルから局面を作る。
    ///
    /// # Panics
    ///
    /// テンソルの数が [`PositionBatch::TENSOR_COUNT`] と異なる場合に panic する。
    pub fn from_tensors(tensors: &[Tensor]) -> Self {
        assert_eq!(tensors.len(), Self::TENSOR_COUNT, "PositionBatch needs 15 tensors");
        Self {
            board: tensors[0].clone(),
            hand: tensors[1].clone(),
            side_to_move: tensors[2].clone(),
            game_ply: tensors[3].clone(),
            ply: tensors[4].clone(),
            board_keys_low: tensors[5].clone(),
            board_keys_high: tensors[6].clone(),
            hand_history: tensors[7].clone(),
            repetition_times: tensors[8].clone(),
            repetition_types: tensors[9].clone(),
            continuous_check: tensors[10].clone(),
            legal_mask: tensors[11].clone(),
            is_in_check: tensors[12].clone(),
            repetition_state: tensors[13].clone(),
            can_declare_win: tensors[14].clone(),
        }
    }

    /// バッチごとに、condition が真なら on_true、偽なら on_false の局面を選ぶ。
    ///
    /// condition は `Pred [B]`。
    pub fn select(condition: &Tensor, on_true: &Self, on_false: &Self) -> Self {
        let batch = condition.dims()[0];
        let tensors = on_true
            .tensors()
            .iter()
            .zip(on_false.tensors())
            .map(|(when_true, when_false)| {
                let mut dims = vec![batch];
                dims.extend(std::iter::repeat_n(1, when_true.dims().len() - 1));
                condition.reshape(&dims).select(when_true, &when_false)
            })
            .collect::<Vec<_>>();
        Self::from_tensors(&tensors)
    }
}

/// 局面を作り、手を適用するグラフ。
pub struct PositionGraph {
    builder: Builder,
    tables: AttackTables,
    entering_king_rule: EnteringKingRule,
    history_capacity: i64,
}

impl PositionGraph {
    /// builder の現在の領域に局面の定数を配置する。
    ///
    /// 入玉宣言は `EnteringKingRule::None` と `EnteringKingRule::Point27` に対応する。
    ///
    /// # Panics
    ///
    /// 対応しない入玉ルールを渡した場合と、履歴の容量が正でない場合に panic する。
    pub fn new(
        builder: &Builder,
        entering_king_rule: EnteringKingRule,
        history_capacity: i64,
    ) -> Self {
        assert!(
            matches!(entering_king_rule, EnteringKingRule::None | EnteringKingRule::Point27),
            "unsupported entering king rule: {entering_king_rule:?}"
        );
        assert!(history_capacity > 0, "history capacity must be positive");
        Self {
            builder: builder.clone(),
            tables: AttackTables::new(builder),
            entering_king_rule,
            history_capacity,
        }
    }

    /// 履歴の容量 H を返す。
    pub fn history_capacity(&self) -> i64 {
        self.history_capacity
    }

    /// 正規化した局面から、履歴を持たない局面のバッチを作る。
    ///
    /// board は `S32 [B, 81]`、hand は `S32 [B, 2, 7]`、side_to_move と game_ply は `S32 [B]`。
    pub fn from_normalized(
        &self,
        board: &Tensor,
        hand: &Tensor,
        side_to_move: &Tensor,
        game_ply: &Tensor,
    ) -> PositionBatch {
        let builder = &self.builder;
        let batch = board.dims()[0];
        let capacity = self.history_capacity;
        let first = builder.iota(ElementType::S32, &[1, capacity], 1).eq(0);
        let key = self.board_key(board, side_to_move);
        let key_history = |lane: i64| {
            first.select(
                key.slice_axis(1, lane, lane + 1),
                builder.fill(ElementType::U32, &[batch, capacity], 0),
            )
        };
        let hand_history = first.select(
            packed_own_hand(hand).reshape(&[batch, 1]),
            builder.fill(ElementType::S32, &[batch, capacity], 0),
        );
        let zeros = builder.fill(ElementType::S32, &[batch, capacity], 0);
        let legal = generate_legal_all(&self.tables, board, hand);
        let can_declare_win = self.can_declare_win(board, hand, side_to_move, &legal.is_in_check);
        PositionBatch {
            board: board.clone(),
            hand: hand.clone(),
            side_to_move: side_to_move.clone(),
            game_ply: game_ply.clone(),
            ply: builder.fill(ElementType::S32, &[batch], 0),
            board_keys_low: key_history(0),
            board_keys_high: key_history(1),
            hand_history,
            repetition_times: zeros.clone(),
            repetition_types: zeros,
            continuous_check: builder.fill(ElementType::S32, &[batch, 2], 0),
            legal_mask: legal.mask,
            is_in_check: legal.is_in_check,
            repetition_state: builder.fill(
                ElementType::S32,
                &[batch],
                RepetitionState::None as i32,
            ),
            can_declare_win,
        }
    }

    /// 手を適用した次の局面を返す。
    ///
    /// label は `S32 [B]` の MoveLabel の raw 値で、各バッチの合法手でなければならない。
    /// 合法でない手や、履歴の容量を超える手の結果は使えない（[履歴の容量](self#履歴の容量)）。
    /// 手数上限（`rsshogi::types::Ply::MAX` を含む）は利用側が管理し、上限に達した局面は適用対象から外す。
    pub fn apply_move(&self, position: &PositionBatch, label: &Tensor) -> PositionBatch {
        let builder = &self.builder;
        let batch = position.board.dims()[0];
        let capacity = self.history_capacity;
        let (moved_board, moved_hand) = self.apply(&position.board, &position.hand, label);
        let (board, hand) = flip(&moved_board, &moved_hand);
        let side_to_move = &position.side_to_move ^ 1;
        let game_ply = &position.game_ply + 1;
        let ply = &position.ply + 1;
        let legal = generate_legal_all(&self.tables, &board, &hand);

        // 指した側の連続王手の手数を更新する。
        let color = builder.iota(ElementType::S32, &[1, 2], 1);
        let is_mover = color.eq(position.side_to_move.reshape(&[batch, 1]));
        let gave_check = legal.is_in_check.reshape(&[batch, 1]);
        let continuous_check = is_mover.select(
            gave_check.select(&position.continuous_check + 2, 0),
            &position.continuous_check,
        );

        let key = self.board_key(&board, &side_to_move);
        let packed_hand = packed_own_hand(&hand);
        let repetition =
            self.repetition(position, &ply, &side_to_move, &key, &packed_hand, &continuous_check);

        let slot = builder.iota(ElementType::S32, &[1, capacity], 1).eq(ply.reshape(&[batch, 1]));
        let can_declare_win =
            self.can_declare_win(&board, &hand, &side_to_move, &legal.is_in_check);
        PositionBatch {
            board_keys_low: slot.select(key.slice_axis(1, 0, 1), &position.board_keys_low),
            board_keys_high: slot.select(key.slice_axis(1, 1, 2), &position.board_keys_high),
            hand_history: slot.select(packed_hand.reshape(&[batch, 1]), &position.hand_history),
            repetition_times: slot
                .select(repetition.times.reshape(&[batch, 1]), &position.repetition_times),
            repetition_types: slot
                .select(repetition.exact_kind.reshape(&[batch, 1]), &position.repetition_types),
            board,
            hand,
            side_to_move,
            game_ply,
            ply,
            continuous_check,
            legal_mask: legal.mask,
            is_in_check: legal.is_in_check,
            repetition_state: repetition.state,
            can_declare_win,
        }
    }

    /// 合法手生成と着手に使う定数テーブルを返す。
    pub(crate) fn tables(&self) -> &AttackTables {
        &self.tables
    }

    /// 手を盤面と持ち駒だけに適用し、相手の手番へ正規化した board と hand を返す。
    ///
    /// 盤面キー、千日手、連続王手、入玉宣言を計算しない。label の契約は [`Self::apply_move`] と同じ。
    pub(crate) fn apply_move_board(
        &self,
        board: &Tensor,
        hand: &Tensor,
        label: &Tensor,
    ) -> (Tensor, Tensor) {
        let (board, hand) = self.apply(board, hand, label);
        flip(&board, &hand)
    }

    /// 手番側の視点で手を盤面と持ち駒に適用する。手番の入れ替えは行わない。
    fn apply(&self, board: &Tensor, hand: &Tensor, label: &Tensor) -> (Tensor, Tensor) {
        let builder = &self.builder;
        let batch = board.dims()[0];
        let classes_per_kind = DIRECTION_CLASS_COUNT as i32;
        let class = label / Square::COUNT as i32;
        let to = label % Square::COUNT as i32;
        let is_drop = class.ge(2 * classes_per_kind);
        let promote = class.ge(classes_per_kind) & !&is_drop;
        let direction = &class % classes_per_kind;

        // 移動方向を逆にたどり、最初に駒がいるマスを移動元とする。
        // TPU ではスカラーの gather が遅いため、マスの one-hot との一致で盤上の値を参照する。
        // 盤外の候補（Square::COUNT）はどのマスとも一致しない。
        let square = builder.iota(ElementType::S32, &[1, N], 1);
        let sources = self.tables.source_rays.take(&(&direction * Square::COUNT as i32 + &to), 0);
        let rays = sources.dims()[1];
        let on_ray = sources.reshape(&[batch, rays, 1]).eq(square.reshape(&[1, 1, N]));
        let first = (on_ray & board.ne(0).reshape(&[batch, 1, N]))
            .any(&[2])
            .convert(ElementType::S32)
            .argmax(1);
        let candidate = builder.iota(ElementType::S32, &[1, rays], 1);
        let from = candidate.eq(first.reshape(&[batch, 1])).select(&sources, 0).sum(&[1]);
        let at = |sq: &Tensor| square.eq(sq.reshape(&[batch, 1])).select(board, 0).sum(&[1]);
        let piece = at(&from);
        let captured = at(&to);

        let moved = promote.select(&piece + i32::from(Piece::PROMOTE_OFFSET), &piece);
        let dropped = &class - (2 * classes_per_kind - 1);
        let placed = is_drop.select(&dropped, &moved);
        let vacated = square.eq(from.reshape(&[batch, 1])) & !is_drop.reshape(&[batch, 1]);
        let board = vacated.select(0, board);
        let board = square.eq(to.reshape(&[batch, 1])).select(placed.reshape(&[batch, 1]), &board);

        // 取った駒は成りを戻して手番側の持ち駒に加える。
        let promote_offset = i32::from(Piece::PROMOTE_OFFSET);
        let captured_type = &captured - OPPONENT;
        let base = captured_type
            .gt(promote_offset)
            .select(&captured_type - promote_offset, &captured_type);
        let kind = builder.iota(ElementType::S32, &[1, HAND], 1);
        let gain = kind.eq((&base - 1).reshape(&[batch, 1])) & captured.ne(0).reshape(&[batch, 1]);
        let spend = kind.eq((&class - 2 * classes_per_kind).reshape(&[batch, 1]))
            & is_drop.reshape(&[batch, 1]);
        let own = own_hand(hand) + gain.convert(ElementType::S32) - spend.convert(ElementType::S32);
        let hand = Tensor::concat(&[own.reshape(&[batch, 1, HAND]), hand.slice_axis(1, 1, 2)], 1);
        (board, hand)
    }
}

/// 盤面を 180 度回転して色を入れ替え、持ち駒の手番側と相手を入れ替える。
///
/// board は `S32 [B, 81]`、hand は `S32 [B, 2, 7]`。手番を渡した後の正規化局面になる。
pub fn flip(board: &Tensor, hand: &Tensor) -> (Tensor, Tensor) {
    let reversed = board.reverse(&[1]);
    let flipped = reversed.ne(0).select(&reversed ^ OPPONENT, 0);
    (flipped, hand.reverse(&[1]))
}

/// 手番側の持ち駒を `S32 [B, 7]` で返す。
fn own_hand(hand: &Tensor) -> Tensor {
    let batch = hand.dims()[0];
    hand.slice_axis(1, 0, 1).reshape(&[batch, HAND])
}

/// 手番側の持ち駒を、持ち駒履歴と同じ 1 個の整数に詰めて `S32 [B]` で返す。
fn packed_own_hand(hand: &Tensor) -> Tensor {
    let scales = HAND_FIELD_SHIFTS.map(|shift| 1 << shift);
    (own_hand(hand) * hand.builder().constant(&scales, &[1, HAND])).sum(&[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "unsupported entering king rule")]
    fn unsupported_entering_king_rule_panics() {
        let builder = Builder::new("unsupported_rule");
        let _ = PositionGraph::new(&builder, EnteringKingRule::Point24, 1);
    }
}
