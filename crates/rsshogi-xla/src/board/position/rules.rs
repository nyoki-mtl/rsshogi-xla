//! 千日手と入玉宣言の判定。

use rsshogi::types::{EnteringKingRule, PieceType, Rank, RepetitionState};

use crate::stablehlo::{ElementType, Tensor};

use super::{HAND, HAND_GUARDS, N, PositionBatch, PositionGraph, own_hand};

const NONE: i32 = RepetitionState::None as i32;
const WIN: i32 = RepetitionState::Win as i32;
const LOSE: i32 = RepetitionState::Lose as i32;
const DRAW: i32 = RepetitionState::Draw as i32;
const SUPERIOR: i32 = RepetitionState::Superior as i32;
const INFERIOR: i32 = RepetitionState::Inferior as i32;

/// 着手後の局面の千日手の判定結果。
pub(super) struct Repetition {
    /// `S32 [B]` の同一局面の出現回数。履歴に記録する。
    pub(super) times: Tensor,
    /// `S32 [B]` の完全一致の分類。履歴に記録する。
    pub(super) exact_kind: Tensor,
    /// `S32 [B]` の現局面の千日手の状態。
    pub(super) state: Tensor,
}

struct RepetitionMatches {
    /// `S32 [1, H]` の履歴の添字。
    index: Tensor,
    /// `Pred [B, H]` の、持ち駒が等しい、または優等の一致。
    superior: Tensor,
    /// `Pred [B, H]` の、持ち駒が等しい、または劣等の一致。
    inferior: Tensor,
}

impl RepetitionMatches {
    fn latest(&self, candidates: &Tensor) -> Tensor {
        candidates.select(&self.index, -1).reduce_max(&[1])
    }

    fn hand_kind(&self, selected: &Tensor, batch: i64) -> Tensor {
        let at = self.index.eq(selected.reshape(&[batch, 1]));
        (&at & &self.superior).any(&[1]).select(SUPERIOR, INFERIOR)
    }
}

impl PositionGraph {
    /// 着手後の局面の千日手を判定する。
    ///
    /// rsshogi と同じく、4 回目の完全一致では千日手を優先する。成立前は最も近い一致が
    /// 持ち駒の優劣ならその分類を返す。完全一致の回数と分類は、持ち駒の優劣とは独立して記録する。
    pub(super) fn repetition(
        &self,
        position: &PositionBatch,
        ply: &Tensor,
        side_to_move: &Tensor,
        key: &Tensor,
        hand: &Tensor,
        continuous_check: &Tensor,
    ) -> Repetition {
        let matches = self.repetition_matches(position, ply, key, hand, None);
        let exact = matches.latest(&(&matches.superior & &matches.inferior));
        let nearest = matches.latest(&(&matches.superior | &matches.inferior));
        let (times, exact_kind) =
            self.exact_repetition(position, ply, side_to_move, continuous_check, &exact);
        let hand_kind = matches.hand_kind(&nearest, ply.dims()[0]);
        let state = times.ge(3).select(&exact_kind, nearest.gt(&exact).select(hand_kind, NONE));
        Repetition { times, exact_kind, state }
    }

    /// depth 手以内で最も近い同一盤面の反復の分類と、その局面までの手数を返す。
    ///
    /// rsshogi の `Position::repetition_state_with_distance` と同じ判定で、4 手以上の偶数手だけを
    /// 遡り、depth と [`PositionBatch::ply`] の小さい方を上限とする。持ち駒が等しければ連続王手から
    /// Win、Lose、Draw を、優劣があれば Superior か Inferior を返し、出現回数は問わない。
    /// 4 回目の同一局面でも、depth の外側の一致は返さない。
    /// 探索木の根からの深さを渡すと、根以降に閉じた反復だけを周期とともに得られる。
    ///
    /// depth は `S32 [B]`。戻り値は RepetitionState の判別値の `S32 [B]`（一致がなければ None）と、
    /// 一致した局面までの手数の `S32 [B]`（一致がなければ 0）。
    pub fn repetition_state_with_distance(
        &self,
        position: &PositionBatch,
        depth: &Tensor,
    ) -> (Tensor, Tensor) {
        let batch = position.ply.dims()[0];
        let key = Tensor::concat(
            &[&position.board_keys_low, &position.board_keys_high]
                .map(|keys| keys.take_rows(&position.ply).reshape(&[batch, 1])),
            1,
        );
        let hand = position.hand_history.take_rows(&position.ply);
        let matches = self.repetition_matches(position, &position.ply, &key, &hand, Some(depth));
        let nearest = matches.latest(&(&matches.superior | &matches.inferior));
        let at = matches.index.eq(nearest.reshape(&[batch, 1]));
        let equal = (&at & &matches.superior & &matches.inferior).any(&[1]);
        let (_, exact_kind) = self.exact_repetition(
            position,
            &position.ply,
            &position.side_to_move,
            &position.continuous_check,
            &nearest,
        );
        let found = nearest.ge(0);
        let kind = equal.select(exact_kind, matches.hand_kind(&nearest, batch));
        (found.select(kind, NONE), found.select(&position.ply - nearest, 0))
    }

    /// ply 手目の局面（盤面と手番のキー key、手番側の持ち駒を詰めた値 hand）について、
    /// position の履歴から盤面が一致し、持ち駒を比較できる候補を求める。
    ///
    /// 4 手以上前の偶数手の局面のうち、持ち駒が等しいか優劣がつくものを対象にする。
    /// limit を渡すと、その手数より遠い局面を対象から外す。
    fn repetition_matches(
        &self,
        position: &PositionBatch,
        ply: &Tensor,
        key: &Tensor,
        hand: &Tensor,
        limit: Option<&Tensor>,
    ) -> RepetitionMatches {
        let builder = &self.builder;
        let batch = ply.dims()[0];
        let capacity = self.history_capacity;
        let index = builder.iota(ElementType::S32, &[1, capacity], 1);
        let distance = ply.reshape(&[batch, 1]) - &index;
        let mut valid = distance.ge(4) & (&distance % 2).eq(0);
        if let Some(limit) = limit {
            valid = valid & distance.le(limit.reshape(&[batch, 1]));
        }
        let key_eq = position.board_keys_low.eq(key.slice_axis(1, 0, 1))
            & position.board_keys_high.eq(key.slice_axis(1, 1, 2));
        // 各欄にガードビットを立ててから引くと、欄ごとの差は 1 以上になり上の欄から借りない。
        // ガードビットが残るのは、その欄で more の枚数が less 以上のときに限る。
        let covers = |more: &Tensor, less: &Tensor| {
            (((more | HAND_GUARDS) - less) & HAND_GUARDS).eq(HAND_GUARDS)
        };
        let current = hand.reshape(&[batch, 1]);
        let valid = valid & key_eq;
        let superior = &valid & covers(&current, &position.hand_history);
        let inferior = &valid & covers(&position.hand_history, &current);
        RepetitionMatches { index, superior, inferior }
    }

    fn exact_repetition(
        &self,
        position: &PositionBatch,
        ply: &Tensor,
        side_to_move: &Tensor,
        continuous_check: &Tensor,
        nearest: &Tensor,
    ) -> (Tensor, Tensor) {
        let batch = ply.dims()[0];
        let index = self.builder.iota(ElementType::S32, &[1, self.history_capacity], 1);
        let at = index.eq(nearest.reshape(&[batch, 1]));
        let previous_times = at.select(&position.repetition_times, 0).sum(&[1]);
        let previous_kind = at.select(&position.repetition_types, 0).sum(&[1]);

        let distance = ply - nearest;
        let color = self.builder.iota(ElementType::S32, &[1, 2], 1);
        let checks_of = |player: &Tensor| {
            color.eq(player.reshape(&[batch, 1])).select(continuous_check, 0).sum(&[1])
        };
        let us = checks_of(side_to_move);
        let them = checks_of(&(side_to_move ^ 1));
        let base = distance.le(&us).select(LOSE, distance.le(&them).select(WIN, DRAW));
        let repeated_kind = (previous_times.gt(0) & base.ne(&previous_kind)).select(DRAW, &base);
        let found = nearest.ge(0);
        (found.select(previous_times + 1, 0), found.select(repeated_kind, NONE))
    }

    /// 手番側が入玉宣言で勝てるかを `Pred [B]` で返す。
    ///
    /// 27 点法では、玉が敵陣にあり、敵陣の自駒が玉を含めて 11 枚以上、王手されておらず、
    /// 敵陣の駒と持ち駒の点数が先手 28 点、後手 27 点以上のときに宣言できる。
    pub(super) fn can_declare_win(
        &self,
        board: &Tensor,
        hand: &Tensor,
        side_to_move: &Tensor,
        is_in_check: &Tensor,
    ) -> Tensor {
        let builder = &self.builder;
        let batch = board.dims()[0];
        if self.entering_king_rule == EnteringKingRule::None {
            return builder.fill(ElementType::Pred, &[batch], false);
        }
        let king = i32::from(PieceType::KING.raw());
        let square = builder.iota(ElementType::S32, &[1, N], 1);
        let camp = (&square % Rank::COUNT as i32).le(2);
        let own = board.ge(1) & board.le(14);
        let count = |mask: Tensor| (mask & &camp).convert(ElementType::S32).sum(&[1]);
        let pieces = count(own);
        let majors = count(board.eq(5) | board.eq(6) | board.eq(13) | board.eq(14));
        let king_in_camp = (board.eq(king) & &camp).any(&[1]);
        let weights = builder.constant(&[1, 1, 1, 1, 5, 5, 1], &[1, HAND]);
        let hand_points = (own_hand(hand) * weights).sum(&[1]);
        let points = hand_points + &pieces + majors * 4 - king_in_camp.convert(ElementType::S32);
        let required = side_to_move.eq(0).select(28, 27);
        !is_in_check & king_in_camp & pieces.ge(11) & points.ge(&required)
    }
}
