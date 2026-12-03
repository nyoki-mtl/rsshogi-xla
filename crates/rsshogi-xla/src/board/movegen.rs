//! 合法手マスクと合法手の数を計算するグラフ。
//!
//! 盤上の遮りは「間のマス」の表と占有の行列積で数え、ピン、王手の回避、玉の移動先、
//! 打ち歩詰めをテンソル演算で判定する。
//! 打ち歩詰めは、打った歩の捕獲と相手玉の移動の可否を求めて判定する。

use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{File, HandPiece, Piece, PieceType, Rank, Square};

use crate::stablehlo::{ElementType, Tensor};

use super::attack_tables::{
    AttackTables, BETWEEN_LINE, NON_PROMOTE_MOVE, PADDED_SQUARES, PROMOTE_MOVE,
};

const N: i64 = Square::COUNT as i64;
const HAND: i64 = HandPiece::COUNT as i64;
const KING: i32 = PieceType::KING.raw() as i32;
const OPPONENT: i32 = Piece::COLOR_BIT as i32;
/// 合法手生成のバッチを切り上げる単位。TPU のベクトルのレーン数に当たる。
const LANES: i64 = 128;

/// 合法手生成の結果。
pub struct LegalMoves {
    /// `Pred [B, MoveLabel::COUNT]`。合法な行動ラベルが真になる。
    pub mask: Tensor,
    /// `Pred [B]`。手番側の玉が王手されているか。
    pub is_in_check: Tensor,
}

/// 正規化した局面の合法手マスクを計算する。
///
/// board は `S32 [B, 81]`、hand は `S32 [B, 2, 7]` の正規化した局面で、双方の玉が盤上にあることを前提にする。
/// 行動ラベルの空間は不成を含むため、rsshogi の `generate_legal_all` と同じ手の集合を返す。
///
/// B が 128 の倍数でなければ、先頭の局面を繰り返して 128 の倍数まで埋めて計算し、先頭の B 行を返す。
/// TPU でバッチの軸をベクトルのレーンに揃えるためで、小さい B では計算量が最大で 128 / B 倍になる。
pub fn generate_legal_all(tables: &AttackTables, board: &Tensor, hand: &Tensor) -> LegalMoves {
    let batch = board.dims()[0];
    let padded = padded_batch(batch);
    if padded == batch {
        return generate(tables, board, hand);
    }
    let moves = generate(tables, &pad_batch(board, padded), &pad_batch(hand, padded));
    LegalMoves {
        mask: moves.mask.slice_axis(0, 0, batch),
        is_in_check: moves.is_in_check.slice_axis(0, 0, batch),
    }
}

/// 正規化した局面ごとの合法手の数を `S32 [B]` で返す。
///
/// 局面とバッチの扱いは [`generate_legal_all`] と同じで、値はその合法手マスクの真の数に一致する。
/// 1 つの方向クラスと移動先に入る合法な移動元は、移動先から最も近い駒の 1 つに限られるため、
/// 盤上の移動は移動元、移動先、成りの組と行動ラベルが 1 対 1 に対応する。
/// 行動ラベルへの集約をせず、その組と駒打ちの数を直接足す。
pub fn count_legal_all(tables: &AttackTables, board: &Tensor, hand: &Tensor) -> Tensor {
    let batch = board.dims()[0];
    let padded = padded_batch(batch);
    if padded == batch {
        return legality(tables, board, hand).count();
    }
    legality(tables, &pad_batch(board, padded), &pad_batch(hand, padded))
        .count()
        .slice_axis(0, 0, batch)
}

/// B を [`LANES`] の倍数に切り上げる。
fn padded_batch(batch: i64) -> i64 {
    (batch + LANES - 1) / LANES * LANES
}

/// 先頭の局面を繰り返し、最初の軸を padded 行に埋める。
fn pad_batch(tensor: &Tensor, padded: i64) -> Tensor {
    let mut dims = tensor.dims().to_vec();
    dims[0] = padded - dims[0];
    Tensor::concat(&[tensor.clone(), tensor.slice_axis(0, 0, 1).broadcast_to(&dims)], 0)
}

/// 行動ラベルへ集約する前の、局面ごとの合法な手。
struct Legality {
    /// `Bf16 [B, 81, 81]`。移動元から移動先への合法な手の重み。
    /// 成らずに動けるなら [`NON_PROMOTE_MOVE`]、成って動けるなら [`PROMOTE_MOVE`] を足した値で、動けなければ 0。
    moves: Tensor,
    /// `Pred [B, 7, 81]`。持ち駒の種類ごとに、打てるマス。
    drops: Tensor,
    /// `S32 [B]`。手番側の玉に王手している駒の数。
    check_count: Tensor,
}

impl Legality {
    /// 盤上の移動の不成と成り、駒打ちの数を局面ごとに足す。
    fn count(&self) -> Tensor {
        let count = |legal: &Tensor| legal.convert(ElementType::S32).sum(&[1, 2]);
        let moves = self.moves.convert(ElementType::S32);
        count(&(&moves & i32::from(NON_PROMOTE_MOVE)).ne(0))
            + count(&(&moves & i32::from(PROMOTE_MOVE)).ne(0))
            + count(&self.drops)
    }
}

/// [`generate_legal_all`] の本体。バッチを埋めずに計算する。
fn generate(tables: &AttackTables, board: &Tensor, hand: &Tensor) -> LegalMoves {
    let batch = board.dims()[0];
    let legal = legality(tables, board, hand);
    // 1 回の行列積で、手の重みを方向クラスごとに足す。
    // 同じ移動先と方向クラスに入る移動元は 1 本の線上（8 マス以下）か桂の 1 マスなので、
    // 不成の数は 16 未満で成りの数と混ざらない。
    let counts = by_direction(tables, &legal.moves);
    let non_promote = (counts.convert(ElementType::S32) & (i32::from(PROMOTE_MOVE) - 1)).ne(0);
    let promote = counts.ge(f32::from(PROMOTE_MOVE));
    let mask = Tensor::concat(&[non_promote, promote, legal.drops], 1)
        .reshape(&[batch, MoveLabel::COUNT as i64]);
    LegalMoves { mask, is_in_check: legal.check_count.gt(0) }
}

/// 合法な盤上の移動と駒打ちを、行動ラベルへ集約する前の形で計算する。バッチを埋めずに計算する。
fn legality(tables: &AttackTables, board: &Tensor, hand: &Tensor) -> Legality {
    let builder = board.builder();
    let batch = board.dims()[0];
    let own = board.ge(1) & board.le(14);
    let opponent = board.ge(OPPONENT + 1);
    let occupied = board.ne(0);

    // [b, f, s]: f の駒が遮りを無視して s へ届く手の重みと、届くか。
    let weights = piece_reach(tables, board);
    let reach = weights.gt(0.0f32);
    let attack = &reach & blockers(tables, &occupied).eq(0);

    // 王手駒とピンは、玉へ届く相手の駒と、その駒と玉の間の占有の数から求める。
    let king_mask = board.eq(KING);
    let to_king = king_mask.reshape(&[batch, 1, N]);
    let king_lines = lines_from(tables, &king_mask);
    let between_king = king_lines.eq(f32::from(BETWEEN_LINE));
    let reach_king = &opponent & (&reach & &to_king).any(&[2]);
    let blockers_to_king =
        (&between_king & occupied.reshape(&[batch, 1, N])).convert(ElementType::S32).sum(&[2]);
    let checkers = &reach_king & blockers_to_king.eq(0);
    let check_count = checkers.convert(ElementType::S32).sum(&[1]);

    // ピン: 玉との間に手番側の駒が 1 枚だけある相手の走り駒。
    let pinners = reach_king & blockers_to_king.eq(1);
    let pinned_by = &between_king & pinners.reshape(&[batch, N, 1]) & own.reshape(&[batch, 1, N]);
    // ピン駒は、玉との間か玉から見て先の同じ線上へだけ動ける。
    let pinned = pinned_by.any(&[1]);

    // 王手の回避先: 王手駒を取るか、間に合駒をする。
    let checker_rows = checkers.reshape(&[batch, N, 1]);
    let block = (&checker_rows & &between_king).any(&[1]);
    let capture_or_block = &block | &checkers;
    let no_check = check_count.eq(0).reshape(&[batch, 1]);
    let single_check = check_count.eq(1).reshape(&[batch, 1]);
    let target_ok = &no_check | (&single_check & capture_or_block);
    let drop_target_ok = &no_check | (&single_check & block);

    // 玉の移動先は、玉を除いた占有で相手の利きを数える。
    let without_king = &occupied & !&king_mask;
    let attacked =
        (&reach & blockers(tables, &without_king).eq(0) & opponent.reshape(&[batch, N, 1]))
            .any(&[1]);

    // 移動元と移動先の条件を [B, 81] で組み合わせてから [B, 81, 81] に広げる。
    // 玉以外の手番側の駒は、ピンされていなければ王手の回避先へ、ピンされていれば玉の線上の回避先へ動ける。
    // ピン元より先のマスへは attack が届かないため、玉の線の全体を許してよい。
    // 玉は相手の利きのないマスへ動ける。どの駒も手番側の駒のあるマスへは動けない。
    let movers = &own & !&king_mask & !&pinned;
    let targets = !&own & &target_ok;
    let king_targets = !&own & !&attacked;
    let on_line = king_lines.gt(0.0f32);
    let other_ok = (movers.reshape(&[batch, N, 1]) | (pinned.reshape(&[batch, N, 1]) & on_line))
        & targets.reshape(&[batch, 1, N]);
    let king_ok = king_mask.reshape(&[batch, N, 1]) & king_targets.reshape(&[batch, 1, N]);
    // 合法な移動に、到達の表の不成と成りの重みを付ける。
    let moves = (&attack & (other_ok | king_ok)).select(&weights, 0.0f32);

    // 駒打ち。
    let empty = board.eq(0);
    let has_piece = hand.slice_axis(1, 0, 1).reshape(&[batch, HAND]).gt(0);
    let files = File::COUNT as i64;
    let ranks = Rank::COUNT as i64;
    let pawn_on_file = board
        .eq(1)
        .reshape(&[batch, files, ranks])
        .any(&[2])
        .reshape(&[batch, files, 1])
        .broadcast_to(&[batch, files, ranks])
        .reshape(&[batch, N]);
    let drops = empty.reshape(&[batch, 1, N])
        & has_piece.reshape(&[batch, HAND, 1])
        & tables.drop_allowed.reshape(&[1, HAND, N])
        & drop_target_ok.reshape(&[batch, 1, N]);
    let pawn_ok = !pawn_on_file;
    let pawn_drop = &pawn_ok & drops.slice_axis(1, 0, 1).reshape(&[batch, N]);
    let pawn_ok =
        pawn_ok & !pawn_drop_mates(tables, board, &own, &opponent, &reach, &attack, &pawn_drop);
    let other_drops = builder.fill(ElementType::Pred, &[batch, HAND - 1, N], true);
    let drop_ok = Tensor::concat(&[pawn_ok.reshape(&[batch, 1, N]), other_drops], 1);
    let drops = drops & drop_ok;
    Legality { moves, drops, check_count }
}

/// 駒コードと移動元ごとに、遮りを無視して届くマスへの手の重みを `Bf16 [B, 81, 81]` で返す。
///
/// 値は到達の表（[`AttackTables`] の reach）の値で、届かないマスは 0 になる。
/// 移動元ごとの駒コードの one-hot `[B, f, 32]` と到達の表 `[32, f, s]` を、
/// 移動元をバッチ次元にした行列積で引く。one-hot は 1 要素だけが 1 なので、和は表の値に一致する。
fn piece_reach(tables: &AttackTables, board: &Tensor) -> Tensor {
    let batch = board.dims()[0];
    let code = board.builder().iota(ElementType::S32, &[1, 1, Piece::COUNT as i64], 2);
    board
        .reshape(&[batch, N, 1])
        .eq(code)
        .convert(ElementType::Bf16)
        .dot_general(&tables.reach, (&[1], &[1]), (&[2], &[0]), ElementType::Bf16)
        .transpose(&[1, 0, 2])
}

/// 2 マスの間にある占有の数を `S32 [B, 81, 81]` で返す。
fn blockers(tables: &AttackTables, occupied: &Tensor) -> Tensor {
    square_rows(&tables.between_by_middle, occupied).convert(ElementType::S32)
}

/// 各バッチの 1 マス a から見た、各マス f と x の線上の位置関係を `F32 [B, f, x]` で返す。
///
/// square_mask は `Pred [B, 81]` で、各バッチで 1 マスだけが真になる。
/// 値は [`AttackTables`] の lines の表の値で、マスの one-hot との行列積で行を取り出す。
/// one-hot の行は 1 要素だけが 1 なので、和は表の値に一致する。
/// 値が [`BETWEEN_LINE`] のマスは、x が a と f の間にあるマスに一致する。
fn lines_from(tables: &AttackTables, square_mask: &Tensor) -> Tensor {
    square_rows(&tables.lines, square_mask)
}

/// `Pred [B, 81]` と 3 マスの表 `Bf16 [81, 81 * 88]` の行列積を `F32 [B, 81, 81]` で返す。
///
/// 出力を `[B, 81, 88]` にしてから最後の軸を 81 に切り出し、TPU で配置を変える reshape を避ける。
fn square_rows(table: &Tensor, squares: &Tensor) -> Tensor {
    let batch = squares.dims()[0];
    squares
        .convert(ElementType::Bf16)
        .dot_general(table, (&[], &[]), (&[1], &[0]), ElementType::F32)
        .reshape(&[batch, N, PADDED_SQUARES])
        .slice_axis(2, 0, N)
}

/// 移動元と移動先の重み `Bf16 [B, f, s]` を、方向クラスごとの和 `F32 [B, 10, s]` へ集約する。
fn by_direction(tables: &AttackTables, moves: &Tensor) -> Tensor {
    moves
        .dot_general(&tables.direction, (&[2], &[1]), (&[1], &[0]), ElementType::F32)
        .transpose(&[1, 2, 0])
}

/// 歩を打つと打ち歩詰めになるマスを `Pred [B, 81]` で返す。
///
/// pawn_drop は打ち歩詰めを除いて歩を打てるマス。
/// 歩打ちの王手は相手玉の正面への接触王手に限られるため、合駒による回避はなく、
/// 応手は玉以外の相手駒によるその歩の捕獲か、相手玉の移動（捕獲または逃げ）に限られる。
fn pawn_drop_mates(
    tables: &AttackTables,
    board: &Tensor,
    own: &Tensor,
    opponent: &Tensor,
    reach: &Tensor,
    attack: &Tensor,
    pawn_drop: &Tensor,
) -> Tensor {
    let builder = board.builder();
    let batch = board.dims()[0];
    let square = builder.iota(ElementType::S32, &[1, N], 1);
    let enemy_king_mask = board.eq(OPPONENT + KING);
    let enemy_king = enemy_king_mask.convert(ElementType::S32).argmax(1);
    // 相手玉の正面（rank が 1 大きいマス）に打つ歩だけが王手になる。
    let has_front = (&enemy_king % Rank::COUNT as i32).ne(Rank::COUNT as i32 - 1);
    let front = square.eq((&enemy_king + 1).reshape(&[batch, 1])) & has_front.reshape(&[batch, 1]);
    let candidate = &front & pawn_drop;

    let opponent_other = opponent & !&enemy_king_mask;
    let without_enemy_king = own | &opponent_other | &front;

    // 玉以外の相手駒による捕獲: 打った歩を含めた占有で相手玉へピンされていない駒だけが取れる。
    // 正面の歩と同筋の後方にある駒は、打った歩自身が間に入るためピンにならない。
    let between_enemy = lines_from(tables, &enemy_king_mask).eq(f32::from(BETWEEN_LINE));
    let reach_enemy_king = (reach & enemy_king_mask.reshape(&[batch, 1, N])).any(&[2]);
    let blockers_to_enemy_king = (&between_enemy & without_enemy_king.reshape(&[batch, 1, N]))
        .convert(ElementType::S32)
        .sum(&[2]);
    let pinners = own & reach_enemy_king & blockers_to_enemy_king.eq(1);
    let pinned = (&between_enemy & pinners.reshape(&[batch, N, 1])).any(&[1]);
    let attacks_front = (attack & front.reshape(&[batch, 1, N])).any(&[2]);
    let can_capture = (&opponent_other & attacks_front & !pinned).any(&[1]);

    // 相手玉の移動: 相手玉を除き打った歩を置いた占有で、自駒の利きがない隣接マスへ動けるか。
    // 相手玉が動けるのは、筋と段の差がともに 1 以下のマス。相手玉のマスは !opponent で除かれる。
    let ranks = Rank::COUNT as i32;
    let king_square = enemy_king.reshape(&[batch, 1]);
    let king_reach = (&square / ranks - &king_square / ranks).abs().le(1)
        & (&square % ranks - &king_square % ranks).abs().le(1);
    let king_targets = king_reach & !opponent;
    let attacked_by_own =
        (reach & blockers(tables, &without_enemy_king).eq(0) & own.reshape(&[batch, N, 1]))
            .any(&[1]);
    let can_escape = (king_targets & !attacked_by_own).any(&[1]);

    let mated = !(can_capture | can_escape);
    candidate & mated.reshape(&[batch, 1])
}
