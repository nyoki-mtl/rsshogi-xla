//! 合法手生成と着手の適用に使う定数テーブル。
//!
//! すべて手番側から見た正規化座標で定義する。
//! マスは rsshogi の Square と同じ file * 9 + rank で、手番側の駒は rank が小さくなる向きへ進む。
//! 表はホストで作り、[`AttackTables::new`] でグラフの定数として配置する。

use rsshogi::labels::policy::MoveLabelClass;
use rsshogi::types::{File, HandPiece, Piece, Rank, Square};

use crate::stablehlo::{Builder, ElementType, Tensor};

/// 盤上の移動方向のクラス数（成りを含まない）。MoveLabelClass の Up から Up2Right に当たる。
pub const DIRECTION_CLASS_COUNT: usize = MoveLabelClass::UpPromote as usize;

/// [`build_lines`] の値。x が a と b の間にある。
pub(crate) const BETWEEN_LINE: u8 = 1;
/// [`build_lines`] の値。b が a と x の間にあり、a から見て x が b の先にある。
pub(crate) const BEYOND_LINE: u8 = 2;
/// [`build_reach`] の重み。手番側の駒が成らずに動ける。
pub(crate) const NON_PROMOTE_MOVE: u8 = 1;
/// [`build_reach`] の重み。手番側の駒が成って動ける。
pub(crate) const PROMOTE_MOVE: u8 = 16;

const N: i64 = Square::COUNT as i64;

/// 3 マスの表の最後の軸を 0 で埋めた長さ。
///
/// TPU は `[B, 81, 81]` の最後の 2 軸のうち最後の軸を 8 行のタイルに並べ、81 を 88 に切り上げる。
/// 行列積の出力 `[B, 81 * 88]` を `[B, 81, 88]` にする reshape は配置を変えずに済む。
pub(crate) const PADDED_SQUARES: i64 = 88;

/// 合法手生成と着手の適用に使う定数をグラフへ配置したもの。
///
/// 定数は作成した領域とその内側でだけ使えるため、最上位の領域で作成する。
pub struct AttackTables {
    /// `Bf16 [32, 81, 81]`。[`build_reach`] の表。
    pub(crate) reach: Tensor,
    /// `Bf16 [81, 81 * 88]`。[x, a * 88 + b] が a と b の間の x を表す。
    pub(crate) between_by_middle: Tensor,
    /// `Bf16 [81, 81 * 88]`。[`build_lines`] の表。
    pub(crate) lines: Tensor,
    /// `Bf16 [81, 81, DIRECTION_CLASS_COUNT]`。移動元と移動先の方向クラスの one-hot。
    pub(crate) direction: Tensor,
    /// `Pred [7, 81]`。行き所のない駒にならずに打てるマス。
    pub(crate) drop_allowed: Tensor,
    /// `S32 [DIRECTION_CLASS_COUNT * 81, 8]`。[`build_source_rays`] の表。
    pub(crate) source_rays: Tensor,
}

impl AttackTables {
    /// builder の現在の領域に定数を配置する。
    pub fn new(builder: &Builder) -> Self {
        let codes = Piece::COUNT as i64;
        let classes = DIRECTION_CLASS_COUNT as i64;
        Self {
            reach: builder.constant(&build_reach(), &[codes, N, N]).convert(ElementType::Bf16),
            between_by_middle: square_table(builder, &middle_first(&build_between())),
            lines: square_table(builder, &build_lines()),
            direction: builder
                .constant(&build_direction_one_hot(), &[N, N, classes])
                .convert(ElementType::Bf16),
            drop_allowed: builder
                .constant(&build_drop_allowed(), &[HandPiece::COUNT as i64, N])
                .ne(0),
            source_rays: builder.constant(&build_source_rays(), &[classes * N, 8]),
        }
    }
}

/// `[81, 81, 81]` の表の最後の軸を [`PADDED_SQUARES`] に埋め、`Bf16 [81, 81 * 88]` の定数にする。
fn square_table(builder: &Builder, table: &[u8]) -> Tensor {
    let squares = Square::COUNT;
    let padded = PADDED_SQUARES as usize;
    let mut values = vec![0u8; squares * squares * padded];
    for (row, chunk) in table.chunks_exact(squares).enumerate() {
        values[row * padded..row * padded + squares].copy_from_slice(chunk);
    }
    builder.constant(&values, &[N, N * PADDED_SQUARES]).convert(ElementType::Bf16)
}

/// `[a, b, x]` の表を `[x, a, b]` に並べ替える。
fn middle_first(table: &[u8]) -> Vec<u8> {
    let squares = Square::COUNT;
    let mut values = vec![0u8; table.len()];
    for (index, &value) in table.iter().enumerate() {
        let (ab, x) = (index / squares, index % squares);
        values[x * squares * squares + ab] = value;
    }
    values
}

const ORTHOGONAL: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
const DIAGONAL: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
const GOLD_STEPS: [(i32, i32); 6] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)];
const SILVER_STEPS: [(i32, i32); 5] = [(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)];
const KING_STEPS: [(i32, i32); 8] =
    [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

fn square(file: i32, rank: i32) -> Option<usize> {
    let on_board =
        (0..File::COUNT as i32).contains(&file) && (0..Rank::COUNT as i32).contains(&rank);
    on_board.then(|| (file * Rank::COUNT as i32 + rank) as usize)
}

fn file_of(sq: usize) -> i32 {
    (sq / Rank::COUNT) as i32
}

fn rank_of(sq: usize) -> i32 {
    (sq % Rank::COUNT) as i32
}

/// 筋と段の変化量。
type Offset = (i32, i32);

/// 手番側の駒種（1 から 14）の一歩の移動と走りの方向を返す。
fn movement(piece_type: u8) -> (Vec<Offset>, Vec<Offset>) {
    match piece_type {
        1 => (vec![(0, -1)], vec![]),
        2 => (vec![], vec![(0, -1)]),
        3 => (vec![(-1, -2), (1, -2)], vec![]),
        4 => (SILVER_STEPS.to_vec(), vec![]),
        5 => (vec![], DIAGONAL.to_vec()),
        6 => (vec![], ORTHOGONAL.to_vec()),
        7 | 9..=12 => (GOLD_STEPS.to_vec(), vec![]),
        8 => (KING_STEPS.to_vec(), vec![]),
        13 => (ORTHOGONAL.to_vec(), DIAGONAL.to_vec()),
        14 => (DIAGONAL.to_vec(), ORTHOGONAL.to_vec()),
        _ => (vec![], vec![]),
    }
}

/// 駒コードと移動元から、遮りを無視して届くマスを列挙する。
fn reachable(code: usize, from: usize) -> Vec<usize> {
    let opponent = code & Piece::COLOR_BIT as usize != 0;
    let (steps, slides) = movement((code & 15) as u8);
    let orient = |(df, dr): (i32, i32)| if opponent { (df, -dr) } else { (df, dr) };
    let (file, rank) = (file_of(from), rank_of(from));
    let mut squares = Vec::new();
    for (df, dr) in steps.into_iter().map(orient) {
        squares.extend(square(file + df, rank + dr));
    }
    for (df, dr) in slides.into_iter().map(orient) {
        let mut distance = 1;
        while let Some(sq) = square(file + df * distance, rank + dr * distance) {
            squares.push(sq);
            distance += 1;
        }
    }
    squares
}

/// 駒コード、移動元、移動先ごとに、遮りを無視して届く手の重みを持つ表。
///
/// 形状は [32, 81, 81]。届かなければ 0 になる。
/// 手番側の駒は、成らずに動けるなら [`NON_PROMOTE_MOVE`]、成って動けるなら [`PROMOTE_MOVE`] を足した値になる。
/// 成りと不成の可否は駒種と移動元と移動先の段だけで決まる。相手の駒は届けば 1 になる。
pub(crate) fn build_reach() -> Vec<u8> {
    let mut reach = vec![0u8; Piece::COUNT * Square::COUNT * Square::COUNT];
    for code in 0..Piece::COUNT {
        for from in 0..Square::COUNT {
            for to in reachable(code, from) {
                let weight = if code & Piece::COLOR_BIT as usize == 0 {
                    move_weight(code as u8, from, to)
                } else {
                    1
                };
                reach[(code * Square::COUNT + from) * Square::COUNT + to] = weight;
            }
        }
    }
    reach
}

/// 手番側の駒種が from から to へ動く手の重み。
///
/// 歩から飛車は、移動元か移動先が敵陣（1 段目から 3 段目）なら成れる。
/// 歩と香の 1 段目、桂の 1 段目と 2 段目への移動は、行き所のない駒になるため成るしかない。
fn move_weight(piece_type: u8, from: usize, to: usize) -> u8 {
    let promotable = (1..=6).contains(&piece_type) && (rank_of(from) <= 2 || rank_of(to) <= 2);
    let must_promote = match piece_type {
        1 | 2 => rank_of(to) == 0,
        3 => rank_of(to) <= 1,
        _ => false,
    };
    let non_promote = if must_promote { 0 } else { NON_PROMOTE_MOVE };
    non_promote + if promotable { PROMOTE_MOVE } else { 0 }
}

/// 2 マスの間にあるマスの表。
///
/// 形状は [81, 81, 81] で、[a, b, x] は a と b が縦、横、斜めの同一線上にあり、
/// x がその間（両端を除く）にあるとき 1 になる。
pub(crate) fn build_between() -> Vec<u8> {
    let mut table = vec![0u8; Square::COUNT * Square::COUNT * Square::COUNT];
    for a in 0..Square::COUNT {
        for b in 0..Square::COUNT {
            let df = file_of(b) - file_of(a);
            let dr = rank_of(b) - rank_of(a);
            let aligned = df == 0 || dr == 0 || df.abs() == dr.abs();
            if a == b || !aligned {
                continue;
            }
            let (sf, sr) = (df.signum(), dr.signum());
            let distance = df.abs().max(dr.abs());
            for step in 1..distance {
                let x = square(file_of(a) + sf * step, rank_of(a) + sr * step)
                    .expect("squares between two board squares are on the board");
                table[(a * Square::COUNT + b) * Square::COUNT + x] = 1;
            }
        }
    }
    table
}

/// 3 マスの線上の位置関係の表。
///
/// 形状は [81, 81, 81] で、[a, b, x] は x が a と b の間にあるとき [`BETWEEN_LINE`]、
/// b が a と x の間にあるとき [`BEYOND_LINE`]、それ以外は 0 になる。
/// a を玉の位置とすると、1 行で各マス b と玉の間と、玉から見て b の先を得られる。
pub(crate) fn build_lines() -> Vec<u8> {
    let between = build_between();
    let at = |a: usize, b: usize, x: usize| (a * Square::COUNT + b) * Square::COUNT + x;
    let mut table = vec![0u8; between.len()];
    for a in 0..Square::COUNT {
        for b in 0..Square::COUNT {
            for x in 0..Square::COUNT {
                if between[at(a, b, x)] != 0 {
                    table[at(a, b, x)] = BETWEEN_LINE;
                } else if between[at(a, x, b)] != 0 {
                    table[at(a, b, x)] = BEYOND_LINE;
                }
            }
        }
    }
    table
}

/// 移動元と移動先から MoveLabel の方向クラス（0 から 9）を返す。
///
/// rsshogi の classify_normal_move と同じ規則で分類する。
pub fn direction_class(from: usize, to: usize) -> usize {
    let dir_x = file_of(from) - file_of(to);
    let dir_y = rank_of(to) - rank_of(from);
    match (dir_x, dir_y) {
        (0, y) if y < 0 => 0,
        (-1, -2) => 8,
        (1, -2) => 9,
        (x, y) if y < 0 && x < 0 => 1,
        (_, y) if y < 0 => 2,
        (x, 0) if x < 0 => 3,
        (_, 0) => 4,
        (0, _) => 5,
        (x, _) if x < 0 => 6,
        _ => 7,
    }
}

/// 移動元、移動先、方向クラスの one-hot 表。
///
/// 形状は [81, 81, DIRECTION_CLASS_COUNT]。移動元と移動先が同じマスの行は 0 になる。
pub(crate) fn build_direction_one_hot() -> Vec<u8> {
    let mut table = vec![0u8; Square::COUNT * Square::COUNT * DIRECTION_CLASS_COUNT];
    for from in 0..Square::COUNT {
        for to in (0..Square::COUNT).filter(|&to| to != from) {
            let class = direction_class(from, to);
            table[(from * Square::COUNT + to) * DIRECTION_CLASS_COUNT + class] = 1;
        }
    }
    table
}

/// 持ち駒の種類とマスごとに、行き所のない駒にならず打てるか。
///
/// 形状は [7, 81]。持ち駒の順は歩、香、桂、銀、角、飛、金。
pub(crate) fn build_drop_allowed() -> Vec<u8> {
    let mut table = vec![0u8; HandPiece::COUNT * Square::COUNT];
    for hand_index in 0..HandPiece::COUNT {
        for sq in 0..Square::COUNT {
            let minimum_rank = match hand_index {
                0 | 1 => 1,
                2 => 2,
                _ => 0,
            };
            table[hand_index * Square::COUNT + sq] = u8::from(rank_of(sq) >= minimum_rank);
        }
    }
    table
}

/// 方向クラスと移動先から、移動元の候補を移動先に近い順に並べた表。
///
/// 形状は [DIRECTION_CLASS_COUNT, 81, 8]。候補がない位置は Square::COUNT（盤外）で埋める。
/// 桂馬の 2 クラスは候補を 1 つだけ持つ。
pub(crate) fn build_source_rays() -> Vec<i32> {
    let mut table = vec![Square::COUNT as i32; DIRECTION_CLASS_COUNT * Square::COUNT * 8];
    for class in 0..DIRECTION_CLASS_COUNT {
        // 移動の向き (df, dr) を逆にたどると移動元へ向かう。
        let (df, dr, slides) = match class {
            0 => (0, -1, true),
            1 => (1, -1, true),
            2 => (-1, -1, true),
            3 => (1, 0, true),
            4 => (-1, 0, true),
            5 => (0, 1, true),
            6 => (1, 1, true),
            7 => (-1, 1, true),
            8 => (1, -2, false),
            _ => (-1, -2, false),
        };
        for to in 0..Square::COUNT {
            let limit = if slides { 8 } else { 1 };
            for distance in 1..=limit {
                let source = square(file_of(to) - df * distance, rank_of(to) - dr * distance);
                let Some(source) = source else { break };
                table[(class * Square::COUNT + to) * 8 + distance as usize - 1] = source as i32;
            }
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flag(table: &[u8], code: usize, from: usize, to: usize) -> u8 {
        table[(code * Square::COUNT + from) * Square::COUNT + to]
    }

    #[test]
    fn reach_follows_piece_movement() {
        let table = build_reach();
        let sq = |file: i32, rank: i32| square(file, rank).unwrap();
        // 手番側の歩は 1 段上だけに届く。
        assert_eq!(flag(&table, 1, sq(4, 4), sq(4, 3)), 1);
        assert_eq!(flag(&table, 1, sq(4, 4), sq(4, 5)), 0);
        // 相手の歩は 1 段下へ届く。
        assert_eq!(flag(&table, 17, sq(4, 4), sq(4, 5)), 1);
        assert_eq!(flag(&table, 17, sq(4, 4), sq(4, 3)), 0);
        // 飛車は遮りを無視すると同じ筋と段のすべてに届く。
        let rook_reach = (0..Square::COUNT).filter(|&to| flag(&table, 6, sq(4, 4), to) != 0);
        assert_eq!(rook_reach.count(), 16);
        // 桂馬は 2 段上の左右だけに届く。
        let knight_reach = (0..Square::COUNT).filter(|&to| flag(&table, 3, sq(4, 4), to) != 0);
        assert_eq!(knight_reach.collect::<Vec<_>>(), vec![sq(3, 2), sq(5, 2)]);
    }

    #[test]
    fn reach_weights_promotion_choices() {
        let table = build_reach();
        let sq = |file: i32, rank: i32| square(file, rank).unwrap();
        let both = NON_PROMOTE_MOVE + PROMOTE_MOVE;
        // 歩は 3 段目へ成りと不成の両方で動け、1 段目へは成るしかない。
        assert_eq!(flag(&table, 1, sq(4, 3), sq(4, 2)), both);
        assert_eq!(flag(&table, 1, sq(4, 1), sq(4, 0)), PROMOTE_MOVE);
        // 香の 1 段目、桂の 2 段目は成るしかなく、桂の 3 段目は両方を選べる。
        assert_eq!(flag(&table, 2, sq(0, 8), sq(0, 0)), PROMOTE_MOVE);
        assert_eq!(flag(&table, 2, sq(0, 8), sq(0, 1)), both);
        assert_eq!(flag(&table, 3, sq(4, 3), sq(3, 1)), PROMOTE_MOVE);
        assert_eq!(flag(&table, 3, sq(4, 4), sq(3, 2)), both);
        // 銀は敵陣から出る移動でも成れる。金と成駒、玉は成れない。
        assert_eq!(flag(&table, 4, sq(4, 2), sq(3, 3)), both);
        assert_eq!(flag(&table, 7, sq(4, 3), sq(4, 2)), NON_PROMOTE_MOVE);
        assert_eq!(flag(&table, 8, sq(4, 3), sq(4, 2)), NON_PROMOTE_MOVE);
        assert_eq!(flag(&table, 14, sq(4, 3), sq(4, 0)), NON_PROMOTE_MOVE);
        // 敵陣に関わらない移動は成れず、相手の駒は届けば 1 になる。
        assert_eq!(flag(&table, 6, sq(4, 4), sq(4, 8)), NON_PROMOTE_MOVE);
        assert_eq!(flag(&table, 17, sq(4, 7), sq(4, 8)), 1);
    }

    #[test]
    fn between_marks_interior_squares_only() {
        let table = build_between();
        let sq = |file: i32, rank: i32| square(file, rank).unwrap();
        let interior = |a: usize, b: usize| {
            (0..Square::COUNT)
                .filter(|&x| table[(a * Square::COUNT + b) * Square::COUNT + x] != 0)
                .collect::<Vec<_>>()
        };
        assert_eq!(interior(sq(0, 0), sq(0, 3)), vec![sq(0, 1), sq(0, 2)]);
        assert_eq!(interior(sq(0, 0), sq(2, 2)), vec![sq(1, 1)]);
        assert!(interior(sq(0, 0), sq(1, 2)).is_empty());
        assert!(interior(sq(4, 4), sq(4, 5)).is_empty());
    }

    #[test]
    fn lines_mark_between_and_beyond() {
        let table = build_lines();
        let sq = |file: i32, rank: i32| square(file, rank).unwrap();
        let at = |a: usize, b: usize, x: usize| table[(a * Square::COUNT + b) * Square::COUNT + x];
        // 玉が (4, 8)、駒が (4, 5) なら、間は (4, 6) と (4, 7)、玉から見た先は (4, 4) から (4, 0)。
        assert_eq!(at(sq(4, 8), sq(4, 5), sq(4, 6)), BETWEEN_LINE);
        assert_eq!(at(sq(4, 8), sq(4, 5), sq(4, 2)), BEYOND_LINE);
        assert_eq!(at(sq(4, 8), sq(4, 5), sq(4, 5)), 0);
        assert_eq!(at(sq(4, 8), sq(4, 5), sq(3, 4)), 0);
        // 斜めの線も同じ。
        assert_eq!(at(sq(0, 8), sq(2, 6), sq(4, 4)), BEYOND_LINE);
        assert_eq!(at(sq(0, 8), sq(2, 6), sq(1, 7)), BETWEEN_LINE);
    }

    #[test]
    fn lines_between_matches_between_table() {
        // 合法手生成は、玉の行の BETWEEN_LINE を間のマスの表の行として使う。
        let lines = build_lines();
        let between = build_between();
        for (index, (&line, &inside)) in lines.iter().zip(&between).enumerate() {
            assert_eq!(line == BETWEEN_LINE, inside != 0, "index {index}");
        }
    }

    #[test]
    fn source_rays_start_next_to_the_destination() {
        let table = build_source_rays();
        let sq = |file: i32, rank: i32| square(file, rank).unwrap() as i32;
        let ray = |class: usize, to: usize| &table[(class * Square::COUNT + to) * 8..][..8];
        // 上へ動く手の移動元は移動先の下側に並ぶ。
        assert_eq!(&ray(0, sq(4, 6) as usize)[..3], &[sq(4, 7), sq(4, 8), Square::COUNT as i32]);
        // 桂馬の移動元は 2 段下にある。
        assert_eq!(direction_class(sq(4, 4) as usize, sq(5, 2) as usize), 8);
        assert_eq!(ray(8, sq(5, 2) as usize)[0], sq(4, 4));
    }
}
