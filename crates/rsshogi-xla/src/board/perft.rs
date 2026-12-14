//! 指定した局面から depth 手で到達する葉の数（perft）をデバイス上で数えるグラフと駆動部。
//!
//! rsshogi の perft と同じく手順前後を区別し、depth 1 では合法手の数をそのまま足す（bulk counting）。
//! 盤面キー、千日手、入玉宣言は葉の数に関係しないため計算しない。
//!
//! # 段のバッファ
//!
//! 同じ深さの局面を、正規化した board、hand と合法手マスクの組で `[R, ...]` の段のバッファに並べる。
//! 行数 R は容量 F に 1 回に読む親の数 B を足した値で、先頭の count 行が有効になる。
//! dynamic_slice は開始位置を範囲内へ丸めるため、F 行目より手前から B 行を読んでも同じ行を読み直さないように、
//! バッファに B 行の余白を持たせる。
//!
//! [`perft_expand_program`] は親の段の offset 行目から順に、子の局面を新しい段へ書き込む。
//! 1 回に B 行の親を読み、子の合計が C 以下に収まる先頭の親だけを展開する。
//! 1 つの親の子を 2 回に分けないため、子の段は書き込む前に C 行の空きを確かめるだけで溢れない。
//! 子の段に C 行の空きがなくなるか、親を読み終えると止まり、次に読む親の位置を返す。
//! [`perft_count_program`] は段の全局面の子を同じ手順で作り、子の合法手の数を足す。
//!
//! [`Perft`] はホストからこの 2 つを呼び、段のバッファをデバイス上に置いたまま深さ優先で受け渡す。
//! ホストが読むのは各実行の件数だけで、葉の数は u64 で足す。

use rsshogi::board::Position;
use rsshogi::labels::policy::MoveLabel;
use rsshogi::types::{EnteringKingRule, HandPiece, Square};

use crate::pjrt::{Buffer, Client, Executable, Result};
use crate::stablehlo::{Builder, ElementType, Tensor};

use super::movegen::{count_legal_all, generate_legal_all};
use super::position::{NormalizedPosition, PositionGraph};

const N: i64 = Square::COUNT as i64;
const HAND: i64 = HandPiece::COUNT as i64;
const LABELS: i64 = MoveLabel::COUNT as i64;
/// 行動ラベルのクラスの数。ラベルはクラス * 81 + 移動先になる。
const CLASSES: i64 = LABELS / N;
/// 将棋の局面の合法手の最大数。
const MAX_LEGAL_MOVES: i64 = 593;

/// perft の参照局面と、depth ごとの葉の数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerftReference {
    /// 局面の名前。
    pub name: &'static str,
    /// 局面の SFEN。
    pub sfen: &'static str,
    /// (depth, 葉の数) の組。
    pub nodes: &'static [(u8, u64)],
}

impl PerftReference {
    /// 名前から参照局面を返す。
    pub fn find(name: &str) -> Option<&'static Self> {
        PERFT_REFERENCES.iter().find(|reference| reference.name == name)
    }

    /// depth の葉の数の参照値を返す。
    pub fn nodes_at(&self, depth: u8) -> Option<u64> {
        self.nodes.iter().find(|(d, _)| *d == depth).map(|(_, nodes)| *nodes)
    }
}

/// rsshogi 1.3.0 の `board::perft` と同じ参照局面と参照値。
pub const PERFT_REFERENCES: &[PerftReference] = &[
    PerftReference {
        name: "startpos",
        sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        nodes: &[(1, 30), (2, 900), (3, 25_470), (4, 719_731), (5, 19_861_490), (6, 547_581_517)],
    },
    PerftReference {
        name: "bench_opening",
        sfen: "lnsgkgsnl/1r7/p1ppp1bpp/1p3pp2/7P1/2P6/PP1PPPP1P/1B3S1R1/LNSGKG1NL b - 9",
        nodes: &[(4, 1_307_221)],
    },
    PerftReference {
        name: "bench_tactical",
        sfen: "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        nodes: &[(3, 4_809_015)],
    },
];

/// 段のバッファと 1 回の展開の大きさ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerftConfig {
    /// 1 回に読む親の局面の数 B。
    pub parents: i64,
    /// 1 回に作る子の局面の数 C。合法手生成のバッチになる。
    pub children: i64,
    /// 段のバッファの容量 F。
    pub capacity: i64,
}

impl PerftConfig {
    /// 段のバッファの行数 R（F + B）を返す。
    pub fn rows(&self) -> i64 {
        self.capacity + self.parents
    }

    fn validate(&self) {
        assert!(self.parents > 0, "parents must be positive");
        assert!(
            self.children >= MAX_LEGAL_MOVES,
            "children must hold the legal moves of any position"
        );
        assert!(self.capacity >= self.children, "capacity must hold one expansion");
    }
}

/// 親の合法手を、子の局面の (親, 行動) の列に詰めた結果。
pub struct CompactedMoves {
    /// `S32` のスカラーで、展開した先頭の親の数。
    pub consumed: Tensor,
    /// `S32` のスカラーで、詰めた手の数。
    pub total: Tensor,
    /// `S32 [C]` の各手の親の行。
    pub parent: Tensor,
    /// `S32 [C]` の各手の MoveLabel の raw 値。
    pub label: Tensor,
    /// `Pred [C]` の、total より前の有効な手か。
    pub valid: Tensor,
}

/// 親の合法手マスクの真の位置を、親の順、ラベルの昇順に capacity 個の列へ詰める。
///
/// mask は `Pred [B, MoveLabel::COUNT]`。手の数の累積が capacity 以下の先頭の親だけを詰め、
/// 1 つの親の手を途中で切らない。capacity は 1 つの局面の合法手の最大数以上とする。
/// 無効な位置（total 以降）は先頭の手と同じ親と行動を指す。手がなければ値は使えない。
pub fn compact_legal_moves(mask: &Tensor, capacity: i64) -> CompactedMoves {
    let builder = mask.builder();
    let batch = mask.dims()[0];
    let counts = mask.convert(ElementType::S32).sum(&[1]);
    let inclusive = inclusive_scan(&counts, 0);
    let taken = inclusive.le(capacity as i32);
    let consumed = taken.convert(ElementType::S32).sum(&[0]);
    let total = taken.select(&counts, 0).sum(&[0]);
    let exclusive = &inclusive - &counts;

    let slot = builder.iota(ElementType::S32, &[capacity], 0);
    let valid = slot.lt(&total);
    let slot = valid.select(&slot, 0);
    let has_moves = total.gt(0);
    // 累積が slot 以下の親の数が、slot 番目の手の親の行になる。
    let before = taken.reshape(&[1, batch])
        & inclusive.reshape(&[1, batch]).le(slot.reshape(&[capacity, 1]));
    let parent = has_moves.select(before.convert(ElementType::S32).sum(&[1]), 0);
    let rank = &slot - exclusive.take(&parent, 0);

    // 親の中の順位から、クラスと移動先を順に求める。
    let class_counts = mask.reshape(&[batch, CLASSES, N]).convert(ElementType::S32).sum(&[2]);
    let class_inclusive = inclusive_scan(&class_counts, 1);
    let parent_inclusive = class_inclusive.take(&parent, 0);
    let parent_exclusive = (&class_inclusive - &class_counts).take(&parent, 0);
    let rank_column = rank.reshape(&[capacity, 1]);
    let class =
        has_moves.select(parent_inclusive.le(&rank_column).convert(ElementType::S32).sum(&[1]), 0);
    let class_column = class.reshape(&[capacity, 1]);
    let classes = builder.iota(ElementType::S32, &[1, CLASSES], 1);
    let start = classes.eq(&class_column).select(&parent_exclusive, 0).sum(&[1]);
    let row = mask.reshape(&[batch * CLASSES, N]).take(&(&parent * CLASSES as i32 + &class), 0);
    let row_inclusive = inclusive_scan(&row.convert(ElementType::S32), 1);
    let offset = (&rank - &start).reshape(&[capacity, 1]);
    let to = has_moves.select(row_inclusive.le(&offset).convert(ElementType::S32).sum(&[1]), 0);
    CompactedMoves { consumed, total, parent, label: class * N as i32 + to, valid }
}

/// S32 のテンソルの axis 番目の次元の累積和を、シフトと加算で求める。
///
/// TPU の行列積は f32 の被演算子を bf16 で扱い、256 を超える整数が丸められるため使わない。
fn inclusive_scan(tensor: &Tensor, axis: usize) -> Tensor {
    let builder = tensor.builder();
    let length = tensor.dims()[axis];
    let mut result = tensor.clone();
    let mut shift = 1;
    while shift < length {
        let mut dims = tensor.dims().to_vec();
        dims[axis] = shift;
        let shifted = Tensor::concat(
            &[builder.fill(ElementType::S32, &dims, 0), result.slice_axis(axis, 0, length - shift)],
            axis,
        );
        result = result + shifted;
        shift *= 2;
    }
    result
}

/// 展開した子の局面。
struct Children {
    moves: CompactedMoves,
    board: Tensor,
    hand: Tensor,
}

/// 段のバッファの offset 行目から B 行の親を読み、子の局面を作る。
fn expand_chunk(
    graph: &PositionGraph,
    config: &PerftConfig,
    level: &[Tensor],
    count: &Tensor,
    offset: &Tensor,
) -> Children {
    let builder = count.builder();
    let parents = config.parents;
    let zero = builder.scalar(ElementType::S32, 0);
    let board = level[0].dynamic_slice(&[offset.clone(), zero.clone()], &[parents, N]);
    let hand =
        level[1].dynamic_slice(&[offset.clone(), zero.clone(), zero.clone()], &[parents, 2, HAND]);
    let mask = level[2].dynamic_slice(&[offset.clone(), zero], &[parents, LABELS]);
    let valid = builder.iota(ElementType::S32, &[parents], 0).lt(count - offset);
    let mask = valid.reshape(&[parents, 1]) & mask;
    let moves = compact_legal_moves(&mask, config.children);
    let (board, hand) = graph.apply_move_board(
        &board.take(&moves.parent, 0),
        &hand.take(&moves.parent, 0),
        &moves.label,
    );
    Children { moves, board, hand }
}

fn level_parameters(builder: &Builder, config: &PerftConfig) -> Vec<Tensor> {
    let rows = config.rows();
    vec![
        builder.parameter(ElementType::S32, &[rows, N]),
        builder.parameter(ElementType::S32, &[rows, 2, HAND]),
        builder.parameter(ElementType::Pred, &[rows, LABELS]),
    ]
}

fn perft_graph(builder: &Builder) -> PositionGraph {
    // 履歴と入玉宣言は使わず、定数テーブルと着手だけを使う。
    PositionGraph::new(builder, EnteringKingRule::None, 1)
}

/// 1 局面から段のバッファを作る module の MLIR テキストを返す。
///
/// 引数は正規化した board `S32 [1, 81]`、hand `S32 [1, 2, 7]`。
/// 戻り値は段のバッファの board `S32 [R, 81]`、hand `S32 [R, 2, 7]`、mask `Pred [R, MoveLabel::COUNT]` で、
/// 先頭の 1 行が入力の局面になる。
///
/// # Panics
///
/// config が [`PerftConfig`] の制約を満たさない場合に panic する。
pub fn perft_root_program(config: &PerftConfig) -> String {
    config.validate();
    let builder = Builder::new("perft_root");
    let board = builder.parameter(ElementType::S32, &[1, N]);
    let hand = builder.parameter(ElementType::S32, &[1, 2, HAND]);
    let graph = perft_graph(&builder);
    let mask = generate_legal_all(graph.tables(), &board, &hand).mask;
    let rest = config.rows() - 1;
    builder.build(&[
        Tensor::concat(&[board, builder.fill(ElementType::S32, &[rest, N], 0)], 0),
        Tensor::concat(&[hand, builder.fill(ElementType::S32, &[rest, 2, HAND], 0)], 0),
        Tensor::concat(&[mask, builder.fill(ElementType::Pred, &[rest, LABELS], false)], 0),
    ])
}

/// 段のバッファの子を新しい段のバッファへ書き込む module の MLIR テキストを返す。
///
/// 引数は段のバッファの board、hand、mask、有効な行数 count `S32 []`、最初に読む親の行 offset `S32 []`。
/// 戻り値は子の段のバッファの board、hand、mask、その有効な行数 `S32 []`、次に読む親の行 `S32 []`。
/// 次に読む親の行が count より小さければ、子の段に空きがなくなって止まっている。
/// 親を読み終えた場合、無効な行も展開済みに数えるため、次に読む親の行は count を超えることがある。
///
/// # Panics
///
/// config が [`PerftConfig`] の制約を満たさない場合に panic する。
pub fn perft_expand_program(config: &PerftConfig) -> String {
    config.validate();
    let builder = Builder::new("perft_expand");
    let level = level_parameters(&builder, config);
    let count = builder.parameter(ElementType::S32, &[]);
    let offset = builder.parameter(ElementType::S32, &[]);
    let graph = perft_graph(&builder);
    let rows = config.rows();
    let init = [
        offset,
        builder.scalar(ElementType::S32, 0),
        builder.fill(ElementType::S32, &[rows, N], 0),
        builder.fill(ElementType::S32, &[rows, 2, HAND], 0),
        builder.fill(ElementType::Pred, &[rows, LABELS], false),
    ];
    let capacity = (config.capacity - config.children) as i32;
    let result = builder.while_loop(
        &init,
        |state| state[0].lt(&count) & state[1].le(capacity),
        |state| {
            let children = expand_chunk(&graph, config, &level, &count, &state[0]);
            let mask = generate_legal_all(graph.tables(), &children.board, &children.hand).mask;
            let zero = builder.scalar(ElementType::S32, 0);
            let at = &state[1];
            vec![
                &state[0] + &children.moves.consumed,
                at + &children.moves.total,
                state[2].dynamic_update_slice(&children.board, &[at.clone(), zero.clone()]),
                state[3].dynamic_update_slice(
                    &children.hand,
                    &[at.clone(), zero.clone(), zero.clone()],
                ),
                state[4].dynamic_update_slice(&mask, &[at.clone(), zero]),
            ]
        },
    );
    builder.build(&[
        result[2].clone(),
        result[3].clone(),
        result[4].clone(),
        result[1].clone(),
        result[0].clone(),
    ])
}

/// 段のバッファの全局面の子の合法手の数を足す module の MLIR テキストを返す。
///
/// 引数は段のバッファの board、hand、mask、有効な行数 count `S32 []`。
/// 戻り値は葉の数 `S64 []`。段の局面から depth 2 の perft の合計になる。
/// 子の合法手は [`count_legal_all`] で数え、合法手マスクを作らない。
///
/// # Panics
///
/// config が [`PerftConfig`] の制約を満たさない場合に panic する。
pub fn perft_count_program(config: &PerftConfig) -> String {
    config.validate();
    let builder = Builder::new("perft_count");
    let level = level_parameters(&builder, config);
    let count = builder.parameter(ElementType::S32, &[]);
    let graph = perft_graph(&builder);
    let init = [builder.scalar(ElementType::S32, 0), builder.scalar(ElementType::S64, 0i64)];
    let result = builder.while_loop(
        &init,
        |state| state[0].lt(&count),
        |state| {
            let children = expand_chunk(&graph, config, &level, &count, &state[0]);
            let legal = count_legal_all(graph.tables(), &children.board, &children.hand);
            let leaves = children.moves.valid.select(&legal, 0).sum(&[0]);
            vec![&state[0] + &children.moves.consumed, &state[1] + leaves.convert(ElementType::S64)]
        },
    );
    builder.build(&[result[1].clone()])
}

/// perft の結果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerftRun {
    /// 葉の数。
    pub nodes: u64,
    /// グラフを実行した回数。
    pub executions: u64,
}

/// コンパイル済みの perft のグラフを持ち、ホストから段を受け渡して葉を数える。
pub struct Perft {
    root: Executable,
    expand: Executable,
    count: Executable,
}

impl Perft {
    /// config の 3 つの module をコンパイルする。
    ///
    /// # Errors
    ///
    /// コンパイルに失敗した場合にエラーを返す。
    ///
    /// # Panics
    ///
    /// config が [`PerftConfig`] の制約を満たさない場合に panic する。
    pub fn new(client: &Client, config: &PerftConfig) -> Result<Self> {
        Ok(Self {
            root: client.compile(&perft_root_program(config))?,
            expand: client.compile(&perft_expand_program(config))?,
            count: client.compile(&perft_count_program(config))?,
        })
    }

    /// position から depth 手で到達する葉の数を数える。
    ///
    /// position は双方の玉が盤上にある局面とする。
    ///
    /// # Errors
    ///
    /// 転送または実行に失敗した場合にエラーを返す。
    ///
    /// # Panics
    ///
    /// depth が 0 の場合に panic する。
    pub fn run(&self, client: &Client, position: &Position, depth: u8) -> Result<PerftRun> {
        assert!(depth > 0, "depth must be positive");
        let normalized = NormalizedPosition::from_position(position);
        let board = client.buffer_from_host(&normalized.board, &[1, N])?;
        let hand = client.buffer_from_host(&normalized.hand_values(), &[1, 2, HAND])?;
        let level = self.root.execute(&[&board, &hand])?;
        let mut run = PerftRun { nodes: 0, executions: 1 };
        let count = client.buffer_from_host(&[1i32], &[])?;
        run.nodes = self.nodes(client, &level, &count, 1, depth, &mut run.executions)?;
        Ok(run)
    }

    /// 段の count 行の局面から depth 手の葉の数を数える。
    fn nodes(
        &self,
        client: &Client,
        level: &[Buffer],
        count: &Buffer,
        rows: i32,
        depth: u8,
        executions: &mut u64,
    ) -> Result<u64> {
        if depth == 2 {
            *executions += 1;
            let leaves = self.count.execute(&[&level[0], &level[1], &level[2], count])?;
            return Ok(u64::try_from(leaves[0].to_host::<i64>()?[0]).expect("leaf count"));
        }
        let mut nodes = 0;
        let mut offset = 0;
        while offset < rows {
            let start = client.buffer_from_host(&[offset], &[])?;
            *executions += 1;
            let mut children =
                self.expand.execute(&[&level[0], &level[1], &level[2], count, &start])?;
            offset = children[4].to_host::<i32>()?[0];
            let child_count = children.swap_remove(3);
            let child_rows = child_count.to_host::<i32>()?[0];
            children.truncate(3);
            nodes += if depth == 1 {
                child_rows as u64
            } else {
                self.nodes(client, &children, &child_count, child_rows, depth - 1, executions)?
            };
        }
        Ok(nodes)
    }
}
