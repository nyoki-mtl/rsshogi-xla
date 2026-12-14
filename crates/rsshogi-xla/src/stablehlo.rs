//! StableHLO の MLIR テキストを組み立てる構築層。
//!
//! [`Builder`] は 1 つの module と main 関数を持ち、[`Tensor`] への演算を
//! 現在の領域へ命令として追加する。
//! 命令は MLIR の generic 形式で出力し、PJRT プラグインの版が異なっても同じ構文で解析させる。
//!
//! 形状の不一致や領域外の値の使用は、グラフ構築時の誤りとして panic する。
//!
//! # Examples
//!
//! ```
//! use rsshogi_xla::stablehlo::{Builder, ElementType};
//!
//! let builder = Builder::new("add_one");
//! let x = builder.parameter(ElementType::S32, &[4]);
//! let y = &x + 1;
//! let text = builder.build(&[y]);
//! assert!(text.contains("stablehlo.add"));
//! ```

use std::cell::RefCell;
use std::fmt::{self, Write as _};
use std::ops;
use std::rc::Rc;

/// テンソルの要素型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementType {
    /// 真偽値（MLIR の i1）。
    Pred,
    /// 符号付き 8 ビット整数。
    S8,
    /// 符号付き 32 ビット整数。
    S32,
    /// 符号付き 64 ビット整数。
    S64,
    /// 符号なし 8 ビット整数。
    U8,
    /// 符号なし 32 ビット整数。
    U32,
    /// 符号なし 64 ビット整数。
    U64,
    /// bfloat16。
    Bf16,
    /// IEEE 754 binary16。
    F16,
    /// 32 ビット浮動小数点数。
    F32,
}

impl ElementType {
    fn mlir(self) -> &'static str {
        match self {
            Self::Pred => "i1",
            Self::S8 => "i8",
            Self::S32 => "i32",
            Self::S64 => "i64",
            Self::U8 => "ui8",
            Self::U32 => "ui32",
            Self::U64 => "ui64",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    fn compare_type(self) -> &'static str {
        match self {
            Self::Pred | Self::U8 | Self::U32 | Self::U64 => "UNSIGNED",
            Self::S8 | Self::S32 | Self::S64 => "SIGNED",
            Self::F16 | Self::Bf16 | Self::F32 => "FLOAT",
        }
    }

    /// 浮動小数点型かどうかを返す。
    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32)
    }

    /// 1 要素のビット数。真偽値は 1 とする。
    pub fn bit_width(self) -> u32 {
        match self {
            Self::Pred => 1,
            Self::S8 | Self::U8 => 8,
            Self::F16 | Self::Bf16 => 16,
            Self::S32 | Self::U32 | Self::F32 => 32,
            Self::S64 | Self::U64 => 64,
        }
    }

    fn literal(self, value: Literal) -> String {
        match (self, value) {
            (Self::Pred, Literal::Int(v)) => (v != 0).to_string(),
            (Self::Pred, Literal::Float(v)) => (v != 0.0).to_string(),
            (Self::F16 | Self::Bf16 | Self::F32, Literal::Int(v)) => format!("{:.17e}", v as f64),
            // MLIR は非有限の浮動小数点数を 16 進のビット表現で受け付ける。
            (Self::F32, Literal::Float(v)) if !v.is_finite() => {
                format!("0x{:08X}", (v as f32).to_bits())
            }
            (Self::Bf16, Literal::Float(v)) if !v.is_finite() => {
                format!("0x{:04X}", (v as f32).to_bits() >> 16)
            }
            (Self::F16, Literal::Float(v)) if !v.is_finite() => {
                let sign = u16::from(v.is_sign_negative()) << 15;
                let bits = if v.is_nan() { 0x7e00 } else { 0x7c00 };
                format!("0x{:04X}", sign | bits)
            }
            (Self::F16 | Self::Bf16 | Self::F32, Literal::Float(v)) => format!("{v:.17e}"),
            (_, Literal::Int(v)) => v.to_string(),
            (_, Literal::Float(v)) => panic!("float literal {v} for integer type {self:?}"),
        }
    }
}

/// 行列積の両入力に指定する StableHLO の精度設定。
///
/// 実際の計算方法はバックエンドが決める。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DotPrecision {
    /// バックエンド既定の精度。
    #[default]
    Default,
    /// 高精度を要求する。
    High,
    /// バックエンドが提供する最高精度を要求する。
    Highest,
}

impl DotPrecision {
    fn mlir(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::High => "HIGH",
            Self::Highest => "HIGHEST",
        }
    }
}

/// スカラー定数の値。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Literal {
    /// 整数値。真偽値型では 0 以外を真とする。
    Int(i64),
    /// 浮動小数点値。
    Float(f64),
}

impl From<i32> for Literal {
    fn from(value: i32) -> Self {
        Self::Int(value.into())
    }
}

impl From<u32> for Literal {
    fn from(value: u32) -> Self {
        Self::Int(value.into())
    }
}

impl From<i64> for Literal {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<bool> for Literal {
    fn from(value: bool) -> Self {
        Self::Int(value.into())
    }
}

impl From<f32> for Literal {
    fn from(value: f32) -> Self {
        Self::Float(value.into())
    }
}

/// ホストの配列から定数を作れる要素型。
pub trait HostElement: Copy {
    /// 対応するテンソルの要素型。
    const ELEMENT_TYPE: ElementType;

    /// リトルエンディアンのバイト列を追加する。
    fn push_le_bytes(self, bytes: &mut Vec<u8>);
}

macro_rules! impl_host_element {
    ($($ty:ty => $element:ident),* $(,)?) => {
        $(
            impl HostElement for $ty {
                const ELEMENT_TYPE: ElementType = ElementType::$element;

                fn push_le_bytes(self, bytes: &mut Vec<u8>) {
                    bytes.extend_from_slice(&self.to_le_bytes());
                }
            }
        )*
    };
}

impl_host_element! {
    i8 => S8,
    i32 => S32,
    i64 => S64,
    u8 => U8,
    u32 => U32,
    u64 => U64,
    f32 => F32,
}

/// 要素型と静的な形状。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorType {
    element: ElementType,
    dims: Vec<i64>,
}

impl TensorType {
    /// 要素型と形状からテンソル型を作る。
    pub fn new(element: ElementType, dims: &[i64]) -> Self {
        assert!(dims.iter().all(|&dim| dim >= 0), "negative dimension in {dims:?}");
        Self { element, dims: dims.to_vec() }
    }

    /// 要素型を返す。
    pub fn element(&self) -> ElementType {
        self.element
    }

    /// 形状を返す。
    pub fn dims(&self) -> &[i64] {
        &self.dims
    }

    /// 要素数を返す。
    pub fn element_count(&self) -> i64 {
        self.dims.iter().product()
    }

    fn with_element(&self, element: ElementType) -> Self {
        Self { element, dims: self.dims.clone() }
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tensor<")?;
        for dim in &self.dims {
            write!(f, "{dim}x")?;
        }
        write!(f, "{}>", self.element.mlir())
    }
}

/// reduce に使う 2 項演算。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    /// 総和。
    Add,
    /// 最大値。
    Max,
    /// 最小値。
    Min,
    /// 論理積またはビット積。
    And,
    /// 論理和またはビット和。
    Or,
    /// 排他的論理和。
    Xor,
}

impl ReduceOp {
    fn op_name(self) -> &'static str {
        match self {
            Self::Add => "stablehlo.add",
            Self::Max => "stablehlo.maximum",
            Self::Min => "stablehlo.minimum",
            Self::And => "stablehlo.and",
            Self::Or => "stablehlo.or",
            Self::Xor => "stablehlo.xor",
        }
    }
}

struct Block {
    id: usize,
    lines: Vec<String>,
}

struct State {
    name: String,
    parameters: Vec<TensorType>,
    blocks: Vec<Block>,
    next_value: usize,
    next_block: usize,
}

/// StableHLO の module を組み立てる。
///
/// 複製したハンドルは同じ module を共有する。
#[derive(Clone)]
pub struct Builder {
    state: Rc<RefCell<State>>,
}

impl Builder {
    /// 空の main 関数を持つ module を作る。name は module の名前に使う。
    pub fn new(name: &str) -> Self {
        let valid_start =
            name.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_');
        assert!(
            valid_start && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
            "module name must be an identifier: {name}"
        );
        let state = State {
            name: name.to_owned(),
            parameters: Vec::new(),
            blocks: vec![Block { id: 0, lines: Vec::new() }],
            next_value: 0,
            next_block: 1,
        };
        Self { state: Rc::new(RefCell::new(state)) }
    }

    /// main 関数の引数を追加する。引数は追加した順に並ぶ。
    ///
    /// # Panics
    ///
    /// 領域の構築中に呼んだ場合に panic する。
    pub fn parameter(&self, element: ElementType, dims: &[i64]) -> Tensor {
        let mut state = self.state.borrow_mut();
        assert_eq!(state.blocks.len(), 1, "parameters must be added at the top level");
        let index = state.parameters.len();
        let ty = TensorType::new(element, dims);
        state.parameters.push(ty.clone());
        Tensor { builder: self.clone(), name: format!("%arg{index}").into(), ty, block: 0 }
    }

    /// 指定した値で埋めた定数を作る。
    pub fn fill(&self, element: ElementType, dims: &[i64], value: impl Into<Literal>) -> Tensor {
        let ty = TensorType::new(element, dims);
        let attr = format!("{{value = dense<{}> : {ty}}}", element.literal(value.into()));
        self.op("stablehlo.constant", &[], &attr, ty)
    }

    /// スカラー定数を作る。
    pub fn scalar(&self, element: ElementType, value: impl Into<Literal>) -> Tensor {
        self.fill(element, &[], value)
    }

    /// ホストの配列から定数を作る。data は行優先で並べる。
    ///
    /// # Panics
    ///
    /// data の長さが dims の要素数と一致しない場合に panic する。
    pub fn constant<T: HostElement>(&self, data: &[T], dims: &[i64]) -> Tensor {
        let ty = TensorType::new(T::ELEMENT_TYPE, dims);
        assert_eq!(data.len() as i64, ty.element_count(), "constant data does not match {ty}");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &value in data {
            value.push_le_bytes(&mut bytes);
        }
        let mut hex = String::with_capacity(bytes.len() * 2 + 2);
        hex.push_str("0x");
        for byte in bytes {
            write!(hex, "{byte:02X}").expect("writing to a String does not fail");
        }
        self.op("stablehlo.constant", &[], &format!("{{value = dense<\"{hex}\"> : {ty}}}"), ty)
    }

    /// 真偽値の配列から定数を作る。
    pub fn constant_pred(&self, data: &[bool], dims: &[i64]) -> Tensor {
        let bytes = data.iter().map(|&value| u8::from(value)).collect::<Vec<_>>();
        self.constant(&bytes, dims).ne(0)
    }

    /// dimension 軸に沿って 0, 1, 2, ... を並べたテンソルを作る。
    pub fn iota(&self, element: ElementType, dims: &[i64], dimension: usize) -> Tensor {
        assert!(dimension < dims.len(), "iota dimension {dimension} out of range for {dims:?}");
        let ty = TensorType::new(element, dims);
        self.op("stablehlo.iota", &[], &format!("{{iota_dimension = {dimension} : i64}}"), ty)
    }

    /// cond が真の間 body を繰り返し、最後の状態を返す。
    ///
    /// cond と body は現在の状態を受け取る。
    /// body は init と同じ型の値を同じ順に返す。
    pub fn while_loop(
        &self,
        init: &[Tensor],
        cond: impl FnOnce(&[Tensor]) -> Tensor,
        body: impl FnOnce(&[Tensor]) -> Vec<Tensor>,
    ) -> Vec<Tensor> {
        assert!(!init.is_empty(), "while_loop requires at least one state tensor");
        let types = init.iter().map(|tensor| tensor.ty.clone()).collect::<Vec<_>>();
        let cond_region = self.region(&types, |args| {
            let predicate = cond(args);
            assert_eq!(
                predicate.ty,
                TensorType::new(ElementType::Pred, &[]),
                "while condition must be a scalar pred"
            );
            vec![predicate]
        });
        let body_region = self.region(&types, |args| {
            let next = body(args);
            let next_types = next.iter().map(|tensor| tensor.ty.clone()).collect::<Vec<_>>();
            assert_eq!(next_types, types, "while body must return the loop state types");
            next
        });
        let operands = init.iter().collect::<Vec<_>>();
        self.multi_op("stablehlo.while", &operands, &[cond_region, body_region], "", &types)
    }

    /// 0 から count - 1 までの添字で body を繰り返す。
    ///
    /// body は添字（S32 のスカラー）と状態を受け取り、次の状態を返す。
    pub fn fori_loop(
        &self,
        count: i32,
        init: &[Tensor],
        body: impl FnOnce(&Tensor, &[Tensor]) -> Vec<Tensor>,
    ) -> Vec<Tensor> {
        let mut state = vec![self.scalar(ElementType::S32, 0)];
        state.extend_from_slice(init);
        let mut result = self.while_loop(
            &state,
            |args| args[0].lt(count),
            |args| {
                let mut next = vec![&args[0] + 1];
                next.extend(body(&args[0], &args[1..]));
                next
            },
        );
        result.remove(0);
        result
    }

    /// main 関数の戻り値を指定し、module の MLIR テキストを返す。
    ///
    /// # Panics
    ///
    /// 領域の構築中に呼んだ場合、または出力が他の領域の値の場合に panic する。
    pub fn build(&self, outputs: &[Tensor]) -> String {
        for output in outputs {
            self.check_operand(output);
        }
        let state = self.state.borrow();
        assert_eq!(state.blocks.len(), 1, "build must be called at the top level");
        let mut text = String::new();
        let arguments = state
            .parameters
            .iter()
            .enumerate()
            .map(|(index, ty)| format!("%arg{index}: {ty}"))
            .collect::<Vec<_>>()
            .join(", ");
        let result_types = join_types(outputs.iter().map(|tensor| &tensor.ty));
        writeln!(text, "module @{} {{", state.name).expect("write to String");
        writeln!(text, "  func.func public @main({arguments}) -> ({result_types}) {{")
            .expect("write to String");
        for line in &state.blocks[0].lines {
            writeln!(text, "    {line}").expect("write to String");
        }
        let names = outputs.iter().map(|tensor| &*tensor.name).collect::<Vec<_>>().join(", ");
        writeln!(text, "    \"func.return\"({names}) : ({result_types}) -> ()")
            .expect("write to String");
        text.push_str("  }\n}\n");
        text
    }

    fn check_operand(&self, tensor: &Tensor) {
        assert!(Rc::ptr_eq(&self.state, &tensor.builder.state), "tensor from another builder");
        let state = self.state.borrow();
        assert!(
            state.blocks.iter().any(|block| block.id == tensor.block),
            "tensor {} is used outside of its region",
            tensor.name
        );
    }

    fn current_block(&self) -> usize {
        self.state.borrow().blocks.last().expect("at least the main block").id
    }

    fn push_line(&self, line: String) {
        self.state
            .borrow_mut()
            .blocks
            .last_mut()
            .expect("at least the main block")
            .lines
            .push(line);
    }

    fn next_value(&self) -> String {
        let mut state = self.state.borrow_mut();
        let name = format!("%v{}", state.next_value);
        state.next_value += 1;
        name
    }

    fn op(&self, name: &str, operands: &[&Tensor], attrs: &str, ty: TensorType) -> Tensor {
        self.multi_op(name, operands, &[], attrs, std::slice::from_ref(&ty)).remove(0)
    }

    fn multi_op(
        &self,
        name: &str,
        operands: &[&Tensor],
        regions: &[String],
        attrs: &str,
        result_types: &[TensorType],
    ) -> Vec<Tensor> {
        for operand in operands {
            self.check_operand(operand);
        }
        let value = self.next_value();
        let operand_names =
            operands.iter().map(|tensor| &*tensor.name).collect::<Vec<_>>().join(", ");
        let operand_types = join_types(operands.iter().map(|tensor| &tensor.ty));
        let mut line = if result_types.len() == 1 {
            format!("{value} = \"{name}\"({operand_names})")
        } else {
            format!("{value}:{} = \"{name}\"({operand_names})", result_types.len())
        };
        if !regions.is_empty() {
            write!(line, " ({})", regions.join(", ")).expect("write to String");
        }
        if !attrs.is_empty() {
            write!(line, " {attrs}").expect("write to String");
        }
        let results = join_types(result_types.iter());
        if result_types.len() == 1 {
            write!(line, " : ({operand_types}) -> {results}").expect("write to String");
        } else {
            write!(line, " : ({operand_types}) -> ({results})").expect("write to String");
        }
        self.push_line(line);
        let block = self.current_block();
        result_types
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                let name = if result_types.len() == 1 {
                    value.clone()
                } else {
                    format!("{value}#{index}")
                };
                Tensor { builder: self.clone(), name: name.into(), ty: ty.clone(), block }
            })
            .collect()
    }

    /// 引数を持つ領域を組み立て、generic 形式のテキストを返す。
    fn region(&self, arg_types: &[TensorType], f: impl FnOnce(&[Tensor]) -> Vec<Tensor>) -> String {
        struct RegionGuard {
            state: Rc<RefCell<State>>,
            id: usize,
            committed: bool,
        }

        impl Drop for RegionGuard {
            fn drop(&mut self) {
                if !self.committed {
                    let mut state = self.state.borrow_mut();
                    if state.blocks.last().is_some_and(|block| block.id == self.id) {
                        state.blocks.pop();
                    }
                }
            }
        }

        let id = {
            let mut state = self.state.borrow_mut();
            let id = state.next_block;
            state.next_block += 1;
            state.blocks.push(Block { id, lines: Vec::new() });
            id
        };
        let mut guard = RegionGuard { state: Rc::clone(&self.state), id, committed: false };
        let args = arg_types
            .iter()
            .enumerate()
            .map(|(index, ty)| Tensor {
                builder: self.clone(),
                name: format!("%b{id}_{index}").into(),
                ty: ty.clone(),
                block: id,
            })
            .collect::<Vec<_>>();
        let results = f(&args);
        for result in &results {
            self.check_operand(result);
        }
        let names = results.iter().map(|tensor| &*tensor.name).collect::<Vec<_>>().join(", ");
        let types = join_types(results.iter().map(|tensor| &tensor.ty));
        self.push_line(format!("\"stablehlo.return\"({names}) : ({types}) -> ()"));
        guard.committed = true;
        let block = self.state.borrow_mut().blocks.pop().expect("region block");
        assert_eq!(block.id, id, "unbalanced region construction");
        let header = args
            .iter()
            .map(|tensor| format!("{}: {}", tensor.name, tensor.ty))
            .collect::<Vec<_>>()
            .join(", ");
        let mut text = format!("{{\n^bb0({header}):\n");
        for line in block.lines {
            writeln!(text, "  {line}").expect("write to String");
        }
        text.push('}');
        text
    }

    fn scalar_region(&self, element: ElementType, op: ReduceOp, count: usize) -> String {
        let scalar = TensorType::new(element, &[]);
        let types = vec![scalar.clone(); 2 * count];
        self.region(&types, |args| {
            (0..count)
                .map(|index| {
                    self.op(op.op_name(), &[&args[index], &args[count + index]], "", scalar.clone())
                })
                .collect()
        })
    }
}

fn join_types<'a>(types: impl Iterator<Item = &'a TensorType>) -> String {
    types.map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

fn i64_array(values: &[i64]) -> String {
    if values.is_empty() {
        return "array<i64>".to_owned();
    }
    let values = values.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
    format!("array<i64: {values}>")
}

fn int_list(values: &[i64]) -> String {
    let values = values.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
    format!("[{values}]")
}

/// 2 つの形状を NumPy の規則でブロードキャストした形状を返す。
fn broadcast_dims(lhs: &[i64], rhs: &[i64]) -> Vec<i64> {
    let rank = lhs.len().max(rhs.len());
    (0..rank)
        .map(|index| {
            let l = if index + lhs.len() >= rank { lhs[index + lhs.len() - rank] } else { 1 };
            let r = if index + rhs.len() >= rank { rhs[index + rhs.len() - rank] } else { 1 };
            match (l, r) {
                (l, r) if l == r => l,
                (1, r) => r,
                (l, 1) => l,
                _ => panic!("cannot broadcast {lhs:?} with {rhs:?}"),
            }
        })
        .collect()
}

/// グラフ上のテンソル値。
///
/// 値は作成された領域と、その内側の領域でだけ使える。
#[derive(Clone)]
pub struct Tensor {
    builder: Builder,
    name: Rc<str>,
    ty: TensorType,
    block: usize,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.ty)
    }
}

impl Tensor {
    /// 型を返す。
    pub fn ty(&self) -> &TensorType {
        &self.ty
    }

    /// 形状を返す。
    pub fn dims(&self) -> &[i64] {
        &self.ty.dims
    }

    /// 要素型を返す。
    pub fn element(&self) -> ElementType {
        self.ty.element
    }

    /// 構築に使っている Builder を返す。
    pub fn builder(&self) -> &Builder {
        &self.builder
    }

    fn scalar_like(&self, value: impl Into<Literal>) -> Tensor {
        self.builder.scalar(self.ty.element, value)
    }

    /// NumPy の規則で target の形状へブロードキャストする。
    pub fn broadcast_to(&self, target: &[i64]) -> Tensor {
        if self.dims() == target {
            return self.clone();
        }
        assert_eq!(broadcast_dims(self.dims(), target), target, "cannot broadcast to {target:?}");
        let offset = target.len() - self.dims().len();
        let dims = (0..self.dims().len() as i64).map(|dim| dim + offset as i64).collect::<Vec<_>>();
        self.broadcast_in_dim(target, &dims)
    }

    /// 各次元を結果の dims 番目の次元へ対応させてブロードキャストする。
    pub fn broadcast_in_dim(&self, target: &[i64], dims: &[i64]) -> Tensor {
        assert_eq!(dims.len(), self.dims().len(), "broadcast dimensions must match the rank");
        let mut seen = vec![false; target.len()];
        for (src_axis, &dst_axis) in dims.iter().enumerate() {
            assert!(
                dst_axis >= 0 && (dst_axis as usize) < target.len(),
                "broadcast dimension {dst_axis} out of range for {target:?}"
            );
            let dst = dst_axis as usize;
            assert!(!seen[dst], "duplicate broadcast dimension {dst_axis}");
            seen[dst] = true;
            let src_dim = self.dims()[src_axis];
            let dst_dim = target[dst];
            assert!(
                src_dim == dst_dim || src_dim == 1,
                "cannot broadcast dim {src_dim} to {dst_dim} at target axis {dst}"
            );
        }
        let ty = TensorType::new(self.ty.element, target);
        let attr = format!("{{broadcast_dimensions = {}}}", i64_array(dims));
        self.builder.op("stablehlo.broadcast_in_dim", &[self], &attr, ty)
    }

    fn binary(&self, rhs: &Tensor, name: &str) -> Tensor {
        assert_eq!(
            self.ty.element, rhs.ty.element,
            "element type mismatch in {name}: {} and {}",
            self.ty, rhs.ty
        );
        let dims = broadcast_dims(self.dims(), rhs.dims());
        let lhs = self.broadcast_to(&dims);
        let rhs = rhs.broadcast_to(&dims);
        self.builder.op(name, &[&lhs, &rhs], "", lhs.ty.clone())
    }

    fn unary(&self, name: &str) -> Tensor {
        self.builder.op(name, &[self], "", self.ty.clone())
    }

    fn unary_highest_accuracy(&self, name: &str) -> Tensor {
        self.builder.op(
            name,
            &[self],
            "{result_accuracy = #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>}",
            self.ty.clone(),
        )
    }

    fn compare(&self, rhs: &Tensor, direction: &str) -> Tensor {
        self.compare_with_type(rhs, direction, self.ty.element.compare_type())
    }

    fn compare_with_type(&self, rhs: &Tensor, direction: &str, compare_type: &str) -> Tensor {
        assert_eq!(self.ty.element, rhs.ty.element, "element type mismatch in compare");
        let dims = broadcast_dims(self.dims(), rhs.dims());
        let lhs = self.broadcast_to(&dims);
        let rhs = rhs.broadcast_to(&dims);
        let attr = format!(
            "{{comparison_direction = #stablehlo<comparison_direction {direction}>, compare_type = #stablehlo<comparison_type {compare_type}>}}"
        );
        self.builder.op(
            "stablehlo.compare",
            &[&lhs, &rhs],
            &attr,
            lhs.ty.with_element(ElementType::Pred),
        )
    }

    fn compare_total_order(&self, rhs: &Tensor, direction: &str) -> Tensor {
        let compare_type =
            if self.ty.element.is_float() { "TOTALORDER" } else { self.ty.element.compare_type() };
        self.compare_with_type(rhs, direction, compare_type)
    }

    /// 要素ごとの等号比較。
    pub fn eq(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "EQ")
    }

    /// 要素ごとの不等号比較。
    pub fn ne(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "NE")
    }

    /// 要素ごとの self < rhs。
    pub fn lt(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "LT")
    }

    /// 要素ごとの self <= rhs。
    pub fn le(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "LE")
    }

    /// 要素ごとの self > rhs。
    pub fn gt(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "GT")
    }

    /// 要素ごとの self >= rhs。
    pub fn ge(&self, rhs: impl IntoOperand) -> Tensor {
        self.compare(&rhs.into_tensor(&self.builder, self.ty.element), "GE")
    }

    /// 要素ごとの最大値。
    pub fn max(&self, rhs: impl IntoOperand) -> Tensor {
        self.binary(&rhs.into_tensor(&self.builder, self.ty.element), "stablehlo.maximum")
    }

    /// 要素ごとの最小値。
    pub fn min(&self, rhs: impl IntoOperand) -> Tensor {
        self.binary(&rhs.into_tensor(&self.builder, self.ty.element), "stablehlo.minimum")
    }

    /// 左シフト。
    pub fn shl(&self, rhs: impl IntoOperand) -> Tensor {
        self.binary(&rhs.into_tensor(&self.builder, self.ty.element), "stablehlo.shift_left")
    }

    /// 論理右シフト。
    pub fn shr(&self, rhs: impl IntoOperand) -> Tensor {
        self.binary(
            &rhs.into_tensor(&self.builder, self.ty.element),
            "stablehlo.shift_right_logical",
        )
    }

    /// self を条件として、真の要素に on_true、偽の要素に on_false を選ぶ。
    ///
    /// # Panics
    ///
    /// self が真偽値型でない場合に panic する。
    pub fn select(&self, on_true: impl IntoOperand, on_false: impl IntoOperand) -> Tensor {
        assert_eq!(self.ty.element, ElementType::Pred, "select condition must be pred");
        let element = on_true
            .element_hint()
            .or(on_false.element_hint())
            .unwrap_or_else(|| on_true.default_element());
        let on_true = on_true.into_tensor(&self.builder, element);
        let on_false = on_false.into_tensor(&self.builder, element);
        assert_eq!(on_true.ty.element, on_false.ty.element, "select branch type mismatch");
        let dims = broadcast_dims(&broadcast_dims(self.dims(), on_true.dims()), on_false.dims());
        let condition = self.broadcast_to(&dims);
        let on_true = on_true.broadcast_to(&dims);
        let on_false = on_false.broadcast_to(&dims);
        let ty = on_true.ty.clone();
        self.builder.op("stablehlo.select", &[&condition, &on_true, &on_false], "", ty)
    }

    /// 自然対数。
    pub fn log(&self) -> Tensor {
        self.unary("stablehlo.log")
    }

    /// 指数関数。
    pub fn exp(&self) -> Tensor {
        self.unary("stablehlo.exponential")
    }

    /// バックエンドに最高の結果精度を要求する指数関数。
    pub fn exp_highest_accuracy(&self) -> Tensor {
        self.unary_highest_accuracy("stablehlo.exponential")
    }

    /// 平方根。
    pub fn sqrt(&self) -> Tensor {
        self.unary("stablehlo.sqrt")
    }

    /// 双曲線正接。
    pub fn tanh(&self) -> Tensor {
        self.unary("stablehlo.tanh")
    }

    /// バックエンドに最高の結果精度を要求する双曲線正接。
    pub fn tanh_highest_accuracy(&self) -> Tensor {
        self.unary_highest_accuracy("stablehlo.tanh")
    }

    /// シグモイド関数。
    pub fn logistic(&self) -> Tensor {
        self.unary("stablehlo.logistic")
    }

    /// log(1 + x)。
    pub fn log_plus_one(&self) -> Tensor {
        self.unary("stablehlo.log_plus_one")
    }

    /// バックエンドに最高の結果精度を要求する log(1 + x)。
    pub fn log_plus_one_highest_accuracy(&self) -> Tensor {
        self.unary_highest_accuracy("stablehlo.log_plus_one")
    }

    /// 絶対値。
    pub fn abs(&self) -> Tensor {
        self.unary("stablehlo.abs")
    }

    /// 平方根の逆数。
    pub fn rsqrt(&self) -> Tensor {
        self.unary("stablehlo.rsqrt")
    }

    /// 要素のビット列をそのまま element の値として読み替える。
    ///
    /// # Panics
    ///
    /// 要素のビット数が element と異なる場合に panic する。
    pub fn bitcast_convert(&self, element: ElementType) -> Tensor {
        assert_eq!(
            self.ty.element.bit_width(),
            element.bit_width(),
            "bitcast_convert needs elements of the same width"
        );
        self.builder.op("stablehlo.bitcast_convert", &[self], "", self.ty.with_element(element))
    }

    /// 要素型を変換する。
    pub fn convert(&self, element: ElementType) -> Tensor {
        if self.ty.element == element {
            return self.clone();
        }
        self.builder.op("stablehlo.convert", &[self], "", self.ty.with_element(element))
    }

    /// 要素の並びを保ったまま形状を変える。
    pub fn reshape(&self, dims: &[i64]) -> Tensor {
        let ty = TensorType::new(self.ty.element, dims);
        assert_eq!(ty.element_count(), self.ty.element_count(), "reshape changes element count");
        if ty == self.ty {
            return self.clone();
        }
        self.builder.op("stablehlo.reshape", &[self], "", ty)
    }

    /// 次元を permutation の順に並べ替える。
    pub fn transpose(&self, permutation: &[i64]) -> Tensor {
        let dims = permutation.iter().map(|&axis| self.dims()[axis as usize]).collect::<Vec<_>>();
        let ty = TensorType::new(self.ty.element, &dims);
        let attr = format!("{{permutation = {}}}", i64_array(permutation));
        self.builder.op("stablehlo.transpose", &[self], &attr, ty)
    }

    /// 指定した次元の並びを逆順にする。
    pub fn reverse(&self, dimensions: &[i64]) -> Tensor {
        let attr = format!("{{dimensions = {}}}", i64_array(dimensions));
        self.builder.op("stablehlo.reverse", &[self], &attr, self.ty.clone())
    }

    /// 静的な範囲を切り出す。
    pub fn slice(&self, start: &[i64], limit: &[i64]) -> Tensor {
        let strides = vec![1; start.len()];
        let dims = start.iter().zip(limit).map(|(s, l)| l - s).collect::<Vec<_>>();
        let ty = TensorType::new(self.ty.element, &dims);
        let attr = format!(
            "{{limit_indices = {}, start_indices = {}, strides = {}}}",
            i64_array(limit),
            i64_array(start),
            i64_array(&strides)
        );
        self.builder.op("stablehlo.slice", &[self], &attr, ty)
    }

    /// axis 番目の次元の [start, limit) を切り出す。
    pub fn slice_axis(&self, axis: usize, start: i64, limit: i64) -> Tensor {
        let mut starts = vec![0; self.dims().len()];
        let mut limits = self.dims().to_vec();
        starts[axis] = start;
        limits[axis] = limit;
        self.slice(&starts, &limits)
    }

    /// 動的な開始位置から sizes の範囲を切り出す。開始位置は範囲内へ丸められる。
    pub fn dynamic_slice(&self, start: &[Tensor], sizes: &[i64]) -> Tensor {
        let ty = TensorType::new(self.ty.element, sizes);
        let mut operands = vec![self];
        operands.extend(start);
        let attr = format!("{{slice_sizes = {}}}", i64_array(sizes));
        self.builder.op("stablehlo.dynamic_slice", &operands, &attr, ty)
    }

    /// 動的な開始位置へ update を書き込む。開始位置は範囲内へ丸められる。
    pub fn dynamic_update_slice(&self, update: &Tensor, start: &[Tensor]) -> Tensor {
        let mut operands = vec![self, update];
        operands.extend(start);
        self.builder.op("stablehlo.dynamic_update_slice", &operands, "", self.ty.clone())
    }

    /// axis 番目の次元で連結する。
    pub fn concat(tensors: &[Tensor], axis: usize) -> Tensor {
        let first = tensors.first().expect("concat of no tensors");
        assert!(axis < first.dims().len(), "concat axis {axis} out of range");
        for tensor in &tensors[1..] {
            assert_eq!(tensor.ty.element, first.ty.element, "concat element type mismatch");
            assert_eq!(tensor.dims().len(), first.dims().len(), "concat rank mismatch");
            for (dim_index, (&lhs, &rhs)) in first.dims().iter().zip(tensor.dims()).enumerate() {
                if dim_index != axis {
                    assert_eq!(lhs, rhs, "concat dim mismatch on axis {dim_index}");
                }
            }
        }
        let mut dims = first.dims().to_vec();
        dims[axis] = tensors.iter().map(|tensor| tensor.dims()[axis]).sum();
        let ty = TensorType::new(first.ty.element, &dims);
        let operands = tensors.iter().collect::<Vec<_>>();
        let attr = format!("{{dimension = {axis} : i64}}");
        first.builder.op("stablehlo.concatenate", &operands, &attr, ty)
    }

    /// 指定した次元を op で畳み込む。
    pub fn reduce(&self, dimensions: &[i64], op: ReduceOp) -> Tensor {
        let init = match (op, self.ty.element) {
            (ReduceOp::Add | ReduceOp::Or | ReduceOp::Xor, _) => self.scalar_like(0),
            (ReduceOp::And, ElementType::Pred) => self.scalar_like(1),
            (ReduceOp::And | ReduceOp::Min, ElementType::U64) => {
                self.builder.constant(&[u64::MAX], &[])
            }
            (ReduceOp::And, element @ (ElementType::U8 | ElementType::U32)) => {
                self.scalar_like(integer_bound(element, true))
            }
            (ReduceOp::And, _) => self.scalar_like(-1),
            (ReduceOp::Max, element) if element.is_float() => self.scalar_like(f32::NEG_INFINITY),
            (ReduceOp::Min, element) if element.is_float() => self.scalar_like(f32::INFINITY),
            (ReduceOp::Max, element) => self.scalar_like(integer_bound(element, false)),
            (ReduceOp::Min, element) => self.scalar_like(integer_bound(element, true)),
        };
        let dims = self
            .dims()
            .iter()
            .enumerate()
            .filter(|(index, _)| !dimensions.contains(&(*index as i64)))
            .map(|(_, &dim)| dim)
            .collect::<Vec<_>>();
        let ty = TensorType::new(self.ty.element, &dims);
        let region = self.builder.scalar_region(self.ty.element, op, 1);
        let attr = format!("{{dimensions = {}}}", i64_array(dimensions));
        self.builder.multi_op("stablehlo.reduce", &[self, &init], &[region], &attr, &[ty]).remove(0)
    }

    /// 指定した次元の総和。
    pub fn sum(&self, dimensions: &[i64]) -> Tensor {
        self.reduce(dimensions, ReduceOp::Add)
    }

    /// 指定した次元のいずれかが真か。
    pub fn any(&self, dimensions: &[i64]) -> Tensor {
        self.reduce(dimensions, ReduceOp::Or)
    }

    /// 指定した次元のすべてが真か。
    pub fn all(&self, dimensions: &[i64]) -> Tensor {
        self.reduce(dimensions, ReduceOp::And)
    }

    /// 指定した次元の最大値。
    pub fn reduce_max(&self, dimensions: &[i64]) -> Tensor {
        self.reduce(dimensions, ReduceOp::Max)
    }

    /// 指定した次元の最小値。
    pub fn reduce_min(&self, dimensions: &[i64]) -> Tensor {
        self.reduce(dimensions, ReduceOp::Min)
    }

    /// axis に沿った最大値の最小の添字を S32 で返す。
    ///
    /// 浮動小数点型では `-0.0` と `+0.0` を同値とし、それ以外は IEEE 754 の全順序で比較する。
    pub fn argmax(&self, axis: usize) -> Tensor {
        assert!(axis < self.dims().len(), "argmax axis {axis} out of range");
        assert!(self.dims()[axis] > 0, "argmax on empty axis {axis}");
        let bound = i32::try_from(self.dims()[axis]).expect("argmax axis exceeds S32 index range");
        let index = self.builder.iota(ElementType::S32, self.dims(), axis);
        if !self.ty.element.is_float() {
            let max = self.reduce_max(&[axis as i64]);
            let mut kept = (0..self.dims().len() as i64).collect::<Vec<_>>();
            kept.remove(axis);
            let max = max.broadcast_in_dim(self.dims(), &kept);
            return self.eq(&max).select(&index, bound).reduce_min(&[axis as i64]);
        }
        let zero = self.scalar_like(0.0f32);
        let values = self.eq(&zero).select(&zero, self);
        let init_idx = self.builder.scalar(ElementType::S32, bound);
        let mut dims = self.dims().to_vec();
        dims.remove(axis);
        let val_ty = TensorType::new(self.ty.element, &dims);
        let idx_ty = TensorType::new(ElementType::S32, &dims);
        let val_scalar = TensorType::new(self.ty.element, &[]);
        let idx_scalar = TensorType::new(ElementType::S32, &[]);
        let region = self.builder.region(
            &[val_scalar.clone(), idx_scalar.clone(), val_scalar, idx_scalar],
            |args| {
                let (lhs_val, lhs_idx, rhs_val, rhs_idx) = (&args[0], &args[1], &args[2], &args[3]);
                let gt = lhs_val.compare_total_order(rhs_val, "GT");
                let eq = lhs_val.compare_total_order(rhs_val, "EQ");
                // 初期値の添字 bound は、どの実要素よりも優先度が低い。
                let take_lhs =
                    lhs_idx.lt(bound) & (rhs_idx.eq(bound) | gt | (eq & lhs_idx.lt(rhs_idx)));
                vec![take_lhs.select(lhs_val, rhs_val), take_lhs.select(lhs_idx, rhs_idx)]
            },
        );
        let attr = format!("{{dimensions = {}}}", i64_array(&[axis as i64]));
        let mut results = self.builder.multi_op(
            "stablehlo.reduce",
            &[&values, &index, &zero, &init_idx],
            &[region],
            &attr,
            &[val_ty, idx_ty],
        );
        results.swap_remove(1)
    }

    /// 一般の行列積。
    ///
    /// 結果の次元は、バッチ次元、self の残りの次元、rhs の残りの次元の順に並ぶ。
    pub fn dot_general(
        &self,
        rhs: &Tensor,
        batch: (&[i64], &[i64]),
        contract: (&[i64], &[i64]),
        result_element: ElementType,
    ) -> Tensor {
        self.dot_general_with_precision(rhs, batch, contract, result_element, DotPrecision::Default)
    }

    /// 両入力の精度を指定する一般の行列積。次元の順序は通常の行列積と同じ。
    pub fn dot_general_with_precision(
        &self,
        rhs: &Tensor,
        batch: (&[i64], &[i64]),
        contract: (&[i64], &[i64]),
        result_element: ElementType,
        precision: DotPrecision,
    ) -> Tensor {
        let free = |dims: &[i64], batch: &[i64], contract: &[i64]| {
            dims.iter()
                .enumerate()
                .filter(|(index, _)| {
                    !batch.contains(&(*index as i64)) && !contract.contains(&(*index as i64))
                })
                .map(|(_, &dim)| dim)
                .collect::<Vec<_>>()
        };
        for (&l, &r) in batch.0.iter().zip(batch.1) {
            assert_eq!(self.dims()[l as usize], rhs.dims()[r as usize], "batch dim mismatch");
        }
        for (&l, &r) in contract.0.iter().zip(contract.1) {
            assert_eq!(self.dims()[l as usize], rhs.dims()[r as usize], "contract dim mismatch");
        }
        let mut dims = batch.0.iter().map(|&axis| self.dims()[axis as usize]).collect::<Vec<_>>();
        dims.extend(free(self.dims(), batch.0, contract.0));
        dims.extend(free(rhs.dims(), batch.1, contract.1));
        let ty = TensorType::new(result_element, &dims);
        let precision = precision.mlir();
        let attr = format!(
            "{{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = {}, rhs_batching_dimensions = {}, lhs_contracting_dimensions = {}, rhs_contracting_dimensions = {}>, precision_config = [#stablehlo<precision {precision}>, #stablehlo<precision {precision}>]}}",
            int_list(batch.0),
            int_list(batch.1),
            int_list(contract.0),
            int_list(contract.1)
        );
        self.builder.op("stablehlo.dot_general", &[self, rhs], &attr, ty)
    }

    fn validate_index(indices: &Tensor, axis_len: i64) {
        assert!(
            matches!(
                indices.ty.element,
                ElementType::S8
                    | ElementType::U8
                    | ElementType::S32
                    | ElementType::S64
                    | ElementType::U32
                    | ElementType::U64
            ),
            "index must be an integer type, got {:?}",
            indices.ty.element,
        );
        assert!(i32::try_from(axis_len).is_ok(), "axis exceeds S32 index range");
    }

    fn clamp_gather_index(indices: &Tensor, axis_len: i64) -> Tensor {
        match indices.ty.element {
            ElementType::S8 | ElementType::U8 | ElementType::S32 => {
                indices.convert(ElementType::S32)
            }
            ElementType::S64 => {
                let max_idx = (axis_len - 1).max(0);
                indices.max(0i64).min(max_idx).convert(ElementType::S32)
            }
            ElementType::U32 | ElementType::U64 => {
                let max_idx = (axis_len - 1).max(0);
                indices.min(max_idx).convert(ElementType::S32)
            }
            other => panic!("gather index must be an integer type, got {other:?}"),
        }
    }

    fn checked_scatter_index(index: &Tensor, axis_len: i64) -> Tensor {
        match index.ty.element {
            ElementType::S8 | ElementType::U8 | ElementType::S32 => index.convert(ElementType::S32),
            ElementType::S64 => {
                let in_bounds = index.ge(0i64) & index.lt(axis_len);
                in_bounds.select(index.convert(ElementType::S32), axis_len as i32)
            }
            ElementType::U32 | ElementType::U64 => {
                let in_bounds = index.lt(axis_len);
                in_bounds.select(index.convert(ElementType::S32), axis_len as i32)
            }
            other => panic!("scatter index must be an integer type, got {other:?}"),
        }
    }

    /// axis 番目の次元から indices の位置を取り出す（NumPy の take）。
    ///
    /// 結果の形状は self.dims[..axis] + indices.dims + self.dims[axis + 1..] になる。
    /// 範囲外の添字は範囲内へ丸められる。
    pub fn take(&self, indices: &Tensor, axis: usize) -> Tensor {
        let rank = self.dims().len();
        assert!(axis < rank, "take axis {axis} out of range");
        Self::validate_index(indices, self.dims()[axis]);
        let index_rank = indices.dims().len();
        let mut dims = self.dims()[..axis].to_vec();
        dims.extend_from_slice(indices.dims());
        dims.extend_from_slice(&self.dims()[axis + 1..]);
        if self.dims()[axis] == 0 {
            assert_eq!(
                indices.ty.element_count(),
                0,
                "cannot take non-empty indices from empty axis {axis}"
            );
            return self.builder.fill(self.ty.element, &dims, 0);
        }
        let offset_dims = (0..axis)
            .chain(axis + index_rank..index_rank + rank - 1)
            .map(|dim| dim as i64)
            .collect::<Vec<_>>();
        let mut slice_sizes = self.dims().to_vec();
        slice_sizes[axis] = 1;
        let indices = Self::clamp_gather_index(indices, self.dims()[axis]);
        let attr = format!(
            "{{dimension_numbers = #stablehlo.gather<offset_dims = {}, collapsed_slice_dims = [{axis}], start_index_map = [{axis}], index_vector_dim = {index_rank}>, indices_are_sorted = false, slice_sizes = {}}}",
            int_list(&offset_dims),
            i64_array(&slice_sizes)
        );
        let ty = TensorType::new(self.ty.element, &dims);
        self.builder.op("stablehlo.gather", &[self, &indices], &attr, ty)
    }

    /// 最後の次元から、先頭の次元ごとに異なる位置を取り出す。
    ///
    /// self は `[..., n]`、indices は `[..., k]` で先頭の次元が一致し、結果は `[..., k]` になる。
    /// 先頭の次元の座標を添字に加えた多次元の gather で取り出し、配列を平坦化しない。
    /// 範囲外の添字は範囲内へ丸められる。
    pub fn take_along_last(&self, indices: &Tensor) -> Tensor {
        let rank = self.dims().len();
        assert!(rank > 0, "take_along_last needs a last axis");
        assert_eq!(rank, indices.dims().len(), "take_along_last needs equal ranks");
        assert_eq!(self.dims()[..rank - 1], indices.dims()[..rank - 1], "leading dims differ");
        Self::validate_index(indices, self.dims()[rank - 1]);
        assert!(
            self.dims()[..rank - 1].iter().all(|&dim| i32::try_from(dim).is_ok()),
            "leading dimension exceeds S32 index range"
        );
        if self.dims()[rank - 1] == 0 {
            assert_eq!(
                indices.ty.element_count(),
                0,
                "cannot take non-empty indices from empty last axis"
            );
            return self.builder.fill(self.ty.element, indices.dims(), 0);
        }
        if indices.dims().contains(&0) {
            return self.builder.fill(self.ty.element, indices.dims(), 0);
        }
        let mut coordinate_dims = indices.dims().to_vec();
        coordinate_dims.push(1);
        let mut coordinates = (0..rank - 1)
            .map(|dim| {
                self.builder.iota(ElementType::S32, indices.dims(), dim).reshape(&coordinate_dims)
            })
            .collect::<Vec<_>>();
        coordinates.push(
            Self::clamp_gather_index(indices, self.dims()[rank - 1]).reshape(&coordinate_dims),
        );
        let coordinates = Tensor::concat(&coordinates, rank);
        let all = (0..rank as i64).collect::<Vec<_>>();
        let attr = format!(
            "{{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = {}, start_index_map = {}, index_vector_dim = {rank}>, indices_are_sorted = false, slice_sizes = {}}}",
            int_list(&all),
            int_list(&all),
            i64_array(&vec![1; rank])
        );
        let ty = TensorType::new(self.ty.element, indices.dims());
        self.builder.op("stablehlo.gather", &[self, &coordinates], &attr, ty)
    }

    /// `[B, N, ...]` から、バッチごとに 2 次元目の index 番目の行を取り出して `[B, ...]` にする。
    ///
    /// index は `[B]` の整数で、範囲外の添字は範囲内へ丸められる。
    pub fn take_rows(&self, index: &Tensor) -> Tensor {
        let dims = self.dims();
        assert!(dims.len() >= 2, "take_rows needs batch and row axes");
        let batch = dims[0];
        assert_eq!(index.dims(), &[batch], "take_rows index must be [B]");
        Self::validate_index(index, dims[1]);
        assert!(i32::try_from(batch).is_ok(), "batch exceeds S32 index range");
        let mut result_dims = vec![batch];
        result_dims.extend_from_slice(&dims[2..]);
        if batch == 0 {
            return self.builder.fill(self.ty.element, &result_dims, 0);
        }
        assert!(dims[1] > 0, "cannot take rows from an empty axis");
        let coordinates = Tensor::concat(
            &[
                self.builder.iota(ElementType::S32, &[batch, 1], 0),
                Self::clamp_gather_index(index, dims[1]).reshape(&[batch, 1]),
            ],
            1,
        );
        let offset_dims = (1..dims.len() as i64 - 1).collect::<Vec<_>>();
        let mut slice_sizes = dims.to_vec();
        slice_sizes[0] = 1;
        slice_sizes[1] = 1;
        let attr = format!(
            "{{dimension_numbers = #stablehlo.gather<offset_dims = {}, collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = {}}}",
            int_list(&offset_dims),
            i64_array(&slice_sizes)
        );
        let ty = TensorType::new(self.ty.element, &result_dims);
        self.builder.op("stablehlo.gather", &[self, &coordinates], &attr, ty)
    }

    /// `[B, N, ...]` の、バッチごとに 2 次元目の index 番目の行へ `[B, ...]` の rows を書き込む。
    ///
    /// [`Tensor::take_rows`] と対になる。範囲外の添字への書き込みは行わない。
    /// 添字はバッチ番号を含むため重複せず、昇順に並ぶ。
    /// 行単位で書き込むため、行の中の配置を変えずに更新できる。
    pub fn scatter_rows(&self, index: &Tensor, rows: &Tensor) -> Tensor {
        let dims = self.dims();
        assert!(dims.len() >= 2, "scatter_rows needs batch and row axes");
        let batch = dims[0];
        assert_eq!(index.dims(), &[batch], "scatter_rows index must be [B]");
        assert_eq!(rows.dims()[0], batch, "one row per batch");
        assert_eq!(&rows.dims()[1..], &dims[2..], "rows must match the operand rows");
        assert_eq!(rows.ty.element, self.ty.element, "rows must match the operand type");
        Self::validate_index(index, dims[1]);
        assert!(i32::try_from(batch).is_ok(), "batch exceeds S32 index range");
        if batch == 0 || dims[1] == 0 {
            return self.clone();
        }
        let coordinates = Tensor::concat(
            &[
                self.builder.iota(ElementType::S32, &[batch, 1], 0),
                Self::checked_scatter_index(index, dims[1]).reshape(&[batch, 1]),
            ],
            1,
        );
        let window = (1..rows.dims().len() as i64).collect::<Vec<_>>();
        let scalar = TensorType::new(self.ty.element, &[]);
        let region = self.builder.region(&[scalar.clone(), scalar], |args| vec![args[1].clone()]);
        let attr = format!(
            "{{indices_are_sorted = true, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = {}, inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = true}}",
            int_list(&window)
        );
        self.builder
            .multi_op(
                "stablehlo.scatter",
                &[self, &coordinates, rows],
                &[region],
                &attr,
                std::slice::from_ref(&self.ty),
            )
            .remove(0)
    }

    /// keys の axis 番目の次元を昇順に並べ替え、values も同じ順に並べ替える。
    ///
    /// 結果は並べ替えた keys と、values の順の並べ替えた値。values は keys と同じ形でなければならない。
    /// 等しいキーは元の順を保つ。
    pub fn sort_by_key(keys: &Tensor, values: &[&Tensor], axis: usize) -> Vec<Tensor> {
        Self::sort_by_key_impl(keys, values, axis, true)
    }

    /// axis 軸で keys の昇順に values を並べ替える。等しいキーの順序は保証しない。
    ///
    /// 引数と戻り値の形は [`Self::sort_by_key`] と同じ。
    /// キーが互いに異なる場合は安定ソートと同じ結果になり、等しいキーの順序を保つ処理を省ける。
    pub fn sort_unstable_by_key(keys: &Tensor, values: &[&Tensor], axis: usize) -> Vec<Tensor> {
        Self::sort_by_key_impl(keys, values, axis, false)
    }

    fn sort_by_key_impl(
        keys: &Tensor,
        values: &[&Tensor],
        axis: usize,
        stable: bool,
    ) -> Vec<Tensor> {
        assert!(axis < keys.dims().len(), "sort axis out of range");
        let mut operands = vec![keys];
        operands.extend(values);
        let mut scalars = Vec::new();
        for operand in &operands {
            assert_eq!(operand.dims(), keys.dims(), "sort operands must have the key shape");
            let scalar = TensorType::new(operand.ty.element, &[]);
            scalars.extend([scalar.clone(), scalar]);
        }
        let region =
            keys.builder.region(&scalars, |args| vec![args[0].compare_total_order(&args[1], "LT")]);
        let attr = format!("{{dimension = {axis} : i64, is_stable = {stable}}}");
        let types = operands.iter().map(|operand| operand.ty.clone()).collect::<Vec<_>>();
        keys.builder.multi_op("stablehlo.sort", &operands, &[region], &attr, &types)
    }
}

fn integer_bound(element: ElementType, max: bool) -> i64 {
    match (element, max) {
        (ElementType::S8, true) => i8::MAX.into(),
        (ElementType::S8, false) => i8::MIN.into(),
        (ElementType::S32, true) => i32::MAX.into(),
        (ElementType::S32, false) => i32::MIN.into(),
        (ElementType::S64, true) => i64::MAX,
        (ElementType::S64, false) => i64::MIN,
        (ElementType::U8, true) => u8::MAX.into(),
        (ElementType::U32, true) => u32::MAX.into(),
        (ElementType::Pred, true) => 1,
        (_, false) => 0,
        (element, true) => panic!("no integer bound for {element:?}"),
    }
}

/// 演算の右辺に渡せる値。テンソルかスカラー定数を受け付ける。
pub trait IntoOperand {
    /// テンソルならその要素型、スカラー定数なら None を返す。
    fn element_hint(&self) -> Option<ElementType>;

    /// 相手の型が決まらないときに使う要素型。
    fn default_element(&self) -> ElementType;

    /// テンソルはそのまま、スカラー定数は element 型の定数として返す。
    fn into_tensor(self, builder: &Builder, element: ElementType) -> Tensor;
}

impl IntoOperand for &Tensor {
    fn element_hint(&self) -> Option<ElementType> {
        Some(self.ty.element)
    }

    fn default_element(&self) -> ElementType {
        self.ty.element
    }

    fn into_tensor(self, _builder: &Builder, _element: ElementType) -> Tensor {
        self.clone()
    }
}

impl IntoOperand for Tensor {
    fn element_hint(&self) -> Option<ElementType> {
        Some(self.ty.element)
    }

    fn default_element(&self) -> ElementType {
        self.ty.element
    }

    fn into_tensor(self, _builder: &Builder, _element: ElementType) -> Tensor {
        self
    }
}

macro_rules! impl_literal_operand {
    ($($ty:ty => $default:ident),* $(,)?) => {
        $(
            impl IntoOperand for $ty {
                fn element_hint(&self) -> Option<ElementType> {
                    None
                }

                fn default_element(&self) -> ElementType {
                    ElementType::$default
                }

                fn into_tensor(self, builder: &Builder, element: ElementType) -> Tensor {
                    builder.scalar(element, self)
                }
            }
        )*
    };
}

impl_literal_operand! {
    i32 => S32,
    u32 => U32,
    i64 => S64,
    bool => Pred,
    f32 => F32,
}

macro_rules! impl_binary_operator {
    ($($trait:ident :: $method:ident => $op:literal),* $(,)?) => {
        $(
            impl<R: IntoOperand> ops::$trait<R> for &Tensor {
                type Output = Tensor;

                fn $method(self, rhs: R) -> Tensor {
                    self.binary(&rhs.into_tensor(&self.builder, self.ty.element), $op)
                }
            }

            impl<R: IntoOperand> ops::$trait<R> for Tensor {
                type Output = Tensor;

                fn $method(self, rhs: R) -> Tensor {
                    self.binary(&rhs.into_tensor(&self.builder, self.ty.element), $op)
                }
            }
        )*
    };
}

impl_binary_operator! {
    Add::add => "stablehlo.add",
    Sub::sub => "stablehlo.subtract",
    Mul::mul => "stablehlo.multiply",
    Div::div => "stablehlo.divide",
    Rem::rem => "stablehlo.remainder",
    BitAnd::bitand => "stablehlo.and",
    BitOr::bitor => "stablehlo.or",
    BitXor::bitxor => "stablehlo.xor",
}

impl ops::Not for &Tensor {
    type Output = Tensor;

    fn not(self) -> Tensor {
        self.unary("stablehlo.not")
    }
}

impl ops::Not for Tensor {
    type Output = Tensor;

    fn not(self) -> Tensor {
        self.unary("stablehlo.not")
    }
}

impl ops::Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.unary("stablehlo.negate")
    }
}

impl ops::Neg for Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.unary("stablehlo.negate")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_literals_use_binary16_encoding() {
        let dtype = ElementType::F16;
        assert_eq!(dtype.literal(Literal::Float(f64::NEG_INFINITY)), "0xFC00");
        assert_eq!(dtype.literal(Literal::Float(f64::INFINITY)), "0x7C00");
        assert_eq!(dtype.literal(Literal::Float(f64::NAN)), "0x7E00");
    }

    #[test]
    fn dot_general_emits_requested_precision_for_both_operands() {
        let builder = Builder::new("dot_precision");
        let lhs = builder.parameter(ElementType::F32, &[2, 3]);
        let rhs = builder.parameter(ElementType::F32, &[3, 4]);
        let batch = (&[][..], &[][..]);
        let contract = (&[1][..], &[0][..]);
        let default = lhs.dot_general(&rhs, batch, contract, ElementType::F32);
        let high = lhs.dot_general_with_precision(
            &rhs,
            batch,
            contract,
            ElementType::F32,
            DotPrecision::High,
        );
        let highest = lhs.dot_general_with_precision(
            &rhs,
            batch,
            contract,
            ElementType::F32,
            DotPrecision::Highest,
        );
        let text = builder.build(&[default, high, highest]);
        let actual =
            text.lines().filter(|line| line.contains("stablehlo.dot_general")).collect::<Vec<_>>();
        assert_eq!(actual.len(), 3);
        for (line, precision) in actual.into_iter().zip(["DEFAULT", "HIGH", "HIGHEST"]) {
            let expected = format!(
                "precision_config = [#stablehlo<precision {precision}>, #stablehlo<precision {precision}>]"
            );
            assert!(line.contains(&expected), "{line}");
        }
    }

    #[test]
    fn tensor_type_formats_as_mlir() {
        assert_eq!(TensorType::new(ElementType::S32, &[2, 3]).to_string(), "tensor<2x3xi32>");
        assert_eq!(TensorType::new(ElementType::Pred, &[]).to_string(), "tensor<i1>");
    }

    #[test]
    fn broadcast_follows_numpy_rules() {
        assert_eq!(broadcast_dims(&[4, 1], &[3]), vec![4, 3]);
        assert_eq!(broadcast_dims(&[], &[2, 5]), vec![2, 5]);
    }

    #[test]
    #[should_panic(expected = "cannot broadcast")]
    fn broadcast_rejects_incompatible_dims() {
        broadcast_dims(&[2], &[3]);
    }

    #[test]
    fn constants_use_little_endian_hex() {
        let builder = Builder::new("constants");
        let values = builder.constant(&[1i32, 256], &[2]);
        let text = builder.build(&[values]);
        assert!(text.contains("dense<\"0x0100000000010000\"> : tensor<2xi32>"), "{text}");
    }

    #[test]
    fn while_loop_emits_regions_and_multiple_results() {
        let builder = Builder::new("loop");
        let x = builder.parameter(ElementType::S32, &[]);
        let result = builder.fori_loop(3, &[x], |_, state| vec![&state[0] * 2]);
        let text = builder.build(&result);
        assert!(text.contains("\"stablehlo.while\""), "{text}");
        assert!(text.contains("#1"), "{text}");
    }

    #[test]
    #[should_panic(expected = "outside of its region")]
    fn region_values_cannot_escape() {
        let builder = Builder::new("escape");
        let x = builder.parameter(ElementType::S32, &[]);
        let mut leaked = None;
        builder.fori_loop(1, &[x], |_, state| {
            leaked = Some(&state[0] + 1);
            vec![state[0].clone()]
        });
        let leaked = leaked.expect("loop body ran");
        let _ = &leaked + 1;
    }

    #[test]
    #[should_panic(expected = "module name must be an identifier")]
    fn empty_module_name_panics() {
        let _ = Builder::new("");
    }

    #[test]
    #[should_panic(expected = "module name must be an identifier")]
    fn digit_leading_module_name_panics() {
        let _ = Builder::new("1invalid");
    }

    #[test]
    #[should_panic(expected = "at least one state tensor")]
    fn empty_while_loop_panics() {
        let builder = Builder::new("empty_while");
        let _ = builder.while_loop(&[], |_| builder.scalar(ElementType::Pred, false), |_| vec![]);
    }

    #[test]
    fn while_loop_panic_restores_region_stack() {
        let builder = Builder::new("recover");
        let x = builder.parameter(ElementType::S32, &[2]);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = builder.while_loop(
                std::slice::from_ref(&x),
                |args| args[0].gt(0),
                |args| args.to_vec(),
            );
        }));
        assert!(caught.is_err());
        let text = builder.build(&[&x + 1]);
        assert!(text.contains("stablehlo.add"), "{text}");
    }

    #[test]
    #[should_panic(expected = "cannot broadcast dim 2 to 3")]
    fn broadcast_in_dim_rejects_mismatched_dim() {
        let builder = Builder::new("bad_bcast");
        let x = builder.parameter(ElementType::S32, &[2]);
        let _ = x.broadcast_in_dim(&[3], &[0]);
    }

    #[test]
    #[should_panic(expected = "concat dim mismatch")]
    fn concat_rejects_mismatched_non_axis_dim() {
        let builder = Builder::new("bad_concat");
        let a = builder.parameter(ElementType::S32, &[1, 2]);
        let b = builder.parameter(ElementType::S32, &[1, 3]);
        let _ = Tensor::concat(&[a, b], 0);
    }
}
