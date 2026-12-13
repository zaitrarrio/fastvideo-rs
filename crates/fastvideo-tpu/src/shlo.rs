//! A small StableHLO text emitter.
//!
//! Programs are written as MLIR text in the generic op form
//! (`"stablehlo.add"(%a, %b) : (T, T) -> T`), which the StableHLO parser in
//! every PJRT plugin accepts without the pretty-printer's per-op syntax. Each
//! value carries its static type, every op checks the shapes it is given and
//! panics on a mismatch: a graph builder bug, found when the program is built
//! (in tests on the host), never on the device.

use std::fmt::Write as _;

/// Element types used by the programs here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elem {
    F32,
    Bf16,
    I32,
    U8,
    I1,
}

impl Elem {
    fn mlir(self) -> &'static str {
        match self {
            Elem::F32 => "f32",
            Elem::Bf16 => "bf16",
            Elem::I32 => "i32",
            Elem::U8 => "ui8",
            Elem::I1 => "i1",
        }
    }
}

/// A ranked tensor type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ty {
    pub elem: Elem,
    pub dims: Vec<i64>,
}

impl Ty {
    pub fn new(elem: Elem, dims: &[i64]) -> Self {
        Self {
            elem,
            dims: dims.to_vec(),
        }
    }
    pub fn f32(dims: &[i64]) -> Self {
        Self::new(Elem::F32, dims)
    }
    pub fn numel(&self) -> i64 {
        self.dims.iter().product()
    }
    pub fn rank(&self) -> usize {
        self.dims.len()
    }
    pub fn mlir(&self) -> String {
        let mut s = String::from("tensor<");
        for d in &self.dims {
            let _ = write!(s, "{d}x");
        }
        s.push_str(self.elem.mlir());
        s.push('>');
        s
    }
    fn with_elem(&self, elem: Elem) -> Self {
        Self {
            elem,
            dims: self.dims.clone(),
        }
    }
}

/// An SSA value with its type.
#[derive(Debug, Clone)]
pub struct Val {
    name: String,
    pub ty: Ty,
}

impl Val {
    pub fn dims(&self) -> &[i64] {
        &self.ty.dims
    }
    pub fn elem(&self) -> Elem {
        self.ty.elem
    }
}

/// Matmul precision (`precision_config`). `Highest` keeps f32 GEMMs in f32
/// on TPU (several bf16 passes); `Default` lets the TPU use one bf16 pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Default,
    Highest,
}

impl Precision {
    fn mlir(self) -> &'static str {
        match self {
            Precision::Default => "DEFAULT",
            Precision::Highest => "HIGHEST",
        }
    }
}

fn arr(v: &[i64]) -> String {
    if v.is_empty() {
        return "array<i64>".into();
    }
    let parts: Vec<String> = v.iter().map(|d| d.to_string()).collect();
    format!("array<i64: {}>", parts.join(", "))
}

fn list(v: &[i64]) -> String {
    let parts: Vec<String> = v.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_f32(v: f32) -> String {
    // MLIR float literals: a hex bit pattern is exact for every value,
    // including infinities.
    format!("0x{:08X}", v.to_bits())
}

/// The body of one function or region: its ops, as text, and the counter that
/// names values (shared with nested regions, so names never repeat).
pub struct Body {
    lines: Vec<String>,
    next: usize,
    indent: usize,
}

impl Body {
    fn new(next: usize, indent: usize) -> Self {
        Self {
            lines: Vec::new(),
            next,
            indent,
        }
    }

    fn fresh(&mut self) -> String {
        let n = format!("%v{}", self.next);
        self.next += 1;
        n
    }

    fn emit(&mut self, line: String) {
        self.lines
            .push(format!("{}{}", "  ".repeat(self.indent), line));
    }

    fn op(&mut self, text: &str, ty: Ty) -> Val {
        let name = self.fresh();
        self.emit(format!("{name} = {text}"));
        Val { name, ty }
    }

    fn sig(ins: &[&Val], out: &Ty) -> String {
        let i: Vec<String> = ins.iter().map(|v| v.ty.mlir()).collect();
        format!("({}) -> {}", i.join(", "), out.mlir())
    }

    fn names(ins: &[&Val]) -> String {
        let n: Vec<&str> = ins.iter().map(|v| v.name.as_str()).collect();
        n.join(", ")
    }

    fn generic(&mut self, op: &str, ins: &[&Val], attrs: &str, out: Ty) -> Val {
        let attrs = if attrs.is_empty() {
            String::new()
        } else {
            format!(" {{{attrs}}}")
        };
        let text = format!(
            "\"stablehlo.{op}\"({}){attrs} : {}",
            Self::names(ins),
            Self::sig(ins, &out)
        );
        self.op(&text, out)
    }

    // ---- constants -------------------------------------------------------

    /// A scalar f32 constant broadcast to `dims`.
    pub fn splat(&mut self, v: f32, dims: &[i64]) -> Val {
        self.splat_elem(v, Elem::F32, dims)
    }

    pub fn splat_elem(&mut self, v: f32, elem: Elem, dims: &[i64]) -> Val {
        // A bf16 constant is written as an f32 literal converted below.
        let lit = match elem {
            Elem::F32 | Elem::Bf16 => fmt_f32(v),
            Elem::I32 | Elem::U8 => format!("{}", v as i64),
            Elem::I1 => (if v != 0.0 { "true" } else { "false" }).to_string(),
        };
        let celem = if elem == Elem::Bf16 { Elem::F32 } else { elem };
        let sty = Ty::new(celem, &[]);
        let c = self.op(
            &format!(
                "\"stablehlo.constant\"() {{value = dense<{lit}> : {}}} : () -> {}",
                sty.mlir(),
                sty.mlir()
            ),
            sty,
        );
        let c = if elem == Elem::Bf16 {
            self.convert(&c, Elem::Bf16)
        } else {
            c
        };
        if dims.is_empty() {
            c
        } else {
            self.broadcast_in_dim(&c, dims, &[])
        }
    }

    pub fn const_i32(&mut self, v: i32) -> Val {
        let ty = Ty::new(Elem::I32, &[]);
        self.op(
            &format!(
                "\"stablehlo.constant\"() {{value = dense<{v}> : tensor<i32>}} : () -> tensor<i32>"
            ),
            ty,
        )
    }

    /// `stablehlo.iota` along `dim`.
    pub fn iota(&mut self, elem: Elem, dims: &[i64], dim: usize) -> Val {
        let ty = Ty::new(elem, dims);
        self.op(
            &format!(
                "\"stablehlo.iota\"() {{iota_dimension = {dim} : i64}} : () -> {}",
                ty.mlir()
            ),
            ty,
        )
    }

    // ---- elementwise -----------------------------------------------------

    fn binary(&mut self, op: &str, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "stablehlo.{op}: operand types differ");
        self.generic(op, &[a, b], "", a.ty.clone())
    }

    pub fn add(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("add", a, b)
    }
    pub fn sub(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("subtract", a, b)
    }
    pub fn mul(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("multiply", a, b)
    }
    pub fn div(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("divide", a, b)
    }
    pub fn max(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("maximum", a, b)
    }
    pub fn min(&mut self, a: &Val, b: &Val) -> Val {
        self.binary("minimum", a, b)
    }

    /// `min(max(a, lo), hi)` for scalar bounds.
    pub fn clamp_scalar(&mut self, a: &Val, lo: f32, hi: f32) -> Val {
        let dims = a.dims().to_vec();
        let l = self.splat_elem(lo, a.elem(), &dims);
        let h = self.splat_elem(hi, a.elem(), &dims);
        let m = self.max(a, &l);
        self.min(&m, &h)
    }

    fn unary(&mut self, op: &str, a: &Val) -> Val {
        self.generic(op, &[a], "", a.ty.clone())
    }

    pub fn exp(&mut self, a: &Val) -> Val {
        self.unary("exponential", a)
    }
    /// `exp` to within 1 ulp in f32 from adds, multiplies and exponent
    /// bits (Cephes `expf`: Cody–Waite reduction `x = k·ln2 + r`, a degree-6
    /// polynomial in `r`, `2^k` built as `(k + 127) << 23`). The TPU's own f32
    /// `exponential` is tens of ulp off (`scripts/tpu/probe_f32_ops.py`);
    /// its adds and multiplies are exact. Inputs are clamped to
    /// [−87.34, 88]: below, the result is the smallest normal; above, e^88.
    pub fn exp_exact(&mut self, x: &Val) -> Val {
        assert_eq!(x.elem(), Elem::F32, "exp_exact is an f32 form");
        let dims = x.dims().to_vec();
        let x = self.clamp_scalar(x, -87.336_54, 88.0);
        let k = self.scale(&x, std::f32::consts::LOG2_E);
        let k = self.unary("round_nearest_even", &k);
        let kc1 = self.scale(&k, 0.693_359_4);
        let r = self.sub(&x, &kc1);
        let kc2 = self.scale(&k, -2.121_944_4e-4);
        let r = self.sub(&r, &kc2);
        let mut p = self.splat(1.987_569_1e-4, &dims);
        for c in [
            1.398_199_9e-3,
            8.333_452e-3,
            4.166_579_6e-2,
            1.666_666_5e-1,
            0.5,
        ] {
            let pr = self.mul(&p, &r);
            p = self.add_scalar(&pr, c);
        }
        let r2 = self.mul(&r, &r);
        let y = self.mul(&p, &r2);
        let y = self.add(&y, &r);
        let y = self.add_scalar(&y, 1.0);
        let ki = self.convert(&k, Elem::I32);
        let e = self.add_scalar(&ki, 127.0);
        let sh = self.splat_elem(23.0, Elem::I32, &dims);
        let e = self.binary("shift_left", &e, &sh);
        let two_k = self.generic("bitcast_convert", &[&e], "", e.ty.with_elem(Elem::F32));
        self.mul(&y, &two_k)
    }

    pub fn rsqrt(&mut self, a: &Val) -> Val {
        self.unary("rsqrt", a)
    }
    pub fn tanh(&mut self, a: &Val) -> Val {
        self.unary("tanh", a)
    }
    pub fn logistic(&mut self, a: &Val) -> Val {
        self.unary("logistic", a)
    }
    pub fn neg(&mut self, a: &Val) -> Val {
        self.unary("negate", a)
    }

    /// `a * s` for a scalar constant `s`.
    pub fn scale(&mut self, a: &Val, s: f32) -> Val {
        let c = self.splat_elem(s, a.elem(), &a.ty.dims.clone());
        self.mul(a, &c)
    }

    /// `a + s` for a scalar constant `s`.
    pub fn add_scalar(&mut self, a: &Val, s: f32) -> Val {
        let c = self.splat_elem(s, a.elem(), &a.ty.dims.clone());
        self.add(a, &c)
    }

    pub fn convert(&mut self, a: &Val, elem: Elem) -> Val {
        if a.elem() == elem {
            return a.clone();
        }
        self.generic("convert", &[a], "", a.ty.with_elem(elem))
    }

    pub fn compare_lt(&mut self, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "compare: operand types differ");
        let out = a.ty.with_elem(Elem::I1);
        self.generic(
            "compare",
            &[a, b],
            "comparison_direction = #stablehlo<comparison_direction LT>",
            out,
        )
    }

    /// `a <dir> b` elementwise, `dir` one of `EQ NE LT LE GT GE`.
    pub fn compare(&mut self, a: &Val, b: &Val, dir: &str) -> Val {
        assert_eq!(a.ty, b.ty, "compare: operand types differ");
        assert!(
            ["EQ", "NE", "LT", "LE", "GT", "GE"].contains(&dir),
            "compare direction {dir}"
        );
        let out = a.ty.with_elem(Elem::I1);
        self.generic(
            "compare",
            &[a, b],
            &format!("comparison_direction = #stablehlo<comparison_direction {dir}>"),
            out,
        )
    }

    /// `pred ? a : b` elementwise.
    pub fn select(&mut self, pred: &Val, a: &Val, b: &Val) -> Val {
        assert_eq!(a.ty, b.ty, "select: operand types differ");
        assert_eq!(pred.ty, a.ty.with_elem(Elem::I1), "select: predicate type");
        self.generic("select", &[pred, a, b], "", a.ty.clone())
    }

    // ---- shapes ----------------------------------------------------------

    pub fn reshape(&mut self, a: &Val, dims: &[i64]) -> Val {
        let out = Ty::new(a.elem(), dims);
        assert_eq!(
            a.ty.numel(),
            out.numel(),
            "reshape {:?} -> {dims:?}",
            a.dims()
        );
        if a.dims() == dims {
            return a.clone();
        }
        self.generic("reshape", &[a], "", out)
    }

    pub fn transpose(&mut self, a: &Val, perm: &[i64]) -> Val {
        assert_eq!(perm.len(), a.ty.rank(), "transpose rank");
        let mut seen = vec![false; perm.len()];
        for &p in perm {
            assert!(!seen[p as usize], "transpose: repeated axis");
            seen[p as usize] = true;
        }
        let dims: Vec<i64> = perm.iter().map(|&p| a.dims()[p as usize]).collect();
        self.generic(
            "transpose",
            &[a],
            &format!("permutation = {}", arr(perm)),
            Ty::new(a.elem(), &dims),
        )
    }

    /// `broadcast_in_dim`: operand axis `i` becomes output axis `map[i]`.
    pub fn broadcast_in_dim(&mut self, a: &Val, dims: &[i64], map: &[i64]) -> Val {
        assert_eq!(map.len(), a.ty.rank(), "broadcast_in_dim: map rank");
        for (i, &m) in map.iter().enumerate() {
            let d = a.dims()[i];
            assert!(
                d == 1 || d == dims[m as usize],
                "broadcast_in_dim {:?} -> {dims:?} via {map:?}",
                a.dims()
            );
        }
        self.generic(
            "broadcast_in_dim",
            &[a],
            &format!("broadcast_dimensions = {}", arr(map)),
            Ty::new(a.elem(), dims),
        )
    }

    /// Broadcast a trailing-aligned operand (numpy rules without new leading
    /// size-1 handling beyond rank extension) to `dims`.
    pub fn broadcast_to(&mut self, a: &Val, dims: &[i64]) -> Val {
        if a.dims() == dims {
            return a.clone();
        }
        let off = dims.len() - a.ty.rank();
        let map: Vec<i64> = (0..a.ty.rank()).map(|i| (i + off) as i64).collect();
        self.broadcast_in_dim(a, dims, &map)
    }

    pub fn slice(&mut self, a: &Val, start: &[i64], limit: &[i64]) -> Val {
        let rank = a.ty.rank();
        assert!(start.len() == rank && limit.len() == rank, "slice rank");
        let dims: Vec<i64> = (0..rank)
            .map(|i| {
                assert!(start[i] >= 0 && start[i] <= limit[i] && limit[i] <= a.dims()[i]);
                limit[i] - start[i]
            })
            .collect();
        let strides = vec![1i64; rank];
        self.generic(
            "slice",
            &[a],
            &format!(
                "start_indices = {}, limit_indices = {}, strides = {}",
                arr(start),
                arr(limit),
                arr(&strides)
            ),
            Ty::new(a.elem(), &dims),
        )
    }

    pub fn concatenate(&mut self, parts: &[&Val], dim: usize) -> Val {
        let first = parts[0];
        let mut dims = first.dims().to_vec();
        dims[dim] = 0;
        for p in parts {
            assert_eq!(p.elem(), first.elem());
            for (i, (&a, &b)) in p.dims().iter().zip(first.dims()).enumerate() {
                if i != dim {
                    assert_eq!(a, b, "concatenate: axis {i}");
                }
            }
            dims[dim] += p.dims()[dim];
        }
        self.generic(
            "concatenate",
            parts,
            &format!("dimension = {dim} : i64"),
            Ty::new(first.elem(), &dims),
        )
    }

    pub fn pad_zero(&mut self, a: &Val, low: &[i64], high: &[i64]) -> Val {
        let rank = a.ty.rank();
        let zero = self.splat_elem(0.0, a.elem(), &[]);
        let dims: Vec<i64> = (0..rank).map(|i| a.dims()[i] + low[i] + high[i]).collect();
        let interior = vec![0i64; rank];
        self.generic(
            "pad",
            &[a, &zero],
            &format!(
                "edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}",
                arr(low),
                arr(high),
                arr(&interior)
            ),
            Ty::new(a.elem(), &dims),
        )
    }

    /// `dynamic_slice` with scalar i32 start indices.
    pub fn dynamic_slice(&mut self, a: &Val, starts: &[&Val], sizes: &[i64]) -> Val {
        assert_eq!(starts.len(), a.ty.rank());
        let mut ins: Vec<&Val> = vec![a];
        ins.extend_from_slice(starts);
        self.generic(
            "dynamic_slice",
            &ins,
            &format!("slice_sizes = {}", arr(sizes)),
            Ty::new(a.elem(), sizes),
        )
    }

    pub fn dynamic_update_slice(&mut self, a: &Val, update: &Val, starts: &[&Val]) -> Val {
        assert_eq!(starts.len(), a.ty.rank());
        let mut ins: Vec<&Val> = vec![a, update];
        ins.extend_from_slice(starts);
        self.generic("dynamic_update_slice", &ins, "", a.ty.clone())
    }

    /// Rows of `table` (its leading axis) at `idx` (i32, any shape):
    /// `out[i..., r...] = table[idx[i...], r...]`, i.e. `table[idx]` in numpy.
    /// Out-of-range indices are clamped (the `gather` semantics).
    pub fn take(&mut self, table: &Val, idx: &Val) -> Val {
        assert_eq!(idx.elem(), Elem::I32, "take: indices must be i32");
        let ir = idx.ty.rank() as i64;
        let tr = table.ty.rank() as i64;
        assert!(tr >= 1, "take: table rank");
        let mut dims: Vec<i64> = idx.dims().to_vec();
        dims.extend_from_slice(&table.dims()[1..]);
        let offset: Vec<i64> = (ir..ir + tr - 1).collect();
        let mut sizes = vec![1i64];
        sizes.extend_from_slice(&table.dims()[1..]);
        let attrs = format!(
            "dimension_numbers = #stablehlo.gather<offset_dims = {}, collapsed_slice_dims = [0], \
             start_index_map = [0], index_vector_dim = {ir}>, indices_are_sorted = false, \
             slice_sizes = {}",
            list(&offset),
            arr(&sizes)
        );
        self.generic(
            "gather",
            &[table, idx],
            &attrs,
            Ty::new(table.elem(), &dims),
        )
    }

    /// Sort `keys` descending along its last axis, stably (equal keys keep
    /// their order, so the lower index comes first), carrying the i32 index
    /// along that axis. Returns `(sorted keys, indices)`.
    pub fn sort_desc_with_index(&mut self, keys: &Val) -> (Val, Val) {
        let r = keys.ty.rank();
        assert!(r >= 1, "sort rank");
        let idx = self.iota(Elem::I32, keys.dims(), r - 1);
        let s = Ty::new(keys.elem(), &[]).mlir();
        let i = Ty::new(Elem::I32, &[]).mlir();
        let (a, b, c, d, g) = (
            self.fresh(),
            self.fresh(),
            self.fresh(),
            self.fresh(),
            self.fresh(),
        );
        let base = self.fresh();
        let pad = "  ".repeat(self.indent);
        let text = format!(
            "{base}:2 = \"stablehlo.sort\"({}, {}) ({{\n\
             {pad}  ^bb0({a}: {s}, {b}: {s}, {c}: {i}, {d}: {i}):\n\
             {pad}    {g} = \"stablehlo.compare\"({a}, {b}) {{comparison_direction = #stablehlo<comparison_direction GT>}} : ({s}, {s}) -> tensor<i1>\n\
             {pad}    \"stablehlo.return\"({g}) : (tensor<i1>) -> ()\n\
             {pad}}}) {{dimension = {} : i64, is_stable = true}} : ({}, {}) -> ({}, {})",
            keys.name,
            idx.name,
            r - 1,
            keys.ty.mlir(),
            idx.ty.mlir(),
            keys.ty.mlir(),
            idx.ty.mlir()
        );
        self.emit(text);
        (
            Val {
                name: format!("{base}#0"),
                ty: keys.ty.clone(),
            },
            Val {
                name: format!("{base}#1"),
                ty: idx.ty.clone(),
            },
        )
    }

    // ---- contractions and reductions --------------------------------------

    /// `dot_general` with the given batch / contracting axes; the output is
    /// `[batch..., lhs free..., rhs free...]` in `out` element type.
    #[allow(clippy::too_many_arguments)]
    pub fn dot_general(
        &mut self,
        lhs: &Val,
        rhs: &Val,
        lb: &[i64],
        rb: &[i64],
        lc: &[i64],
        rc: &[i64],
        out: Elem,
        precision: Precision,
    ) -> Val {
        assert_eq!(lhs.elem(), rhs.elem(), "dot_general operand types");
        let mut dims = Vec::new();
        for (&l, &r) in lb.iter().zip(rb) {
            assert_eq!(lhs.dims()[l as usize], rhs.dims()[r as usize], "batch dims");
            dims.push(lhs.dims()[l as usize]);
        }
        for (&l, &r) in lc.iter().zip(rc) {
            assert_eq!(
                lhs.dims()[l as usize],
                rhs.dims()[r as usize],
                "contracting dims {:?} x {:?}",
                lhs.dims(),
                rhs.dims()
            );
        }
        for (i, &d) in lhs.dims().iter().enumerate() {
            let i = i as i64;
            if !lb.contains(&i) && !lc.contains(&i) {
                dims.push(d);
            }
        }
        for (i, &d) in rhs.dims().iter().enumerate() {
            let i = i as i64;
            if !rb.contains(&i) && !rc.contains(&i) {
                dims.push(d);
            }
        }
        let p = precision.mlir();
        let attrs = format!(
            "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = {}, \
             rhs_batching_dimensions = {}, lhs_contracting_dimensions = {}, \
             rhs_contracting_dimensions = {}>, precision_config = \
             [#stablehlo<precision {p}>, #stablehlo<precision {p}>]",
            list(lb),
            list(rb),
            list(lc),
            list(rc)
        );
        self.generic("dot_general", &[lhs, rhs], &attrs, Ty::new(out, &dims))
    }

    /// A 3-D convolution in PyTorch's layout: `x` is `[N, Cin, D, H, W]`,
    /// `w` is `[Cout, Cin, kD, kH, kW]` (cross-correlation, stride 1, no
    /// dilation), `pad` is `[(lo, hi); 3]` zero padding per spatial axis.
    /// The output is `[N, Cout, D', H', W']` in element type `out` (f32
    /// accumulation from bf16 operands, as `dot_general`).
    pub fn conv3d(
        &mut self,
        x: &Val,
        w: &Val,
        pad: [(i64, i64); 3],
        out: Elem,
        precision: Precision,
    ) -> Val {
        assert_eq!(x.elem(), w.elem(), "conv3d operand types");
        assert_eq!(x.ty.rank(), 5, "conv3d input rank");
        assert_eq!(w.ty.rank(), 5, "conv3d kernel rank");
        assert_eq!(
            x.dims()[1],
            w.dims()[1],
            "conv3d channels {:?} x {:?}",
            x.dims(),
            w.dims()
        );
        let mut dims = vec![x.dims()[0], w.dims()[0]];
        for (i, &(lo, hi)) in pad.iter().enumerate() {
            let o = x.dims()[2 + i] + lo + hi - w.dims()[2 + i] + 1;
            assert!(o > 0, "conv3d: empty output on axis {i}");
            dims.push(o);
        }
        let p = precision.mlir();
        let attrs = format!(
            "batch_group_count = 1 : i64, \
             dimension_numbers = #stablehlo.conv<[b, f, 0, 1, 2]x[o, i, 0, 1, 2]->[b, f, 0, 1, 2]>, \
             feature_group_count = 1 : i64, \
             padding = dense<[[{}, {}], [{}, {}], [{}, {}]]> : tensor<3x2xi64>, \
             precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>], \
             rhs_dilation = array<i64: 1, 1, 1>, window_strides = array<i64: 1, 1, 1>",
            pad[0].0, pad[0].1, pad[1].0, pad[1].1, pad[2].0, pad[2].1
        );
        self.generic("convolution", &[x, w], &attrs, Ty::new(out, &dims))
    }

    /// A 2-D convolution in PyTorch's layout: `x` `[N, Cin, H, W]`, `w`
    /// `[Cout, Cin, kH, kW]`, stride 1, zero padding `pad` on every side.
    pub fn conv2d(&mut self, x: &Val, w: &Val, pad: i64, out: Elem, precision: Precision) -> Val {
        assert_eq!(x.elem(), w.elem(), "conv2d operand types");
        assert_eq!(x.ty.rank(), 4, "conv2d input rank");
        assert_eq!(w.ty.rank(), 4, "conv2d kernel rank");
        assert_eq!(
            x.dims()[1],
            w.dims()[1],
            "conv2d channels {:?} x {:?}",
            x.dims(),
            w.dims()
        );
        let oh = x.dims()[2] + 2 * pad - w.dims()[2] + 1;
        let ow = x.dims()[3] + 2 * pad - w.dims()[3] + 1;
        assert!(oh > 0 && ow > 0, "conv2d: empty output");
        let p = precision.mlir();
        let attrs = format!(
            "batch_group_count = 1 : i64, \
             dimension_numbers = #stablehlo.conv<[b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]>, \
             feature_group_count = 1 : i64, \
             padding = dense<[[{pad}, {pad}], [{pad}, {pad}]]> : tensor<2x2xi64>, \
             precision_config = [#stablehlo<precision {p}>, #stablehlo<precision {p}>], \
             rhs_dilation = array<i64: 1, 1>, window_strides = array<i64: 1, 1>"
        );
        let dims = [x.dims()[0], w.dims()[0], oh, ow];
        self.generic("convolution", &[x, w], &attrs, Ty::new(out, &dims))
    }

    /// Round half to even.
    pub fn round_even(&mut self, a: &Val) -> Val {
        self.unary("round_nearest_even", a)
    }

    fn reduce(&mut self, a: &Val, axes: &[i64], op: &str, init: f32) -> Val {
        let init_v = self.splat_elem(init, a.elem(), &[]);
        let dims: Vec<i64> = a
            .dims()
            .iter()
            .enumerate()
            .filter(|(i, _)| !axes.contains(&(*i as i64)))
            .map(|(_, &d)| d)
            .collect();
        let out = Ty::new(a.elem(), &dims);
        let s = Ty::new(a.elem(), &[]).mlir();
        let x = self.fresh();
        let y = self.fresh();
        let r = self.fresh();
        let name = self.fresh();
        let pad = "  ".repeat(self.indent);
        let text = format!(
            "{name} = \"stablehlo.reduce\"({}, {}) ({{\n\
             {pad}  ^bb0({x}: {s}, {y}: {s}):\n\
             {pad}    {r} = \"stablehlo.{op}\"({x}, {y}) : ({s}, {s}) -> {s}\n\
             {pad}    \"stablehlo.return\"({r}) : ({s}) -> ()\n\
             {pad}}}) {{dimensions = {}}} : ({}, {s}) -> {}",
            a.name,
            init_v.name,
            arr(axes),
            a.ty.mlir(),
            out.mlir()
        );
        self.emit(text);
        Val { name, ty: out }
    }

    pub fn reduce_sum(&mut self, a: &Val, axes: &[i64]) -> Val {
        self.reduce(a, axes, "add", 0.0)
    }

    pub fn reduce_max(&mut self, a: &Val, axes: &[i64]) -> Val {
        self.reduce(a, axes, "maximum", f32::NEG_INFINITY)
    }

    // ---- control flow ------------------------------------------------------

    /// `stablehlo.while` over `carried` values. `cond` returns an `i1`
    /// scalar; `body` returns the next carried values (same types). Regions
    /// see only the carried values (pass everything they read through them).
    pub fn while_loop(
        &mut self,
        carried: &[&Val],
        cond: impl FnOnce(&mut Body, &[Val]) -> Val,
        body: impl FnOnce(&mut Body, &[Val]) -> Vec<Val>,
    ) -> Vec<Val> {
        let tys: Vec<Ty> = carried.iter().map(|v| v.ty.clone()).collect();
        let ty_list: Vec<String> = tys.iter().map(|t| t.mlir()).collect();
        let ty_list = ty_list.join(", ");
        let region = |me: &mut Body, f: &mut dyn FnMut(&mut Body, &[Val]) -> Vec<Val>| {
            let mut r = Body::new(me.next, me.indent + 2);
            let args: Vec<Val> = tys
                .iter()
                .map(|t| Val {
                    name: r.fresh(),
                    ty: t.clone(),
                })
                .collect();
            let res = f(&mut r, &args);
            me.next = r.next;
            let header: Vec<String> = args
                .iter()
                .map(|a| format!("{}: {}", a.name, a.ty.mlir()))
                .collect();
            let rnames: Vec<&str> = res.iter().map(|v| v.name.as_str()).collect();
            let rtys: Vec<String> = res.iter().map(|v| v.ty.mlir()).collect();
            let pad = "  ".repeat(me.indent + 1);
            let mut text = format!("{pad}^bb0({}):\n", header.join(", "));
            for l in &r.lines {
                text.push_str(l);
                text.push('\n');
            }
            let _ = write!(
                text,
                "{pad}  \"stablehlo.return\"({}) : ({}) -> ()",
                rnames.join(", "),
                rtys.join(", ")
            );
            (text, res)
        };
        let mut cond = Some(cond);
        let (ctext, cres) = region(self, &mut |r: &mut Body, a: &[Val]| {
            let f = cond.take().expect("cond region built once");
            vec![f(r, a)]
        });
        assert_eq!(
            cres[0].ty,
            Ty::new(Elem::I1, &[]),
            "while cond must be i1[]"
        );
        let mut body = Some(body);
        let (btext, bres) = region(self, &mut |r: &mut Body, a: &[Val]| {
            let f = body.take().expect("body region built once");
            f(r, a)
        });
        let btys: Vec<Ty> = bres.iter().map(|v| v.ty.clone()).collect();
        assert_eq!(btys, tys, "while body must return the carried types");
        let base = self.fresh();
        let pad = "  ".repeat(self.indent);
        let text = format!(
            "{base}:{} = \"stablehlo.while\"({}) ({{\n{ctext}\n{pad}}}, {{\n{btext}\n{pad}}}) : ({ty_list}) -> ({ty_list})",
            carried.len(),
            Self::names(carried),
        );
        self.emit(text);
        (0..carried.len())
            .map(|i| Val {
                name: format!("{base}#{i}"),
                ty: tys[i].clone(),
            })
            .collect()
    }

    /// `func.call @callee(args) : (...) -> out`.
    pub fn call(&mut self, callee: &str, ins: &[&Val], out: Ty) -> Val {
        let text = format!(
            "func.call @{callee}({}) : {}",
            Self::names(ins),
            Self::sig(ins, &out)
        );
        self.op(&text, out)
    }
}

/// One `func.func` in a module.
pub struct Func {
    name: String,
    public: bool,
    params: Vec<Val>,
    pub body: Body,
}

impl Func {
    pub fn new(name: &str, public: bool) -> Self {
        Self {
            name: name.to_string(),
            public,
            params: Vec::new(),
            body: Body::new(0, 2),
        }
    }

    /// Add a parameter (all parameters before any op).
    pub fn param(&mut self, ty: Ty) -> Val {
        assert!(self.body.lines.is_empty(), "parameters come before ops");
        let v = Val {
            name: format!("%arg{}", self.params.len()),
            ty,
        };
        self.params.push(v.clone());
        v
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// The function's text, returning `results`.
    pub fn finish(self, results: &[&Val]) -> String {
        let params: Vec<String> = self
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty.mlir()))
            .collect();
        let rtys: Vec<String> = results.iter().map(|v| v.ty.mlir()).collect();
        let rnames: Vec<&str> = results.iter().map(|v| v.name.as_str()).collect();
        let vis = if self.public { "public" } else { "private" };
        let rsig = if rtys.len() == 1 {
            rtys[0].clone()
        } else {
            format!("({})", rtys.join(", "))
        };
        let mut s = format!(
            "  func.func {vis} @{}({}) -> {rsig} {{\n",
            self.name,
            params.join(", ")
        );
        for l in &self.body.lines {
            s.push_str(l);
            s.push('\n');
        }
        let _ = writeln!(
            s,
            "    \"func.return\"({}) : ({}) -> ()",
            rnames.join(", "),
            rtys.join(", ")
        );
        s.push_str("  }\n");
        s
    }
}

/// Wrap function texts into a module; `main` must be one of them.
pub fn module(name: &str, funcs: &[String]) -> String {
    let mut s = format!("module @{name} {{\n");
    for f in funcs {
        s.push_str(f);
    }
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_print_as_mlir() {
        assert_eq!(Ty::f32(&[2, 3]).mlir(), "tensor<2x3xf32>");
        assert_eq!(Ty::new(Elem::I32, &[]).mlir(), "tensor<i32>");
        assert_eq!(Ty::new(Elem::Bf16, &[4]).mlir(), "tensor<4xbf16>");
    }

    #[test]
    fn add_function_text() {
        let mut f = Func::new("main", true);
        let a = f.param(Ty::f32(&[2]));
        let b = f.param(Ty::f32(&[2]));
        let c = f.body.add(&a, &b);
        let text = module("m", &[f.finish(&[&c])]);
        assert!(text.contains(
            "%v0 = \"stablehlo.add\"(%arg0, %arg1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>"
        ));
        assert!(text.contains(
            "func.func public @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32>"
        ));
    }

    #[test]
    fn dot_general_shape() {
        let mut f = Func::new("main", true);
        let a = f.param(Ty::f32(&[4, 5, 6]));
        let b = f.param(Ty::f32(&[4, 7, 6]));
        let c = f.body.dot_general(
            &a,
            &b,
            &[0],
            &[0],
            &[2],
            &[2],
            Elem::F32,
            Precision::Highest,
        );
        assert_eq!(c.dims(), &[4, 5, 7]);
    }

    #[test]
    fn exp_exact_emits_no_device_exponential() {
        let mut f = Func::new("main", true);
        let x = f.param(Ty::f32(&[4]));
        let y = f.body.exp_exact(&x);
        assert_eq!(y.ty, Ty::f32(&[4]));
        let text = f.finish(&[&y]);
        assert!(!text.contains("stablehlo.exponential"));
        assert!(text.contains("stablehlo.round_nearest_even"));
        assert!(text.contains("stablehlo.shift_left"));
        assert!(text.contains("stablehlo.bitcast_convert"));
    }

    #[test]
    fn conv3d_shape_and_text() {
        let mut f = Func::new("main", true);
        let x = f.param(Ty::f32(&[1, 4, 5, 6, 7]));
        let w = f.param(Ty::f32(&[8, 4, 3, 3, 3]));
        let y = f.body.conv3d(
            &x,
            &w,
            [(0, 0), (1, 1), (1, 1)],
            Elem::F32,
            Precision::Highest,
        );
        assert_eq!(y.dims(), &[1, 8, 3, 6, 7]);
        let text = f.finish(&[&y]);
        assert!(text.contains("tensor<3x2xi64>"));
    }

    #[test]
    fn reduce_drops_axes() {
        let mut f = Func::new("main", true);
        let a = f.param(Ty::f32(&[3, 4, 5]));
        let r = f.body.reduce_sum(&a, &[1]);
        assert_eq!(r.dims(), &[3, 5]);
    }

    #[test]
    #[should_panic(expected = "operand types differ")]
    fn mismatched_add_panics() {
        let mut f = Func::new("main", true);
        let a = f.param(Ty::f32(&[2]));
        let b = f.param(Ty::f32(&[3]));
        f.body.add(&a, &b);
    }

    #[test]
    fn take_shapes_and_text() {
        let mut f = Func::new("main", true);
        let t = f.param(Ty::f32(&[10, 3, 4]));
        let i = f.param(Ty::new(Elem::I32, &[2, 5]));
        let g = f.body.take(&t, &i);
        assert_eq!(g.dims(), &[2, 5, 3, 4]);
        let text = f.finish(&[&g]);
        assert!(text.contains("offset_dims = [2, 3]"));
        assert!(text.contains("index_vector_dim = 2"));
        assert!(text.contains("slice_sizes = array<i64: 1, 3, 4>"));
    }

    #[test]
    fn sort_returns_keys_and_indices() {
        let mut f = Func::new("main", true);
        let a = f.param(Ty::f32(&[3, 7]));
        let (k, i) = f.body.sort_desc_with_index(&a);
        assert_eq!(k.ty, Ty::f32(&[3, 7]));
        assert_eq!(i.ty, Ty::new(Elem::I32, &[3, 7]));
        let text = f.finish(&[&k, &i]);
        assert!(text.contains("is_stable = true"));
        assert!(text.contains("dimension = 1 : i64"));
        assert!(text.contains("comparison_direction GT"));
    }

    #[test]
    fn empty_arrays_print_without_colon() {
        assert_eq!(arr(&[]), "array<i64>");
        assert_eq!(arr(&[1, 0]), "array<i64: 1, 0>");
    }

    #[test]
    fn float_literals_are_exact() {
        assert_eq!(fmt_f32(1.0), "0x3F800000");
        assert_eq!(fmt_f32(f32::NEG_INFINITY), "0xFF800000");
    }
}
