//! Streaming Odyssey graphs use a row-major [time, channels] working set.
//! The leading batch dimension is a view; convolution history is not an IO port.
use crate::{onnx::*, *};
use serde_json::json;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct Matrix {
    id: u16,
    rows: u16,
    cols: u16,
    batched: bool,
    exclusive: bool,
}

fn dim(n: usize) -> Result<u16, String> {
    u16::try_from(n)
        .ok()
        .filter(|&n| n != 0)
        .ok_or_else(|| format!("invalid matrix dimension {n}"))
}

impl Matrix {
    fn from_shape(shape: &[usize]) -> Result<Self, String> {
        let (&rows, &cols) = match shape {
            [r, c] | [1, r, c] => (r, c),
            _ => return Err(format!("expected [T,C] or [1,T,C], got {shape:?}")),
        };
        Ok(Self {
            id: NO_TENSOR,
            rows: dim(rows)?,
            cols: dim(cols)?,
            batched: shape.len() == 3,
            exclusive: true,
        })
    }

    fn op(self, code: OpCode) -> OpDesc {
        OpDesc {
            opcode: code as u8,
            src0: self.id,
            m: self.rows,
            k: self.cols,
            n: self.cols,
            quant_dtype: DType::F32 as u8,
            ..Default::default()
        }
    }
}

struct Graph<'a> {
    constants: HashMap<&'a str, &'a TensorProto>,
    users: HashMap<&'a str, Vec<&'a NodeProto>>,
    outputs: HashMap<&'a str, &'a ValueInfoProto>,
}

impl<'a> Graph<'a> {
    fn new(g: &'a GraphProto) -> Result<Self, String> {
        let mut graph = Self {
            constants: g.initializer.iter().map(|t| (t.name.as_str(), t)).collect(),
            users: HashMap::new(),
            outputs: g.output.iter().map(|t| (t.name.as_str(), t)).collect(),
        };
        for n in &g.node {
            // Check arities before following edges, including nodes consumed by fusions.
            let count = n.input.len();
            let valid = match n.op_type.as_str() {
                "HybridGemm" => (5..=6).contains(&count),
                "Concat" => count >= 2 && n.int("axis", -1) == 0,
                "Slice" => (3..=5).contains(&count),
                "Add" | "Sub" | "Mul" | "Reshape" => count == 2,
                "Squeeze" | "Unsqueeze" => (1..=2).contains(&count),
                "ReduceSum" | "ReduceMax" => {
                    count == 1 && n.ints("axes") == Some(&[0][..]) && n.int("keepdims", 1) == 1
                }
                "Relu" | "Sigmoid" | "Softmax" | "Tanh" | "Identity" | "Flatten" => count == 1,
                _ => false,
            };
            if !valid || n.output.len() != 1 || n.output[0].is_empty() {
                return Err(format!("unsupported Odyssey {} at {}", n.op_type, n.name));
            }
            for input in &n.input {
                if !input.is_empty() {
                    graph.users.entry(input).or_default().push(n);
                }
            }
        }
        Ok(graph)
    }

    fn constant(&self, name: &str) -> Result<&'a TensorProto, String> {
        self.constants
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing initializer {name}"))
    }

    fn scalar(&self, name: &str) -> Result<i64, String> {
        match self.constant(name)?.ints()?.as_slice() {
            &[i] => Ok(i),
            _ => Err(format!("expected single integer in {name}")),
        }
    }

    fn users(&self, name: &str) -> &[&'a NodeProto] {
        self.users.get(name).map_or(&[], Vec::as_slice)
    }

    // Never fuse through a value exposed to another branch or to the caller.
    fn unique(&self, name: &str) -> Option<&'a NodeProto> {
        match self.users(name) {
            &[node] if !self.outputs.contains_key(name) => Some(node),
            _ => None,
        }
    }

    fn next(&self, node: &NodeProto, op: &str) -> Result<&'a NodeProto, String> {
        self.unique(&node.output[0])
            .filter(|n| n.op_type == op)
            .ok_or_else(|| format!("expected one {op} after {}", node.output[0]))
    }

    fn slice(&self, n: &NodeProto, total: usize) -> Result<(usize, usize), String> {
        if n.op_type != "Slice" {
            return Err(format!("expected Slice, got {}", n.op_type));
        }
        for (name, expected) in n.input[3..].iter().zip([0, 1]) {
            if !name.is_empty() && self.scalar(name)? != expected {
                return Err(format!("expected contiguous row slice at {}", n.output[0]));
            }
        }
        let start = self.scalar(&n.input[1])?;
        let start = if start < 0 {
            total as i64 + start
        } else {
            start
        };
        let end = self.scalar(&n.input[2])?;
        if start < 0 || start >= end || end > total as i64 {
            return Err(format!("invalid slice [{start}:{end}] of {total} rows"));
        }
        Ok((start as usize, end as usize))
    }

    fn alias(&self, n: &NodeProto, mut x: Matrix) -> Result<Matrix, String> {
        match n.op_type.as_str() {
            "Identity" => (),
            "Squeeze" | "Unsqueeze" => {
                let squeeze = n.op_type == "Squeeze";
                let axis_zero = match n.input.get(1) {
                    Some(name) => self.scalar(name)? == 0,
                    None => n.ints("axes") == Some(&[0][..]),
                };
                if x.batched != squeeze || !axis_zero {
                    return Err("expected singleton batch axis".into());
                }
                x.batched = !squeeze;
            }
            "Flatten" if n.int("axis", 1) == 1 => {
                if x.batched {
                    x.cols = x
                        .rows
                        .checked_mul(x.cols)
                        .ok_or("flattened matrix too wide")?;
                    x.rows = 1;
                    x.batched = false;
                }
            }
            "Reshape" => {
                let shape = self
                    .constant(&n.input[1])?
                    .ints()?
                    .into_iter()
                    .map(|d| usize::try_from(d).map_err(|_| "invalid reshape dimension"))
                    .collect::<Result<Vec<_>, _>>()?;
                let y = Matrix::from_shape(&shape)?;
                if u32::from(y.rows) * u32::from(y.cols) != u32::from(x.rows) * u32::from(x.cols) {
                    return Err("reshape changes element count".into());
                }
                x = Matrix {
                    id: x.id,
                    exclusive: x.exclusive,
                    ..y
                };
            }
            _ => return Err(format!("unsupported view {}", n.op_type)),
        }
        Ok(x)
    }
}

struct Lower<'a> {
    b: Builder,
    values: HashMap<&'a str, Matrix>,
    fused: HashSet<&'a str>,
}

impl<'a> Lower<'a> {
    fn get(&self, name: &str) -> Result<Matrix, String> {
        self.values
            .get(name)
            .copied()
            .ok_or_else(|| format!("unmapped Odyssey tensor {name}"))
    }

    fn take(&mut self, n: &'a NodeProto) -> &'a str {
        self.fused.insert(&n.output[0]);
        &n.output[0]
    }

    fn emit(&mut self, name: &'a str, mut op: OpDesc, batched: bool) -> Result<(), String> {
        let rows = if op.opcode == OpCode::ElementwiseAct as u8
            && op.param0 == ActKind::ReduceMax as u32
        {
            1
        } else {
            op.m
        };
        if op.dst == NO_TENSOR {
            op.dst = self.b.tensor(
                name,
                &[rows as usize, op.n as usize],
                TENSOR_FLAG_INTERMEDIATE,
            )?;
        }
        self.values.insert(
            name,
            Matrix {
                id: op.dst,
                rows,
                cols: op.n,
                batched,
                exclusive: true,
            },
        );
        self.b.plan.ops.push(op);
        Ok(())
    }

    fn gemm(&mut self, g: &Graph<'a>, n: &'a NodeProto, x: Matrix) -> Result<(), String> {
        let w = g.constant(&n.input[1])?;
        let shape = w.shape()?;
        if n.int("transA", 0) != 0
            || n.int("transB", 1) != 1
            || n.float("alpha", 1.) != 1.
            || n.float("beta", 1.) != 1.
            || shape.len() != 2
            || shape[1] != x.cols as usize
            || w.data_type != 3
        {
            return Err(format!(
                "unsupported HybridGemm dimensions, type or attributes at {}",
                n.output[0]
            ));
        }
        let cols = dim(shape[0])?;
        let bias = n
            .input
            .get(5)
            .filter(|s| !s.is_empty())
            .map(|s| g.constant(s)?.f32())
            .transpose()?;
        let (weight_off, meta_off) = self.b.gemm(
            w,
            &g.constant(&n.input[2])?.f32()?,
            &g.constant(&n.input[3])?.i32()?,
            &g.constant(&n.input[4])?.i32()?,
            bias.as_deref(),
        )?;
        let mut op = OpDesc {
            n: cols,
            weight_off,
            meta_off,
            quant_dtype: DType::I8 as u8,
            ..x.op(OpCode::HybridGemmFused)
        };
        let mut out = n.output[0].as_str();
        if let Some(add) = g.unique(out).filter(|n| n.op_type == "Add") {
            let other = &add.input[usize::from(add.input[0] == out)];
            // The skip projection can appear before the main branch in graph order.
            if let Some(res) = self.values.get(other.as_str()) {
                if (res.rows, res.cols, res.batched) != (x.rows, cols, x.batched) {
                    return Err(format!("residual shape mismatch at {}", add.name));
                }
                op.src1 = res.id;
                op.epilogue_flags |= EPILOGUE_RES_ADD;
                out = self.take(add);
            }
        }
        let mut y = Matrix { cols, ..x };
        if let Some(view) = g.unique(out).filter(|n| n.op_type == "Unsqueeze") {
            y = g.alias(view, y)?;
            out = self.take(view);
        }
        if let Some(act) = g.unique(out) {
            let flag = match act.op_type.as_str() {
                "Relu" => EPILOGUE_RELU,
                "Sigmoid" => EPILOGUE_SIGMOID,
                "Softmax" => {
                    check_softmax(act, y)?;
                    EPILOGUE_SOFTMAX
                }
                _ => 0,
            };
            if flag != 0 {
                op.epilogue_flags |= flag;
                out = self.take(act);
            }
        }
        self.emit(out, op, y.batched)
    }

    fn normalize(&mut self, g: &Graph<'a>, n: &'a NodeProto, x: Matrix) -> Result<(), String> {
        let mul = g.next(n, "Mul")?;
        let mut params = g.constant(&n.input[1])?.f32()?;
        let inv = g.constant(&mul.input[1])?.f32()?;
        if params.len() != x.cols as usize || inv.len() != params.len() {
            return Err("normalization channel mismatch".into());
        }
        params.extend_from_slice(&inv);
        let mut op = x.op(OpCode::GlobalNorm);
        op.aux_off = self.b.aux(&params);
        if x.exclusive {
            op.dst = x.id;
        }
        let out = self.take(mul);
        self.emit(out, op, x.batched)
    }

    // Match either per-row pooling or depthwise filtering. In both cases the
    // join's input order must agree with the chronological order of the slices.
    fn windows(
        &mut self,
        g: &Graph<'a>,
        branches: &[&'a NodeProto],
        total: usize,
        op: &mut OpDesc,
    ) -> Result<&'a str, String> {
        let pool = op.opcode == OpCode::MaxPool1d as u8;
        let mut slices = branches
            .iter()
            .map(|&s| Ok((g.slice(s, total)?, s)))
            .collect::<Result<Vec<_>, String>>()?;
        slices.sort_unstable_by_key(|&((start, _), _)| start);
        if slices.len() < 2 {
            return Err("expected multiple streaming windows".into());
        }
        let ((first, width), _) = slices[0];
        let ((stride, _), _) = slices[1];
        if stride == 0
            || stride > u8::MAX as usize
            || first != 0
            || slices.last().map(|&((_, end), _)| end) != Some(total)
        {
            return Err("invalid streaming window coverage".into());
        }
        let taps = !pool && slices.len() == 2;
        let mut kernel = Vec::new();
        let mut join: Option<&'a NodeProto> = None;
        for (i, ((start, end), slice)) in slices.iter().enumerate() {
            if *start != i * stride || end - start != width {
                return Err("irregular streaming windows".into());
            }
            self.take(slice);
            let last = if pool {
                g.next(slice, "ReduceMax")?
            } else {
                let mul = g.next(slice, "Mul")?;
                let w = g.constant(&mul.input[1])?;
                let rows = if taps { 1 } else { width };
                if w.shape()? != [rows, op.k as usize] {
                    return Err("invalid depthwise kernel shape".into());
                }
                let weights = w.f32()?;
                if taps {
                    kernel.extend_from_slice(&weights);
                    mul
                } else {
                    if i == 0 {
                        kernel = weights;
                    } else if weights != kernel {
                        return Err("depthwise kernels differ between windows".into());
                    }
                    self.take(mul);
                    g.next(mul, "ReduceSum")?
                }
            };
            self.take(last);
            let dest = g.next(last, if taps { "Add" } else { "Concat" })?;
            if dest.input.len() != slices.len()
                || dest.input[i] != last.output[0]
                || join.is_some_and(|other| !std::ptr::eq(other, dest))
            {
                return Err("inconsistent streaming window join".into());
            }
            join = Some(dest);
        }
        if taps && (stride != 1 || width != op.param0 as usize) {
            return Err("invalid two-tap depthwise convolution".into());
        }
        op.m = dim(if taps { width } else { slices.len() })?;
        op.k_h = if taps {
            2
        } else {
            u8::try_from(width).map_err(|_| "window too wide")?
        };
        op.s_h = stride as u8;
        if !pool {
            op.aux_off = self.b.aux(&kernel);
        }
        Ok(self.take(join.ok_or("missing window join")?))
    }

    fn depthwise(&mut self, g: &Graph<'a>, n: &'a NodeProto) -> Result<(), String> {
        let state = g.constant(&n.input[0])?;
        let shape = state.shape()?;
        let x = self.get(&n.input[1])?;
        if n.input.len() != 2
            || x.batched
            || shape.len() != 2
            || shape[1] != x.cols as usize
            || shape[0] == 0
        {
            return Err(format!("invalid streaming state {}", state.name));
        }
        let total = shape[0] + x.rows as usize;
        let mut branches = Vec::new();
        let mut update = None;
        for &node in g.users(&n.output[0]) {
            if let Some(output) = g
                .outputs
                .get(node.output[0].as_str())
                .filter(|o| o.name.starts_with("conv_buffer_output/"))
            {
                // Save exactly the tail of [history; current], after evaluating all taps.
                if update.is_some()
                    || g.slice(node, total)? != (x.rows as usize, total)
                    || output.shape()? != shape
                    || !g.users(&output.name).is_empty()
                {
                    return Err(format!("invalid state update {}", output.name));
                }
                update = Some(node);
            } else {
                branches.push(node);
            }
        }
        self.take(update.ok_or_else(|| format!("missing state update for {}", state.name))?);
        let mut op = OpDesc {
            param0: x.rows.into(),
            k_w: 1,
            s_w: 1,
            ..x.op(OpCode::DepthwiseConv1d)
        };
        op.state_slot = self.b.state(
            &state.name,
            shape[0],
            shape[1],
            StateSlotKind::RingConv,
            Some(&state.f32()?),
        )?;
        let out = match branches.as_slice() {
            &[mul] if mul.op_type == "Mul" => {
                let sum = g.next(mul, "ReduceSum")?;
                let kernel = g.constant(&mul.input[1])?;
                if kernel.shape()? != [total, shape[1]] {
                    return Err("decoder kernel shape mismatch".into());
                }
                op.m = 1;
                op.k_h = u8::try_from(total).map_err(|_| "decoder kernel too large")?;
                op.s_h = 1;
                op.aux_off = self.b.aux(&kernel.f32()?);
                self.take(mul);
                self.take(sum)
            }
            _ => self.windows(g, &branches, total, &mut op)?,
        };
        self.emit(out, op, false)
    }

    fn node(&mut self, g: &Graph<'a>, n: &'a NodeProto) -> Result<(), String> {
        let out = n.output[0].as_str();
        if self.fused.contains(out) {
            return Ok(());
        }
        if n.op_type == "Concat" {
            return self.depthwise(g, n);
        }
        let mut x = self.get(&n.input[0])?;
        x.exclusive &= g.unique(&n.input[0]).is_some();
        match n.op_type.as_str() {
            "Identity" | "Squeeze" | "Unsqueeze" | "Reshape" | "Flatten" => {
                self.values.insert(out, g.alias(n, x)?);
                Ok(())
            }
            "Sub" => self.normalize(g, n, x),
            "HybridGemm" => self.gemm(g, n, x),
            "Slice" if !x.batched => {
                let slices: Vec<_> = g
                    .users(&n.input[0])
                    .iter()
                    .copied()
                    .filter(|s| s.op_type == "Slice")
                    .collect();
                let mut op = OpDesc {
                    param0: x.rows.into(),
                    k_w: 1,
                    s_w: 1,
                    ..x.op(OpCode::MaxPool1d)
                };
                let name = self.windows(g, &slices, x.rows as usize, &mut op)?;
                self.emit(name, op, false)
            }
            kind => {
                let act = match kind {
                    "ReduceMax" if !x.batched => ActKind::ReduceMax,
                    "Relu" => ActKind::Relu,
                    "Sigmoid" => ActKind::Sigmoid,
                    "Tanh" => ActKind::Tanh,
                    "Softmax" => {
                        check_softmax(n, x)?;
                        ActKind::Softmax
                    }
                    _ => return Err(format!("unmatched {kind} at {out}")),
                };
                self.emit(
                    out,
                    OpDesc {
                        param0: act as u32,
                        ..x.op(OpCode::ElementwiseAct)
                    },
                    x.batched,
                )
            }
        }
    }
}

fn check_softmax(n: &NodeProto, x: Matrix) -> Result<(), String> {
    let axis = n.int("axis", -1);
    if axis != -1 && axis != if x.batched { 2 } else { 1 } {
        return Err("expected softmax over channels".into());
    }
    Ok(())
}

pub(crate) fn lower(g: &GraphProto, props: &HashMap<String, String>) -> Result<Plan, String> {
    let index = Graph::new(g)?;
    let mut inputs = g
        .input
        .iter()
        .filter(|i| !index.constants.contains_key(i.name.as_str()));
    let input = inputs.next().ok_or("missing Odyssey input")?;
    if inputs.next().is_some() {
        return Err("expected one Odyssey input".into());
    }
    let step = props
        .get("step_ms")
        .map(|s| s.parse::<u16>())
        .transpose()
        .map_err(|_| "invalid step_ms")?
        .unwrap_or(80);
    if step == 0 {
        return Err("zero step_ms".into());
    }
    let role = g
        .output
        .iter()
        .find(|o| !o.name.starts_with("conv_buffer_output/"))
        .ok_or("missing Odyssey output")?;
    let id = props
        .get("model_id")
        .map(String::as_str)
        .unwrap_or(match role.name.as_str() {
            "encoder_embeddings" => "odyssey_encoder",
            "msww/posteriors" => "odyssey_msww",
            "sid/embeddings" => "odyssey_sid",
            "dvad/posteriors" => "odyssey_dvad",
            _ => "odyssey",
        });
    let mut b = Builder::new(id, step);
    let shape = input.shape()?;
    let mut x = Matrix::from_shape(&shape)?;
    x.id = b.tensor(
        &input.name,
        &[x.rows as usize, x.cols as usize],
        TENSOR_FLAG_INPUT,
    )?;
    b.input(x.id, &input.name, &shape)?;
    let mut lower = Lower {
        b,
        values: HashMap::from([(input.name.as_str(), x)]),
        fused: HashSet::new(),
    };
    for n in &g.node {
        lower
            .node(&index, n)
            .map_err(|e| format!("{}: {e}", n.output[0]))?;
    }
    for o in &g.output {
        if o.name.starts_with("conv_buffer_output/") && lower.fused.contains(o.name.as_str()) {
            continue;
        }
        let y = lower.get(&o.name)?;
        let shape = o.shape()?;
        let expected = Matrix::from_shape(&shape)?;
        if (expected.rows, expected.cols, expected.batched) != (y.rows, y.cols, y.batched) {
            return Err(format!("output shape mismatch for {}", o.name));
        }
        lower.b.output(y.id, &o.name, &shape)?;
    }
    lower
        .b
        .finish(json!({"source_format":"nemort_onnx", "quant_scheme":"nemort_i8_cpunk_u8_0_127"}))
}
