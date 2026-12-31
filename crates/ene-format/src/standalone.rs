//! Lower NeMoRt streaming CNNs and single-step recurrent heads. Replicated
//! training batches represent independent streams; a session owns one lane.

use crate::{onnx::*, *};
use serde_json::json;
use std::collections::HashMap;

type Result<T, E = String> = std::result::Result<T, E>;

fn dim(x: usize) -> Result<u16> {
    u16::try_from(x)
        .ok()
        .filter(|&v| v != 0)
        .ok_or_else(|| format!("invalid standalone dimension {x}"))
}

fn pair(lo: usize, hi: usize) -> Result<u32> {
    Ok(u32::from(dim(lo)?) | (u32::from(dim(hi)?) << 16))
}

fn input(node: &NodeProto, i: usize) -> Result<&str> {
    node.input
        .get(i)
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .ok_or_else(|| format!("missing input {i} on {}", node.name))
}

fn output(node: &NodeProto) -> Result<&str> {
    node.output
        .first()
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .ok_or_else(|| format!("missing output on {}", node.name))
}

fn buffer_input(s: &str) -> bool {
    s.starts_with("streaming_conv_buffer_input_") || s.starts_with("conv_buffer_input/")
}

fn buffer_output(s: &str) -> bool {
    s.starts_with("streaming_conv_buffer_output_") || s.starts_with("conv_buffer_output/")
}

fn state_output(s: &str) -> bool {
    buffer_output(s)
        || matches!(
            s,
            "lstm_ww_1"
                | "lstm_ww_1_1"
                | "lstm_se_1"
                | "lstm_se_1_1"
                | "output_h_ww"
                | "output_c_ww"
                | "output_h_se"
                | "output_c_se"
        )
}

// Shapes are left-padded with singleton axes. Thus a matrix [m,k] is
// [1,1,m,k], and a convolution output retains its physical NCHW layout.
#[derive(Clone, Copy)]
struct Value {
    id: u16,
    dims: [usize; 4],
    // Only a sole consumer may change the producer's epilogue.
    producer: Option<usize>,
}

impl Value {
    fn vector(self) -> Result<usize> {
        match self.dims {
            [1, 1, 1, k] => Ok(k),
            _ => Err(format!(
                "expected a single feature vector, got {:?}",
                self.dims
            )),
        }
    }

    fn flatten(&mut self) -> Result<()> {
        if let [1, c, 1, 1] = self.dims {
            self.dims = [1, 1, 1, c];
        }
        self.vector()?;
        Ok(())
    }

    fn reshape(&mut self, shape: &[i64]) -> Result<()> {
        if !(1..=4).contains(&shape.len()) {
            return Err("unsupported Reshape rank".into());
        }
        let mut target = [1; 4];
        let mut inferred = None;
        let mut remaining = self.dims.iter().product::<usize>();
        for (i, &d) in shape.iter().enumerate() {
            let axis = 4 - shape.len() + i;
            let size = match d {
                -1 if inferred.is_none() => {
                    inferred = Some(axis);
                    continue;
                }
                // The exported normalization reshape copies the batch axis.
                0 if i == 0 => 1,
                1..=65535 => d as usize,
                _ => return Err(format!("invalid Reshape target {shape:?}")),
            };
            if remaining % size != 0 {
                return Err(format!("Reshape changes element count: {shape:?}"));
            }
            target[axis] = size;
            remaining /= size;
        }
        if let Some(axis) = inferred {
            target[axis] = remaining;
        } else if remaining != 1 {
            return Err("Reshape changes element count".into());
        }
        let non_unit = |dims: [usize; 4]| dims.into_iter().filter(|&d| d > 1);
        if !non_unit(self.dims).eq(non_unit(target)) {
            return Err(format!(
                "non-layout-preserving Reshape {:?} -> {target:?}",
                self.dims
            ));
        }
        self.dims = target;
        Ok(())
    }
}

struct Graph<'a> {
    nodes: &'a [NodeProto],
    constants: HashMap<&'a str, &'a TensorProto>,
    users: HashMap<&'a str, Vec<usize>>,
    consumed: Vec<bool>,
    dtype: DType,
    bn_count: usize,
}

impl<'a> Graph<'a> {
    fn new(g: &'a GraphProto) -> Result<Self> {
        let constants: HashMap<_, _> = g.initializer.iter().map(|t| (t.name.as_str(), t)).collect();
        let mut users: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut dtype = None;
        for (index, node) in g.node.iter().enumerate() {
            output(node)?;
            if node.op_type == "Shape" {
                continue;
            }
            for name in &node.input {
                if !name.is_empty() {
                    users.entry(name).or_default().push(index);
                }
            }
            if matches!(
                node.op_type.as_str(),
                "HybridConv" | "HybridGemm" | "HybridLSTM"
            ) {
                let ty = match constants.get(input(node, 1)?).map(|w| w.data_type) {
                    Some(3) => DType::I8,
                    Some(5) => DType::I16,
                    _ => return Err(format!("invalid quantized weights for {}", node.name)),
                };
                if dtype.replace(ty).is_some_and(|prev| prev != ty) {
                    return Err("mixed NeMoRt weight types".into());
                }
            }
        }
        // A graph output also observes its producer before any following op.
        for v in &g.output {
            users.entry(&v.name).or_default().push(g.node.len());
        }
        Ok(Self {
            nodes: &g.node,
            constants,
            users,
            consumed: vec![false; g.node.len()],
            dtype: dtype.ok_or("no NeMoRt weights")?,
            bn_count: 0,
        })
    }

    fn constant(&self, n: &NodeProto, i: usize) -> Result<&'a TensorProto> {
        let name = input(n, i)?;
        self.constants
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing initializer {name}"))
    }

    fn floats(&self, n: &NodeProto, i: usize, count: usize) -> Result<Vec<f32>> {
        let values = self.constant(n, i)?.f32()?;
        if values.len() != count {
            return Err(format!(
                "expected {count} values for input {i} of {}",
                n.name
            ));
        }
        Ok(values)
    }

    fn sole(&self, name: &str) -> Option<usize> {
        match self.users.get(name)?.as_slice() {
            &[i] if i < self.nodes.len() => Some(i),
            _ => None,
        }
    }

    fn take(&mut self, name: &mut &'a str, op: &str) -> Option<&'a NodeProto> {
        let i = self.sole(name)?;
        let node = &self.nodes[i];
        if self.consumed[i] || node.op_type != op {
            return None;
        }
        self.consumed[i] = true;
        *name = &node.output[0];
        Some(node)
    }

    fn normalize(
        &mut self,
        b: &mut Builder,
        node: &'a NodeProto,
        x: Value,
        m: usize,
        k: usize,
    ) -> Result<&'a str> {
        let mut name = output(node)?;
        let subtract = node.op_type == "Sub";
        let next = self
            .take(&mut name, if subtract { "Mul" } else { "Add" })
            .ok_or("expected paired feature normalization")?;
        if input(next, 0)? != output(node)? {
            return Err("invalid normalization order".into());
        }
        let first = self.floats(node, 1, k)?;
        let second = self.floats(next, 1, k)?;
        let (mut mean, scale) = if subtract {
            (first, second)
        } else {
            let mut bias = second;
            for (v, &s) in bias.iter_mut().zip(&first) {
                *v = -*v / s;
            }
            (bias, first)
        };
        mean.extend(scale);
        global_norm(b, x.id, m, k, &mean)?;
        Ok(name)
    }

    fn check_tile(&self, node: &NodeProto) -> Result<()> {
        let repeats = self.constant(node, 1)?.ints()?;
        if repeats == [1, 1, 1] {
            return Ok(());
        }
        let transpose = self
            .sole(output(node)?)
            .map(|i| &self.nodes[i])
            .filter(|n| n.op_type == "Transpose" && n.ints("perm") == Some(&[1, 0, 2]))
            .ok_or("unsupported non-recurrent Tile")?;
        let users = self
            .users
            .get(output(transpose)?)
            .ok_or("unused recurrent Tile")?;
        if !matches!(repeats.as_slice(), [n, 1, 1] if *n > 0)
            || !users
                .iter()
                .all(|&i| self.nodes.get(i).is_some_and(|n| n.op_type == "HybridLSTM"))
        {
            return Err(format!("unsupported Tile repeats {repeats:?}"));
        }
        Ok(())
    }

    fn slice(&self, b: &mut Builder, n: &NodeProto, x: Value) -> Result<Value> {
        let k = x.vector()?;
        if n.input.len() != 4 {
            return Err("unsupported data Slice".into());
        }
        let starts = self.constant(n, 1)?.ints()?;
        let ends = self.constant(n, 2)?.ints()?;
        let axes = self.constant(n, 3)?.ints()?;
        if starts == [0, -1, 0]
            && axes == [0, 1, 2]
            && ends.len() == 3
            && ends.iter().all(|&v| v >= k as i64)
            && self
                .sole(output(n)?)
                .is_some_and(|i| self.nodes[i].op_type == "Tile")
        {
            // The last CNN time step is already the only one.
            return Ok(x);
        }
        // Some split heads expose just a subset of the posterior classes.
        if let ([start], [end], [2]) = (starts.as_slice(), ends.as_slice(), axes.as_slice()) {
            let bound = |v: i64| {
                (if v < 0 {
                    (v + k as i64).max(0)
                } else {
                    v.min(k as i64)
                }) as usize
            };
            let lo = bound(*start);
            let count = bound(*end)
                .checked_sub(lo)
                .ok_or("invalid posterior Slice")?;
            let width = dim(count)?;
            let id = b.tensor(output(n)?, &[1, count], TENSOR_FLAG_INTERMEDIATE)?;
            b.plan.ops.push(OpDesc {
                opcode: OpCode::SliceCopy as u8,
                quant_dtype: DType::F32 as u8,
                src0: x.id,
                dst: id,
                m: 1,
                n: width,
                param0: lo as u32,
                ..Default::default()
            });
            return Ok(Value {
                id,
                dims: [1, 1, 1, count],
                producer: None,
            });
        }
        Err(format!("unsupported data Slice {}", n.name))
    }

    fn gemm(&mut self, b: &mut Builder, n: &'a NodeProto, x: Value) -> Result<(&'a str, Value)> {
        if n.int("transB", 1) != 1
            || n.int("transA", 0) != 0
            || n.float("alpha", 1.) != 1.
            || n.float("beta", 1.) != 1.
        {
            return Err("unsupported HybridGemm attributes".into());
        }
        let [1, 1, m, k] = x.dims else {
            return Err("expected a matrix for HybridGemm".into());
        };
        let w = self.constant(n, 1)?;
        let [rows, cols] = w.shape()?[..] else {
            return Err("expected matrix weights".into());
        };
        if cols != k {
            return Err(format!("HybridGemm input width {k} != {cols}"));
        }
        let mut name = output(n)?;
        let mut bias = self.bias(n, rows)?;
        let mut y = Value {
            id: 0,
            dims: [1, 1, m, rows],
            producer: Some(b.plan.ops.len()),
        };
        // TensorFlow exports Tensordot as Gemm -> Reshape -> Add.
        while let Some(reshape) = self.take(&mut name, "Reshape") {
            self.reshape(reshape, &mut y)?;
        }
        if bias.is_none() {
            let previous = name;
            if let Some(add) = self.take(&mut name, "Add") {
                let index = usize::from(input(add, 0)? == previous);
                bias = Some(self.floats(add, index, rows)?);
            }
        }
        let (weight_off, meta_off) = self.pack(b, n, 1, bias.as_deref())?;
        y.id = b.tensor(name, &[m, rows], TENSOR_FLAG_INTERMEDIATE)?;
        b.plan.ops.push(OpDesc {
            opcode: OpCode::HybridGemmFused as u8,
            quant_dtype: self.dtype as u8,
            src0: x.id,
            dst: y.id,
            m: dim(m)?,
            k: dim(k)?,
            n: dim(rows)?,
            weight_off,
            meta_off,
            ..Default::default()
        });
        Ok((name, y))
    }

    fn bias(&self, n: &NodeProto, rows: usize) -> Result<Option<Vec<f32>>> {
        n.input
            .get(5)
            .filter(|s| !s.is_empty())
            .map(|_| self.floats(n, 5, rows))
            .transpose()
    }

    fn pack(
        &self,
        b: &mut Builder,
        n: &NodeProto,
        i: usize,
        bias: Option<&[f32]>,
    ) -> Result<(u64, u64)> {
        b.gemm(
            self.constant(n, i)?,
            &self.constant(n, i + 1)?.f32()?,
            &self.constant(n, i + 2)?.i32()?,
            &self.constant(n, i + 3)?.i32()?,
            bias,
        )
    }

    fn lstm(&self, b: &mut Builder, n: &NodeProto, x: Value) -> Result<Value> {
        let k = x.vector()?;
        let h = usize::try_from(n.int("hidden_size", 0)).map_err(|_| "invalid hidden_size")?;
        let gates = usize::from(dim(h)?) * 4;
        let gate_count = dim(gates)?;
        let w = self.constant(n, 1)?;
        let r = self.constant(n, 5)?;
        if w.data_type != r.data_type
            || w.shape()? != [1, gates, k]
            || r.shape()? != [1, gates, h]
            || self.constant(n, 9)?.shape()? != [1, 2 * gates]
        {
            return Err(format!("invalid HybridLSTM weights in {}", n.name));
        }
        if n.attribute.iter().any(|a| match a.name.as_str() {
            "direction" => a.s != b"forward",
            "activations" => {
                !a.strings
                    .iter()
                    .map(Vec::as_slice)
                    .eq([b"Sigmoid".as_slice(), b"Tanh", b"Tanh"])
            }
            "clip" | "activation_alpha" | "activation_beta" => true,
            _ => false,
        }) || n.int("input_forget", 0) != 0
            || n.int("layout", 0) != 0
            || n.input.get(10).is_some_and(|s| !s.is_empty())
            || n.input.iter().skip(13).any(|s| !s.is_empty())
        {
            return Err("unsupported HybridLSTM configuration".into());
        }
        let bias = self.floats(n, 9, 2 * gates)?;
        let (wx, wr) = bias.split_at(gates);
        let (weight_off, meta_off) = self.pack(b, n, 1, Some(wx))?;
        let (rw, rm) = self.pack(b, n, 5, Some(wr))?;
        let mut offsets = [0; 16];
        offsets[..8].copy_from_slice(&rw.to_le_bytes());
        offsets[8..].copy_from_slice(&rm.to_le_bytes());
        let aux_off = b.aux_bytes(&offsets);
        let hidden = b.state(&format!("{}.h", n.name), 1, h, StateSlotKind::LstmH, None)?;
        let cell = b.state(&format!("{}.c", n.name), 1, h, StateSlotKind::LstmC, None)?;
        b.plan.state_slots[hidden as usize].pair_id = u32::from(cell);
        b.plan.state_slots[cell as usize].pair_id = u32::from(hidden);
        let scratch = b.tensor(
            &format!("{}_gates_scratch", n.name),
            &[1, gates],
            TENSOR_FLAG_SCRATCH,
        )?;
        let id = b.tensor(output(n)?, &[1, h], TENSOR_FLAG_INTERMEDIATE)?;
        b.plan.ops.push(OpDesc {
            opcode: OpCode::LstmStepFused as u8,
            quant_dtype: self.dtype as u8,
            src0: x.id,
            dst: id,
            state_slot: hidden,
            m: 1,
            k: dim(k)?,
            n: gate_count,
            weight_off,
            meta_off,
            aux_off,
            param0: h as u32,
            param1: u32::from(scratch),
            ..Default::default()
        });
        Ok(Value {
            id,
            dims: [1, 1, 1, h],
            producer: None,
        })
    }

    fn reshape(&self, n: &NodeProto, x: &mut Value) -> Result<()> {
        if let Some(shape) = self.constants.get(input(n, 1)?) {
            x.reshape(&shape.ints()?)
        } else {
            // Shape/Gather/Concat restores singleton batch/time dimensions.
            x.flatten()
        }
    }

    fn conv(
        &mut self,
        b: &mut Builder,
        n: &'a NodeProto,
        x: Value,
        state: Option<&TensorProto>,
    ) -> Result<(&'a str, Value)> {
        let [1, c, h, w] = x.dims else {
            return Err("expected single-stream NCHW".into());
        };
        let (state_slot, history) = if let Some(st) = state {
            let [1, channels, rows, width] = st.shape()?[..] else {
                return Err("expected NCHW conv state".into());
            };
            if st.data_type != 1 || channels != c || width != w {
                return Err(format!("invalid state {} for {:?}", st.name, x.dims));
            }
            dim(rows)?;
            let init = (!st.is_empty()).then(|| st.f32()).transpose()?;
            (
                b.state(
                    &st.name,
                    c,
                    rows * w,
                    StateSlotKind::RingConv,
                    init.as_deref(),
                )?,
                rows,
            )
        } else {
            (NO_STATE, 0)
        };
        let (mut op, oh, ow) = spatial(n, h + history, w)?;
        let weights = self.constant(n, 1)?;
        let [out, k] = weights.shape()?[..] else {
            return Err("expected flattened convolution weights".into());
        };
        if k != c * usize::from(op.k_h) * usize::from(op.k_w) {
            return Err(format!("invalid convolution width {k} for {}", n.name));
        }
        op.opcode = OpCode::HybridConv2dFused as u8;
        op.quant_dtype = self.dtype as u8;
        op.src0 = x.id;
        op.state_slot = state_slot;
        op.k = dim(k)?;
        op.n = dim(out)?;
        op.param0 = pair(c, h)?;
        op.param1 = pair(w, oh)?;
        op.reserved2 = ow as u64 | ((history as u64) << 16);

        let mut name = output(n)?;
        let relu = self.take(&mut name, "Relu").is_some();
        let pool = self.take(&mut name, "MaxPool");
        // ReLU and max-pooling commute, so both orders use the same kernel.
        if relu || (pool.is_some() && self.take(&mut name, "Relu").is_some()) {
            op.epilogue_flags = EPILOGUE_RELU;
        }
        let mut scales = self.floats(n, 2, out)?;
        let mut bias = self.bias(n, out)?.unwrap_or_else(|| vec![0.; out]);
        let mut post_norm = None;
        if let Some(bn) = self.take(&mut name, "BatchNormalization") {
            let eps = bn.float("epsilon", 1e-5);
            let mut alpha = self.floats(bn, 1, out)?;
            let beta = self.floats(bn, 2, out)?;
            let mut mean = self.floats(bn, 3, out)?;
            let variance = self.floats(bn, 4, out)?;
            for (a, v) in alpha.iter_mut().zip(variance) {
                *a /= (v + eps).sqrt();
            }
            if !alpha.iter().all(|v| v.is_finite() && *v != 0.) {
                return Err("invalid BatchNormalization scale".into());
            }
            if alpha.iter().all(|&v| v > 0.) {
                // Only positive scales commute with ReLU. Apply the offset
                // after the activation, before any max-pooling.
                for i in 0..out {
                    scales[i] *= alpha[i];
                    bias[i] *= alpha[i];
                    mean[i] = beta[i] - mean[i] * alpha[i];
                }
                if !mean
                    .iter()
                    .chain(&scales)
                    .chain(&bias)
                    .all(|v| v.is_finite())
                {
                    return Err("non-finite folded normalization".into());
                }
                op.aux_off = b.aux(&mean);
            } else if pool.is_none() && oh == 1 && ow == 1 {
                for i in 0..out {
                    mean[i] -= beta[i] / alpha[i];
                }
                mean.extend(alpha);
                post_norm = Some(mean);
            } else {
                return Err("unsupported negative spatial normalization scale".into());
            }
            self.bn_count += 1;
        }
        (op.weight_off, op.meta_off) = b.gemm(
            weights,
            &scales,
            &self.constant(n, 3)?.i32()?,
            &self.constant(n, 4)?.i32()?,
            Some(&bias),
        )?;
        let mut dims = [1, out, oh, ow];
        let conv_name = if pool.is_some() { output(n)? } else { name };
        op.dst = b.tensor(conv_name, &dims, TENSOR_FLAG_INTERMEDIATE)?;
        let mut producer =
            (op.epilogue_flags == 0 && op.aux_off == NO_OFFSET).then_some(b.plan.ops.len());
        let mut id = op.dst;
        b.plan.ops.push(op);
        if let Some(norm) = post_norm {
            global_norm(b, id, 1, out, &norm)?;
            producer = None;
        }
        if let Some(pool) = pool {
            let (mut op, ph, pw) = spatial(pool, oh, ow)?;
            dims = [1, out, ph, pw];
            op.opcode = OpCode::MaxPool2d as u8;
            op.quant_dtype = DType::F32 as u8;
            op.src0 = id;
            id = b.tensor(name, &dims, TENSOR_FLAG_INTERMEDIATE)?;
            op.dst = id;
            op.k = dim(out)?;
            op.n = op.k;
            op.param0 = pair(oh, ow)?;
            op.param1 = pair(ph, pw)?;
            b.plan.ops.push(op);
            producer = None;
        }
        Ok((name, Value { id, dims, producer }))
    }
}

fn global_norm(b: &mut Builder, id: u16, m: usize, k: usize, params: &[f32]) -> Result<()> {
    if !params.iter().all(|v| v.is_finite()) {
        return Err("invalid feature normalization".into());
    }
    let aux_off = b.aux(params);
    b.plan.ops.push(OpDesc {
        opcode: OpCode::GlobalNorm as u8,
        quant_dtype: DType::F32 as u8,
        src0: id,
        dst: id,
        m: dim(m)?,
        k: dim(k)?,
        n: dim(k)?,
        aux_off,
        ..Default::default()
    });
    Ok(())
}

fn spatial(node: &NodeProto, h: usize, w: usize) -> Result<(OpDesc, usize, usize)> {
    if node.int("group", 1) != 1
        || node.int("ceil_mode", 0) != 0
        || node.ints("dilations").unwrap_or(&[1, 1]) != [1, 1]
        || node.ints("pads").is_some_and(|pads| pads != [0, 0, 0, 0])
        || node.attribute.iter().any(|a| {
            (a.name == "auto_pad" && a.s != b"NOTSET" && a.s != b"VALID")
                || (a.name == "data_format" && a.s != b"NCHW")
        })
    {
        return Err(format!("unsupported spatial attributes in {}", node.name));
    }
    let axes = |attr| match node.ints(attr) {
        Some(&[y @ 1..=255, x @ 1..=255]) => Ok((y as u8, x as u8)),
        _ => Err(format!("invalid {attr} in {}", node.name)),
    };
    let (k_h, k_w) = axes("kernel_shape")?;
    let (s_h, s_w) = axes("strides")?;
    let size = |d: usize, k: u8, s: u8| {
        d.checked_sub(k as usize)
            .map(|v| v / s as usize + 1)
            .ok_or("kernel exceeds input")
    };
    let oh = size(h, k_h, s_h)?;
    let ow = size(w, k_w, s_w)?;
    let m = dim(oh.checked_mul(ow).ok_or("spatial size overflow")?)?;
    Ok((
        OpDesc {
            m,
            k_h,
            k_w,
            s_h,
            s_w,
            ..Default::default()
        },
        oh,
        ow,
    ))
}

pub(crate) fn lower(g: &GraphProto, _props: &HashMap<String, String>) -> Result<Plan> {
    let mut graph = Graph::new(g)?;
    let mut inputs = g.input.iter().filter(|v| {
        !graph.constants.contains_key(v.name.as_str())
            && !buffer_input(&v.name)
            && !v.name.starts_with("input_h_")
            && !v.name.starts_with("input_c_")
    });
    let root = inputs.next().ok_or("missing standalone input")?;
    if inputs.next().is_some() {
        return Err("expected one standalone input".into());
    }
    let mut shape = root.shape()?;
    let (m, k, step_ms) = match shape.as_slice() {
        [0 | 1, 0 | 6, 64] | [0 | 1, 0 | 6, 64, 1] => (6, 64, 60),
        [0 | 1, 1, d] if *d > 0 && *d != 64 => (1, *d, 80),
        _ => return Err(format!("unsupported standalone input {shape:?}")),
    };
    shape[0] = 1;
    shape[1] = m;
    let mut b = Builder::new(&g.name, step_ms);
    let id = b.tensor(&root.name, &[m, k], TENSOR_FLAG_INPUT)?;
    b.input(id, &root.name, &shape)?;
    let dims = if shape.len() == 4 {
        [1, m, k, 1]
    } else {
        [1, 1, m, k]
    };
    let mut values = HashMap::from([(
        root.name.as_str(),
        Value {
            id,
            dims,
            producer: None,
        },
    )]);
    let mut pending = HashMap::new();
    let mut normalized = false;
    for (index, node) in g.node.iter().enumerate() {
        if graph.consumed[index] {
            continue;
        }
        graph.consumed[index] = true;
        let op = node.op_type.as_str();
        let mut name = output(node)?;
        let src = input(node, 0)?;
        if op == "Shape" {
            continue;
        }
        if op == "Concat" && buffer_input(src) {
            if node.input.len() != 2 || node.int("axis", -1) != 2 {
                return Err("invalid convolution state Concat".into());
            }
            let state = graph.constant(node, 0)?;
            let x = *values
                .get(input(node, 1)?)
                .ok_or("missing convolution input")?;
            pending.insert(name, (state, x));
            continue;
        }
        if op == "Slice" && buffer_output(name) {
            let &(state, x) = pending.get(src).ok_or("missing convolution state Concat")?;
            let history = *state.dims.get(2).ok_or("missing history dimension")?;
            if node.input.len() != 4
                || graph.constant(node, 1)?.ints()? != [-history]
                || graph.constant(node, 3)?.ints()? != [2]
            {
                return Err("expected a tail slice of convolution history".into());
            }
            if let Some(end) = graph.constants.get(input(node, 2)?) {
                if !matches!(end.ints()?.as_slice(), &[v] if v >= history + x.dims[2] as i64) {
                    return Err("truncated convolution history".into());
                }
            }
            continue;
        }
        let (state, mut x) = if let Some(&(state, x)) = pending.get(src) {
            if op != "HybridConv" {
                return Err("unsupported state consumer".into());
            }
            (Some(state), x)
        } else if let Some(&value) = values.get(src) {
            (None, value)
        } else if matches!(
            op,
            "Cast" | "Gather" | "ReduceProd" | "Slice" | "Concat" | "Squeeze" | "Unsqueeze"
        ) && !node.input.iter().any(|s| values.contains_key(s.as_str()))
        {
            // Shape arithmetic and the h/c state IO adapters have no runtime
            // activation. Their consumers use the inferred shape or state bank.
            continue;
        } else {
            return Err(format!("missing activation {src} for {op} {}", node.name));
        };
        if graph.sole(src) != Some(index) {
            x.producer = None;
        }
        match op {
            "Sub" | "Mul" if x.id == id && !normalized && graph.sole(src) == Some(index) => {
                name = graph.normalize(&mut b, node, x, m, k)?;
                normalized = true;
            }
            "Reshape" => graph.reshape(node, &mut x)?,
            "Transpose" => match (node.ints("perm"), x.dims) {
                (Some([0, 3, 1, 2]), [1, h, w, 1]) => x.dims = [1, 1, h, w],
                (Some([0, 2, 3, 1]), [1, c, 1, 1]) => x.dims = [1, 1, 1, c],
                (Some([1, 0, 2]), [1, 1, 1, _]) => (),
                _ => return Err(format!("unsupported Transpose on {:?}", x.dims)),
            },
            "Squeeze" | "Unsqueeze" => x.flatten()?,
            "Tile" => {
                x.vector()?;
                graph.check_tile(node)?;
            }
            "Slice" => x = graph.slice(&mut b, node, x)?,
            "HybridConv" => (name, x) = graph.conv(&mut b, node, x, state)?,
            "HybridGemm" => (name, x) = graph.gemm(&mut b, node, x)?,
            "HybridLSTM" => x = graph.lstm(&mut b, node, x)?,
            "Softmax" | "Relu" => {
                let producer = x
                    .producer
                    .take()
                    .ok_or_else(|| format!("cannot fuse {}", node.name))?;
                let flag = if op == "Softmax" {
                    x.vector()?;
                    if !matches!(node.int("axis", -1), -1 | 2) {
                        return Err("unsupported Softmax axis".into());
                    }
                    EPILOGUE_SOFTMAX
                } else {
                    EPILOGUE_RELU
                };
                b.plan.ops[producer].epilogue_flags |= flag;
            }
            _ => return Err(format!("unsupported standalone node {op} {}", node.name)),
        }
        values.insert(name, x);
    }
    let mut outputs = 0;
    for out in g.output.iter().filter(|v| !state_output(&v.name)) {
        let value = values
            .get(out.name.as_str())
            .ok_or_else(|| format!("missing output {}", out.name))?;
        let mut shape = out.shape()?;
        if !(1..=4).contains(&shape.len()) {
            return Err("invalid output rank".into());
        }
        if shape.len() > 1 {
            shape[0] = 1;
        }
        for d in &mut shape {
            *d = (*d).max(1);
        }
        let count = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
        if count != Some(value.dims.iter().product()) {
            return Err(format!("invalid output shape for {}", out.name));
        }
        b.output(value.id, &out.name, &shape)?;
        outputs += 1;
    }
    if outputs == 0 {
        return Err("missing standalone output".into());
    }
    let scheme = if graph.dtype == DType::I16 {
        "nemort_i16_cpunk_s16"
    } else {
        "nemort_i8_cpunk_u8_0_127"
    };
    b.finish(json!({"source_format":"nemort_onnx", "quant_scheme":scheme,
        "meta_layout":"nemort_ws_wzp_wsums_bias", "bn_folded_count":graph.bn_count}))
}
