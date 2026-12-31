//! Shared planning and packing for all source importers. Tensor IDs are local
//! to the lowered graph. The arena is live only for one streaming step.
use crate::*;
use onnx::TensorProto;
use serde_json::{json, Value};

pub(crate) struct Builder {
    pub plan: Plan,
    model_id: String,
    inputs: Vec<Value>,
    outputs: Vec<Value>,
}
fn hash(name: &str) -> u32 {
    name.bytes()
        .fold(2166136261, |h, b| (h ^ u32::from(b)).wrapping_mul(16777619))
}
fn dims4(d: &[usize]) -> Result<[u16; 4], String> {
    if d.is_empty() || d.len() > 4 || d.contains(&0) {
        return Err(format!("unsupported tensor shape {d:?}"));
    }
    let mut out = [0; 4];
    for (v, &n) in out.iter_mut().zip(d) {
        *v = n.try_into().map_err(|_| "oversized dimension")?;
    }
    Ok(out)
}
fn append(buf: &mut Vec<u8>, bytes: &[u8]) -> u64 {
    let off = align_up(buf.len(), 64);
    buf.resize(off, 0);
    buf.extend_from_slice(bytes);
    off as u64
}
fn floats(buf: &mut Vec<u8>, data: &[f32]) -> u64 {
    let off = append(buf, &[]);
    buf.reserve(data.len() * 4);
    for f in data {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    off
}
impl Builder {
    pub fn new(id: &str, step_ms: u16) -> Self {
        Self {
            plan: Plan {
                step_ms_x10: step_ms.saturating_mul(10),
                ..Default::default()
            },
            model_id: id.into(),
            inputs: vec![],
            outputs: vec![],
        }
    }
    pub fn tensor(&mut self, name: &str, dims: &[usize], flags: u8) -> Result<u16, String> {
        let id = self.plan.tensors.len();
        if id >= 4096 {
            return Err("too many activations".into());
        }
        let dims4 = dims4(dims)?;
        self.plan.tensors.push(TensorDesc {
            arena_offset: 0,
            byte_len: (elements(dims)? * 4) as u32,
            dims: dims4,
            dtype: DType::F32 as u8,
            flags,
            reserved: 0,
            id: id as u32,
            name_hash: hash(name),
            reserved2: 0,
        });
        Ok(id as u16)
    }
    pub fn state(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        kind: StateSlotKind,
        init: Option<&[f32]>,
    ) -> Result<u16, String> {
        let dims = dims4(&[rows, cols])?;
        let len = elements(&[rows, cols])?;
        let id = self.plan.state_slots.len();
        if id >= 4096 {
            return Err("too many state slots".into());
        }
        let init_blob_offset = if let Some(v) = init {
            if v.len() != len {
                return Err(format!("invalid initial state {name}"));
            }
            if v.iter().any(|&x| x != 0.) {
                floats(&mut self.plan.primed_state_init, v) as u32
            } else {
                NO_INIT_BLOB
            }
        } else {
            NO_INIT_BLOB
        };
        let off = align_up(self.plan.state_bank_bytes as usize, 64);
        let end = off + len * 4;
        if end > MAX_MODEL_BYTES {
            return Err("excessive recurrent state".into());
        }
        self.plan.state_bank_bytes = align_up(end, 64) as u32;
        self.plan.state_slots.push(StateSlotDesc {
            bank_offset: off as u32,
            byte_len: (len * 4) as u32,
            init_blob_offset,
            rows: dims[0],
            cols: dims[1],
            dtype: DType::F32 as u8,
            kind: kind as u8,
            reserved: 0,
            pair_id: u32::MAX,
            name_hash: hash(name),
            reserved2: 0,
        });
        Ok(id as u16)
    }
    pub fn input(&mut self, id: u16, name: &str, shape: &[usize]) -> Result<(), String> {
        self.binding(id, name, shape, false)
    }
    pub fn output(&mut self, id: u16, name: &str, shape: &[usize]) -> Result<(), String> {
        self.binding(id, name, shape, true)
    }
    fn binding(
        &mut self,
        id: u16,
        name: &str,
        shape: &[usize],
        output: bool,
    ) -> Result<(), String> {
        let t = self
            .plan
            .tensors
            .get_mut(id as usize)
            .ok_or("unbound IO tensor")?;
        if elements(shape)? * 4 != t.byte_len as usize {
            return Err(format!("incompatible IO shape for {name}"));
        }
        t.flags |= if output {
            TENSOR_FLAG_OUTPUT
        } else {
            TENSOR_FLAG_INPUT
        };
        self.plan.io_table.push(IoEntry {
            tensor_id: id.into(),
            direction: u8::from(output),
            rank: shape.len() as u8,
            reserved: 0,
            dims: dims4(shape)?,
        });
        let table = if output {
            &mut self.outputs
        } else {
            &mut self.inputs
        };
        table.push(json!({"name":name,"shape":shape,"tensor_id":id,"dtype":"f32"}));
        Ok(())
    }
    pub fn aux(&mut self, data: &[f32]) -> u64 {
        floats(&mut self.plan.aux_f32_blob, data)
    }
    pub fn aux_bytes(&mut self, data: &[u8]) -> u64 {
        append(&mut self.plan.aux_f32_blob, data)
    }
    pub fn weight(&mut self, data: &[u8]) -> u64 {
        append(&mut self.plan.weight_blob, data)
    }
    pub fn gemm(
        &mut self,
        w: &TensorProto,
        scales: &[f32],
        zps: &[i32],
        sums: &[i32],
        bias: Option<&[f32]>,
    ) -> Result<(u64, u64), String> {
        let dims = w.shape()?;
        let (n, k) = match dims.as_slice() {
            [n, k] | [1, n, k] if *n != 0 && *k != 0 => (*n, *k),
            _ => return Err(format!("invalid weight matrix {}", w.name)),
        };
        if scales.len() != n
            || zps.len() != n
            || sums.len() != n
            || bias.is_some_and(|b| b.len() != n)
            || scales.iter().any(|v| !v.is_finite())
            || bias.is_some_and(|b| b.iter().any(|v| !v.is_finite()))
        {
            return Err(format!("invalid per-row parameters for {}", w.name));
        }
        let size = match w.data_type {
            3 => 1,
            5 => 2,
            _ => return Err("expected INT8 or INT16 weights".into()),
        };
        if size == 2 {
            self.plan.panel_k_step = PANEL_K_STEP_I16 as u8;
        }
        if w.raw_data.len() != n * k * size {
            return Err(format!("expected raw quantized weights for {}", w.name));
        }
        let stride = k * size;
        let n_pad = pad_nr4(n);
        let padded = n_pad * align_up(stride, 16);
        if padded > MAX_MODEL_BYTES
            || self.plan.weight_blob.len() + padded + n_pad * 16 > 2 * MAX_MODEL_BYTES
        {
            return Err("packed model exceeds size limit".into());
        }
        let start = self.weight(&[]) as usize;
        let buf = &mut self.plan.weight_blob;
        buf.resize(start + padded, 0);
        let span = (46340.0_f32 / (k as f32).sqrt()).floor() as i64 - 1;
        // Each cache line holds a 16-byte span of each of four rows, with zero tails.
        for (r, row) in w.raw_data.chunks_exact(stride).enumerate() {
            let sum = if size == 1 {
                if row.contains(&128) {
                    return Err("INT8 weight out of range".into());
                }
                row.iter().map(|&x| x as i8 as i32).sum::<i32>()
            } else {
                let mut peak = 0;
                let mut sum = 0;
                for &b in row.as_chunks::<2>().0 {
                    let v = i16::from_le_bytes(b) as i32;
                    peak = peak.max(v.abs());
                    sum += v;
                }
                if peak > 32767 || peak as i64 * span * k as i64 > i32::MAX as i64 {
                    return Err("INT16 weight exceeds accumulator bound".into());
                }
                sum
            };
            if sum != sums[r] {
                return Err(format!("weight row sum mismatch for {} row {r}", w.name));
            }
            let panel = start + (r / 4) * 4 * align_up(stride, 16) + (r % 4) * 16;
            for (block, bytes) in row.chunks(16).enumerate() {
                let pos = panel + block * 64;
                buf[pos..pos + bytes.len()].copy_from_slice(bytes);
            }
        }
        let meta = buf.len();
        buf.resize(meta + n_pad * 16, 0);
        for r in 0..n {
            let offset = meta + 4 * r;
            for (i, b) in [
                scales[r].to_le_bytes(),
                zps[r].to_le_bytes(),
                sums[r].to_le_bytes(),
                bias.map_or(0., |v| v[r]).to_le_bytes(),
            ]
            .iter()
            .enumerate()
            {
                let p = offset + i * n_pad * 4;
                buf[p..p + 4].copy_from_slice(b);
            }
        }
        Ok((start as u64, meta as u64))
    }
    pub fn finish(mut self, mut extra: Value) -> Result<Plan, String> {
        if self.inputs.is_empty() || self.outputs.is_empty() || self.plan.ops.is_empty() {
            return Err("model requires input, output and operations".into());
        }
        let p = &mut self.plan;
        p.peak_arena_bytes = arena(&mut p.tensors, &p.ops)?;
        let meta = extra.as_object_mut().ok_or("metadata must be an object")?;
        meta.insert("model_id".into(), self.model_id.into());
        meta.insert("step_ms".into(), (p.step_ms_x10 / 10).into());
        meta.insert("inputs".into(), self.inputs.into());
        meta.insert("outputs".into(), self.outputs.into());
        meta.insert(
            "has_primed_state".into(),
            (!p.primed_state_init.is_empty()).into(),
        );
        p.metadata_json = Some(extra.to_string());
        Ok(self.plan)
    }
}
// Inclusive lifetimes keep inputs alive until their last reader and retain all
// outputs through the end of the step. LSTM scratch is an implicit operand.
fn arena(tensors: &mut [TensorDesc], ops: &[OpDesc]) -> Result<u32, String> {
    let mut intervals: Vec<_> = tensors
        .iter()
        .map(|t| {
            (
                if t.flags & TENSOR_FLAG_INPUT != 0 {
                    0
                } else {
                    usize::MAX
                },
                if t.flags & TENSOR_FLAG_OUTPUT != 0 {
                    ops.len() + 1
                } else {
                    0
                },
            )
        })
        .collect();
    for (i, op) in ops.iter().enumerate() {
        let scratch = if op.opcode == OpCode::LstmStepFused as u8 {
            u16::try_from(op.param1).map_err(|_| "invalid gate buffer")?
        } else {
            NO_TENSOR
        };
        for id in [op.src0, op.src1, op.dst, scratch] {
            if id != NO_TENSOR {
                let range = intervals
                    .get_mut(id as usize)
                    .ok_or("invalid tensor reference")?;
                range.0 = range.0.min(i + 1);
                range.1 = range.1.max(i + 1);
            }
        }
    }
    let mut order: Vec<_> = (0..tensors.len()).collect();
    order.sort_unstable_by_key(|&i| (intervals[i].0, std::cmp::Reverse(tensors[i].byte_len), i));
    let mut slots: Vec<(usize, usize, usize)> = Vec::new();
    let mut peak = 0;
    for id in order {
        let (begin, end) = intervals[id];
        let t = &mut tensors[id];
        let size = align_up(t.byte_len as usize, 64);
        slots.retain(|&(_, _, last)| last >= begin);
        let mut at = 0;
        let mut i = 0;
        for &(lo, hi, _) in &slots {
            if at + size <= lo {
                break;
            }
            at = hi;
            i += 1;
        }
        if at + size > MAX_MODEL_BYTES {
            return Err("activation arena exceeds size limit".into());
        }
        slots.insert(i, (at, at + size, end));
        t.arena_offset = at as u32;
        peak = peak.max(at + size);
    }
    Ok(peak as u32)
}
