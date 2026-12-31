//! Original Pryon DNNRT v1 acoustic-event networks.

use std::collections::HashMap;

use serde_json::json;

use crate::pack::{pad_k16, PANEL_K_STEP_I8, PANEL_NR};
use crate::{
    ActKind, Builder, DType, OpCode, OpDesc, Plan, StateSlotKind, EPILOGUE_DNNRT_QMAT,
    EPILOGUE_GATE_GIFO, TENSOR_FLAG_INPUT, TENSOR_FLAG_INTERMEDIATE, TENSOR_FLAG_OUTPUT,
    TENSOR_FLAG_SCRATCH,
};

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let data = self.0.get(..n).ok_or("truncated DNNRT component")?;
        self.0 = &self.0[n..];
        Ok(data)
    }

    fn expect(&mut self, tag: &[u8]) -> Result<(), String> {
        self.0 = self
            .0
            .strip_prefix(tag)
            .ok_or_else(|| format!("expected DNNRT tag {:?}", String::from_utf8_lossy(tag)))?;
        Ok(())
    }

    fn text_until(&mut self, end: u8) -> Result<&'a str, String> {
        let len = self
            .0
            .iter()
            .position(|&c| c == end)
            .ok_or("unterminated DNNRT token")?;
        let token = &self.take(len + 1)?[..len];
        if token.is_empty() || !token.is_ascii() {
            return Err("invalid DNNRT token".into());
        }
        std::str::from_utf8(token).map_err(|e| e.to_string())
    }

    fn dim(&mut self) -> Result<u16, String> {
        self.expect(&[4])?;
        let n = i32::from_le_bytes(self.take(4)?.try_into().unwrap());
        if !(1..=u16::MAX as i32).contains(&n) {
            return Err(format!("invalid DNNRT dimension {n}"));
        }
        Ok(n as u16)
    }

    fn qdim(&mut self) -> Result<usize, String> {
        self.expect(&[0xf8])?;
        let n = i64::from_le_bytes(self.take(8)?.try_into().unwrap());
        usize::try_from(n).map_err(|_| "invalid DNNRT qmat dimension".into())
    }

    fn vector(&mut self, n: u16) -> Result<&'a [u8], String> {
        self.expect(b"FV ")?;
        if self.dim()? != n {
            return Err("DNNRT vector size mismatch".into());
        }
        self.take(4 * n as usize)
    }

    fn matrix(&mut self, n: u16, k: u16) -> Result<&'a [u8], String> {
        self.expect(b"FM ")?;
        if self.dim()? != n || self.dim()? != k {
            return Err("DNNRT matrix size mismatch".into());
        }
        self.take(
            (4 * n as usize)
                .checked_mul(k as usize)
                .ok_or("DNNRT matrix overflow")?,
        )
    }

    fn qmat(
        &mut self,
        b: &mut Builder,
        n: u16,
        k: u16,
        recurrent: bool,
    ) -> Result<(u64, u64), String> {
        self.expect(b"v1 ")?;
        let scales = [self.vector(n)?, self.vector(n)?, self.vector(n)?];
        let rows = n as usize;
        let cols = k as usize;
        if self.qdim()? != rows || self.qdim()? != cols {
            return Err("DNNRT qmat size mismatch".into());
        }
        let stride = self.qdim()?;
        if stride < cols {
            return Err("DNNRT qmat stride too short".into());
        }
        let src = self.take(rows.checked_mul(stride).ok_or("DNNRT qmat overflow")?)?;
        let bias = self.vector(n)?;
        if recurrent && floats(bias).any(|x| x != 0.0) {
            return Err("unsupported DNNRT recurrent bias".into());
        }

        // Four gate rows per cell: every panel is complete. Ignore source row padding
        // both when packing directly into the plan and when computing the -65 correction.
        let weight_off = b.weight(&[]);
        let blob = &mut b.plan.weight_blob;
        let packed_cols = pad_k16(cols);
        let packed_len = rows
            .checked_mul(packed_cols)
            .ok_or("DNNRT packed size overflow")?;
        let start = blob.len();
        blob.reserve(packed_len + 5 * rows * 4);
        blob.resize(start + packed_len, 0);
        let meta_off = blob.len() as u64;
        for scale in scales {
            blob.extend_from_slice(scale);
        }
        for (r, padded) in src.chunks_exact(stride).enumerate() {
            let row = &padded[..cols];
            if row.contains(&0x80) {
                return Err("DNNRT weight outside [-127,127]".into());
            }
            let mut pos =
                start + (r / PANEL_NR) * PANEL_NR * packed_cols + (r % PANEL_NR) * PANEL_K_STEP_I8;
            for block in row.chunks(PANEL_K_STEP_I8) {
                blob[pos..pos + block.len()].copy_from_slice(block);
                pos += PANEL_NR * PANEL_K_STEP_I8;
            }
            let sum: i32 = row.iter().map(|&x| x as i8 as i32).sum();
            blob.extend_from_slice(&sum.to_le_bytes());
        }
        blob.extend_from_slice(bias);
        Ok((weight_off, meta_off))
    }
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
}

enum Kind<'a> {
    Lstm {
        weight_off: u64,
        meta_off: u64,
        aux_off: u64,
    },
    Affine {
        weights: &'a [u8],
        bias: &'a [u8],
    },
    Sigmoid,
}

struct Component<'a> {
    sources: Vec<&'a str>,
    n: u16,
    k: u16,
    kind: Kind<'a>,
}

impl Component<'_> {
    fn lstm(&self, b: &mut Builder, name: &str, src0: u16, scratch: u16) -> Result<u16, String> {
        let Kind::Lstm {
            weight_off,
            meta_off,
            aux_off,
        } = self.kind
        else {
            return Err(format!("expected DNNRT LSTM {name}"));
        };
        let hidden = self.n as usize;
        let h = b.state(&format!("{name}.h"), 1, hidden, StateSlotKind::LstmH, None)?;
        let c = b.state(&format!("{name}.c"), 1, hidden, StateSlotKind::LstmC, None)?;
        b.plan.state_slots[h as usize].pair_id = c.into();
        b.plan.state_slots[c as usize].pair_id = h.into();
        let dst = b.tensor(&format!("{name}_h"), &[1, hidden], TENSOR_FLAG_INTERMEDIATE)?;
        b.plan.ops.push(OpDesc {
            opcode: OpCode::LstmStepFused as u8,
            epilogue_flags: EPILOGUE_GATE_GIFO | EPILOGUE_DNNRT_QMAT,
            quant_dtype: DType::I8 as u8,
            src0,
            dst,
            state_slot: h,
            m: 1,
            k: self.k,
            n: 4 * self.n,
            weight_off,
            meta_off,
            aux_off,
            param0: self.n.into(),
            param1: scratch.into(),
            ..OpDesc::default()
        });
        Ok(dst)
    }

    fn affine(&self, b: &mut Builder, src0: u16, dst: u16, col: u32) -> Result<(), String> {
        let Kind::Affine { weights, bias } = self.kind else {
            return Err("expected DNNRT affine transform".into());
        };
        let aux_off = b.aux_bytes(weights);
        b.plan.aux_f32_blob.extend_from_slice(bias);
        b.plan.ops.push(OpDesc {
            opcode: OpCode::AffineF32 as u8,
            quant_dtype: DType::F32 as u8,
            src0,
            dst,
            m: 1,
            k: self.k,
            n: self.n,
            aux_off,
            param0: col,
            ..OpDesc::default()
        });
        Ok(())
    }

    // Repeated output classes may share a branch. A non-one-hot transform must
    // retain the full affine computation, including its bias.
    fn selector(&self) -> Option<Vec<u32>> {
        let Kind::Affine { weights, bias } = self.kind else {
            return None;
        };
        if floats(bias).any(|v| v != 0.0) {
            return None;
        }
        weights
            .chunks_exact(4 * self.k as usize)
            .map(|row| {
                let mut selected = None;
                for (i, value) in floats(row).enumerate() {
                    if value == 1.0 && selected.is_none() {
                        selected = Some(i as u32);
                    } else if value != 0.0 {
                        return None;
                    }
                }
                selected
            })
            .collect()
    }
}

pub(crate) fn lower(bytes: &[u8]) -> Result<Plan, String> {
    let mut r = Reader(bytes);
    r.expect(b"\0B<dnnversion> ")?;
    if r.dim()? != 1 {
        return Err("unsupported DNNRT version".into());
    }
    r.expect(b"<graph> [")?;
    let mut edges = HashMap::new();
    for stmt in r
        .text_until(b']')?
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (dst, src) = stmt.split_once(':').ok_or("invalid DNNRT edge")?;
        let sources: Vec<_> = src.split_ascii_whitespace().collect();
        if sources.is_empty() || edges.insert(dst.trim(), sources).is_some() {
            return Err(format!("invalid DNNRT inputs for {dst}"));
        }
    }
    r.expect(b" ")?;
    let mut b = Builder::new("aed_qmlp", 10);
    b.plan.max_batch_m = 6;
    let mut nodes = HashMap::new();
    let mut max_gates = 0;
    let mut root = None;
    let mut output = None;
    while !r.0.is_empty() {
        r.expect(b"<component> ")?;
        let name = r.text_until(b' ')?;
        let tag = r.text_until(b' ')?;
        let n = r.dim()?;
        let k = r.dim()?;
        let sources = edges.remove(name).unwrap_or_default();
        if sources.is_empty() && root.replace(name).is_some() {
            return Err("multiple DNNRT roots".into());
        }
        let kind = match tag {
            "<dynamic_quant_int_8_lstm>" => {
                if r.dim()? != n || r.dim()? != 1 {
                    return Err("unsupported DNNRT LSTM dimensions".into());
                }
                let gates = n.checked_mul(4).ok_or("DNNRT gate count overflow")?;
                max_gates = max_gates.max(gates);
                let (weight_off, meta_off) = r.qmat(&mut b, gates, k, false)?;
                let (wr, mr) = r.qmat(&mut b, gates, n, true)?;
                if floats(r.matrix(3, n)?).any(|x| x != 0.0) {
                    return Err("unsupported DNNRT peephole weights".into());
                }
                let mut offsets = [0; 16];
                offsets[..8].copy_from_slice(&wr.to_le_bytes());
                offsets[8..].copy_from_slice(&mr.to_le_bytes());
                Kind::Lstm {
                    weight_off,
                    meta_off,
                    aux_off: b.aux_bytes(&offsets),
                }
            }
            "<affinetransform>" => Kind::Affine {
                weights: r.matrix(n, k)?,
                bias: r.vector(n)?,
            },
            "<sigmoid>" if k == n && output.replace(name).is_none() => Kind::Sigmoid,
            _ => return Err(format!("unsupported DNNRT component {name}: {tag}")),
        };
        if nodes
            .insert(
                name,
                Component {
                    sources,
                    n,
                    k,
                    kind,
                },
            )
            .is_some()
        {
            return Err(format!("duplicate DNNRT component {name}"));
        }
    }
    if !edges.is_empty() || max_gates == 0 {
        return Err("incomplete DNNRT graph".into());
    }
    let root = root.ok_or("missing DNNRT root")?;
    let stem = nodes.remove(root).ok_or("missing DNNRT stem")?;
    let sigmoid = nodes
        .remove(output.ok_or("missing DNNRT output")?)
        .ok_or("invalid DNNRT output")?;
    let &[selector_name] = sigmoid.sources.as_slice() else {
        return Err("invalid sigmoid inputs".into());
    };
    let selector = nodes
        .remove(selector_name)
        .ok_or("missing DNNRT output transform")?;
    if selector.n != sigmoid.k || selector.sources.len() != selector.k as usize {
        return Err("invalid DNNRT output transform dimensions".into());
    }
    let input_dim = stem.k as usize;
    let input = b.tensor("input", &[1, input_dim], TENSOR_FLAG_INPUT)?;
    b.input(input, "input", &[1, 1, input_dim])?;
    let scratch = b.tensor(
        "lstm_gates_scratch",
        &[1, max_gates as usize],
        TENSOR_FLAG_SCRATCH,
    )?;
    let stem_out = stem.lstm(&mut b, root, input, scratch)?;
    let concat = b.tensor(
        "concat",
        &[1, selector.k as usize],
        TENSOR_FLAG_INTERMEDIATE,
    )?;

    // Follow the output transform's input order, not component record order. Emit
    // each branch with its affine head so hidden activations can share an arena slot.
    for (col, &head) in selector.sources.iter().enumerate() {
        let affine = nodes
            .remove(head)
            .ok_or_else(|| format!("missing DNNRT head {head}"))?;
        let &[name] = affine.sources.as_slice() else {
            return Err("invalid affine inputs".into());
        };
        let branch = nodes
            .remove(name)
            .ok_or_else(|| format!("missing DNNRT branch {name}"))?;
        if branch.sources != [root] || branch.k != stem.n || affine.k != branch.n || affine.n != 1 {
            return Err(format!("invalid DNNRT branch {name}"));
        }
        let hidden = branch.lstm(&mut b, name, stem_out, scratch)?;
        affine.affine(&mut b, hidden, concat, col as u32)?;
    }
    if !nodes.is_empty() {
        return Err("unused DNNRT components".into());
    }
    let out_dim = sigmoid.n as usize;
    let logits = b.tensor(selector_name, &[1, out_dim], TENSOR_FLAG_INTERMEDIATE)?;
    let indices = selector.selector();
    if let Some(indices) = &indices {
        let aux_off = b.aux_bytes(&[]);
        for index in indices {
            b.plan.aux_f32_blob.extend_from_slice(&index.to_le_bytes());
        }
        b.plan.ops.push(OpDesc {
            opcode: OpCode::SelectorAlias as u8,
            quant_dtype: DType::F32 as u8,
            src0: concat,
            dst: logits,
            m: 1,
            k: selector.k,
            n: selector.n,
            aux_off,
            ..OpDesc::default()
        });
    } else {
        selector.affine(&mut b, concat, logits, 0)?;
    }
    let out = b.tensor("output", &[1, out_dim], TENSOR_FLAG_OUTPUT)?;
    b.plan.ops.push(OpDesc {
        opcode: OpCode::ElementwiseAct as u8,
        quant_dtype: DType::F32 as u8,
        src0: logits,
        dst: out,
        m: 1,
        k: sigmoid.k,
        n: sigmoid.n,
        param0: ActKind::Sigmoid as u32,
        ..OpDesc::default()
    });
    b.output(out, "output", &[1, 1, out_dim])?;
    b.finish(json!({
        "source_format": "pryon_dnnrt_v1",
        "quant_scheme": "dnnrt_pryon_i8_shifted_minus65",
        "meta_layout": "dnnrt_fv1_fv2_fv3_wsums_bias",
        "gate_order": "gifo",
        "batch_size_hint": 6,
        "skip_frame_count_hint": 1,
        "selector_indices": indices.unwrap_or_default(),
    }))
}
