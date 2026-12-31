//! Original Echo model import. Operators and memory layouts are transient Rust
//! data; only the source graph and its configuration belong on disk.
#![forbid(unsafe_code)]
mod aed;
mod builder;
mod bundle;
mod odyssey;
pub mod onnx;
pub mod pack;
mod standalone;
use builder::Builder;
pub use bundle::{model_paths, prepare_model, read_model, read_model_bytes};
pub use pack::{
    align_up, checked_align_up, compute_row_sums_i16_i32, compute_row_sums_i32, pack_i16_nr4_k8,
    pack_i8_nr4_k16, packed_i16_len, packed_i8_len, pad_k16, pad_k8, pad_nr4, pad_to,
    unpack_i16_nr4_k8, unpack_i8_nr4_k16, CACHE_LINE_BYTES, PANEL_K_STEP_I16, PANEL_K_STEP_I8,
    PANEL_NR,
};
use std::collections::HashMap;
/// Epilogue bit flags stored in `OpDesc::epilogue_flags`.
pub const EPILOGUE_RELU: u8 = 1 << 0;
pub const EPILOGUE_RES_ADD: u8 = 1 << 1;
pub const EPILOGUE_SOFTMAX: u8 = 1 << 2;
pub const EPILOGUE_SIGMOID: u8 = 1 << 3;
pub const EPILOGUE_GATE_GIFO: u8 = 1 << 4;
pub const EPILOGUE_DNNRT_QMAT: u8 = 1 << 5;
pub const EPILOGUE_FOLDED_POOL: u8 = 1 << 6;
pub const EPILOGUE_TANH: u8 = 1 << 7;

/// Tensor descriptor flags stored in `TensorDesc::flags`.
pub const TENSOR_FLAG_INTERMEDIATE: u8 = 0;
pub const TENSOR_FLAG_INPUT: u8 = 1 << 0;
pub const TENSOR_FLAG_OUTPUT: u8 = 1 << 1;
pub const TENSOR_FLAG_SCRATCH: u8 = 1 << 2;

/// Sentinel `src0` / `src1` / `dst` / `state_slot` index meaning "not present".
pub const NO_INDEX: u16 = u16::MAX;
pub const NO_TENSOR: u16 = u16::MAX;
pub const NO_STATE: u16 = u16::MAX;
/// Sentinel `StateSlotDesc::init_blob_offset` meaning zero-initialized.
pub const NO_INIT_BLOB: u32 = u32::MAX;
/// Sentinel `OpDesc` `weight_off` / `meta_off` / `aux_off` meaning unused.
pub const NO_OFFSET: u64 = u64::MAX;

/// Additional epilogue flag placed in `OpDesc::pad_flags` for fused `LogSoftmax`.
pub const PAD_FLAG_LOG_SOFTMAX: u16 = 1 << 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EneError {
    InvalidDType(u8),
    InvalidStateSlotKind(u8),
    InvalidOpCode(u8),
    InvalidActKind(u32),
}
/// Element data types used in `TensorDesc`, `StateSlotDesc`, and `OpDesc`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32 = 0,
    I8 = 1,
    U8 = 2,
    I16 = 3,
    I32 = 4,
}

impl DType {
    pub fn from_u8(v: u8) -> Result<Self, EneError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::I8),
            2 => Ok(Self::U8),
            3 => Ok(Self::I16),
            4 => Ok(Self::I32),
            _ => Err(EneError::InvalidDType(v)),
        }
    }

    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::I16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

/// Kind of persistent state buffer slot.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSlotKind {
    RingConv = 0,
    LstmH = 1,
    LstmC = 2,
    ConvWindowYPrev = 3,
}

impl StateSlotKind {
    pub fn from_u8(v: u8) -> Result<Self, EneError> {
        match v {
            0 => Ok(Self::RingConv),
            1 => Ok(Self::LstmH),
            2 => Ok(Self::LstmC),
            3 => Ok(Self::ConvWindowYPrev),
            _ => Err(EneError::InvalidStateSlotKind(v)),
        }
    }
}

/// Supported operator opcodes.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpCode {
    /// Global input mean/inv-std normalization.
    GlobalNorm = 0,
    /// Streaming 1D depthwise conv with explicit ring-buffer state slot, stride 1/2, optional ReLU.
    DepthwiseConv1d = 1,
    /// NeMoRt CPUNK (`EPILOGUE_DNNRT_QMAT == 0`) or Pryon `dnnrt` `pryon_i8` (`EPILOGUE_DNNRT_QMAT != 0`) fused matmul.
    HybridGemmFused = 2,
    /// Fused 2D streaming quantized convolution (`NCHW`, `I8`/`I16`, optional BN `post_bias` in `aux_off`).
    HybridConv2dFused = 3,
    /// 1D max pooling over time rows.
    MaxPool1d = 4,
    /// 2D max pooling (`NCHW`, `param0 = h_in | (w_in << 16)`, `param1 = h_out | (w_out << 16)`).
    MaxPool2d = 5,
    /// Kaldi `[g, i, f, o]` (`EPILOGUE_GATE_GIFO`) or ONNX `[i, o, f, c]` LSTM step with packed `Wi`/`Wr`.
    LstmStepFused = 6,
    /// Unquantized `f32` affine transform (`x @ W^T + b`), writing to `dst[param0 .. param0 + m*n]`.
    AffineF32 = 7,
    /// Standalone activation or reduction selected by `ActKind` in `param0`.
    ElementwiseAct = 8,
    /// Index gather (`dst[i] = src0[idxs[i]]`) using `u32` indices from `AuxF32Blob`.
    SelectorAlias = 9,
    /// Contiguous slice copy.
    SliceCopy = 10,
}

impl OpCode {
    pub fn from_u8(v: u8) -> Result<Self, EneError> {
        match v {
            0 => Ok(Self::GlobalNorm),
            1 => Ok(Self::DepthwiseConv1d),
            2 => Ok(Self::HybridGemmFused),
            3 => Ok(Self::HybridConv2dFused),
            4 => Ok(Self::MaxPool1d),
            5 => Ok(Self::MaxPool2d),
            6 => Ok(Self::LstmStepFused),
            7 => Ok(Self::AffineF32),
            8 => Ok(Self::ElementwiseAct),
            9 => Ok(Self::SelectorAlias),
            10 => Ok(Self::SliceCopy),
            _ => Err(EneError::InvalidOpCode(v)),
        }
    }

    #[inline]
    pub const fn uses_packed_weights(self) -> bool {
        matches!(
            self,
            Self::HybridGemmFused | Self::HybridConv2dFused | Self::LstmStepFused
        )
    }
}

/// Activation / reduction sub-opcode stored in `OpDesc::param0` for `OpCode::ElementwiseAct`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    Relu = 0,
    Sigmoid = 1,
    Tanh = 2,
    Softmax = 3,
    ReduceMax = 4,
}

impl ActKind {
    pub fn from_u32(v: u32) -> Result<Self, EneError> {
        match v {
            0 => Ok(Self::Relu),
            1 => Ok(Self::Sigmoid),
            2 => Ok(Self::Tanh),
            3 => Ok(Self::Softmax),
            4 => Ok(Self::ReduceMax),
            _ => Err(EneError::InvalidActKind(v)),
        }
    }
}
/// Activation arena tensor descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub arena_offset: u32,
    pub byte_len: u32,
    pub dims: [u16; 4],
    pub dtype: u8,
    pub flags: u8,
    pub reserved: u16,
    pub id: u32,
    pub name_hash: u32,
    pub reserved2: u32,
}

/// Persistent state slot descriptor (ring buffer, LSTM `h`/`c`, or `ConvWindow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSlotDesc {
    pub bank_offset: u32,
    pub byte_len: u32,
    pub init_blob_offset: u32,
    pub rows: u16,
    pub cols: u16,
    pub dtype: u8,
    pub kind: u8,
    pub reserved: u16,
    pub pair_id: u32,
    pub name_hash: u32,
    pub reserved2: u32,
}
/// Static execution-plan operator descriptor.
///
/// For `OpCode::LstmStepFused`:
/// - `weight_off`: 64-byte-aligned offset of packed `Wi` weights in `WeightBlob`.
/// - `meta_off`: 64-byte-aligned offset of `Wi` metadata (`dnnrt` when `EPILOGUE_DNNRT_QMAT != 0`, else NeMoRt CPUNK).
/// - `aux_off`: offset into `AuxF32Blob` holding `<QQ` `(wr_weight_off, wr_meta_off)` in `WeightBlob`.
/// - `state_slot`: `h` state slot index (paired with `c` via `StateSlotDesc::pair_id`).
/// - `param0`: `hidden_size`.
/// - `param1`: scratch tensor ID for the `4 * hidden_size` gate buffer.
///
/// For `OpCode::HybridConv2dFused` (`NCHW`):
/// - `src0` `[1, C_in, H_in, W_in]`, `dst` `[1, C_out, H_out, W_out]`, `state_slot` (`RingConv` or `NO_STATE`).
/// - `m = H_out * W_out`, `k = C_in * k_h * k_w`, `n = C_out`.
/// - `aux_off`: optional 64-byte-aligned `f32[C_out]` BN `post_bias` offset added after ReLU (`NO_OFFSET` if absent).
/// - `param0 = c_in | (h_in << 16)`, `param1 = w_in | (h_out << 16)`, `reserved2 = w_out | (h_state << 16)`.
///
/// For `OpCode::MaxPool2d` (`NCHW`):
/// - `m = H_out * W_out`, `k = C`, `n = C`, `param0 = h_in | (w_in << 16)`, `param1 = h_out | (w_out << 16)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpDesc {
    pub opcode: u8,
    pub epilogue_flags: u8,
    pub quant_dtype: u8,
    pub reserved: u8,
    pub src0: u16,
    pub src1: u16,
    pub dst: u16,
    pub state_slot: u16,
    pub m: u16,
    pub k: u16,
    pub n: u16,
    pub k_h: u8,
    pub k_w: u8,
    pub s_h: u8,
    pub s_w: u8,
    pub pad_flags: u16,
    pub weight_off: u64,
    pub meta_off: u64,
    pub aux_off: u64,
    pub param0: u32,
    pub param1: u32,
    pub reserved2: u64,
}

impl Default for OpDesc {
    fn default() -> Self {
        Self {
            opcode: OpCode::SliceCopy as u8,
            epilogue_flags: 0,
            quant_dtype: DType::I8 as u8,
            reserved: 0,
            src0: NO_TENSOR,
            src1: NO_TENSOR,
            dst: NO_TENSOR,
            state_slot: NO_STATE,
            m: 0,
            k: 0,
            n: 0,
            k_h: 0,
            k_w: 0,
            s_h: 0,
            s_w: 0,
            pad_flags: 0,
            weight_off: NO_OFFSET,
            meta_off: NO_OFFSET,
            aux_off: NO_OFFSET,
            param0: 0,
            param1: 0,
            reserved2: 0,
        }
    }
}
impl OpDesc {
    #[inline]
    pub fn op_code(&self) -> Result<OpCode, EneError> {
        OpCode::from_u8(self.opcode)
    }

    #[inline]
    pub fn has_relu(&self) -> bool {
        self.epilogue_flags & EPILOGUE_RELU != 0
    }

    #[inline]
    pub fn has_residual(&self) -> bool {
        self.epilogue_flags & EPILOGUE_RES_ADD != 0
    }

    #[inline]
    pub fn has_softmax(&self) -> bool {
        self.epilogue_flags & EPILOGUE_SOFTMAX != 0
    }

    #[inline]
    pub fn has_sigmoid(&self) -> bool {
        self.epilogue_flags & EPILOGUE_SIGMOID != 0
    }

    #[inline]
    pub fn has_dnnrt_qmat(&self) -> bool {
        self.epilogue_flags & EPILOGUE_DNNRT_QMAT != 0
    }

    #[inline]
    pub fn has_log_softmax(&self) -> bool {
        self.pad_flags & PAD_FLAG_LOG_SOFTMAX != 0
    }
}
/// Input/output binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoEntry {
    pub tensor_id: u32,
    pub direction: u8,
    pub rank: u8,
    pub reserved: u16,
    pub dims: [u16; 4],
}

/// A transient lowering result, consumed by the execution planner. No wire ABI.
#[derive(Debug)]
pub struct Plan {
    pub panel_nr: u8,
    pub panel_k_step: u8,
    pub peak_arena_bytes: u32,
    pub state_bank_bytes: u32,
    pub max_batch_m: u16,
    pub step_ms_x10: u16,
    pub metadata_json: Option<String>,
    pub tensors: Vec<TensorDesc>,
    pub state_slots: Vec<StateSlotDesc>,
    pub ops: Vec<OpDesc>,
    pub io_table: Vec<IoEntry>,
    pub weight_blob: Vec<u8>,
    pub primed_state_init: Vec<u8>,
    pub aux_f32_blob: Vec<u8>,
}
impl Default for Plan {
    fn default() -> Self {
        Self {
            panel_nr: PANEL_NR as u8,
            panel_k_step: PANEL_K_STEP_I8 as u8,
            peak_arena_bytes: 0,
            state_bank_bytes: 0,
            max_batch_m: 1,
            step_ms_x10: 800,
            metadata_json: None,
            tensors: vec![],
            state_slots: vec![],
            ops: vec![],
            io_table: vec![],
            weight_blob: vec![],
            primed_state_init: vec![],
            aux_f32_blob: vec![],
        }
    }
}
const MAX_MODEL_BYTES: usize = 16 * 1024 * 1024;
fn elements(dims: &[usize]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d.max(1))
            .filter(|&p| p <= MAX_MODEL_BYTES)
            .ok_or_else(|| "tensor exceeds model limits".to_string())
    })
}
/// Lower supported original graphs. Path-based callers should use [`read_model`]
/// first to resolve the companion spotter configuration.
pub fn load(bytes: &[u8]) -> Result<Plan, String> {
    if bytes.len() > MAX_MODEL_BYTES {
        return Err("model exceeds 16 MiB".into());
    }
    if bytes.starts_with(b"\0B<dnnversion> ") {
        return aed::lower(bytes);
    }
    if bytes.get(4..8) == Some(b"TFL3") {
        return Err("TFLite is not an ONNX model".into());
    }
    if bytes.starts_with(b"ENE1") {
        return Err("retired ENE1 plan: supply the original ONNX or DNNRT model".into());
    }
    let model = onnx::ModelProto::decode_bytes(bytes)?;
    let g = model.graph.ok_or("missing ONNX graph")?;
    g.validate()?;
    let mut props = HashMap::new();
    for kv in model.metadata_props {
        if props.insert(kv.key, kv.value).is_some() {
            return Err("duplicate ONNX metadata key".into());
        }
    }
    let mut plan = if g
        .node
        .iter()
        .any(|n| matches!(n.op_type.as_str(), "HybridConv" | "HybridLSTM"))
    {
        standalone::lower(&g, &props)?
    } else if g.node.iter().any(|n| n.op_type == "HybridGemm") {
        odyssey::lower(&g, &props)?
    } else {
        return Err(
            "unsupported ONNX graph: expected Echo HybridGemm, HybridConv or HybridLSTM".into(),
        );
    };
    if let Some(profile) = props.get("spotter_bundle") {
        let mut meta: serde_json::Value =
            serde_json::from_str(plan.metadata_json.as_deref().ok_or("no model metadata")?)
                .map_err(|e| e.to_string())?;
        meta["spotter_bundle"] =
            serde_json::from_str(profile).map_err(|e| format!("invalid spotter_bundle: {e}"))?;
        plan.metadata_json = Some(meta.to_string());
    }
    Ok(plan)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pack_i8_nr4_k16_invariants_and_roundtrip() {
        for &(rows, cols) in &[(1, 1), (4, 16), (5, 20), (15, 512), (100, 576), (384, 96)] {
            let mut w = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                for c in 0..cols {
                    let val = (((r * 31 + c * 17) % 255) as i32 - 127) as i8;
                    w.push(val);
                }
            }
            let packed = pack_i8_nr4_k16(&w, rows, cols);
            let n_panels = rows.div_ceil(4);
            let k_blocks = cols.div_ceil(16);
            assert_eq!(packed.len(), n_panels * k_blocks * 64);

            // Check exact cache-line layout for every valid element.
            for r in 0..rows {
                let np = r / 4;
                let n_sub = r % 4;
                for c in 0..cols {
                    let kb = c / 16;
                    let k_sub = c % 16;
                    let idx = ((np * k_blocks + kb) * 4 + n_sub) * 16 + k_sub;
                    assert_eq!(packed[idx], w[r * cols + c]);
                }
            }

            // Check zero padding for out-of-bounds rows/cols.
            for np in 0..n_panels {
                for kb in 0..k_blocks {
                    for n_sub in 0..4 {
                        let r = np * 4 + n_sub;
                        for k_sub in 0..16 {
                            let c = kb * 16 + k_sub;
                            if r >= rows || c >= cols {
                                let idx = ((np * k_blocks + kb) * 4 + n_sub) * 16 + k_sub;
                                assert_eq!(packed[idx], 0);
                            }
                        }
                    }
                }
            }

            // Unpack round-trip matches byte-for-byte.
            assert_eq!(unpack_i8_nr4_k16(&packed, rows, cols), w);

            // Row sums match direct accumulation.
            let sums = compute_row_sums_i32(&w, rows, cols);
            assert_eq!(sums.len(), rows);
            for r in 0..rows {
                let expected: i32 = w[r * cols..(r + 1) * cols].iter().map(|&x| x as i32).sum();
                assert_eq!(sums[r], expected);
            }
        }
    }

    #[test]
    fn pack_i16_nr4_k8_invariants() {
        for &(rows, cols) in &[(1, 1), (4, 8), (5, 11), (15, 200), (96, 35), (128, 1440)] {
            let w: Vec<i16> = (0..(rows * cols) as i32)
                .map(|i| (((i * 193) % 20001) - 10000) as i16)
                .collect();
            let packed = pack_i16_nr4_k8(&w, rows, cols);
            let n_panels = rows.div_ceil(4);
            let k_blocks = cols.div_ceil(8);
            assert_eq!(packed.len(), n_panels * k_blocks * 4 * 8);
            assert_eq!(unpack_i16_nr4_k8(&packed, rows, cols), w);
            let sums = compute_row_sums_i16_i32(&w, rows, cols);
            for r in 0..rows {
                let expected: i32 = w[r * cols..(r + 1) * cols].iter().map(|&x| x as i32).sum();
                assert_eq!(sums[r], expected);
            }
        }
    }

    #[test]
    fn rejects_external_weights_and_inconsistent_tensor_shapes() {
        use crate::onnx::*;
        let mut t = TensorProto {
            name: "w".into(),
            data_type: 3,
            dims: vec![2, 8],
            raw_data: vec![1; 16],
            ..Default::default()
        };
        let graph = |w| GraphProto {
            initializer: vec![w],
            input: vec![ValueInfoProto::f32("x", &[1, 8])],
            output: vec![ValueInfoProto::f32("out", &[1, 2])],
            node: vec![NodeProto {
                input: vec!["x".into(), "w".into()],
                output: vec!["out".into()],
                op_type: "MatMul".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut g = graph(t.clone());
        let constant = ValueInfoProto::f32("w", &[2, 8]);
        g.input.extend([constant.clone(), constant]);
        g.validate().unwrap();
        g.input[2] = ValueInfoProto::f32("w", &[8, 2]);
        assert!(g.validate().unwrap_err().contains("ambiguous"));
        g.input.pop();
        g.input.push(g.input[0].clone());
        assert!(g.validate().unwrap_err().contains("ambiguous"));
        t.data_location = 1;
        assert!(graph(t.clone())
            .validate()
            .unwrap_err()
            .contains("external"));
        t.data_location = 0;
        t.dims[0] = 3;
        assert!(graph(t).validate().unwrap_err().contains("length"));
    }
}
