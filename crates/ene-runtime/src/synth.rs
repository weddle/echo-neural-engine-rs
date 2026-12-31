//! Public-safe synthetic `ENE1` v1.0 plan builders for standalone testing and offline demos.
//!
//! Produces strictly valid, CRC32-verified, 64-byte-aligned `ENE1` binary plans with zero
//! proprietary weights or private fixtures. Supports:
//! - Single-stage `step_hops * 64 -> [3, 2]` wake (+ optional Stop) plans (e.g. 6-hop)
//! - Two-stage encoder (`step_hops * 64 -> 100`) + multi-word head (`100 -> [15, 2]`) plans
//! - Playback-role (`"playback"`) single-stage or two-stage reference plans
//! - 20-bin -> 12-class AED plans

use ene_format::{
    align_up, compute_row_sums_i32, pack_i8_nr4_k16, ActKind, DType, EneBuilder, IoEntry, OpCode,
    OpDesc, TensorDesc, ARCH_GENERIC, EPILOGUE_RELU, NO_OFFSET, TENSOR_FLAG_INPUT,
    TENSOR_FLAG_OUTPUT,
};
use ene_frontend::{AED_NUM_BINS, ODYSSEY_NUM_BINS};

use crate::aed::AED_NUM_CLASSES;
use crate::odyssey::{ODYSSEY_EMB_DIM, ODYSSEY_FRAMES_PER_STEP, ODYSSEY_MSWW_CLASSES};
use crate::profile::StreamRole;
use crate::reducer::STANDALONE_FRAMES_PER_STEP;

/// Deterministic 64-hex synthetic bundle digest (public-safe placeholder, never a vendor digest).
pub const SYNTHETIC_BUNDLE_SHA256: &str =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// Options for building a synthetic single-stage wake (+ optional Stop) `ENE1` plan.
#[derive(Clone, Debug)]
pub struct SyntheticSingleSpec {
    pub model_id: String,
    pub step_hops: usize,
    pub role: StreamRole,
    pub include_stop: bool,
    pub wake_label: String,
    pub wake_accept: f32,
    pub wake_notify: Option<f32>,
    pub stop_accept: f32,
    pub stop_notify: Option<f32>,
    pub awake_timeout_hops: u64,
    /// Bias logits `[other, wake, stop]` added before Softmax to make synthetic tests deterministic.
    pub class_logits: [f32; 3],
}

impl Default for SyntheticSingleSpec {
    fn default() -> Self {
        Self {
            model_id: "synthetic_single_6hop".to_string(),
            step_hops: STANDALONE_FRAMES_PER_STEP,
            role: StreamRole::Input,
            include_stop: true,
            wake_label: "COMPUTER".to_string(),
            wake_accept: 0.80,
            wake_notify: Some(0.50),
            stop_accept: 0.50,
            stop_notify: None,
            awake_timeout_hops: 175,
            class_logits: [2.0, -1.0, -1.0],
        }
    }
}

fn append_cpunk_gemm_weights(
    b: &mut EneBuilder,
    w: &[i8],
    rows: usize,
    cols: usize,
    w_scale: f32,
    bias: &[f32],
) -> (u64, u64) {
    let aligned = align_up(b.weight_blob.len(), 64);
    b.weight_blob.resize(aligned, 0);
    let w_off = b.weight_blob.len() as u64;
    let packed = pack_i8_nr4_k16(w, rows, cols);
    for &v in &packed {
        b.weight_blob.push(v as u8);
    }
    let meta_aligned = align_up(b.weight_blob.len(), 64);
    b.weight_blob.resize(meta_aligned, 0);
    let meta_off = b.weight_blob.len() as u64;
    let n_pad = align_up(rows, 4);
    let sums = compute_row_sums_i32(w, rows, cols);
    for r in 0..n_pad {
        let s = if r < rows { w_scale } else { 0.0 };
        b.weight_blob.extend_from_slice(&s.to_le_bytes());
    }
    for _ in 0..n_pad {
        b.weight_blob.extend_from_slice(&0_i32.to_le_bytes());
    }
    for r in 0..n_pad {
        let s = if r < rows { sums[r] } else { 0 };
        b.weight_blob.extend_from_slice(&s.to_le_bytes());
    }
    for r in 0..n_pad {
        let bv = if r < rows {
            bias.get(r).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        b.weight_blob.extend_from_slice(&bv.to_le_bytes());
    }
    (w_off, meta_off)
}

/// Builds a valid synthetic single-stage `ENE1` plan (`[1, step_hops * 64] -> [1, 3], [1, 2]`)
/// with an embedded `spotter_bundle` v1 manifest.
pub fn build_synthetic_single_plan(spec: &SyntheticSingleSpec) -> Vec<u8> {
    build_single_plan(spec, false)
}

#[cfg(test)]
pub(crate) fn stop_only_plan() -> Vec<u8> {
    build_single_plan(&SyntheticSingleSpec {
        class_logits: [-5.0, -5.0, 5.0],
        ..SyntheticSingleSpec::default()
    }, true)
}

fn build_single_plan(spec: &SyntheticSingleSpec, stop_only: bool) -> Vec<u8> {
    let step_hops = spec.step_hops.max(1);
    let in_len = step_hops * ODYSSEY_NUM_BINS;
    let wake_upper = spec.wake_label.to_ascii_uppercase();
    let wake_notify_json = spec
        .wake_notify
        .map_or_else(String::new, |v| format!(r#", "notify-threshold": {v:e}"#));
    let stop_notify_json = spec
        .stop_notify
        .map_or_else(String::new, |v| format!(r#", "notify-threshold": {v:e}"#));

    let stop_spotter_json = if spec.include_stop {
        format!(
            r#",
            "STOP": {{
              "name": "STOP",
              "classifier": {{"type": "exponential-decay", "decay-rate": 0.5}},
              "spotter": {{
                "lock-period": 100,
                "classification-thresholds": {{"accept-threshold": {:e}{stop_notify_json}}},
                "word-component-array": [{{
                  "scorer-output-component": {{"name": "output_ww_score"}},
                  "scorer-index": 2,
                  "keyword-start-end-component": {{"name": "output_se"}},
                  "keyword-start-scorer-index": 0,
                  "keyword-end-scorer-index": 1
                }}]
              }}
            }}"#,
            spec.stop_accept
        )
    } else {
        String::new()
    };

    let awake_stop_rule = if spec.include_stop {
        r#", {"name": "STOP", "next": "sleep"}"#
    } else {
        ""
    };

    let spotter_config = if stop_only {
        format!(r#""spotters": {{{}}}"#, stop_spotter_json.trim_start_matches(','))
    } else {
        format!(r#"
            "spotters": {{
              "{wake_upper}": {{
                "name": "{wake_upper}",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.5}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{
                    "accept-threshold": {wake_accept:e}{wake_notify_json},
                    "overrides": [
                      {{"clientProperties": [{{"name": "AlarmState", "equals": 1}}], "accept-threshold": {alarm_accept:e}}}
                    ]
                  }},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "output_ww_score"}},
                    "scorer-index": 1,
                    "keyword-start-end-component": {{"name": "output_se"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }}{stop_spotter_json}
            }},
            "state_machine": {{
              "initial": "sleep",
              "sleep": {{"rules": [{{"name": "{wake_upper}", "next": "awake"}}]}},
              "awake": {{
                "rules": [
                  {{"name": "{wake_upper}", "next": "awake"}}{awake_stop_rule}
                ],
                "timeout": {{"duration": {timeout}, "next": "sleep"}}
              }}
            }}"#,
            wake_accept = spec.wake_accept,
            alarm_accept = (spec.wake_accept * 0.75).max(0.05),
            timeout = spec.awake_timeout_hops,
        )
    };
    let meta = format!(
        r#"{{
          "model_id": "{model_id}",
          "quant_scheme": "cpunk_i8_synthetic",
          "inputs": [{{"name": "input_feats", "shape": [1, {step_hops}, 64]}}],
          "outputs": [
            {{"name": "output_ww_score", "shape": [1, 3]}},
            {{"name": "output_se", "shape": [1, 2]}}
          ],
          "spotter_bundle": {{
            "schema_version": 1,
            "role": "{role}",
            "bundle_sha256": "{SYNTHETIC_BUNDLE_SHA256}",
            "keyword_config": "synthetic/kw.cfg.json",
            "sample_rate": 16000,
            "hop_ms": 10,
            "blockers": [],{spotter_config}
          }}
        }}"#,
        model_id = spec.model_id,
        role = spec.role.as_str(),
    );

    let in_bytes = (in_len * 4) as u32;
    let out_ww_off = align_up(in_bytes as usize, 64) as u32;
    let out_se_off = align_up(out_ww_off as usize + 16, 64) as u32;
    let peak_arena = align_up(out_se_off as usize + 16, 64) as u32;

    let mut b = EneBuilder::new();
    b.arch_target = ARCH_GENERIC;
    b.peak_arena_bytes = peak_arena;
    b.max_batch_m = step_hops as u16;
    b.step_ms_x10 = (step_hops * 100) as u16;
    b.metadata_json = Some(meta);

    b.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: in_bytes,
        dims: [1, in_len as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    b.tensors.push(TensorDesc {
        arena_offset: out_ww_off,
        byte_len: 12,
        dims: [1, 3, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    b.tensors.push(TensorDesc {
        arena_offset: out_se_off,
        byte_len: 8,
        dims: [1, 2, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 2,
        name_hash: 3,
        reserved2: 0,
    });
    for (tid, dir, cols) in [(0, 0, in_len as u16), (1, 1, 3u16), (2, 1, 2u16)] {
        b.io_table.extend_from_slice(
            &IoEntry {
                tensor_id: tid,
                direction: dir,
                rank: 2,
                reserved: 0,
                dims: [1, cols, 0, 0],
            }
            .to_le_bytes(),
        );
    }

    // Zero weights + configurable bias logits -> deterministic probabilities after Softmax.
    let w_ww = vec![0i8; 3 * in_len];
    let (w_ww_off, m_ww_off) =
        append_cpunk_gemm_weights(&mut b, &w_ww, 3, in_len, 1e-4, &spec.class_logits);
    let w_se = vec![0i8; 2 * in_len];
    let (w_se_off, m_se_off) =
        append_cpunk_gemm_weights(&mut b, &w_se, 2, in_len, 1e-4, &[0.25, 0.75]);

    b.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 1,
        m: 1,
        k: in_len as u16,
        n: 3,
        weight_off: w_ww_off,
        meta_off: m_ww_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    b.ops.push(OpDesc {
        opcode: OpCode::ElementwiseAct as u8,
        quant_dtype: DType::F32 as u8,
        src0: 1,
        dst: 1,
        m: 1,
        k: 3,
        n: 3,
        param0: ActKind::Softmax as u32,
        ..OpDesc::default()
    });
    b.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 2,
        m: 1,
        k: in_len as u16,
        n: 2,
        weight_off: w_se_off,
        meta_off: m_se_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });

    b.build().expect("synthetic single ENE1 plan must build")
}

/// Builds a valid synthetic two-stage Odyssey-layout encoder (`8*64 -> 100`) and multi-word head
/// (`100 -> [15, 2]`) with AMAZON, COMPUTER, HEY_DISNEY, ZIGGY, and STOP in `spotter_bundle` v1.
pub fn build_synthetic_odyssey_plans(
    role: StreamRole,
    class_logits: &[f32; ODYSSEY_MSWW_CLASSES],
) -> (Vec<u8>, Vec<u8>) {
    // 1. Encoder: [1, 8*64] -> [1, 100]
    let enc_in = ODYSSEY_FRAMES_PER_STEP * ODYSSEY_NUM_BINS;
    let enc_in_bytes = (enc_in * 4) as u32;
    let enc_out_off = align_up(enc_in_bytes as usize, 64) as u32;
    let enc_arena = align_up(enc_out_off as usize + ODYSSEY_EMB_DIM * 4, 64) as u32;

    let mut enc = EneBuilder::new();
    enc.arch_target = ARCH_GENERIC;
    enc.peak_arena_bytes = enc_arena;
    enc.max_batch_m = ODYSSEY_FRAMES_PER_STEP as u16;
    enc.step_ms_x10 = 800;
    enc.metadata_json = Some(
        r#"{"model_id":"synthetic_odyssey_encoder","inputs":[{"name":"input_feats","shape":[1,8,64]}],"outputs":[{"name":"encoder_embeddings","shape":[1,1,100]}]}"#.to_string(),
    );
    enc.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: enc_in_bytes,
        dims: [1, enc_in as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    enc.tensors.push(TensorDesc {
        arena_offset: enc_out_off,
        byte_len: (ODYSSEY_EMB_DIM * 4) as u32,
        dims: [1, ODYSSEY_EMB_DIM as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    for (tid, dir, cols) in [(0, 0, enc_in as u16), (1, 1, ODYSSEY_EMB_DIM as u16)] {
        enc.io_table.extend_from_slice(
            &IoEntry {
                tensor_id: tid,
                direction: dir,
                rank: 2,
                reserved: 0,
                dims: [1, cols, 0, 0],
            }
            .to_le_bytes(),
        );
    }
    let w_enc = vec![0i8; ODYSSEY_EMB_DIM * enc_in];
    let b_enc = vec![0.1_f32; ODYSSEY_EMB_DIM];
    let (we_off, me_off) =
        append_cpunk_gemm_weights(&mut enc, &w_enc, ODYSSEY_EMB_DIM, enc_in, 1e-4, &b_enc);
    enc.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        epilogue_flags: EPILOGUE_RELU,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 1,
        m: 1,
        k: enc_in as u16,
        n: ODYSSEY_EMB_DIM as u16,
        weight_off: we_off,
        meta_off: me_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    let enc_bytes = enc.build().expect("synthetic encoder must build");

    // 2. Head: [1, 100] -> [1, 15], [1, 2]
    let head_meta = format!(
        r#"{{
          "model_id": "synthetic_odyssey_msww",
          "inputs": [{{"name": "encoder_embeddings", "shape": [1, 100]}}],
          "outputs": [
            {{"name": "msww/posteriors", "shape": [1, 15]}},
            {{"name": "mww/start_end", "shape": [1, 2]}}
          ],
          "spotter_bundle": {{
            "schema_version": 1,
            "role": "{role}",
            "bundle_sha256": "{SYNTHETIC_BUNDLE_SHA256}",
            "keyword_config": "synthetic/odyssey/kw.cfg.json",
            "sample_rate": 16000,
            "hop_ms": 10,
            "blockers": [],
            "spotters": {{
              "AMAZON": {{
                "name": "AMAZON",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.6}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.576, "notify-threshold": 0.203}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "msww/posteriors"}},
                    "scorer-index": 5,
                    "keyword-start-end-component": {{"name": "mww/start_end"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }},
              "COMPUTER": {{
                "name": "COMPUTER",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.6}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.523, "notify-threshold": 0.12}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "msww/posteriors"}},
                    "scorer-index": 7,
                    "keyword-start-end-component": {{"name": "mww/start_end"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }},
              "HEY_DISNEY": {{
                "name": "HEY_DISNEY",
                "classifier": {{"type": "weighted-geometric-average-aggregator", "weights": [1.0, 1.0]}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.35, "notify-threshold": 0.10}},
                  "posterior-smoothers": [
                    {{"type": "exponential-decay", "decay-rate": 0.0}},
                    {{"type": "exponential-decay", "decay-rate": 0.0}}
                  ],
                  "word-component-array": [
                    {{
                      "scorer-output-component": {{"name": "msww/posteriors"}},
                      "scorer-index": 3,
                      "word-score-history-size": 100,
                      "keyword-start-end-component": {{"name": "mww/start_end"}},
                      "keyword-start-scorer-index": 0,
                      "keyword-end-scorer-index": 1
                    }},
                    {{
                      "scorer-output-component": {{"name": "msww/posteriors"}},
                      "scorer-index": 11,
                      "word-score-history-size": 1,
                      "keyword-start-end-component": {{"name": "mww/start_end"}},
                      "keyword-start-scorer-index": 0,
                      "keyword-end-scorer-index": 1
                    }}
                  ]
                }}
              }},
              "ZIGGY": {{
                "name": "ZIGGY",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.0}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.845, "notify-threshold": 0.10}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "msww/posteriors"}},
                    "scorer-index": 14,
                    "keyword-start-end-component": {{"name": "mww/start_end"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }},
              "STOP": {{
                "name": "STOP",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.3}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.573}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "msww/posteriors"}},
                    "scorer-index": 2,
                    "keyword-start-end-component": {{"name": "mww/start_end"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }}
            }},
            "state_machine": {{
              "initial": "sleep",
              "sleep": {{"rules": [
                {{"name": "AMAZON", "next": "awake"}},
                {{"name": "COMPUTER", "next": "awake"}},
                {{"name": "HEY_DISNEY", "next": "awake"}},
                {{"name": "ZIGGY", "next": "awake"}}
              ]}},
              "awake": {{
                "rules": [
                  {{"name": "AMAZON", "next": "awake"}},
                  {{"name": "COMPUTER", "next": "awake"}},
                  {{"name": "HEY_DISNEY", "next": "awake"}},
                  {{"name": "ZIGGY", "next": "awake"}},
                  {{"name": "STOP", "next": "sleep"}}
                ],
                "timeout": {{"duration": 175, "next": "sleep"}}
              }}
            }}
          }}
        }}"#,
        role = role.as_str(),
    );

    let mut head = EneBuilder::new();
    head.arch_target = ARCH_GENERIC;
    head.peak_arena_bytes = 1024;
    head.max_batch_m = 1;
    head.step_ms_x10 = 800;
    head.metadata_json = Some(head_meta);

    head.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: (ODYSSEY_EMB_DIM * 4) as u32,
        dims: [1, ODYSSEY_EMB_DIM as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    head.tensors.push(TensorDesc {
        arena_offset: 512,
        byte_len: (ODYSSEY_MSWW_CLASSES * 4) as u32,
        dims: [1, ODYSSEY_MSWW_CLASSES as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    head.tensors.push(TensorDesc {
        arena_offset: 640,
        byte_len: 8,
        dims: [1, 2, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 2,
        name_hash: 3,
        reserved2: 0,
    });
    for (tid, dir, cols) in [
        (0, 0, ODYSSEY_EMB_DIM as u16),
        (1, 1, ODYSSEY_MSWW_CLASSES as u16),
        (2, 1, 2u16),
    ] {
        head.io_table.extend_from_slice(
            &IoEntry {
                tensor_id: tid,
                direction: dir,
                rank: 2,
                reserved: 0,
                dims: [1, cols, 0, 0],
            }
            .to_le_bytes(),
        );
    }

    let w_p = vec![0i8; ODYSSEY_MSWW_CLASSES * ODYSSEY_EMB_DIM];
    let (wp_off, mp_off) = append_cpunk_gemm_weights(
        &mut head,
        &w_p,
        ODYSSEY_MSWW_CLASSES,
        ODYSSEY_EMB_DIM,
        1e-4,
        class_logits,
    );
    let w_se = vec![0i8; 2 * ODYSSEY_EMB_DIM];
    let (wse_off, mse_off) =
        append_cpunk_gemm_weights(&mut head, &w_se, 2, ODYSSEY_EMB_DIM, 1e-4, &[0.2, 0.8]);

    head.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 1,
        m: 1,
        k: ODYSSEY_EMB_DIM as u16,
        n: ODYSSEY_MSWW_CLASSES as u16,
        weight_off: wp_off,
        meta_off: mp_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    head.ops.push(OpDesc {
        opcode: OpCode::ElementwiseAct as u8,
        quant_dtype: DType::F32 as u8,
        src0: 1,
        dst: 1,
        m: 1,
        k: ODYSSEY_MSWW_CLASSES as u16,
        n: ODYSSEY_MSWW_CLASSES as u16,
        param0: ActKind::Softmax as u32,
        ..OpDesc::default()
    });
    head.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 2,
        m: 1,
        k: ODYSSEY_EMB_DIM as u16,
        n: 2,
        weight_off: wse_off,
        meta_off: mse_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });

    let head_bytes = head.build().expect("synthetic head must build");
    (enc_bytes, head_bytes)
}

/// Builds a valid synthetic 20-bin -> 12-class AED `ENE1` plan with configurable pre-sigmoid logits.
pub fn build_synthetic_aed_plan(class_logits: &[f32; AED_NUM_CLASSES]) -> Vec<u8> {
    let mut b = EneBuilder::new();
    b.arch_target = ARCH_GENERIC;
    b.peak_arena_bytes = 256;
    b.max_batch_m = 1;
    b.step_ms_x10 = 100;
    b.metadata_json = Some(
        r#"{"model_id":"synthetic_aed_qmlp","inputs":[{"name":"lfbe20","shape":[1,20]}],"outputs":[{"name":"aed_probs","shape":[1,12]}]}"#
            .to_string(),
    );
    b.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: (AED_NUM_BINS * 4) as u32,
        dims: [1, AED_NUM_BINS as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    b.tensors.push(TensorDesc {
        arena_offset: 128,
        byte_len: (AED_NUM_CLASSES * 4) as u32,
        dims: [1, AED_NUM_CLASSES as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    for (tid, dir, cols) in [
        (0, 0, AED_NUM_BINS as u16),
        (1, 1, AED_NUM_CLASSES as u16),
    ] {
        b.io_table.extend_from_slice(
            &IoEntry {
                tensor_id: tid,
                direction: dir,
                rank: 2,
                reserved: 0,
                dims: [1, cols, 0, 0],
            }
            .to_le_bytes(),
        );
    }
    let w = vec![0i8; AED_NUM_CLASSES * AED_NUM_BINS];
    let (w_off, m_off) = append_cpunk_gemm_weights(
        &mut b,
        &w,
        AED_NUM_CLASSES,
        AED_NUM_BINS,
        1e-4,
        class_logits,
    );
    b.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 1,
        m: 1,
        k: AED_NUM_BINS as u16,
        n: AED_NUM_CLASSES as u16,
        weight_off: w_off,
        meta_off: m_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    b.ops.push(OpDesc {
        opcode: OpCode::ElementwiseAct as u8,
        quant_dtype: DType::F32 as u8,
        src0: 1,
        dst: 1,
        m: 1,
        k: AED_NUM_CLASSES as u16,
        n: AED_NUM_CLASSES as u16,
        param0: ActKind::Sigmoid as u32,
        ..OpDesc::default()
    });
    b.build().expect("synthetic AED ENE1 plan must build")
}

/// Builds a synthetic 100-dim-embedding single-word + Stop head compatible with the encoder
/// produced by [`build_synthetic_odyssey_plans`] (`100 -> [3, 2]` with `[bg, wake_label, STOP]`).
pub fn build_synthetic_odyssey_single_word_head(
    wake_label: &str,
    role: StreamRole,
    class_logits: &[f32; 3],
) -> Vec<u8> {
    build_odyssey_head(wake_label, role, class_logits, true)
}

pub(crate) fn build_odyssey_head(
    wake_label: &str,
    role: StreamRole,
    class_logits: &[f32; 3],
    include_stop: bool,
) -> Vec<u8> {
    let (stop_spotter, stop_rule) = if include_stop {
        (r#",
              "STOP": {
                "name": "STOP",
                "classifier": {"type": "exponential-decay", "decay-rate": 0.5},
                "spotter": {
                  "lock-period": 100,
                  "classification-thresholds": {
                    "accept-threshold": 0.50,
                    "notify-threshold": 0.25
                  },
                  "word-component-array": [{
                    "scorer-output-component": {"name": "output_ww_score"},
                    "scorer-index": 2
                  }]
                }
              }"#, r#", {"name": "STOP", "next": "sleep"}"#)
    } else {
        ("", "")
    };
    let wake_upper = wake_label.to_ascii_uppercase();
    let in_bytes = (ODYSSEY_EMB_DIM * 4) as u32;
    let out_ww_off = align_up(in_bytes as usize, 64) as u32;
    let out_se_off = align_up(out_ww_off as usize + 16, 64) as u32;
    let peak_arena = align_up(out_se_off as usize + 16, 64) as u32;

    let meta = format!(
        r#"{{
          "model_id": "synthetic_odyssey_head_{wake_lower}",
          "inputs": [{{"name": "encoder_embeddings", "shape": [1, 1, {emb}]}}],
          "outputs": [
            {{"name": "output_ww_score", "shape": [1, 3]}},
            {{"name": "output_se", "shape": [1, 2]}}
          ],
          "spotter_bundle": {{
            "schema_version": 1,
            "bundle_sha256": "{SYNTHETIC_BUNDLE_SHA256}",
            "role": "{role}",
            "sample_rate": 16000,
            "hop_ms": 10,
            "spotters": {{
              "{wake_upper}": {{
                "name": "{wake_upper}",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.5}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{
                    "accept-threshold": 0.80,
                    "notify-threshold": 0.45
                  }},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "output_ww_score"}},
                    "scorer-index": 1,
                    "keyword-start-end-component": {{"name": "output_se"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }}{stop_spotter}
            }},
            "state_machine": {{
              "initial": "sleep",
              "sleep": {{"rules": [{{"name": "{wake_upper}", "next": "awake"}}]}},
              "awake": {{
                "rules": [
                  {{"name": "{wake_upper}", "next": "awake"}}{stop_rule}
                ],
                "timeout": {{"duration": 175, "next": "sleep"}}
              }}
            }}
          }}
        }}"#,
        wake_lower = wake_upper.to_ascii_lowercase(),
        emb = ODYSSEY_EMB_DIM,
        role = role.as_str(),
    );

    let mut b = EneBuilder::new();
    b.arch_target = ARCH_GENERIC;
    b.peak_arena_bytes = peak_arena;
    b.max_batch_m = 1;
    b.step_ms_x10 = 800;
    b.metadata_json = Some(meta);

    b.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: in_bytes,
        dims: [1, ODYSSEY_EMB_DIM as u16, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    b.tensors.push(TensorDesc {
        arena_offset: out_ww_off,
        byte_len: 12,
        dims: [1, 3, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    b.tensors.push(TensorDesc {
        arena_offset: out_se_off,
        byte_len: 8,
        dims: [1, 2, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 2,
        name_hash: 3,
        reserved2: 0,
    });
    for (tid, dir, cols) in [(0, 0, ODYSSEY_EMB_DIM as u16), (1, 1, 3u16), (2, 1, 2u16)] {
        b.io_table.extend_from_slice(
            &IoEntry {
                tensor_id: tid,
                direction: dir,
                rank: 2,
                reserved: 0,
                dims: [1, cols, 0, 0],
            }
            .to_le_bytes(),
        );
    }
    let w_cls = vec![0i8; 3 * ODYSSEY_EMB_DIM];
    let (wc_off, mc_off) =
        append_cpunk_gemm_weights(&mut b, &w_cls, 3, ODYSSEY_EMB_DIM, 1e-4, class_logits);
    b.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 1,
        m: 1,
        k: ODYSSEY_EMB_DIM as u16,
        n: 3,
        weight_off: wc_off,
        meta_off: mc_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    b.ops.push(OpDesc {
        opcode: OpCode::ElementwiseAct as u8,
        quant_dtype: DType::F32 as u8,
        src0: 1,
        dst: 1,
        m: 1,
        k: 3,
        n: 3,
        param0: ActKind::Softmax as u32,
        ..OpDesc::default()
    });
    let w_se = vec![0i8; 2 * ODYSSEY_EMB_DIM];
    let b_se = [10.0_f32, 2.0_f32];
    let (ws_off, ms_off) =
        append_cpunk_gemm_weights(&mut b, &w_se, 2, ODYSSEY_EMB_DIM, 1e-4, &b_se);
    b.ops.push(OpDesc {
        opcode: OpCode::HybridGemmFused as u8,
        quant_dtype: DType::I8 as u8,
        src0: 0,
        dst: 2,
        m: 1,
        k: ODYSSEY_EMB_DIM as u16,
        n: 2,
        weight_off: ws_off,
        meta_off: ms_off,
        aux_off: NO_OFFSET,
        ..OpDesc::default()
    });
    b.build()
        .expect("synthetic Odyssey single-word head ENE1 plan must build")
}
