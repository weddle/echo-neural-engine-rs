//! Synthetic ONNX models for testing and offline demos. The graphs use unpacked
//! int8 weights and the same HybridGemm import path as streaming models.

use ene_format::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto,
    TensorProto, ValueInfoProto,
};
use ene_frontend::{AED_NUM_BINS, ODYSSEY_NUM_BINS};
use serde_json::{json, Value};

use crate::aed::AED_NUM_CLASSES;
use crate::odyssey::{ODYSSEY_EMB_DIM, ODYSSEY_FRAMES_PER_STEP, ODYSSEY_MSWW_CLASSES};
use crate::profile::StreamRole;
use crate::reducer::STANDALONE_FRAMES_PER_STEP;

/// Deterministic 64-hex synthetic bundle digest (public-safe placeholder, never a vendor digest).
pub const SYNTHETIC_BUNDLE_SHA256: &str =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// Options for building a synthetic single-stage wake (+ optional Stop) model.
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

fn int_attr(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        i,
        r#type: 2, // INT
        ..Default::default()
    }
}

struct Network {
    graph: GraphProto,
    features: &'static str,
    width: usize,
}

impl Network {
    fn new(input: &'static str, shape: &[usize]) -> Self {
        let mut graph = GraphProto {
            input: vec![ValueInfoProto::f32(input, shape)],
            ..Default::default()
        };
        let features = if shape.len() == 3 {
            graph.node.push(NodeProto {
                op_type: "Flatten".into(),
                input: vec![input.into()],
                output: vec!["frames".into()],
                attribute: vec![int_attr("axis", 1)],
                ..Default::default()
            });
            "frames"
        } else {
            input
        };
        Self {
            graph,
            features,
            width: shape[1..].iter().product(),
        }
    }

    // Each output has an independent projection from the same feature vector.
    fn project(&mut self, output: &str, bias: &[f32], weights: Option<&[i8]>, act: Option<&str>) {
        const FLOAT: i32 = 1;
        const INT8: i32 = 3;
        const INT32: i32 = 6;
        let n = bias.len();
        let k = self.width;
        let (raw_data, sums) = match weights {
            Some(w) => {
                assert_eq!(w.len(), n * k);
                let sums = w
                    .chunks_exact(k)
                    .map(|row| row.iter().map(|&x| i32::from(x)).sum())
                    .collect();
                (w.iter().map(|&x| x as u8).collect(), sums)
            }
            None => (vec![0; n * k], vec![0; n]),
        };
        let vector = |suffix: &str, data_type| TensorProto {
            name: format!("{output}.{suffix}"),
            data_type,
            dims: vec![n as i64],
            ..Default::default()
        };
        let mut input = vec![self.features.into()];
        for tensor in [
            TensorProto {
                name: format!("{output}.weight"),
                dims: vec![n as i64, k as i64],
                data_type: INT8,
                raw_data,
                ..Default::default()
            },
            TensorProto {
                float_data: vec![0.005; n],
                ..vector("scale", FLOAT)
            },
            TensorProto {
                int32_data: vec![0; n],
                ..vector("zero_point", INT32)
            },
            TensorProto {
                int32_data: sums,
                ..vector("row_sum", INT32)
            },
            TensorProto {
                float_data: bias.to_vec(),
                ..vector("bias", FLOAT)
            },
        ] {
            input.push(tensor.name.clone());
            self.graph.initializer.push(tensor);
        }
        let projected = if act.is_some() {
            format!("{output}.logits")
        } else {
            output.into()
        };
        self.graph.node.push(NodeProto {
            op_type: "HybridGemm".into(),
            input,
            output: vec![projected.clone()],
            attribute: vec![int_attr("transB", 1)],
            ..Default::default()
        });
        if let Some(op) = act {
            self.graph.node.push(NodeProto {
                op_type: op.into(),
                input: vec![projected],
                output: vec![output.into()],
                attribute: if op == "Softmax" {
                    vec![int_attr("axis", -1)]
                } else {
                    vec![]
                },
                ..Default::default()
            });
        }
        self.graph.output.push(ValueInfoProto::f32(output, &[1, n]));
    }

    fn encode(mut self, id: &str, hops: usize, bundle: Option<String>) -> Vec<u8> {
        self.graph.name = id.into();
        let prop = |key: &str, value| StringStringEntryProto {
            key: key.into(),
            value,
        };
        let mut metadata_props = vec![
            prop("model_id", id.into()),
            prop("step_ms", (hops * 10).to_string()),
        ];
        if let Some(bundle) = bundle {
            metadata_props.push(prop("spotter_bundle", bundle));
        }
        ModelProto {
            ir_version: 7,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 13,
            }],
            graph: Some(self.graph),
            metadata_props,
            ..Default::default()
        }
        .encode_bytes()
    }
}

fn bundle(role: StreamRole) -> Value {
    json!({
        "schema_version": 1,
        "role": role.as_str(),
        "bundle_sha256": SYNTHETIC_BUNDLE_SHA256,
        "sample_rate": 16000,
        "hop_ms": 10,
        "blockers": [],
        "spotters": {}
    })
}

fn state_machine(labels: &[&str], stop: bool, timeout: u64) -> Value {
    let mut rules: Vec<_> = labels
        .iter()
        .map(|label| json!({"name": label, "next": "awake"}))
        .collect();
    let sleep = json!({"rules": rules});
    if stop {
        rules.push(json!({"name": "STOP", "next": "sleep"}));
    }
    json!({
        "initial": "sleep",
        "sleep": sleep,
        "awake": {"rules": rules, "timeout": {"duration": timeout, "next": "sleep"}}
    })
}

fn component(scores: &str, index: usize, timing: Option<&str>) -> Value {
    let mut word = json!({
        "scorer-output-component": {"name": scores},
        "scorer-index": index
    });
    if let Some(name) = timing {
        word["keyword-start-end-component"] = json!({"name": name});
        word["keyword-start-scorer-index"] = json!(0);
        word["keyword-end-scorer-index"] = json!(1);
    }
    word
}

fn spotter(label: &str, word: Value, decay: f32, accept: f32, notify: Option<f32>) -> Value {
    let mut thresholds = json!({"accept-threshold": accept});
    if let Some(v) = notify {
        thresholds["notify-threshold"] = json!(v);
    }
    json!({
        "name": label,
        "classifier": {"type": "exponential-decay", "decay-rate": decay},
        "spotter": {
            "lock-period": 100,
            "classification-thresholds": thresholds,
            "word-component-array": [word]
        }
    })
}

/// Single-stage ONNX model with an embedded `spotter_bundle` v1 manifest.
pub fn build_synthetic_single_plan(spec: &SyntheticSingleSpec) -> Vec<u8> {
    build_single_plan(spec, false)
}

#[cfg(test)]
pub(crate) fn stop_only_plan() -> Vec<u8> {
    build_single_plan(
        &SyntheticSingleSpec {
            class_logits: [-5.0, -5.0, 5.0],
            ..SyntheticSingleSpec::default()
        },
        true,
    )
}

fn build_single_plan(spec: &SyntheticSingleSpec, stop_only: bool) -> Vec<u8> {
    let mut profile = bundle(spec.role);
    profile["keyword_config"] = json!("synthetic/kw.cfg.json");
    let word = |i| component("output_ww_score", i, Some("output_se"));
    if !stop_only {
        let label = spec.wake_label.to_ascii_uppercase();
        let mut wake = spotter(&label, word(1), 0.5, spec.wake_accept, spec.wake_notify);
        wake["spotter"]["classification-thresholds"]["overrides"] = json!([{
            "clientProperties": [{"name": "AlarmState", "equals": 1}],
            "accept-threshold": (spec.wake_accept * 0.75).max(0.05)
        }]);
        profile["spotters"][&label] = wake;
        profile["state_machine"] =
            state_machine(&[&label], spec.include_stop, spec.awake_timeout_hops);
    }
    if spec.include_stop {
        profile["spotters"]["STOP"] =
            spotter("STOP", word(2), 0.5, spec.stop_accept, spec.stop_notify);
    }
    single_onnx(spec, profile.to_string(), None)
}

/// Single-stage model with caller-supplied `spotter_bundle` JSON. Uses only the
/// model ID, hop count and bias logits from `spec`. Optional classifier weights
/// are row-major `[3, step_hops * 64]` int8 at scale 0.005; omitted means zero.
pub fn build_synthetic_single_onnx(
    spec: &SyntheticSingleSpec,
    spotter_bundle: &str,
    weights: Option<&[i8]>,
) -> Vec<u8> {
    single_onnx(spec, spotter_bundle.into(), weights)
}

fn single_onnx(spec: &SyntheticSingleSpec, profile: String, weights: Option<&[i8]>) -> Vec<u8> {
    let hops = spec.step_hops.max(1);
    let mut net = Network::new("input_feats", &[1, hops, ODYSSEY_NUM_BINS]);
    net.project(
        "output_ww_score",
        &spec.class_logits,
        weights,
        Some("Softmax"),
    );
    net.project("output_se", &[0.25, 0.75], None, None);
    net.encode(&spec.model_id, hops, Some(profile))
}

/// Odyssey-layout encoder and multi-word head with AMAZON, COMPUTER, HEY_DISNEY, ZIGGY and STOP.
pub fn build_synthetic_odyssey_plans(
    role: StreamRole,
    class_logits: &[f32; ODYSSEY_MSWW_CLASSES],
) -> (Vec<u8>, Vec<u8>) {
    let mut enc = Network::new(
        "input_feats",
        &[1, ODYSSEY_FRAMES_PER_STEP, ODYSSEY_NUM_BINS],
    );
    enc.project(
        "encoder_embeddings",
        &[0.1; ODYSSEY_EMB_DIM],
        None,
        Some("Relu"),
    );

    let mut profile = bundle(role);
    profile["keyword_config"] = json!("synthetic/odyssey/kw.cfg.json");
    let word = |i| component("msww/posteriors", i, Some("mww/start_end"));
    for (label, index, decay, accept, notify) in [
        ("AMAZON", 5, 0.6, 0.576, Some(0.203)),
        ("COMPUTER", 7, 0.6, 0.523, Some(0.12)),
        ("ZIGGY", 14, 0.0, 0.845, Some(0.10)),
        ("STOP", 2, 0.3, 0.573, None),
    ] {
        profile["spotters"][label] = spotter(label, word(index), decay, accept, notify);
    }
    let mut hey = word(3);
    hey["word-score-history-size"] = json!(100);
    let mut disney = word(11);
    disney["word-score-history-size"] = json!(1);
    profile["spotters"]["HEY_DISNEY"] = json!({
        "name": "HEY_DISNEY",
        "classifier": {"type": "weighted-geometric-average-aggregator", "weights": [1.0, 1.0]},
        "spotter": {
            "lock-period": 100,
            "classification-thresholds": {"accept-threshold": 0.35, "notify-threshold": 0.10},
            "posterior-smoothers": [
                {"type": "exponential-decay", "decay-rate": 0.0},
                {"type": "exponential-decay", "decay-rate": 0.0}
            ],
            "word-component-array": [hey, disney]
        }
    });
    profile["state_machine"] =
        state_machine(&["AMAZON", "COMPUTER", "HEY_DISNEY", "ZIGGY"], true, 175);
    let mut head = Network::new("encoder_embeddings", &[1, ODYSSEY_EMB_DIM]);
    head.project("msww/posteriors", class_logits, None, Some("Softmax"));
    head.project("mww/start_end", &[0.2, 0.8], None, None);
    (
        enc.encode("synthetic_odyssey_encoder", ODYSSEY_FRAMES_PER_STEP, None),
        head.encode(
            "synthetic_odyssey_msww",
            ODYSSEY_FRAMES_PER_STEP,
            Some(profile.to_string()),
        ),
    )
}

/// Synthetic 20-bin -> 12-class AED model with configurable pre-sigmoid logits.
pub fn build_synthetic_aed_plan(class_logits: &[f32; AED_NUM_CLASSES]) -> Vec<u8> {
    let mut net = Network::new("lfbe20", &[1, AED_NUM_BINS]);
    net.project("aed_probs", class_logits, None, Some("Sigmoid"));
    net.encode("synthetic_aed_qmlp", 1, None)
}

/// Single-word + Stop head compatible with the encoder from [`build_synthetic_odyssey_plans`].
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
    let label = wake_label.to_ascii_uppercase();
    let mut profile = bundle(role);
    profile["spotters"][&label] = spotter(
        &label,
        component("output_ww_score", 1, Some("output_se")),
        0.5,
        0.8,
        Some(0.45),
    );
    if include_stop {
        profile["spotters"]["STOP"] = spotter(
            "STOP",
            component("output_ww_score", 2, None),
            0.5,
            0.5,
            Some(0.25),
        );
    }
    profile["state_machine"] = state_machine(&[&label], include_stop, 175);
    let mut head = Network::new("encoder_embeddings", &[1, ODYSSEY_EMB_DIM]);
    head.project("output_ww_score", class_logits, None, Some("Softmax"));
    head.project("output_se", &[10.0, 2.0], None, None);
    head.encode(
        &format!("synthetic_odyssey_head_{}", label.to_ascii_lowercase()),
        ODYSSEY_FRAMES_PER_STEP,
        Some(profile.to_string()),
    )
}
