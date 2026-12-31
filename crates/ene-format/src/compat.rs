//! Versioned `ENE1` plan compatibility validation and explicit unsupported-format diagnostics.
//!
//! Keeps format sniffing, version/panel validation, and actionable diagnostics inside the
//! `#![forbid(unsafe_code)]` format crate so hosts and CLI tools reject incompatible or
//! uncompiled vendor models cleanly at startup.

use core::fmt;

use crate::{
    DType, EneError, EneFile, OpCode, SectionKind, ENE_MAGIC, ENE_VERSION_MAJOR, ENE_VERSION_MINOR,
    FLAG_DNNRT_QMAT_LAYOUT, FLAG_HAS_CRC32, FLAG_HAS_PRIMED_STATE, PANEL_K_STEP_I16,
    PANEL_K_STEP_I8, PANEL_NR,
};

/// Recognized non-ENE1 or incompatible input artifact kinds for explicit diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedFormatKind {
    /// Input is too short to hold even a 4-byte magic tag or 64-byte ENE1 header.
    TruncatedOrEmpty,
    /// `ENE1` container with an unsupported major/minor version.
    UnsupportedEneVersion,
    /// `ENE1` container with incompatible panel geometry or corrupt structure/CRC.
    IncompatibleEnePlan,
    /// Gzip-compressed artifact (e.g. `.mlp.gz` / `.dnn.gz` NeMoDNN model).
    GzipCompressedModel,
    /// TensorFlow Lite / microWakeWord FlatBuffer (`TFL3`/`TFL2`).
    TfliteFlatBuffer,
    /// Legacy Kaldi / NeMoDNN acoustic network (binary `\0B` or text `<Nnet>`/`<Pryon>`).
    KaldiOrNeMoDnn,
    /// Finite-state transducer / HMM search graph (`.pfst` / OpenFst).
    FiniteStateGraph,
    /// Raw ONNX protobuf model (requires offline compilation to `.ene`).
    RawOnnxModel,
    /// JSON configuration or manifest rather than a compiled `.ene` plan.
    JsonConfigOrManifest,
    /// Unrecognized binary format.
    UnknownBinary,
}

/// Structured diagnostic returned when bytes are not a supported, compatible `ENE1` plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanDiagnostic {
    pub kind: UnsupportedFormatKind,
    pub summary: String,
    pub remediation: &'static str,
    pub ene_error: Option<EneError>,
}

impl fmt::Display for PlanDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{:?}] {} ({})",
            self.kind, self.summary, self.remediation
        )
    }
}

impl std::error::Error for PlanDiagnostic {}

/// Verified runtime compatibility summary for a parsed `ENE1` plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanCompatibility {
    pub version_major: u16,
    pub version_minor: u16,
    pub arch_target: u16,
    pub panel_nr: u8,
    pub panel_k_step: u8,
    pub has_primed_state: bool,
    pub has_crc32: bool,
    pub is_dnnrt_qmat: bool,
    pub has_metadata_json: bool,
    pub input_count: usize,
    pub output_count: usize,
    pub op_count: u32,
    pub tensor_count: u32,
    pub state_slot_count: u32,
    pub peak_arena_bytes: u32,
    pub state_bank_bytes: u32,
    pub max_batch_m: u16,
    pub step_ms_x10: u16,
}

impl PlanCompatibility {
    /// Returns true if weights are packed for 8-bit `NR=4, K_STEP=16` kernels.
    #[inline]
    pub const fn is_i8_packed(&self) -> bool {
        self.panel_nr as usize == PANEL_NR && self.panel_k_step as usize == PANEL_K_STEP_I8
    }

    /// Returns true if weights are packed for 16-bit `NR=4, K_STEP=8` kernels.
    #[inline]
    pub const fn is_i16_packed(&self) -> bool {
        self.panel_nr as usize == PANEL_NR && self.panel_k_step as usize == PANEL_K_STEP_I16
    }
}

/// Validates that a parsed `EneFile` is compatible with the current portable ENE runtime.
pub fn validate_plan_compatibility(file: &EneFile<'_>) -> Result<PlanCompatibility, PlanDiagnostic> {
    let h = file.header();
    if h.version_major != ENE_VERSION_MAJOR || h.version_minor > ENE_VERSION_MINOR {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::UnsupportedEneVersion,
            summary: format!(
                "ENE1 version {}.{} is newer/incompatible with runtime v{}.{}",
                h.version_major, h.version_minor, ENE_VERSION_MAJOR, ENE_VERSION_MINOR
            ),
            remediation: "recompile the plan for ENE1 v1.0 or upgrade the runtime",
            ene_error: Some(EneError::UnsupportedVersion {
                major: h.version_major,
                minor: h.version_minor,
            }),
        });
    }

    let nr = h.panel_nr as usize;
    let ks = h.panel_k_step as usize;
    if nr != PANEL_NR || (ks != PANEL_K_STEP_I8 && ks != PANEL_K_STEP_I16) {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::IncompatibleEnePlan,
            summary: format!(
                "unsupported packed weight geometry NR={nr}, K_STEP={ks} (expected NR={PANEL_NR} and K_STEP in {{{PANEL_K_STEP_I16}, {PANEL_K_STEP_I8}}})"
            ),
            remediation: "repack the model with NR=4 and K_STEP=16 (i8) or K_STEP=8 (i16)",
            ene_error: Some(EneError::InvalidPanelGeometry {
                panel_nr: h.panel_nr,
                panel_k_step: h.panel_k_step,
            }),
        });
    }

    let ops = file.ops().map_err(|e| PlanDiagnostic {
        kind: UnsupportedFormatKind::IncompatibleEnePlan,
        summary: format!("failed to decode op table: {e}"),
        remediation: "verify plan integrity and recompile",
        ene_error: Some(e),
    })?;
    for (idx, op) in ops.iter().enumerate() {
        let code = op.op_code().map_err(|e| PlanDiagnostic {
            kind: UnsupportedFormatKind::IncompatibleEnePlan,
            summary: format!("op[{idx}] uses unsupported opcode {}: {e}", op.opcode),
            remediation: "upgrade the ENE runtime or compile with a supported operator set",
            ene_error: Some(e),
        })?;
        let dtype = DType::from_u8(op.quant_dtype).map_err(|e| PlanDiagnostic {
            kind: UnsupportedFormatKind::IncompatibleEnePlan,
            summary: format!("op[{idx}] ({code:?}) uses unsupported dtype {}", op.quant_dtype),
            remediation: "recompile with F32, I8, U8, I16, or I32 descriptors",
            ene_error: Some(e),
        })?;
        if matches!(
            code,
            OpCode::HybridGemmFused | OpCode::HybridConv2dFused | OpCode::LstmStepFused
        ) && !matches!(dtype, DType::I8 | DType::I16)
        {
            return Err(PlanDiagnostic {
                kind: UnsupportedFormatKind::IncompatibleEnePlan,
                summary: format!(
                    "op[{idx}] ({code:?}) requires I8 or I16 quantized weights, got {dtype:?}"
                ),
                remediation: "recompile the quantized operator with I8 or I16 weights",
                ene_error: None,
            });
        }
    }

    let tensors = file.tensors().map_err(|e| PlanDiagnostic {
        kind: UnsupportedFormatKind::IncompatibleEnePlan,
        summary: format!("failed to decode tensor table: {e}"),
        remediation: "verify plan integrity and recompile",
        ene_error: Some(e),
    })?;
    let ios = file.io_entries().map_err(|e| PlanDiagnostic {
        kind: UnsupportedFormatKind::IncompatibleEnePlan,
        summary: format!("failed to decode IO table: {e}"),
        remediation: "verify plan integrity and recompile",
        ene_error: Some(e),
    })?;
    let mut input_count = 0usize;
    let mut output_count = 0usize;
    for io in &ios {
        if (io.tensor_id as usize) >= tensors.len() {
            return Err(PlanDiagnostic {
                kind: UnsupportedFormatKind::IncompatibleEnePlan,
                summary: format!(
                    "IO entry references tensor_id {} outside tensor table (len {})",
                    io.tensor_id,
                    tensors.len()
                ),
                remediation: "regenerate the ENE1 plan so IO entries match declared tensors",
                ene_error: None,
            });
        }
        if io.direction == 0 {
            input_count += 1;
        } else if io.direction == 1 {
            output_count += 1;
        } else {
            return Err(PlanDiagnostic {
                kind: UnsupportedFormatKind::IncompatibleEnePlan,
                summary: format!("IO entry has invalid direction {}", io.direction),
                remediation: "IO direction must be 0 (input) or 1 (output)",
                ene_error: None,
            });
        }
    }
    if ios.is_empty() {
        for td in &tensors {
            if td.flags & crate::TENSOR_FLAG_INPUT != 0 {
                input_count += 1;
            }
            if td.flags & crate::TENSOR_FLAG_OUTPUT != 0 {
                output_count += 1;
            }
        }
    }

    Ok(PlanCompatibility {
        version_major: h.version_major,
        version_minor: h.version_minor,
        arch_target: h.arch_target,
        panel_nr: h.panel_nr,
        panel_k_step: h.panel_k_step,
        has_primed_state: (h.flags & FLAG_HAS_PRIMED_STATE) != 0,
        has_crc32: (h.flags & FLAG_HAS_CRC32) != 0,
        is_dnnrt_qmat: (h.flags & FLAG_DNNRT_QMAT_LAYOUT) != 0,
        has_metadata_json: file.section(SectionKind::MetadataJson).is_some(),
        input_count,
        output_count,
        op_count: h.op_count,
        tensor_count: h.tensor_count,
        state_slot_count: h.state_slot_count,
        peak_arena_bytes: h.peak_arena_bytes,
        state_bank_bytes: h.state_bank_bytes,
        max_batch_m: h.max_batch_m,
        step_ms_x10: h.step_ms_x10,
    })
}

/// Validates raw plan bytes or returns an explicit structured diagnostic identifying common
/// uncompiled/unsupported model formats (ONNX, TFLite, Kaldi/NeMoDNN, PFST, gzip, JSON).
pub fn diagnose_plan_bytes(bytes: &[u8]) -> Result<PlanCompatibility, PlanDiagnostic> {
    if bytes.len() < 4 {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::TruncatedOrEmpty,
            summary: format!("input is too short ({} bytes) to be a valid ENE1 plan", bytes.len()),
            remediation: "supply a complete compiled .ene plan",
            ene_error: Some(EneError::Truncated {
                expected: crate::HEADER_SIZE,
                actual: bytes.len(),
            }),
        });
    }

    if bytes[0..4] == ENE_MAGIC {
        let file = EneFile::parse(bytes).map_err(|e| {
            let kind = match e {
                EneError::UnsupportedVersion { .. } => UnsupportedFormatKind::UnsupportedEneVersion,
                EneError::Truncated { .. } => UnsupportedFormatKind::TruncatedOrEmpty,
                _ => UnsupportedFormatKind::IncompatibleEnePlan,
            };
            PlanDiagnostic {
                kind,
                summary: format!("invalid or incompatible ENE1 plan: {e}"),
                remediation: "verify checksums and recompile the plan",
                ene_error: Some(e),
            }
        })?;
        return validate_plan_compatibility(&file);
    }

    // Sniff known non-ENE1 formats to provide actionable diagnostics instead of raw magic errors.
    if bytes[0] == 0x1F && bytes[1] == 0x8B {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::GzipCompressedModel,
            summary: "input is gzip-compressed (e.g. .mlp.gz / .dnn.gz), not an ENE1 plan".into(),
            remediation: "compile supported graphs offline to .ene",
            ene_error: None,
        });
    }
    if bytes.len() >= 8 && (&bytes[4..8] == b"TFL3" || &bytes[4..8] == b"TFL2") {
        let tag = core::str::from_utf8(&bytes[4..8]).unwrap_or("TFL?");
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::TfliteFlatBuffer,
            summary: format!(
                "input is a TFLite FlatBuffer ({tag}, e.g. microWakeWord), not an ENE1 plan"
            ),
            remediation: "use a dedicated TFLite runtime/importer with its own operating points; never apply Pryon spotter profiles to TFLite",
            ene_error: None,
        });
    }
    if bytes[0] == 0x00 && bytes[1] == b'B' {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::KaldiOrNeMoDnn,
            summary: "input is a Kaldi binary stream/network (\\0B header), not an ENE1 plan".into(),
            remediation: "legacy Kaldi/vector-space models require a separate acoustic+PFST decoder (deferred; not direct word posteriors)",
            ene_error: None,
        });
    }
    if bytes[0..4] == [0xD6, 0xFD, 0x02, 0x7E]
        || &bytes[0..4] == b"PFST"
        || &bytes[0..4] == b"std-"
    {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::FiniteStateGraph,
            summary: "input is an OpenFst/Pryon PFST finite-state search graph, not an ENE1 plan"
                .into(),
            remediation: "PFST graphs belong to the deferred vector-space/HMM decoder family",
            ene_error: None,
        });
    }

    let trimmed = bytes
        .iter()
        .position(|&b| !b.is_ascii_whitespace())
        .map_or(&[][..], |idx| &bytes[idx..]);
    if trimmed.starts_with(b"{") {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::JsonConfigOrManifest,
            summary: "input is a JSON config/manifest rather than a compiled ENE1 binary plan"
                .into(),
            remediation: "compile the referenced neural model and manifest into a .ene plan",
            ene_error: None,
        });
    }
    if trimmed.starts_with(b"<Nnet")
        || trimmed.starts_with(b"<Pryon")
        || trimmed.starts_with(b"<AffineTransform")
        || trimmed.starts_with(b"<Splice")
    {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::KaldiOrNeMoDnn,
            summary: "input is a text Kaldi/NeMoDNN acoustic network, not an ENE1 plan".into(),
            remediation: "supply a compiled ENE1 plan; legacy Kaldi wake graphs require the deferred vector-space decoder",
            ene_error: None,
        });
    }

    // Heuristic ONNX protobuf check: field 1 varint (0x08) for ir_version + ASCII marker in head.
    let probe_len = bytes.len().min(4096);
    let head = &bytes[..probe_len];
    if bytes[0] == 0x08
        && (contains_subslice(head, b"ai.onnx")
            || contains_subslice(head, b"onnx")
            || contains_subslice(head, b"pytorch")
            || contains_subslice(head, b"tf2onnx")
            || contains_subslice(head, b"Conv")
            || contains_subslice(head, b"MatMul"))
    {
        return Err(PlanDiagnostic {
            kind: UnsupportedFormatKind::RawOnnxModel,
            summary: "input appears to be a raw ONNX protobuf model, not a compiled ENE1 plan"
                .into(),
            remediation: "compile offline to a versioned .ene plan",
            ene_error: None,
        });
    }

    Err(PlanDiagnostic {
        kind: UnsupportedFormatKind::UnknownBinary,
        summary: format!(
            "unrecognized binary header [{:02x} {:02x} {:02x} {:02x}] (expected ENE1 magic [45 4e 45 31])",
            bytes[0], bytes[1], bytes[2], bytes[3]
        ),
        remediation: "supply a valid ENE1 v1.0 plan",
        ene_error: Some(EneError::InvalidMagic([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])),
    })
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}
