//! Zero-dependency CLI for inspecting, validating, running, benchmarking, and streaming
//! `ENE1` v1.0 models through the unified [`UniversalStreamSession`] engine.

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;
use std::time::Instant;

use ene_format::{
    diagnose_plan_bytes, EneFile, OpCode, ARCH_AARCH64_SDOT, ARCH_ARMV7_NEON_A53, ARCH_GENERIC,
    ARCH_X86_64_AVX2, ARCH_X86_64_VNNI, FLAG_DNNRT_QMAT_LAYOUT, FLAG_HAS_CRC32,
    FLAG_HAS_PRIMED_STATE, FLAG_LITTLE_ENDIAN,
};
use ene_frontend::{SharedAudioFrontEnd, AED_NUM_BINS, FRAME_LEN, FRAME_SHIFT, ODYSSEY_NUM_BINS};
use ene_kernels::EneBackend;
use ene_runtime::{
    build_synthetic_aed_plan, build_synthetic_odyssey_plans, build_synthetic_single_plan,
    AedCmnSilenceGuard, AedEmissionMode, AedPipeline, BundleProfile, DetectionEvent, EneSession,
    JsonValue, OdysseyPipeline, PlaybackPolicyConfig, PlaybackReferenceStatus, ServiceContext,
    SpotterClientState, StopEligibilityMode, StreamRole, SuppressionMode, SyntheticSingleSpec,
    UniversalStreamConfig, UniversalStreamSession, AED_NUM_CLASSES, PAIRED_RENDER_BLOCK_SAMPLES,
};

fn make_backend() -> ene_kernels::DefaultBackend {
    ene_kernels::default_backend_instance()
}

fn arch_name(code: u16) -> &'static str {
    match code {
        ARCH_GENERIC => "generic",
        ARCH_ARMV7_NEON_A53 => "armv7-neon-a53",
        ARCH_AARCH64_SDOT => "aarch64-sdot",
        ARCH_X86_64_AVX2 => "x86_64-avx2",
        ARCH_X86_64_VNNI => "x86_64-vnni",
        _ => "unknown",
    }
}

fn format_flags(flags: u32) -> String {
    let mut parts = Vec::new();
    if flags & FLAG_HAS_PRIMED_STATE != 0 {
        parts.push("PRIMED_STATE");
    }
    if flags & FLAG_LITTLE_ENDIAN != 0 {
        parts.push("LE");
    }
    if flags & FLAG_HAS_CRC32 != 0 {
        parts.push("CRC32");
    }
    if flags & FLAG_DNNRT_QMAT_LAYOUT != 0 {
        parts.push("DNNRT_QMAT");
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join("|")
    }
}

fn print_usage() {
    eprintln!(
        "Usage:
  ene-cli inspect <model.ene> [--require-stop]
  ene-cli run <model.ene> --input-bin <path> --output-bin <path> --steps <N>
  ene-cli bench <model.ene> --iters <N> [--warmup <W>] [--batch <B>] [--verify-batch]
  ene-cli pipeline --encoder <e.ene> --msww <m.ene> [--dvad <d.ene>] [--sid <s.ene>] [--aed <a.ene>] --pcm-i16 <raw.pcm>
  ene-cli split-score --encoder <e.ene> --head <h.ene> --input <path.wav|path.pcm> [--format auto|wav|pcm16] [--json]
  ene-cli stream (--model <m.ene> | --encoder <e.ene> --head <h.ene> | --synthetic | --synthetic-odyssey) \\
                 [--word <COMPUTER>] [--require-stop] [--standalone-stop] [--alarm] [--media] \\
                 [--input <path.wav|path.pcm|->] [--format auto|wav|pcm16] [--synthetic-tone-ms <MS>] \\
                 [--playback-model <p.ene> [--playback-head <ph.ene>]] [--playback-input <path.wav|path.pcm>] \\
                 [--playback-window-ms <MS>] [--suppression-mode strict|fork-safety] \\
                 [--aed <aed.ene> [--enable-aed]] [--aed-classes <c1,c2>] [--aed-cooldown-ms <MS>] \\
                 [--aed-emission-mode immediate|interval-end] [--aed-cmn-silence-guard] \\
                 [--ambient-input <path.wav|path.pcm>] [--aed-shared-mic-tap] [--json]"
    );
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("inspect requires <model.ene> [--require-stop]".to_string());
    }
    let path = &args[0];
    let require_stop = args[1..].iter().any(|a| a == "--require-stop");
    let bytes = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;

    let compat = diagnose_plan_bytes(&bytes)
        .map_err(|diag| format!("unsupported/incompatible model {path}: {diag}"))?;
    let ene = EneFile::parse(&bytes).map_err(|e| format!("invalid ENE1 file {path}: {e}"))?;
    let h = ene.header();

    println!("file: {path}");
    println!("magic: ENE1 v{}.{}", h.version_major, h.version_minor);
    println!("compatibility: ok (i8_packed={} i16_packed={})", compat.is_i8_packed(), compat.is_i16_packed());
    println!("arch_target: {} ({})", arch_name(h.arch_target), h.arch_target);
    println!("flags: 0x{:08x} ({})", h.flags, format_flags(h.flags));
    println!("panel_geometry: NR={} K_STEP={}", h.panel_nr, h.panel_k_step);
    println!("total_file_bytes: {}", h.total_file_bytes);
    println!("sections: {}", h.section_count);
    println!("ops: {}", h.op_count);
    println!("tensors: {}", h.tensor_count);
    println!("state_slots: {}", h.state_slot_count);
    println!("peak_arena_bytes: {}", h.peak_arena_bytes);
    println!("state_bank_bytes: {}", h.state_bank_bytes);
    println!("max_batch_m: {}", h.max_batch_m);
    println!("step_ms: {:.1}", h.step_ms_x10 as f32 / 10.0);

    let ios = ene.io_entries().map_err(|e| format!("io_entries error: {e}"))?;
    println!("io_entries ({}):", ios.len());
    for io in &ios {
        let dir = if io.direction == 0 { "in" } else { "out" };
        let r = (io.rank as usize).min(4);
        println!(
            "  [{dir}] tensor_id={} rank={} dims={:?}",
            io.tensor_id,
            io.rank,
            &io.dims[..r]
        );
    }

    let ops = ene.ops().map_err(|e| format!("ops error: {e}"))?;
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for op in &ops {
        let name = op
            .op_code()
            .map(|c: OpCode| format!("{c:?}"))
            .unwrap_or_else(|_| format!("Unknown({})", op.opcode));
        *counts.entry(name).or_insert(0) += 1;
    }
    println!("op_histogram: {counts:?}");

    if let Some(meta_str) = ene.metadata_json() {
        if let Ok(meta) = JsonValue::parse(meta_str) {
            if let Some(id) = meta.get("model_id").and_then(JsonValue::as_str) {
                println!("metadata.model_id: {id}");
            }
            if let Some(q) = meta.get("quant_scheme").and_then(JsonValue::as_str) {
                println!("metadata.quant_scheme: {q}");
            }
            if let Some(src) = meta.get("source_filename").and_then(JsonValue::as_str) {
                println!("metadata.source_filename: {src}");
            }
            if let Some(sb) = meta
                .get("spotter_bundle")
                .and_then(|s| s.get("spotters"))
                .and_then(JsonValue::as_object)
            {
                let names: Vec<&str> = sb.keys().map(String::as_str).collect();
                println!("metadata.spotters: {:?}", names);
            }
            if let Some(classes) = meta.get("aed_classes").and_then(JsonValue::as_array) {
                println!("metadata.aed_classes: {} classes", classes.len());
            }
        } else {
            println!("metadata_json_bytes: {}", meta_str.len());
        }
    }

    // Explicitly validate spotter_bundle & native Stop capability.
    if let Ok(sess) = EneSession::from_bytes(&bytes, make_backend()) {
        match BundleProfile::from_session(&sess) {
            Ok(prof) => {
                let stop_cfg = prof.stop_id().is_some();
                println!(
                    "spotter_bundle: valid schema=v{} role={} digest={} cadence={}Hz/{}ms spotters={} stop_configured={}",
                    prof.schema_version,
                    prof.role.as_str(),
                    prof.bundle_sha256,
                    prof.sample_rate,
                    prof.hop_ms,
                    prof.spotters.len(),
                    stop_cfg
                );
                for sp in &prof.spotters {
                    println!(
                        "  spotter[{}] name={} is_stop={} accept={:.4} notify={:?} lock_hops={} classifier={:?}",
                        sp.id.0,
                        sp.name,
                        sp.is_stop,
                        sp.thresholds.accept,
                        sp.thresholds.notify,
                        sp.lock_period_hops,
                        sp.classifier
                    );
                }
                if require_stop && !stop_cfg {
                    return Err(format!(
                        "{path}: --require-stop requested but spotter_bundle declares no native Stop"
                    ));
                }
            }
            Err(e) => {
                println!("spotter_bundle: absent/invalid ({e})");
                if require_stop {
                    return Err(format!(
                        "{path}: --require-stop failed capability check (repack with embed_spotter_configs=True): {e}"
                    ));
                }
            }
        }
    } else if require_stop {
        return Err(format!("{path}: failed to stage EneSession for --require-stop"));
    }

    Ok(())
}

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == flag {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_f32_le_file(path: &str) -> Result<Vec<f32>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    if raw.len() % 4 != 0 {
        return Err(format!("{path} size {} is not a multiple of 4 bytes", raw.len()));
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_f32_le_file(path: &str, data: &[f32]) -> Result<(), String> {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, raw).map_err(|e| format!("failed to write {path}: {e}"))
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("run requires <model.ene>".to_string());
    }
    let model_path = &args[0];
    let input_bin = parse_flag_value(&args[1..], "--input-bin")
        .ok_or_else(|| "run requires --input-bin <path>".to_string())?;
    let output_bin = parse_flag_value(&args[1..], "--output-bin")
        .ok_or_else(|| "run requires --output-bin <path>".to_string())?;
    let steps: usize = parse_flag_value(&args[1..], "--steps")
        .ok_or_else(|| "run requires --steps <N>".to_string())?
        .parse()
        .map_err(|_| "invalid --steps integer".to_string())?;

    let ene_bytes = fs::read(model_path).map_err(|e| format!("failed to read {model_path}: {e}"))?;
    let mut session = EneSession::new(ene_bytes, make_backend())
        .map_err(|e| format!("failed to create EneSession: {e}"))?;

    if session.input_count() != 1 {
        return Err(format!(
            "run expects single-input model, got {} inputs",
            session.input_count()
        ));
    }
    let in_len = session.input_len(0);
    let out_lens: Vec<usize> = (0..session.output_count())
        .map(|i| session.output_len(i))
        .collect();
    let total_out_per_step: usize = out_lens.iter().sum();

    let all_in = read_f32_le_file(&input_bin)?;
    let expected_in = steps
        .checked_mul(in_len)
        .ok_or_else(|| "input size overflow".to_string())?;
    if all_in.len() != expected_in {
        return Err(format!(
            "input length mismatch: got {} f32s, expected {steps} * {in_len} = {expected_in}",
            all_in.len()
        ));
    }

    let mut all_out = Vec::with_capacity(steps * total_out_per_step);
    let t0 = Instant::now();
    for s in 0..steps {
        let inp = &all_in[s * in_len..(s + 1) * in_len];
        session
            .step(&[inp])
            .map_err(|e| format!("step {s} failed: {e}"))?;
        for oi in 0..session.output_count() {
            all_out.extend_from_slice(session.output(oi));
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    write_f32_le_file(&output_bin, &all_out)?;

    let per_step = if steps > 0 {
        elapsed_ms / steps as f64
    } else {
        0.0
    };
    println!(
        "backend={} steps={} in_elems={} out_lens={:?} total_ms={:.3} ms_per_step={:.3}",
        session.backend_name(),
        steps,
        in_len,
        out_lens,
        elapsed_ms,
        per_step
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("bench requires <model.ene>".to_string());
    }
    let model_path = &args[0];
    let iters: usize = parse_flag_value(&args[1..], "--iters")
        .ok_or_else(|| "bench requires --iters <N>".to_string())?
        .parse()
        .map_err(|_| "invalid --iters integer".to_string())?;
    let warmup: usize = parse_flag_value(&args[1..], "--warmup")
        .map(|s| s.parse().map_err(|_| "invalid --warmup integer".to_string()))
        .transpose()?
        .unwrap_or(2);
    let batch: usize = parse_flag_value(&args[1..], "--batch")
        .map(|s| s.parse().map_err(|_| "invalid --batch integer".to_string()))
        .transpose()?
        .unwrap_or(1);
    if batch == 0 {
        return Err("--batch must be >= 1".to_string());
    }
    let verify_batch = args[1..].iter().any(|a| a == "--verify-batch");

    let ene_bytes = fs::read(model_path).map_err(|e| format!("failed to read {model_path}: {e}"))?;
    let mut session = EneSession::from_bytes(&ene_bytes, make_backend())
        .map_err(|e| format!("failed to create EneSession: {e}"))?;

    let in_len = session.input_len(0);
    let out_len = session.output_len(0);
    if batch == 1 && !verify_batch {
        let synth_in: Vec<f32> = (0..in_len)
            .map(|i| 10.0 + 2.0 * (i as f32 * 0.13).sin())
            .collect();

        for _ in 0..warmup {
            session
                .step(&[&synth_in])
                .map_err(|e| format!("warmup failed: {e}"))?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            session
                .step(&[&synth_in])
                .map_err(|e| format!("bench step failed: {e}"))?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_step = if iters > 0 {
            elapsed_ms / iters as f64
        } else {
            0.0
        };
        println!(
            "backend={} model={} iters={} warmup={} ms_per_step={:.3} arena_bytes={} state_bytes={}",
            session.backend_name(),
            model_path,
            iters,
            warmup,
            ms_per_step,
            session.arena_bytes(),
            session.state_bank_bytes()
        );
        return Ok(());
    }

    let synth_in: Vec<f32> = (0..batch * in_len)
        .map(|i| 10.0 + 2.0 * (i as f32 * 0.13).sin())
        .collect();
    let mut out_buf = vec![0.0_f32; batch * out_len];

    if verify_batch {
        let mut seq_sess = EneSession::from_bytes(&ene_bytes, make_backend())
            .map_err(|e| format!("failed to create verify EneSession: {e}"))?;
        let mut seq_out = vec![0.0_f32; batch * out_len];
        for t in 0..batch {
            seq_sess
                .step(&[&synth_in[t * in_len..(t + 1) * in_len]])
                .map_err(|e| format!("verify seq step {t} failed: {e}"))?;
            seq_out[t * out_len..(t + 1) * out_len].copy_from_slice(seq_sess.output(0));
        }
        session.reset_state();
        session
            .step_batch_branch_major(&synth_in, batch, &mut out_buf)
            .map_err(|e| format!("verify batch failed: {e}"))?;
        let mut max_abs_diff = 0.0_f32;
        let mut bit_diffs = 0usize;
        for (a, b) in out_buf.iter().zip(seq_out.iter()) {
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
            if a.to_bits() != b.to_bits() {
                bit_diffs += 1;
            }
        }
        println!(
            "verify_batch batch={} branch_major={} max_abs_diff={:.3e} bit_diffs={}",
            batch,
            session.is_branch_major(),
            max_abs_diff,
            bit_diffs
        );
        if bit_diffs != 0 {
            return Err(format!(
                "batch parity failed: max_abs_diff={max_abs_diff:.3e} bit_diffs={bit_diffs}"
            ));
        }
    }

    for _ in 0..warmup {
        session
            .step_batch_branch_major(&synth_in, batch, &mut out_buf)
            .map_err(|e| format!("batch warmup failed: {e}"))?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        session
            .step_batch_branch_major(&synth_in, batch, &mut out_buf)
            .map_err(|e| format!("batch bench failed: {e}"))?;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ms_per_batch = if iters > 0 {
        elapsed_ms / iters as f64
    } else {
        0.0
    };
    let ms_per_frame = ms_per_batch / batch as f64;
    println!(
        "backend={} model={} iters={} warmup={} batch={} branch_major={} ms_per_batch={:.3} ms_per_step={:.3} arena_bytes={} state_bytes={}",
        session.backend_name(),
        model_path,
        iters,
        warmup,
        batch,
        session.is_branch_major(),
        ms_per_batch,
        ms_per_frame,
        session.arena_bytes(),
        session.state_bank_bytes()
    );
    Ok(())
}

fn decode_pcm_i16_le(raw: &[u8], label: &str) -> Result<Vec<i16>, String> {
    if raw.len() % 2 != 0 {
        return Err(format!("{label} size {} is not a multiple of 2 bytes", raw.len()));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn read_pcm_i16_le(path: &str) -> Result<Vec<i16>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    decode_pcm_i16_le(&raw, path)
}

/// Strictly parses a RIFF/WAVE PCM16 mono 16 kHz audio file into `Vec<i16>`.
fn parse_wav_pcm16_mono_16k(bytes: &[u8], label: &str) -> Result<Vec<i16>, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{label}: missing RIFF/WAVE header"));
    }
    let mut off = 12usize;
    let mut fmt_ok = false;
    let mut pcm_data: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let size = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        off += 8;
        let end = off
            .checked_add(size)
            .ok_or_else(|| format!("{label}: chunk size overflow"))?;
        if end > bytes.len() {
            return Err(format!(
                "{label}: truncated chunk {:?} (expected {size} bytes, {} remain)",
                core::str::from_utf8(id).unwrap_or("????"),
                bytes.len() - off
            ));
        }
        let payload = &bytes[off..end];
        if id == b"fmt " {
            if payload.len() < 16 {
                return Err(format!("{label}: fmt chunk shorter than 16 bytes"));
            }
            let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            if audio_format != 1 {
                return Err(format!(
                    "{label}: unsupported WAV format {audio_format} (expected 1 = PCM)"
                ));
            }
            if channels != 1 {
                return Err(format!(
                    "{label}: unsupported WAV channels {channels} (expected 1 = mono)"
                ));
            }
            if sample_rate != 16_000 {
                return Err(format!(
                    "{label}: unsupported WAV sample rate {sample_rate} Hz (expected 16000 Hz)"
                ));
            }
            if bits_per_sample != 16 {
                return Err(format!(
                    "{label}: unsupported WAV bit depth {bits_per_sample} (expected 16-bit)"
                ));
            }
            fmt_ok = true;
        } else if id == b"data" {
            pcm_data = Some(payload);
        }
        // Chunks are word-aligned (2-byte padded if odd length).
        off = end.saturating_add(size & 1);
    }

    if !fmt_ok {
        return Err(format!("{label}: missing fmt chunk"));
    }
    let data = pcm_data.ok_or_else(|| format!("{label}: missing data chunk"))?;
    decode_pcm_i16_le(data, label)
}

fn load_audio_file_auto(path: &str, format: &str) -> Result<Vec<i16>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    match format {
        "wav" => parse_wav_pcm16_mono_16k(&raw, path),
        "pcm16" => decode_pcm_i16_le(&raw, path),
        "auto" => {
            if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
                parse_wav_pcm16_mono_16k(&raw, path)
            } else {
                decode_pcm_i16_le(&raw, path)
            }
        }
        other => Err(format!(
            "unsupported --format '{other}' (expected auto|wav|pcm16)"
        )),
    }
}

fn format_event_json<B: EneBackend>(session: &UniversalStreamSession<B>, ev: &DetectionEvent) -> String {
    let label = session.event_label(ev);
    let age_str = match ev.playback_age_ms {
        Some(ms) => ms.to_string(),
        None => "null".to_string(),
    };
    format!(
        "{{\"type\":\"event\",\"kind\":\"{}\",\"label\":\"{}\",\"epoch\":{},\"reply_generation\":{},\"hop\":{},\"sample\":{},\"timestamp_ms\":{},\"score\":{:.6},\"raw_score\":{:.6},\"threshold\":{:.6},\"rejection\":\"{:?}\",\"playback_ref_status\":\"{}\",\"playback_age_ms\":{}}}",
        ev.kind.as_str(),
        label,
        ev.epoch,
        ev.reply_generation,
        ev.decision_hop,
        ev.decision_sample,
        ev.timestamp_ms,
        ev.score,
        ev.raw_score,
        ev.threshold,
        ev.rejection,
        ev.reference_status.as_str(),
        age_str
    )
}

#[derive(Default, Debug)]
struct StreamRunStats {
    total_samples: u64,
    mic_steps: u64,
    playback_hits: usize,
    events: Vec<DetectionEvent>,
    peak_wake: f32,
    peak_stop: f32,
}

fn run_stream_reader<B: EneBackend, R: Read>(
    session: &mut UniversalStreamSession<B>,
    mut reader: R,
    playback_pcm: Option<&[i16]>,
    ambient_pcm: Option<&[i16]>,
    emit_jsonl: bool,
) -> Result<StreamRunStats, String> {
    let mut stats = StreamRunStats::default();
    let mut raw_buf = [0u8; PAIRED_RENDER_BLOCK_SAMPLES * 2];
    let mut pcm_block = [0i16; PAIRED_RENDER_BLOCK_SAMPLES];
    let mut pb_pos = 0usize;
    let mut amb_pos = 0usize;

    if playback_pcm.is_some() {
        let _ = session.start_reply();
    }

    loop {
        let mut filled = 0usize;
        while filled < raw_buf.len() {
            let n = reader
                .read(&mut raw_buf[filled..])
                .map_err(|e| format!("stream read failed: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        let samples_in_block = filled / 2;
        if samples_in_block == 0 {
            break;
        }
        for i in 0..samples_in_block {
            pcm_block[i] = i16::from_le_bytes([raw_buf[2 * i], raw_buf[2 * i + 1]]);
        }
        let now_ms = stats.total_samples / 16;

        if let Some(pb) = playback_pcm {
            if pb_pos < pb.len() {
                let take = samples_in_block.min(pb.len() - pb_pos);
                let mut pb_evs = Vec::new();
                let hits = session
                    .feed_playback_ref(&pb[pb_pos..pb_pos + take], now_ms, |ev| pb_evs.push(ev))
                    .map_err(|e| format!("playback_ref step failed: {e}"))?;
                stats.playback_hits += hits;
                for ev in pb_evs {
                    if emit_jsonl {
                        println!("{}", format_event_json(session, &ev));
                    }
                    stats.events.push(ev);
                }
                pb_pos += take;
            }
        }

        let mut step_evs = Vec::new();
        session
            .feed_mic_pcm_each(
                &pcm_block[..samples_in_block],
                now_ms,
                |st| {
                    stats.mic_steps += 1;
                    if st.decision.wake.score > stats.peak_wake {
                        stats.peak_wake = st.decision.wake.score;
                    }
                    if st.decision.stop.score > stats.peak_stop {
                        stats.peak_stop = st.decision.stop.score;
                    }
                },
                |ev| step_evs.push(ev),
            )
            .map_err(|e| format!("mic stream step failed: {e}"))?;
        for ev in step_evs {
            if emit_jsonl {
                println!("{}", format_event_json(session, &ev));
            }
            stats.events.push(ev);
        }

        if let Some(amb) = ambient_pcm {
            if amb_pos < amb.len() {
                let take = samples_in_block.min(amb.len() - amb_pos);
                let mut amb_evs = Vec::new();
                session
                    .feed_ambient_pcm_each(
                        &amb[amb_pos..amb_pos + take],
                        now_ms,
                        |_| {},
                        |ev| amb_evs.push(ev),
                    )
                    .map_err(|e| format!("ambient AED step failed: {e}"))?;
                for ev in amb_evs {
                    if emit_jsonl {
                        println!("{}", format_event_json(session, &ev));
                    }
                    stats.events.push(ev);
                }
                amb_pos += take;
            }
        }

        stats.total_samples = stats.total_samples.saturating_add(samples_in_block as u64);
    }

    Ok(stats)
}

fn cmd_stream(args: &[String]) -> Result<(), String> {
    let model_path = parse_flag_value(args, "--model");
    let enc_path = parse_flag_value(args, "--encoder");
    let mut head_paths: Vec<String> = Vec::new();
    let mut hi = 0;
    while hi + 1 < args.len() {
        if args[hi] == "--head" {
            head_paths.push(args[hi + 1].clone());
            hi += 2;
        } else {
            hi += 1;
        }
    }
    let synthetic_single = has_flag(args, "--synthetic");
    let synthetic_odyssey = has_flag(args, "--synthetic-odyssey");
    let word = parse_flag_value(args, "--word").unwrap_or_else(|| "COMPUTER".to_string());
    let require_stop = has_flag(args, "--require-stop");
    let standalone_stop = has_flag(args, "--standalone-stop");
    let alarm = has_flag(args, "--alarm");
    let media = has_flag(args, "--media");
    let input_path = parse_flag_value(args, "--input");
    let format = parse_flag_value(args, "--format").unwrap_or_else(|| "auto".to_string());
    let synth_tone_ms: Option<usize> = parse_flag_value(args, "--synthetic-tone-ms")
        .map(|s| s.parse().map_err(|_| "invalid --synthetic-tone-ms integer".to_string()))
        .transpose()?;
    let pb_model_path = parse_flag_value(args, "--playback-model");
    let pb_head_path = parse_flag_value(args, "--playback-head");
    let pb_input_path = parse_flag_value(args, "--playback-input");
    let pb_window_ms: Option<u64> = parse_flag_value(args, "--playback-window-ms")
        .map(|s| s.parse().map_err(|_| "invalid --playback-window-ms".to_string()))
        .transpose()?;
    let suppression_mode = match parse_flag_value(args, "--suppression-mode")
        .as_deref()
        .unwrap_or("fork-safety")
    {
        "strict" | "strict-show" | "strict_show" => SuppressionMode::StrictShow,
        "fork-safety" | "fork_safety" => SuppressionMode::ForkSafety,
        other => {
            return Err(format!(
                "invalid --suppression-mode '{other}' (expected strict|fork-safety)"
            ))
        }
    };
    let aed_path = parse_flag_value(args, "--aed");
    let enable_aed = has_flag(args, "--enable-aed");
    let aed_classes_raw = parse_flag_value(args, "--aed-classes");
    let aed_cooldown_ms: Option<u32> = parse_flag_value(args, "--aed-cooldown-ms")
        .map(|s| s.parse().map_err(|_| "invalid --aed-cooldown-ms integer".to_string()))
        .transpose()?;
    let aed_emission_mode = match parse_flag_value(args, "--aed-emission-mode")
        .as_deref()
        .unwrap_or("immediate")
    {
        "immediate" => AedEmissionMode::Immediate,
        "interval-end" | "interval_end" => AedEmissionMode::IntervalEnd,
        other => {
            return Err(format!(
                "invalid --aed-emission-mode '{other}' (expected immediate|interval-end)"
            ))
        }
    };
    let aed_cmn_silence_guard = has_flag(args, "--aed-cmn-silence-guard");
    let min_playback_delta_ms: i64 = parse_flag_value(args, "--min-playback-delta-ms")
        .map(|s| {
            s.parse()
                .map_err(|_| "invalid --min-playback-delta-ms integer".to_string())
        })
        .transpose()?
        .unwrap_or(0);
    let retrospective_hold_ms: u32 = parse_flag_value(args, "--retrospective-hold-ms")
        .map(|s| {
            s.parse()
                .map_err(|_| "invalid --retrospective-hold-ms integer".to_string())
        })
        .transpose()?
        .unwrap_or(0);
    let ambient_input_path = parse_flag_value(args, "--ambient-input");
    let aed_shared_mic_tap = has_flag(args, "--aed-shared-mic-tap");
    let stop_disabled = has_flag(args, "--stop-disabled");
    let emit_jsonl = has_flag(args, "--json");

    // Collect repeatable `--override SPOTTER=VALUE` flags.
    let mut overrides: Vec<(String, f32)> = Vec::new();
    let mut ai = 0;
    while ai + 1 < args.len() {
        if args[ai] == "--override" {
            let spec = &args[ai + 1];
            let Some((k, v)) = spec.split_once('=') else {
                return Err(format!(
                    "invalid --override '{spec}' (expected SPOTTER=ACCEPT_FLOAT)"
                ));
            };
            let val: f32 = v
                .parse()
                .map_err(|_| format!("invalid float in --override '{spec}'"))?;
            overrides.push((k.to_string(), val));
            ai += 2;
        } else {
            ai += 1;
        }
    }

    let backend = make_backend();
    let backend_name = backend.name();
    let cfg = UniversalStreamConfig {
        playback_policy: PlaybackPolicyConfig {
            window_ms: pb_window_ms,
            word_window_overrides: Vec::new(),
            mode: suppression_mode,
            suppressed_wake_ttl_hops: 175,
            min_playback_delta_ms,
            retrospective_hold_ms,
        },
        playback_reference_status: PlaybackReferenceStatus::Unavailable,
        aed_enabled: enable_aed,
        aed_apply_cmn: true,
        aed_use_shared_mic_tap: aed_shared_mic_tap,
        aed_batch_size: 6,
    };

    let mut session = if synthetic_odyssey {
        let mut logits = [-6.0_f32; 15];
        logits[7] = 3.0; // COMPUTER
        let (enc_b, head_b) = build_synthetic_odyssey_plans(StreamRole::Input, &logits);
        UniversalStreamSession::from_odyssey_bytes(
            &enc_b,
            &head_b,
            backend.clone(),
            &word,
            require_stop,
            cfg,
        )
        .map_err(|e| format!("synthetic odyssey init failed: {e}"))?
    } else if synthetic_single {
        let mut spec = SyntheticSingleSpec::default();
        spec.wake_label = word.to_ascii_uppercase();
        spec.class_logits = [-4.0, 4.0, -4.0];
        let plan_b = build_synthetic_single_plan(&spec);
        UniversalStreamSession::from_single_bytes(
            &plan_b,
            backend.clone(),
            &word,
            require_stop,
            cfg,
        )
        .map_err(|e| format!("synthetic single init failed: {e}"))?
    } else if let Some(ref mp) = model_path {
        let bytes = fs::read(mp).map_err(|e| format!("read {mp}: {e}"))?;
        let _ = diagnose_plan_bytes(&bytes)
            .map_err(|d| format!("incompatible model {mp}: {d}"))?;
        UniversalStreamSession::from_single_bytes(&bytes, backend.clone(), &word, require_stop, cfg)
            .map_err(|e| format!("load {mp}: {e}"))?
    } else if let Some(ref ep) = enc_path {
        if head_paths.is_empty() {
            return Err("stream with --encoder requires at least one --head <h.ene>".to_string());
        }
        let eb = fs::read(ep).map_err(|e| format!("read {ep}: {e}"))?;
        let _ = diagnose_plan_bytes(&eb).map_err(|d| format!("incompatible encoder {ep}: {d}"))?;
        let mut head_bufs: Vec<Vec<u8>> = Vec::with_capacity(head_paths.len());
        for hp in &head_paths {
            let hb = fs::read(hp).map_err(|e| format!("read {hp}: {e}"))?;
            let _ = diagnose_plan_bytes(&hb).map_err(|d| format!("incompatible head {hp}: {d}"))?;
            head_bufs.push(hb);
        }
        let head_slices: Vec<&[u8]> = head_bufs.iter().map(Vec::as_slice).collect();
        UniversalStreamSession::from_odyssey_multi_head_bytes(
            &eb,
            &head_slices,
            backend.clone(),
            &word,
            require_stop,
            cfg,
        )
        .map_err(|e| format!("load shared-encoder stream failed: {e}"))?
    } else {
        return Err(
            "stream requires --model <m.ene>, --encoder <e.ene> --head <h.ene>, --synthetic, or --synthetic-odyssey"
                .to_string(),
        );
    };

    if stop_disabled {
        if require_stop {
            return Err("--stop-disabled cannot be combined with --require-stop".to_string());
        }
        session
            .set_stop_enabled(false)
            .map_err(|e| format!("disable stop failed: {e}"))?;
    }
    for (label, accept) in &overrides {
        session
            .set_spotter_threshold_override(label, *accept, None)
            .map_err(|e| format!("threshold override {label}={accept} failed: {e}"))?;
    }

    if let Some(ref pmp) = pb_model_path {
        let pb_bytes = fs::read(pmp).map_err(|e| format!("read {pmp}: {e}"))?;
        let _ = diagnose_plan_bytes(&pb_bytes)
            .map_err(|d| format!("incompatible playback model {pmp}: {d}"))?;
        if let Some(ref php) = pb_head_path {
            let ph_bytes = fs::read(php).map_err(|e| format!("read {php}: {e}"))?;
            session
                .attach_playback_odyssey_bytes(&pb_bytes, &ph_bytes, backend.clone(), &word)
                .map_err(|e| format!("attach playback odyssey: {e}"))?;
        } else {
            session
                .attach_playback_single_bytes(&pb_bytes, backend.clone(), &word)
                .map_err(|e| format!("attach playback single: {e}"))?;
        }
    }

    if let Some(ref ap) = aed_path {
        let ab = fs::read(ap).map_err(|e| format!("read {ap}: {e}"))?;
        let _ = diagnose_plan_bytes(&ab).map_err(|d| format!("incompatible AED {ap}: {d}"))?;
        session
            .attach_aed_bytes(&ab, backend.clone(), 6)
            .map_err(|e| format!("attach AED: {e}"))?;
    } else if enable_aed && (synthetic_single || synthetic_odyssey) {
        let mut aed_logits = [-5.0_f32; AED_NUM_CLASSES];
        aed_logits[2] = 5.0;
        let ab = build_synthetic_aed_plan(&aed_logits);
        session
            .attach_aed_bytes(&ab, backend.clone(), 6)
            .map_err(|e| format!("attach synthetic AED: {e}"))?;
    }
    if let Some(ref cls_csv) = aed_classes_raw {
        let names: Vec<&str> = cls_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        session
            .set_aed_enabled_class_names(&names)
            .map_err(|e| format!("--aed-classes failed: {e}"))?;
    }
    if let Some(cd_ms) = aed_cooldown_ms {
        session
            .set_aed_all_class_cooldowns_ms(cd_ms)
            .map_err(|e| format!("--aed-cooldown-ms failed: {e}"))?;
    }
    if aed_emission_mode != AedEmissionMode::Immediate {
        session
            .set_aed_emission_mode(aed_emission_mode)
            .map_err(|e| format!("--aed-emission-mode failed: {e}"))?;
    }
    if aed_cmn_silence_guard {
        session
            .set_aed_cmn_silence_guard(Some(AedCmnSilenceGuard::digital_silence_default()))
            .map_err(|e| format!("--aed-cmn-silence-guard failed: {e}"))?;
    }
    session.set_aed_enabled(enable_aed);

    session.set_client_state(SpotterClientState {
        alarm_active: alarm,
        audio_player_active: media,
        audio_playback: media,
    });
    session.set_stop_eligibility(if standalone_stop {
        StopEligibilityMode::Standalone { active: true }
    } else {
        StopEligibilityMode::StrictReference
    });
    session.set_service_context(if alarm {
        ServiceContext::Alert
    } else if standalone_stop {
        ServiceContext::Reply
    } else if media {
        ServiceContext::Media
    } else {
        ServiceContext::WakeFollowing
    });

    let playback_pcm = match pb_input_path {
        Some(ref p) => Some(load_audio_file_auto(p, "auto")?),
        None => None,
    };
    let ambient_pcm = match ambient_input_path {
        Some(ref p) => Some(load_audio_file_auto(p, "auto")?),
        None => None,
    };

    let t0 = Instant::now();
    let stats = if let Some(ms) = synth_tone_ms {
        let samples = ms * 16;
        let mut bytes = Vec::with_capacity(samples * 2);
        for i in 0..samples {
            let s = (((i as f32) * 0.08).sin() * 3500.0) as i16;
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        run_stream_reader(
            &mut session,
            io::Cursor::new(bytes),
            playback_pcm.as_deref(),
            ambient_pcm.as_deref(),
            emit_jsonl,
        )?
    } else {
        let inp = input_path.as_deref().unwrap_or("-");
        if inp == "-" {
            if format == "wav" {
                let mut all = Vec::new();
                io::stdin()
                    .read_to_end(&mut all)
                    .map_err(|e| format!("stdin read failed: {e}"))?;
                let pcm = parse_wav_pcm16_mono_16k(&all, "stdin")?;
                let mut raw = Vec::with_capacity(pcm.len() * 2);
                for s in pcm {
                    raw.extend_from_slice(&s.to_le_bytes());
                }
                run_stream_reader(
                    &mut session,
                    io::Cursor::new(raw),
                    playback_pcm.as_deref(),
                    ambient_pcm.as_deref(),
                    emit_jsonl,
                )?
            } else {
                // True incremental stdin PCM16 streaming (320-sample blocks).
                let stdin = io::stdin();
                let handle = stdin.lock();
                run_stream_reader(
                    &mut session,
                    handle,
                    playback_pcm.as_deref(),
                    ambient_pcm.as_deref(),
                    emit_jsonl,
                )?
            }
        } else {
            let pcm = load_audio_file_auto(inp, &format)?;
            let mut raw = Vec::with_capacity(pcm.len() * 2);
            for s in pcm {
                raw.extend_from_slice(&s.to_le_bytes());
            }
            run_stream_reader(
                &mut session,
                io::Cursor::new(raw),
                playback_pcm.as_deref(),
                ambient_pcm.as_deref(),
                emit_jsonl,
            )?
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tel = session.reply_telemetry();
    let margin_json = if tel.best_stop_subthreshold_margin.is_finite() {
        format!("{:.6}", tel.best_stop_subthreshold_margin)
    } else {
        "null".to_string()
    };

    if emit_jsonl {
        println!(
            "{{\"type\":\"summary\",\"backend\":\"{}\",\"word\":\"{}\",\"step_hops\":{},\"stop_configured\":{},\"stop_enabled\":{},\"aed_enabled\":{},\"playback_ref_status\":\"{}\",\"render_decoder_attached\":{},\"render_veto_active\":{},\"samples\":{},\"mic_steps\":{},\"playback_hits\":{},\"events\":{},\"peak_wake\":{:.6},\"peak_stop\":{:.6},\"stop_accepted\":{},\"stop_vetoed_window\":{},\"stop_vetoed_cascade\":{},\"stop_subthreshold\":{},\"peak_stop_accepted\":{:.6},\"peak_stop_vetoed\":{:.6},\"peak_stop_subthreshold\":{:.6},\"best_stop_subthreshold_margin\":{},\"final_state\":\"{:?}\",\"elapsed_ms\":{:.3}}}",
            backend_name,
            session.selected_wake_name(),
            session.mic_step_hops(),
            session.stop_configured(),
            session.is_stop_enabled(),
            session.is_aed_enabled(),
            session.playback_ref_status().as_str(),
            session.has_active_playback_ref(),
            session.is_render_veto_active(),
            stats.total_samples,
            stats.mic_steps,
            stats.playback_hits,
            stats.events.len(),
            stats.peak_wake,
            stats.peak_stop,
            tel.stop_accepted,
            tel.stop_vetoed_window,
            tel.stop_vetoed_cascade,
            tel.stop_subthreshold,
            tel.peak_stop_accepted,
            tel.peak_stop_vetoed,
            tel.peak_stop_subthreshold,
            margin_json,
            session.machine_state(),
            elapsed_ms
        );
    } else {
        println!(
            "backend={backend_name} word={} step_hops={} stop_configured={} stop_enabled={} aed_enabled={} pb_ref={} render_attached={} render_veto_active={} samples={} steps={} events={} peak_wake={:.4} peak_stop={:.4} stop_acc={} stop_veto_win={} stop_veto_casc={} stop_sub={} peak_stop_sub={:.4} best_stop_margin={} final_state={:?} elapsed_ms={elapsed_ms:.3}",
            session.selected_wake_name(),
            session.mic_step_hops(),
            session.stop_configured(),
            session.is_stop_enabled(),
            session.is_aed_enabled(),
            session.playback_ref_status().as_str(),
            session.has_active_playback_ref(),
            session.is_render_veto_active(),
            stats.total_samples,
            stats.mic_steps,
            stats.events.len(),
            stats.peak_wake,
            stats.peak_stop,
            tel.stop_accepted,
            tel.stop_vetoed_window,
            tel.stop_vetoed_cascade,
            tel.stop_subthreshold,
            tel.peak_stop_subthreshold,
            margin_json,
            session.machine_state()
        );
        for ev in &stats.events {
            println!(
                "  event kind={} label={} hop={} t_ms={} score={:.4} thr={:.4} rej={:?}",
                ev.kind.as_str(),
                session.event_label(ev),
                ev.decision_hop,
                ev.timestamp_ms,
                ev.score,
                ev.threshold,
                ev.rejection
            );
        }
    }
    Ok(())
}

fn cmd_pipeline(args: &[String]) -> Result<(), String> {
    let enc_path = parse_flag_value(args, "--encoder")
        .ok_or_else(|| "pipeline requires --encoder <e.ene>".to_string())?;
    let msww_path = parse_flag_value(args, "--msww")
        .ok_or_else(|| "pipeline requires --msww <m.ene>".to_string())?;
    let dvad_path = parse_flag_value(args, "--dvad");
    let sid_path = parse_flag_value(args, "--sid");
    let aed_path = parse_flag_value(args, "--aed");
    let pcm_path = parse_flag_value(args, "--pcm-i16")
        .ok_or_else(|| "pipeline requires --pcm-i16 <raw.pcm>".to_string())?;

    let backend = make_backend();
    let backend_name = backend.name();
    let load_session = |path: &str| -> Result<EneSession<_>, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        EneSession::from_bytes(&bytes, backend.clone())
            .map_err(|e| format!("load {path}: {e}"))
    };
    let enc_sess = load_session(&enc_path)?;
    let msww_sess = load_session(&msww_path)?;
    let dvad_sess = match dvad_path {
        Some(ref p) => Some(load_session(p)?),
        None => None,
    };
    let sid_sess = match sid_path {
        Some(ref p) => Some(load_session(p)?),
        None => None,
    };

    let mut odyssey = OdysseyPipeline::from_sessions(enc_sess, msww_sess, dvad_sess, sid_sess)
        .map_err(|e| format!("OdysseyPipeline init failed: {e}"))?;

    let mut aed = match aed_path {
        Some(p) => {
            let b = fs::read(&p).map_err(|e| format!("read {p}: {e}"))?;
            Some(
                AedPipeline::from_bytes(&b, make_backend(), 6)
                    .map_err(|e| format!("AedPipeline: {e}"))?,
            )
        }
        None => None,
    };

    let pcm = read_pcm_i16_le(&pcm_path)?;
    let t0 = Instant::now();
    let mut aed_peaks = [0.0_f32; AED_NUM_CLASSES];
    let mut aed_batches = 0usize;
    let mut aed_detections = Vec::new();

    let steps = odyssey
        .push_pcm_i16_with_aed_pcm(&pcm, |pcm_hop, lfbe20| {
            if let Some(ref mut aed_pipe) = aed {
                aed_pipe.push_pcm_i16_frame_energy(pcm_hop);
                if let Some(res) = aed_pipe.push_lfbe20(lfbe20, true)? {
                    aed_batches += 1;
                    for c in 0..AED_NUM_CLASSES {
                        if res.max_probs[c] > aed_peaks[c] {
                            aed_peaks[c] = res.max_probs[c];
                        }
                    }
                    for (name, score) in res.detections {
                        aed_detections.push((res.frame_index, name, score));
                    }
                }
            }
            Ok(())
        })
        .map_err(|e| format!("pipeline failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut peak_spotter = std::collections::BTreeMap::<String, f32>::new();
    let mut kws_detections = Vec::new();
    let mut kws_alignments = Vec::new();
    let mut dvad_peak = 0.0_f32;
    let mut dvad_in_span_steps = 0usize;
    for st in &steps {
        if let Some(dv) = st.dvad_state {
            if dv.speech_prob > dvad_peak {
                dvad_peak = dv.speech_prob;
            }
            if dv.in_span {
                dvad_in_span_steps += 1;
            }
        }
        for sp in &st.spotter_scores {
            let entry = peak_spotter.entry(sp.name.clone()).or_insert(0.0);
            if sp.smoothed_score > *entry {
                *entry = sp.smoothed_score;
            }
            if sp.accepted {
                kws_detections.push((st.step_index, sp.name.clone(), sp.smoothed_score));
                if let Some(al) = sp.alignment {
                    kws_alignments.push((
                        sp.name.clone(),
                        al.start_frame,
                        al.end_frame,
                        al.start_sample,
                        al.end_sample,
                        al.status,
                    ));
                }
            }
        }
    }

    println!(
        "backend={backend_name} pcm_samples={} odyssey_steps={} elapsed_ms={elapsed_ms:.3} final_state={:?}",
        pcm.len(),
        steps.len(),
        odyssey.machine_state()
    );
    println!("odyssey_peak_scores: {peak_spotter:?}");
    println!("odyssey_detections: {kws_detections:?}");
    if !kws_alignments.is_empty() {
        println!("odyssey_alignments: {kws_alignments:?}");
    }
    if odyssey.dvad_tracker().is_some() {
        let spans = odyssey.dvad_tracker().map_or(0, |t| t.history().len());
        println!(
            "dvad_peak_prob={dvad_peak:.4} dvad_in_span_steps={dvad_in_span_steps} dvad_completed_spans={spans}"
        );
    }
    if let Some(matcher) = odyssey.sid_matcher() {
        println!(
            "sid_ring_len={} sid_profiles={}",
            matcher.ring_len(),
            matcher.profiles().len()
        );
    }
    if let Some(ref aed_pipe) = aed {
        let named_peaks: Vec<(&str, f32)> = aed_pipe
            .classes()
            .iter()
            .map(|c| (c.name.as_str(), aed_peaks[c.index]))
            .collect();
        println!(
            "aed_batches={aed_batches} aed_branch_major={} aed_peaks={named_peaks:?}",
            aed_pipe.is_branch_major()
        );
        println!("aed_detections: {aed_detections:?}");
    }
    Ok(())
}

fn format_split_score_json(
    backend_name: &str,
    step_hops: usize,
    emb_dim: usize,
    has_spotter_bundle: bool,
    samples: usize,
    steps: u64,
    peak_outputs: &[Vec<f32>],
    peak_hops: &[Vec<u64>],
    elapsed_ms: f64,
) -> String {
    let mut outs_json = String::from("[");
    for oi in 0..peak_outputs.len() {
        if oi > 0 {
            outs_json.push(',');
        }
        let vals: Vec<String> = peak_outputs[oi]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    format!("{v:.6}")
                } else {
                    "null".to_string()
                }
            })
            .collect();
        let hops: Vec<String> = peak_hops[oi].iter().map(|h| h.to_string()).collect();
        outs_json.push_str(&format!(
            "{{\"output_index\":{},\"dim\":{},\"peak_values\":[{}],\"peak_hops\":[{}]}}",
            oi,
            peak_outputs[oi].len(),
            vals.join(","),
            hops.join(",")
        ));
    }
    outs_json.push(']');
    format!(
        "{{\"type\":\"split_score\",\"backend\":\"{}\",\"step_hops\":{},\"emb_dim\":{},\"has_spotter_bundle\":{},\"samples\":{},\"steps\":{},\"outputs\":{},\"elapsed_ms\":{:.3}}}",
        backend_name, step_hops, emb_dim, has_spotter_bundle, samples, steps, outs_json, elapsed_ms
    )
}

/// Executes a two-stage `(encoder -> embedding -> split head)` chain directly over 16 kHz
/// mono WAV/PCM audio and reports raw per-output peak posteriors (never inventing wake/Stop
/// thresholds when the split head has no embedded `spotter_bundle`).
fn cmd_split_score(args: &[String]) -> Result<(), String> {
    let enc_path = parse_flag_value(args, "--encoder")
        .ok_or_else(|| "split-score requires --encoder <e.ene>".to_string())?;
    let head_path = parse_flag_value(args, "--head")
        .ok_or_else(|| "split-score requires --head <h.ene>".to_string())?;
    let input_path = parse_flag_value(args, "--input")
        .ok_or_else(|| "split-score requires --input <path.wav|path.pcm>".to_string())?;
    let format = parse_flag_value(args, "--format").unwrap_or_else(|| "auto".to_string());
    let emit_json = has_flag(args, "--json");

    let enc_bytes = fs::read(&enc_path).map_err(|e| format!("read {enc_path}: {e}"))?;
    let head_bytes = fs::read(&head_path).map_err(|e| format!("read {head_path}: {e}"))?;
    let _ = diagnose_plan_bytes(&enc_bytes).map_err(|d| format!("incompatible encoder: {d}"))?;
    let _ = diagnose_plan_bytes(&head_bytes).map_err(|d| format!("incompatible head: {d}"))?;

    let backend = make_backend();
    let backend_name = backend.name();
    let mut enc = EneSession::from_bytes(&enc_bytes, backend.clone())
        .map_err(|e| format!("encoder load failed: {e}"))?;
    let mut head = EneSession::from_bytes(&head_bytes, backend)
        .map_err(|e| format!("head load failed: {e}"))?;

    if enc.input_count() < 1 || enc.output_count() < 1 {
        return Err("encoder plan must declare at least 1 input and 1 output".to_string());
    }
    if head.input_count() < 1 || head.output_count() < 1 {
        return Err("head plan must declare at least 1 input and 1 output".to_string());
    }

    let enc_in_len = enc.input_len(0);
    if enc_in_len == 0 || enc_in_len % ODYSSEY_NUM_BINS != 0 {
        return Err(format!(
            "encoder input len {enc_in_len} must be a positive multiple of {ODYSSEY_NUM_BINS}"
        ));
    }
    let step_hops = enc_in_len / ODYSSEY_NUM_BINS;
    let emb_dim = enc.output_len(0);
    if head.input_len(0) != emb_dim {
        return Err(format!(
            "head input dim {} does not match encoder embedding dim {}",
            head.input_len(0),
            emb_dim
        ));
    }
    let has_spotter_bundle = BundleProfile::from_session(&head).is_ok();

    let pcm = load_audio_file_auto(&input_path, &format)?;
    let mut frontend = SharedAudioFrontEnd::new();
    let mut out_64 = [0.0_f32; ODYSSEY_NUM_BINS];
    let mut out_20 = [0.0_f32; AED_NUM_BINS];
    let mut lfbe_batch = vec![0.0_f32; enc_in_len];
    let mut emb_buf = vec![0.0_f32; emb_dim];
    let out_count = head.output_count();
    let mut peak_outputs: Vec<Vec<f32>> = (0..out_count)
        .map(|i| vec![f32::NEG_INFINITY; head.output_len(i)])
        .collect();
    let mut peak_hops: Vec<Vec<u64>> = (0..out_count)
        .map(|i| vec![0u64; head.output_len(i)])
        .collect();

    let t0 = Instant::now();
    let mut filled = 0usize;
    let mut total_hops = 0u64;
    let mut steps = 0u64;
    let mut pos = 0usize;
    while pos + FRAME_LEN <= pcm.len() {
        frontend.process_frame_i16(&pcm[pos..pos + FRAME_LEN], &mut out_64, &mut out_20);
        lfbe_batch[filled * ODYSSEY_NUM_BINS..(filled + 1) * ODYSSEY_NUM_BINS]
            .copy_from_slice(&out_64);
        filled += 1;
        total_hops += 1;
        pos += FRAME_SHIFT;
        if filled < step_hops {
            continue;
        }
        filled = 0;
        enc.step(&[&lfbe_batch])
            .map_err(|e| format!("encoder step failed: {e}"))?;
        emb_buf.copy_from_slice(enc.output(0));
        head.step(&[&emb_buf])
            .map_err(|e| format!("head step failed: {e}"))?;
        steps += 1;
        for oi in 0..out_count {
            let out_s = head.output(oi);
            for (ci, &v) in out_s.iter().enumerate() {
                if v > peak_outputs[oi][ci] {
                    peak_outputs[oi][ci] = v;
                    peak_hops[oi][ci] = total_hops;
                }
            }
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if emit_json {
        println!(
            "{}",
            format_split_score_json(
                backend_name,
                step_hops,
                emb_dim,
                has_spotter_bundle,
                pcm.len(),
                steps,
                &peak_outputs,
                &peak_hops,
                elapsed_ms,
            )
        );
    } else {
        println!(
            "split-score backend={backend_name} step_hops={step_hops} emb_dim={emb_dim} has_spotter_bundle={has_spotter_bundle} samples={} steps={steps} elapsed_ms={elapsed_ms:.3}",
            pcm.len()
        );
        for oi in 0..out_count {
            println!(
                "  out[{oi}] dim={} peaks={:?} peak_hops={:?}",
                peak_outputs[oi].len(),
                peak_outputs[oi],
                peak_hops[oi]
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print_usage();
        return ExitCode::FAILURE;
    };
    let rest = &args[1..];
    let res = match cmd.as_str() {
        "inspect" => cmd_inspect(rest),
        "run" => cmd_run(rest),
        "bench" => cmd_bench(rest),
        "pipeline" => cmd_pipeline(rest),
        "split-score" => cmd_split_score(rest),
        "stream" => cmd_stream(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ene_runtime::DetectionEventKind;

    fn make_wav(sample_rate: u32, channels: u16, bits: u16, pcm: &[i16]) -> Vec<u8> {
        let data_bytes = (pcm.len() * 2) as u32;
        let byte_rate = sample_rate * channels as u32 * (bits as u32 / 8);
        let block_align = channels * (bits / 8);
        let riff_size = 4 + (8 + 16) + (8 + 4) + (8 + data_bytes);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        // Include an extra JUNK chunk to verify chunk skipping.
        out.extend_from_slice(b"JUNK");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in pcm {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_parser_accepts_16k_mono_pcm16_and_rejects_mismatches() {
        let samples = vec![0i16, 1234, -5678, 32767, -32768];
        let good = make_wav(16_000, 1, 16, &samples);
        assert_eq!(parse_wav_pcm16_mono_16k(&good, "good.wav").unwrap(), samples);

        let stereo = make_wav(16_000, 2, 16, &samples);
        assert!(parse_wav_pcm16_mono_16k(&stereo, "stereo.wav").is_err());

        let sr48k = make_wav(48_000, 1, 16, &samples);
        assert!(parse_wav_pcm16_mono_16k(&sr48k, "48k.wav").is_err());

        let bad_magic = b"NOTAWAVFILE12345";
        assert!(parse_wav_pcm16_mono_16k(bad_magic, "bad").is_err());
    }

    #[test]
    fn stream_reader_runs_synthetic_session_over_pcm_stream() {
        let mut spec = SyntheticSingleSpec::default();
        spec.class_logits = [-5.0, 5.0, -5.0];
        let plan = build_synthetic_single_plan(&spec);
        let mut sess = UniversalStreamSession::from_single_bytes(
            &plan,
            make_backend(),
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();

        let mut raw = Vec::with_capacity(3_200 * 2);
        for i in 0..3_200 {
            let s = (((i as f32) * 0.08).sin() * 3000.0) as i16;
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let stats = run_stream_reader(&mut sess, io::Cursor::new(raw), None, None, false).unwrap();
        assert_eq!(stats.total_samples, 3_200);
        assert!(stats.mic_steps > 0);
        assert!(stats
            .events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeAccepted));
    }

    #[test]
    fn inspect_validates_capability_and_diagnoses_unsupported_formats() {
        let dir = std::env::temp_dir().join(format!("ene_cli_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let with_stop = dir.join("with_stop.ene");
        fs::write(
            &with_stop,
            build_synthetic_single_plan(&SyntheticSingleSpec::default()),
        )
        .unwrap();

        let mut wake_only_spec = SyntheticSingleSpec::default();
        wake_only_spec.include_stop = false;
        let wake_only = dir.join("wake_only.ene");
        fs::write(&wake_only, build_synthetic_single_plan(&wake_only_spec)).unwrap();

        let bad_tflite = dir.join("mww.tflite");
        fs::write(&bad_tflite, b"\x1c\x00\x00\x00TFL3\x00\x00\x00\x00").unwrap();

        assert!(cmd_inspect(&[
            with_stop.to_str().unwrap().to_string(),
            "--require-stop".to_string()
        ])
        .is_ok());
        assert!(cmd_inspect(&[
            wake_only.to_str().unwrap().to_string(),
            "--require-stop".to_string()
        ])
        .is_err());
        let err = cmd_inspect(&[bad_tflite.to_str().unwrap().to_string()]).unwrap_err();
        assert!(err.contains("TFLite"), "expected TFLite diagnostic, got: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_score_zero_step_short_clip_and_zero_io_guard() {
        // 1. Directly assert strict RFC 8259 JSON serialization for 0-step (-inf) peaks.
        let json_str = format_split_score_json(
            "scalar-ref",
            8,
            100,
            false,
            320,
            0,
            &[vec![f32::NEG_INFINITY, f32::NEG_INFINITY], vec![f32::NAN]],
            &[vec![0, 0], vec![0]],
            0.0,
        );
        assert!(!json_str.contains("-inf") && !json_str.contains("NaN"));
        assert!(json_str.contains("\"peak_values\":[null,null]"));
        let parsed = JsonValue::parse(&json_str).expect("must be valid RFC 8259 JSON");
        assert_eq!(parsed.get("steps").and_then(JsonValue::as_f64), Some(0.0));

        let dir = std::env::temp_dir().join(format!("ene_cli_split_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (enc_b, head_b) = build_synthetic_odyssey_plans(StreamRole::Input, &[-5.0_f32; 15]);
        let enc_p = dir.join("enc.ene");
        let head_p = dir.join("head.ene");
        let short_pcm = dir.join("short.pcm");
        fs::write(&enc_p, &enc_b).unwrap();
        fs::write(&head_p, &head_b).unwrap();
        // 320 samples (20 ms < 1 8-hop Odyssey step) -> steps == 0!
        fs::write(&short_pcm, vec![0u8; 320 * 2]).unwrap();

        assert!(cmd_split_score(&[
            "--encoder".into(),
            enc_p.to_str().unwrap().into(),
            "--head".into(),
            head_p.to_str().unwrap().into(),
            "--input".into(),
            short_pcm.to_str().unwrap().into(),
            "--format".into(),
            "pcm16".into(),
            "--json".into(),
        ])
        .is_ok());

        // Build a valid ENE1 plan with 0 IO entries -> must return Err (never panic!).
        let zero_io_p = dir.join("zero_io.ene");
        let mut b = ene_format::EneBuilder::new();
        b.metadata_json = Some("{\"format\":\"ENE1\",\"model_id\":\"zero_io\"}".to_string());
        fs::write(&zero_io_p, b.build().expect("build zero_io")).unwrap();
        let err = cmd_split_score(&[
            "--encoder".into(),
            zero_io_p.to_str().unwrap().into(),
            "--head".into(),
            head_p.to_str().unwrap().into(),
            "--input".into(),
            short_pcm.to_str().unwrap().into(),
            "--format".into(),
            "pcm16".into(),
        ])
        .unwrap_err();
        assert!(
            err.contains("at least 1 input and 1 output"),
            "unexpected zero-IO error: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
