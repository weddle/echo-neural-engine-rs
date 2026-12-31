//! Stable C ABI (v1.0/v1.1) for Echo Neural Engine streaming inference.
//!
//! Provides v1.0 compatibility entry points (64-byte [`EchoEneResult`], `ECHO_ENE_FLAG_*` bits `0..=11`,
//! `ECHO_ENE_CTX_*`, `ene_open`, `ene_open_word`, `ene_feed_dual`, `ene_feed`,
//! `ene_set_context`, `ene_reset`, `ene_stop_configured`, `ene_close`, `ene_show_open`,
//! `ene_show_close`, `ene_show_filter`) while adding cleanly versioned v1.1 data-driven
//! entry points (`ene_abi_version`, `ene_open_plan`, `ene_show_open_plan`, `ene_set_muted`,
//! `ene_notify_discontinuity`, `ene_start_reply`, `ene_end_reply`, `ene_feed_playback_ref`,
//! `ene_set_aed_enabled`, `ene_feed_ambient`, `ene_validate_plan_file`).
//!

use std::ffi::CStr;
use std::fs;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use ene_format::{model_paths, read_model};
use ene_runtime::{
    AedFrameSummary, BundleProfile, EneSession, KeywordAlignment, PairedRenderFilter,
    PlaybackPolicyConfig, PlaybackReferenceStatus, ServiceContext, SpotterClientState,
    SpotterEngine, StopEligibilityMode, SuppressionMode, UniversalStepOutput,
    UniversalStreamConfig, UniversalStreamSession, WakeMachineState, AED_NUM_CLASSES,
    PAIRED_RENDER_BLOCK_SAMPLES,
};

type Backend = ene_kernels::DefaultBackend;

#[inline]
fn make_backend() -> Backend {
    ene_kernels::default_backend_instance()
}

pub const ECHO_ENE_ABI_VERSION_MAJOR: u32 = 1;
pub const ECHO_ENE_ABI_VERSION_MINOR: u32 = 1;
pub const ECHO_ENE_ABI_VERSION: u32 =
    (ECHO_ENE_ABI_VERSION_MAJOR << 16) | ECHO_ENE_ABI_VERSION_MINOR;

pub const ECHO_ENE_FLAG_STEP: u32 = 1 << 0;
pub const ECHO_ENE_FLAG_ERROR: u32 = 1 << 1;
pub const ECHO_ENE_FLAG_WAKE_ACCEPTED: u32 = 1 << 2;
pub const ECHO_ENE_FLAG_WAKE_NOTIFIED: u32 = 1 << 3;
pub const ECHO_ENE_FLAG_STOP_CONFIGURED: u32 = 1 << 4;
pub const ECHO_ENE_FLAG_STOP_ACCEPTED: u32 = 1 << 5;
pub const ECHO_ENE_FLAG_STOP_NOTIFIED: u32 = 1 << 6;
pub const ECHO_ENE_FLAG_AWAKE: u32 = 1 << 7;
pub const ECHO_ENE_FLAG_EXPIRED: u32 = 1 << 8;
pub const ECHO_ENE_FLAG_WAKE_VETO: u32 = 1 << 9;
pub const ECHO_ENE_FLAG_STOP_VETO: u32 = 1 << 10;
pub const ECHO_ENE_FLAG_RENDER_HIT: u32 = 1 << 11;
pub const ECHO_ENE_FLAG_MUTED: u32 = 1 << 12;

pub const ECHO_ENE_CTX_ALARM_ACTIVE: u32 = 1 << 0;
pub const ECHO_ENE_CTX_AUDIO_PLAYER: u32 = 1 << 1;
pub const ECHO_ENE_CTX_AUDIO_PLAYBACK: u32 = 1 << 2;
pub const ECHO_ENE_CTX_STANDALONE_STOP: u32 = 1 << 3;

pub const ECHO_ENE_SUPPRESS_STRICT_SHOW: u8 = 0;
pub const ECHO_ENE_SUPPRESS_FORK_SAFETY: u8 = 1;

const MAX_MODEL_FILE_BYTES: u64 = 16 << 20;

/// Fixed-layout, caller-owned dual wake + Stop decision block (exact 64 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EchoEneResult {
    pub flags: u32,
    pub wake_spotter_id: u32,
    pub stop_spotter_id: u32,
    pub wake_rejection: u8,
    pub stop_rejection: u8,
    pub reserved: [u8; 2],
    pub decision_hop: u64,
    pub decision_sample: u64,
    pub wake_raw_score: f32,
    pub wake_score: f32,
    pub wake_threshold: f32,
    pub wake_lag_samples: i32,
    pub stop_raw_score: f32,
    pub stop_score: f32,
    pub stop_threshold: f32,
    pub stop_lag_samples: i32,
}

/// Data-driven v1.1 plan specification (zero board names).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EchoEnePlanSpec {
    pub struct_size: u32,
    pub reserved0: u32,
    pub primary_model_path: *const c_char,
    pub head_model_path: *const c_char,
    pub playback_model_path: *const c_char,
    pub playback_head_path: *const c_char,
    pub aed_model_path: *const c_char,
    pub wake_word: *const c_char,
    pub require_stop: u8,
    pub aed_enabled: u8,
    pub suppression_mode: u8,
    pub playback_ref_status: u8,
    pub aed_batch_size: u32,
    pub playback_window_ms: u64,
}

impl Default for EchoEnePlanSpec {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            reserved0: 0,
            primary_model_path: ptr::null(),
            head_model_path: ptr::null(),
            playback_model_path: ptr::null(),
            playback_head_path: ptr::null(),
            aed_model_path: ptr::null(),
            wake_word: ptr::null(),
            require_stop: 0,
            aed_enabled: 0,
            suppression_mode: ECHO_ENE_SUPPRESS_FORK_SAFETY,
            playback_ref_status: PlaybackReferenceStatus::Unavailable as u8,
            aed_batch_size: 6,
            playback_window_ms: 0,
        }
    }
}

/// Fixed-layout, caller-owned 12-class AED batch summary.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EchoEneAedResult {
    pub frame_index: u64,
    pub detected_mask: u32,
    pub near_miss_mask: u32,
    pub max_energy_level: i16,
    pub interval_reset: u8,
    pub reserved: u8,
    pub probs: [f32; AED_NUM_CLASSES],
    pub max_probs: [f32; AED_NUM_CLASSES],
}

impl From<AedFrameSummary> for EchoEneAedResult {
    fn from(s: AedFrameSummary) -> Self {
        Self {
            frame_index: s.frame_index,
            detected_mask: s.detected_mask,
            near_miss_mask: s.near_miss_mask,
            max_energy_level: s.max_energy_level,
            interval_reset: u8::from(s.interval_reset),
            reserved: 0,
            probs: s.probs,
            max_probs: s.max_probs,
        }
    }
}

/// Opaque C handle owning a [`UniversalStreamSession`].
pub struct EchoEne {
    session: UniversalStreamSession<Backend>,
    samples: u64,
    context_flags: u32,
}

/// Opaque C handle owning an independent paired-render [`PairedRenderFilter`].
pub struct EchoShowReference {
    filter: PairedRenderFilter<Backend>,
}

fn read_bounded_file(path: &Path) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if meta.len() > MAX_MODEL_FILE_BYTES {
        return Err(format!(
            "{} exceeds maximum model size ({} > {MAX_MODEL_FILE_BYTES} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let bytes = read_model(path)?;
    if bytes.len() as u64 > MAX_MODEL_FILE_BYTES {
        return Err(format!(
            "{} with profile exceeds {MAX_MODEL_FILE_BYTES} bytes",
            path.display()
        ));
    }
    Ok(bytes)
}

unsafe fn opt_cstr<'a>(p: *const c_char) -> Result<Option<&'a str>, ()> {
    if p.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(p).to_str().map(Some).map_err(|_| ())
}

fn write_c_diag(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

fn lag_for(al: Option<KeywordAlignment>, total_samples: u64) -> i32 {
    let Some(a) = al else {
        return -1;
    };
    if a.status == 1 || a.start_sample >= a.end_sample || a.end_sample > total_samples {
        return -1;
    }
    if total_samples.saturating_sub(a.start_sample) > 32_000 {
        return -1;
    }
    (total_samples - a.end_sample) as i32
}

/// Converts a [`UniversalStepOutput`] into the 64-byte [`EchoEneResult`] wire layout.
pub fn step_output_to_cabi(out: &UniversalStepOutput, total_samples: u64) -> Option<EchoEneResult> {
    let d = out.decision;
    if !d.wake.score.is_finite() || !d.stop.score.is_finite() {
        return None;
    }
    let mut flags = ECHO_ENE_FLAG_STEP;
    if d.wake.accepted {
        flags |= ECHO_ENE_FLAG_WAKE_ACCEPTED;
    }
    if d.wake.notified {
        flags |= ECHO_ENE_FLAG_WAKE_NOTIFIED;
    }
    if d.stop.spotter_id.is_some() {
        flags |= ECHO_ENE_FLAG_STOP_CONFIGURED;
    }
    if d.stop.accepted {
        flags |= ECHO_ENE_FLAG_STOP_ACCEPTED;
    }
    if d.stop.notified {
        flags |= ECHO_ENE_FLAG_STOP_NOTIFIED;
    }
    if d.state_after == WakeMachineState::Awake {
        flags |= ECHO_ENE_FLAG_AWAKE;
    }
    if d.expired_at_hop.is_some() {
        flags |= ECHO_ENE_FLAG_EXPIRED;
    }
    if out.wake_suppression.veto_full {
        flags |= ECHO_ENE_FLAG_WAKE_VETO;
    }
    if out.stop_suppression.veto_full {
        flags |= ECHO_ENE_FLAG_STOP_VETO;
    }
    if out.muted {
        flags |= ECHO_ENE_FLAG_MUTED;
    }
    Some(EchoEneResult {
        flags,
        wake_spotter_id: d.wake.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
        stop_spotter_id: d.stop.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
        wake_rejection: d.wake.rejection as u8,
        stop_rejection: d.stop.rejection as u8,
        reserved: [0; 2],
        decision_hop: d.decision_hop,
        decision_sample: d.decision_sample,
        wake_raw_score: d.wake.raw_score,
        wake_score: d.wake.score,
        wake_threshold: d.wake.accept_threshold,
        wake_lag_samples: lag_for(d.wake.alignment, total_samples),
        stop_raw_score: d.stop.raw_score,
        stop_score: d.stop.score,
        stop_threshold: d.stop.accept_threshold,
        stop_lag_samples: lag_for(d.stop.alignment, total_samples),
    })
}

fn load_engine_from_dir(
    dir: &Path,
    single_stage_layout: bool,
    word: &str,
    require_stop: bool,
) -> Result<SpotterEngine<Backend>, String> {
    let backend = make_backend();
    let (encoder, model) = model_paths(dir, !single_stage_layout)?;
    let bytes = read_bounded_file(&model)?;
    if let Some(path) = encoder {
        let enc_bytes = read_bounded_file(&path)?;
        SpotterEngine::from_odyssey_bytes(&enc_bytes, &bytes, backend, word, require_stop)
    } else {
        SpotterEngine::from_single_bytes(&bytes, backend, word, require_stop)
    }
    .map_err(|e| e.to_string())
}

impl EchoEne {
    fn apply_context(&mut self, context_flags: u32) {
        self.context_flags = context_flags;
        let alarm = (context_flags & ECHO_ENE_CTX_ALARM_ACTIVE) != 0;
        let player = (context_flags & ECHO_ENE_CTX_AUDIO_PLAYER) != 0;
        let playback = (context_flags & ECHO_ENE_CTX_AUDIO_PLAYBACK) != 0;
        let standalone = (context_flags & ECHO_ENE_CTX_STANDALONE_STOP) != 0;

        self.session.set_client_state(SpotterClientState {
            alarm_active: alarm,
            audio_player_active: player,
            audio_playback: playback,
        });
        self.session.set_stop_eligibility(if standalone {
            StopEligibilityMode::Standalone { active: true }
        } else {
            StopEligibilityMode::StrictReference
        });
        let ctx = if alarm {
            ServiceContext::Alert
        } else if standalone {
            ServiceContext::Reply
        } else if player || playback {
            ServiceContext::Media
        } else {
            ServiceContext::WakeFollowing
        };
        self.session.set_service_context(ctx);
    }

    fn reset(&mut self) {
        self.samples = 0;
        self.session.reset();
    }

    fn feed_dual(
        &mut self,
        block: &[i16; PAIRED_RENDER_BLOCK_SAMPLES],
    ) -> Result<Option<EchoEneResult>, ()> {
        if self.session.is_muted() {
            return Ok(None);
        }
        let block_start_samples = self.samples;
        self.samples = self
            .samples
            .saturating_add(PAIRED_RENDER_BLOCK_SAMPLES as u64);
        let now_ms = block_start_samples / 16;
        let mut last: Option<UniversalStepOutput> = None;
        self.session
            .feed_mic_pcm_each(block, now_ms, |st| last = Some(st), |_| {})
            .map_err(|_| ())?;
        let Some(st) = last else {
            return Ok(None);
        };
        step_output_to_cabi(&st, self.samples).map(Some).ok_or(())
    }
}

#[no_mangle]
pub extern "C" fn ene_abi_version() -> u32 {
    ECHO_ENE_ABI_VERSION
}

/// Returns a static NUL-terminated C string naming the active compiled ENE kernel backend
/// (`"armv7-neon-a53"`, `"aarch64-neon"`, or `"scalar-ref"`).
#[no_mangle]
pub extern "C" fn ene_backend_name() -> *const c_char {
    ene_kernels::active_backend_name_cstr().as_ptr()
}

/// Imports an ONNX or AED MLP model and checks optional native Stop capability.
/// Returns `0` on success, non-zero on failure, writing a UTF-8 diagnostic to `diag_buf`.
#[no_mangle]
pub unsafe extern "C" fn ene_validate_plan_file(
    path: *const c_char,
    require_stop: bool,
    diag_buf: *mut c_char,
    diag_buf_len: usize,
) -> i32 {
    let Ok(Some(path_str)) = opt_cstr(path) else {
        write_c_diag(diag_buf, diag_buf_len, "null or non-UTF-8 path");
        return -1;
    };
    let bytes = match read_bounded_file(Path::new(path_str)) {
        Ok(b) => b,
        Err(e) => {
            write_c_diag(diag_buf, diag_buf_len, &e);
            return -2;
        }
    };
    let sess = match EneSession::new(bytes, make_backend()) {
        Ok(sess) => sess,
        Err(e) => {
            write_c_diag(diag_buf, diag_buf_len, &e.to_string());
            return -3;
        }
    };
    if require_stop
        || sess
            .metadata()
            .and_then(|m| m.get("spotter_bundle"))
            .is_some()
    {
        match BundleProfile::from_session(&sess) {
            Ok(prof) => {
                if require_stop && prof.stop_id().is_none() {
                    write_c_diag(
                        diag_buf,
                        diag_buf_len,
                        "loaded profile declares no native Stop spotter",
                    );
                    return -5;
                }
            }
            Err(e) => {
                write_c_diag(
                    diag_buf,
                    diag_buf_len,
                    &format!("missing or invalid spotter profile; check pryon.manifest and its referenced configuration files: {e}"),
                );
                return -5;
            }
        }
    }
    let summary = format!(
        "ok: inputs={} outputs={} arena_bytes={} state_bytes={}",
        sess.input_count(),
        sess.output_count(),
        sess.arena_bytes(),
        sess.state_bank_bytes()
    );
    write_c_diag(diag_buf, diag_buf_len, &summary);
    0
}

#[no_mangle]
pub unsafe extern "C" fn ene_open_word(
    directory: *const c_char,
    crown: bool,
    word: *const c_char,
    require_stop: bool,
) -> *mut EchoEne {
    let (Ok(Some(dir_str)), Ok(Some(word_str))) = (opt_cstr(directory), opt_cstr(word)) else {
        return ptr::null_mut();
    };
    let Ok(mic) = load_engine_from_dir(Path::new(dir_str), crown, word_str, require_stop) else {
        return ptr::null_mut();
    };
    let session = UniversalStreamSession::new(mic, UniversalStreamConfig::default());
    Box::into_raw(Box::new(EchoEne {
        session,
        samples: 0,
        context_flags: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn ene_open(directory: *const c_char, crown: bool) -> *mut EchoEne {
    ene_open_word(directory, crown, c"computer".as_ptr(), false)
}

#[no_mangle]
pub unsafe extern "C" fn ene_open_plan(spec: *const EchoEnePlanSpec) -> *mut EchoEne {
    let Some(spec) = spec.as_ref() else {
        return ptr::null_mut();
    };
    if (spec.struct_size as usize) < core::mem::size_of::<EchoEnePlanSpec>() {
        return ptr::null_mut();
    }
    let Ok(Some(primary_path)) = opt_cstr(spec.primary_model_path) else {
        return ptr::null_mut();
    };
    let Ok(head_path) = opt_cstr(spec.head_model_path) else {
        return ptr::null_mut();
    };
    let Ok(pb_path) = opt_cstr(spec.playback_model_path) else {
        return ptr::null_mut();
    };
    let Ok(pb_head_path) = opt_cstr(spec.playback_head_path) else {
        return ptr::null_mut();
    };
    let Ok(aed_path) = opt_cstr(spec.aed_model_path) else {
        return ptr::null_mut();
    };
    let wake_word = match opt_cstr(spec.wake_word) {
        Ok(Some(w)) if !w.is_empty() => w,
        Ok(None) => "COMPUTER",
        _ => return ptr::null_mut(),
    };

    let Ok(primary_bytes) = read_bounded_file(Path::new(primary_path)) else {
        return ptr::null_mut();
    };

    let mode = if spec.suppression_mode == ECHO_ENE_SUPPRESS_STRICT_SHOW {
        SuppressionMode::StrictShow
    } else {
        SuppressionMode::ForkSafety
    };
    let pb_policy = PlaybackPolicyConfig {
        window_ms: (spec.playback_window_ms > 0).then_some(spec.playback_window_ms),
        word_window_overrides: Vec::new(),
        mode,
        suppressed_wake_ttl_hops: 175,
        ..PlaybackPolicyConfig::default()
    };
    let pb_status = PlaybackReferenceStatus::from_u8(spec.playback_ref_status)
        .unwrap_or(PlaybackReferenceStatus::Unavailable);
    let aed_batch = if spec.aed_batch_size == 0 {
        6
    } else {
        spec.aed_batch_size as usize
    };
    let cfg = UniversalStreamConfig {
        playback_policy: pb_policy,
        playback_reference_status: pb_status,
        aed_enabled: spec.aed_enabled != 0,
        aed_apply_cmn: true,
        aed_use_shared_mic_tap: false,
        aed_batch_size: aed_batch,
    };

    let backend = make_backend();
    let mut session = match head_path {
        Some(hp) => {
            let Ok(head_bytes) = read_bounded_file(Path::new(hp)) else {
                return ptr::null_mut();
            };
            let Ok(s) = UniversalStreamSession::from_odyssey_bytes(
                &primary_bytes,
                &head_bytes,
                backend.clone(),
                wake_word,
                spec.require_stop != 0,
                cfg,
            ) else {
                return ptr::null_mut();
            };
            s
        }
        None => {
            let Ok(s) = UniversalStreamSession::from_single_bytes(
                &primary_bytes,
                backend.clone(),
                wake_word,
                spec.require_stop != 0,
                cfg,
            ) else {
                return ptr::null_mut();
            };
            s
        }
    };

    drop(primary_bytes);
    if let Some(p_path) = pb_path {
        let Ok(p_bytes) = read_bounded_file(Path::new(p_path)) else {
            return ptr::null_mut();
        };
        let res = match pb_head_path {
            Some(ph_path) => {
                let Ok(ph_bytes) = read_bounded_file(Path::new(ph_path)) else {
                    return ptr::null_mut();
                };
                session.attach_playback_odyssey_bytes(
                    &p_bytes,
                    &ph_bytes,
                    backend.clone(),
                    wake_word,
                )
            }
            None => session.attach_playback_single_bytes(&p_bytes, backend.clone(), wake_word),
        };
        if res.is_err() {
            return ptr::null_mut();
        }
    }

    if let Some(a_path) = aed_path {
        let Ok(a_bytes) = read_bounded_file(Path::new(a_path)) else {
            return ptr::null_mut();
        };
        if session
            .attach_aed_bytes(&a_bytes, backend, aed_batch)
            .is_err()
        {
            return ptr::null_mut();
        }
    }

    Box::into_raw(Box::new(EchoEne {
        session,
        samples: 0,
        context_flags: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn ene_close(handle: *mut EchoEne) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_context(handle: *mut EchoEne, context_flags: u32) {
    if let Some(s) = handle.as_mut() {
        s.apply_context(context_flags);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_reset(handle: *mut EchoEne) {
    if let Some(s) = handle.as_mut() {
        s.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_stop_configured(handle: *const EchoEne) -> bool {
    handle.as_ref().is_some_and(|s| s.session.stop_configured())
}

#[no_mangle]
pub unsafe extern "C" fn ene_feed_dual(
    handle: *mut EchoEne,
    data: *const i16,
    out: *mut EchoEneResult,
) -> i32 {
    let (Some(s), Some(res_out)) = (handle.as_mut(), out.as_mut()) else {
        return -1;
    };
    *res_out = EchoEneResult::default();
    if data.is_null() {
        res_out.flags = ECHO_ENE_FLAG_ERROR;
        return -1;
    }
    let slice = core::slice::from_raw_parts(data, PAIRED_RENDER_BLOCK_SAMPLES);
    let block: &[i16; PAIRED_RENDER_BLOCK_SAMPLES] = match slice.try_into() {
        Ok(b) => b,
        Err(_) => {
            res_out.flags = ECHO_ENE_FLAG_ERROR;
            return -1;
        }
    };
    match s.feed_dual(block) {
        Ok(None) => 0,
        Ok(Some(r)) => {
            *res_out = r;
            1
        }
        Err(()) => {
            res_out.flags = ECHO_ENE_FLAG_ERROR;
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_feed(handle: *mut EchoEne, data: *const i16, lag: *mut i32) -> f32 {
    let mut res = EchoEneResult::default();
    if !lag.is_null() {
        *lag = -1;
    }
    match ene_feed_dual(handle, data, &mut res) {
        0 => -1.0,
        1 => {
            if !lag.is_null() {
                *lag = res.wake_lag_samples;
            }
            res.wake_score
        }
        _ => -2.0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_show_open(
    directory: *const c_char,
    crown: bool,
    word: *const c_char,
) -> *mut EchoShowReference {
    let (Ok(Some(dir_str)), Ok(Some(word_str))) = (opt_cstr(directory), opt_cstr(word)) else {
        return ptr::null_mut();
    };
    let Ok(decoder) = load_engine_from_dir(Path::new(dir_str), crown, word_str, true) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(EchoShowReference {
        filter: PairedRenderFilter::new(decoder, PlaybackPolicyConfig::show_strict()),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn ene_show_open_plan(
    spec: *const EchoEnePlanSpec,
) -> *mut EchoShowReference {
    let Some(spec) = spec.as_ref() else {
        return ptr::null_mut();
    };
    if (spec.struct_size as usize) < core::mem::size_of::<EchoEnePlanSpec>() {
        return ptr::null_mut();
    }
    let Ok(Some(primary_path)) = opt_cstr(spec.primary_model_path) else {
        return ptr::null_mut();
    };
    let Ok(head_path) = opt_cstr(spec.head_model_path) else {
        return ptr::null_mut();
    };
    let wake_word = match opt_cstr(spec.wake_word) {
        Ok(Some(w)) if !w.is_empty() => w,
        Ok(None) => "COMPUTER",
        _ => return ptr::null_mut(),
    };
    let Ok(primary_bytes) = read_bounded_file(Path::new(primary_path)) else {
        return ptr::null_mut();
    };
    let backend = make_backend();
    let decoder = match head_path {
        Some(hp) => {
            let Ok(head_bytes) = read_bounded_file(Path::new(hp)) else {
                return ptr::null_mut();
            };
            let Ok(d) = SpotterEngine::from_odyssey_bytes(
                &primary_bytes,
                &head_bytes,
                backend,
                wake_word,
                spec.require_stop != 0,
            ) else {
                return ptr::null_mut();
            };
            d
        }
        None => {
            let Ok(d) = SpotterEngine::from_single_bytes(
                &primary_bytes,
                backend,
                wake_word,
                spec.require_stop != 0,
            ) else {
                return ptr::null_mut();
            };
            d
        }
    };
    let mode = if spec.suppression_mode == ECHO_ENE_SUPPRESS_STRICT_SHOW {
        SuppressionMode::StrictShow
    } else {
        SuppressionMode::ForkSafety
    };
    let window_ms = (spec.playback_window_ms > 0).then_some(spec.playback_window_ms);
    let policy = PlaybackPolicyConfig {
        window_ms,
        word_window_overrides: Vec::new(),
        mode,
        suppressed_wake_ttl_hops: 175,
        ..PlaybackPolicyConfig::default()
    };
    Box::into_raw(Box::new(EchoShowReference {
        filter: PairedRenderFilter::new(decoder, policy),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn ene_show_close(reference: *mut EchoShowReference) {
    if !reference.is_null() {
        drop(Box::from_raw(reference));
    }
}

/// Optional local timing override on an open [`EchoShowReference`] (independent local engineering
/// control, NOT Amazon WWM behavior; `ene_show_open` defaults remain `1100, 0, 0`).
/// Returns `0` on success, `-1` on null pointer, `-2` on invalid bounds.
#[no_mangle]
pub unsafe extern "C" fn ene_show_set_timing(
    reference: *mut EchoShowReference,
    window_ms: u32,
    min_delta_ms: i32,
    retrospective_hold_ms: u32,
) -> i32 {
    let Some(r) = reference.as_mut() else {
        return -1;
    };
    let win = (window_ms > 0).then_some(window_ms as u64);
    match r
        .filter
        .set_timing(win, min_delta_ms as i64, retrospective_hold_ms)
    {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_show_filter(
    reference: *mut EchoShowReference,
    mic: *const EchoEne,
    render: *const [i16; PAIRED_RENDER_BLOCK_SAMPLES],
    position: u64,
    reset: bool,
    disabled: bool,
    wake_cutoff: f32,
    out: *mut EchoEneResult,
) -> i32 {
    let (Some(r), Some(m), Some(res)) = (reference.as_mut(), mic.as_ref(), out.as_mut()) else {
        return -2;
    };
    let phase = (m.samples / PAIRED_RENDER_BLOCK_SAMPLES as u64).saturating_sub(1);
    let step_ran = (res.flags & ECHO_ENE_FLAG_STEP) != 0;
    let stop_acc = (res.flags & ECHO_ENE_FLAG_STOP_ACCEPTED) != 0;
    let wake_locked = res.wake_rejection == (ene_runtime::RejectionReason::LockedOut as u8);
    let wake_triggered =
        !wake_locked && res.wake_score.is_finite() && res.wake_score >= wake_cutoff;
    let flush_held_on_disable = disabled && !reset && !m.session.is_muted();
    let stop_meta = stop_acc.then_some(ene_runtime::HeldStopMetadata {
        spotter_id: res.stop_spotter_id,
        decision_hop: res.decision_hop,
        decision_sample: res.decision_sample,
        timestamp_ms: position / 16,
        score: res.stop_score,
        raw_score: res.stop_raw_score,
        threshold: res.stop_threshold,
        deadline_ms: 0,
    });
    match r.filter.step_gated_with_stop_meta(
        render.as_ref(),
        position,
        phase,
        reset,
        disabled,
        flush_held_on_disable,
        step_ran,
        wake_triggered,
        stop_acc,
        res.decision_hop,
        res.decision_sample,
        stop_meta,
    ) {
        Ok(verdict) => {
            if verdict.render_hit {
                res.flags |= ECHO_ENE_FLAG_RENDER_HIT;
            }
            if verdict.wake_veto {
                res.flags |= ECHO_ENE_FLAG_WAKE_VETO;
            }
            if verdict.stop_held {
                // Defer Stop dispatch until release or retroactive veto (zero duplicate hold).
                res.flags &= !ECHO_ENE_FLAG_STOP_ACCEPTED;
            }
            if let Some(held) = verdict.released_stop {
                res.flags = (res.flags & !ECHO_ENE_FLAG_STOP_VETO)
                    | ECHO_ENE_FLAG_STOP_ACCEPTED
                    | ECHO_ENE_FLAG_STOP_CONFIGURED;
                res.stop_score = held.score;
                res.stop_raw_score = held.raw_score;
                res.stop_threshold = held.threshold;
                res.stop_spotter_id = held.spotter_id;
                res.stop_rejection = ene_runtime::RejectionReason::None as u8;
                res.decision_hop = held.decision_hop;
                res.decision_sample = held.decision_sample;
                res.stop_lag_samples = m
                    .samples
                    .saturating_sub(held.decision_sample)
                    .min(i32::MAX as u64) as i32;
            }
            if let Some(held) = verdict.retroactively_vetoed_stop {
                // Match synchronous veto: keep ECHO_ENE_FLAG_STOP_ACCEPTED set alongside
                // ECHO_ENE_FLAG_STOP_VETO so hosts record Suppressed: true ("playback_suppressed")
                // rather than misclassifying the vetoed candidate as below_threshold.
                res.flags |= ECHO_ENE_FLAG_STOP_ACCEPTED
                    | ECHO_ENE_FLAG_STOP_VETO
                    | ECHO_ENE_FLAG_STOP_CONFIGURED;
                res.stop_score = held.score;
                res.stop_raw_score = held.raw_score;
                res.stop_threshold = held.threshold;
                res.stop_spotter_id = held.spotter_id;
                res.stop_rejection = ene_runtime::RejectionReason::PlaybackSuppressed as u8;
                res.decision_hop = held.decision_hop;
                res.decision_sample = held.decision_sample;
                res.stop_lag_samples = m
                    .samples
                    .saturating_sub(held.decision_sample)
                    .min(i32::MAX as u64) as i32;
            } else if verdict.stop_veto {
                res.flags |= ECHO_ENE_FLAG_STOP_VETO;
            }
            verdict
                .age_ms
                .map_or(-1, |ms| ms.min(i32::MAX as u64) as i32)
        }
        Err(_) => {
            r.filter.clear();
            -2
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_muted(handle: *mut EchoEne, muted: bool) {
    if let Some(s) = handle.as_mut() {
        let was_muted = s.session.is_muted();
        s.session.set_muted(muted);
        if was_muted != muted {
            s.samples = 0;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_notify_discontinuity(handle: *mut EchoEne) {
    if let Some(s) = handle.as_mut() {
        s.session.notify_discontinuity();
        s.samples = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_start_reply(handle: *mut EchoEne) -> u64 {
    handle.as_mut().map_or(0, |s| s.session.start_reply())
}

#[no_mangle]
pub unsafe extern "C" fn ene_end_reply(handle: *mut EchoEne) {
    if let Some(s) = handle.as_mut() {
        s.session.end_reply();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_feed_playback_ref(
    handle: *mut EchoEne,
    samples: *const i16,
    len: usize,
    timestamp_ms: u64,
) -> i32 {
    let Some(s) = handle.as_mut() else {
        return -1;
    };
    if len == 0 {
        return 0;
    }
    if samples.is_null() {
        return -1;
    }
    let pcm = core::slice::from_raw_parts(samples, len);
    match s.session.feed_playback_ref(pcm, timestamp_ms, |_| {}) {
        Ok(hits) => hits.min(i32::MAX as usize) as i32,
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_aed_enabled(handle: *mut EchoEne, enabled: bool) -> bool {
    handle
        .as_mut()
        .is_some_and(|s| s.session.set_aed_enabled(enabled))
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_aed_class_mask(handle: *mut EchoEne, mask: u32) -> i32 {
    let Some(s) = handle.as_mut() else {
        return -1;
    };
    if s.session.set_aed_class_mask(mask).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_stop_enabled(handle: *mut EchoEne, enabled: bool) -> i32 {
    let Some(s) = handle.as_mut() else {
        return -1;
    };
    if s.session.set_stop_enabled(enabled).is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_set_threshold_override(
    handle: *mut EchoEne,
    spotter_label: *const c_char,
    accept: f32,
    notify_or_nan: f32,
) -> i32 {
    let (Some(s), Ok(Some(label))) = (handle.as_mut(), opt_cstr(spotter_label)) else {
        return -1;
    };
    let notify = if notify_or_nan.is_nan() {
        None
    } else {
        Some(notify_or_nan)
    };
    if s.session
        .set_spotter_threshold_override(label, accept, notify)
        .is_ok()
    {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_clear_threshold_overrides(handle: *mut EchoEne) {
    if let Some(s) = handle.as_mut() {
        s.session.clear_spotter_threshold_overrides();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ene_is_render_veto_active(handle: *const EchoEne) -> bool {
    handle
        .as_ref()
        .is_some_and(|s| s.session.is_render_veto_active())
}

#[no_mangle]
pub unsafe extern "C" fn ene_feed_ambient(
    handle: *mut EchoEne,
    samples: *const i16,
    len: usize,
    out: *mut EchoEneAedResult,
) -> i32 {
    let (Some(s), Some(res_out)) = (handle.as_mut(), out.as_mut()) else {
        return -1;
    };
    *res_out = EchoEneAedResult::default();
    if len == 0 {
        return 0;
    }
    if samples.is_null() {
        return -1;
    }
    let pcm = core::slice::from_raw_parts(samples, len);
    let now_ms = s.samples / 16;
    let mut last: Option<AedFrameSummary> = None;
    match s
        .session
        .feed_ambient_pcm_each(pcm, now_ms, |sum| last = Some(sum), |_| {})
    {
        Ok(()) => match last {
            Some(sum) => {
                *res_out = sum.into();
                1
            }
            None => 0,
        },
        Err(_) => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ene_kernels::EneBackend;
    use ene_runtime::{
        build_synthetic_aed_plan, build_synthetic_single_plan, StreamRole, SyntheticSingleSpec,
    };
    use std::ffi::CString;

    #[test]
    fn abi_layout_version_and_null_guards() {
        assert_eq!(core::mem::size_of::<EchoEneResult>(), 64);
        assert_eq!(core::mem::align_of::<EchoEneResult>(), 8);
        assert_eq!(ene_abi_version(), ECHO_ENE_ABI_VERSION);
        let bn_ptr = ene_backend_name();
        assert!(!bn_ptr.is_null());
        let bn = unsafe { CStr::from_ptr(bn_ptr).to_str().unwrap() };
        assert_eq!(bn, ene_kernels::active_backend_name());
        assert_eq!(bn, make_backend().name());
        unsafe {
            assert!(ene_open_word(ptr::null(), false, c"computer".as_ptr(), true).is_null());
            assert!(ene_open_plan(ptr::null()).is_null());
            assert!(ene_show_open(ptr::null(), false, c"computer".as_ptr()).is_null());
            assert!(ene_show_open_plan(ptr::null()).is_null());
            assert!(!ene_stop_configured(ptr::null()));
            assert!(!ene_is_render_veto_active(ptr::null()));
            assert_eq!(ene_set_stop_enabled(ptr::null_mut(), true), -1);
            assert_eq!(ene_set_aed_class_mask(ptr::null_mut(), 1), -1);
            assert_eq!(
                ene_set_threshold_override(ptr::null_mut(), c"STOP".as_ptr(), 0.5, f32::NAN),
                -1
            );
            ene_clear_threshold_overrides(ptr::null_mut());
            let mut out = EchoEneResult::default();
            assert_eq!(ene_feed_dual(ptr::null_mut(), ptr::null(), &mut out), -1);
            assert_eq!(
                ene_feed(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                -2.0
            );
            assert_eq!(
                ene_show_filter(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    false,
                    false,
                    0.5,
                    &mut out
                ),
                -2
            );
            assert_eq!(
                ene_feed_playback_ref(ptr::null_mut(), ptr::null(), 320, 0),
                -1
            );
            let mut aed_out = EchoEneAedResult::default();
            assert_eq!(
                ene_feed_ambient(ptr::null_mut(), ptr::null(), 320, &mut aed_out),
                -1
            );
            ene_set_context(ptr::null_mut(), 0);
            ene_set_muted(ptr::null_mut(), true);
            ene_notify_discontinuity(ptr::null_mut());
            assert_eq!(ene_start_reply(ptr::null_mut()), 0);
            ene_end_reply(ptr::null_mut());
            assert!(!ene_set_aed_enabled(ptr::null_mut(), true));
            ene_reset(ptr::null_mut());
            ene_close(ptr::null_mut());
            ene_show_close(ptr::null_mut());
        }
    }

    #[test]
    fn directory_loader_and_validation_reject_invalid_or_oversize_models() {
        let dir = std::env::temp_dir().join(format!("ene_cabi_models_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("int16_streaming.onnx");
        let c_dir = CString::new(dir.to_str().unwrap()).unwrap();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let bytes = build_synthetic_single_plan(&SyntheticSingleSpec::default());
        fs::write(&path, &bytes).unwrap();
        let mut diag = [0 as c_char; 256];
        unsafe {
            let handle = ene_open(c_dir.as_ptr(), true);
            assert!(!handle.is_null());
            ene_close(handle);
            assert!(ene_open(c_dir.as_ptr(), false).is_null());

            for invalid in [&bytes[..0], &bytes[..bytes.len() - 1]] {
                fs::write(&path, invalid).unwrap();
                assert!(ene_open(c_dir.as_ptr(), true).is_null());
                assert_ne!(
                    ene_validate_plan_file(c_path.as_ptr(), false, diag.as_mut_ptr(), diag.len()),
                    0
                );
                assert_ne!(diag[0], 0);
            }

            fs::File::create(&path)
                .unwrap()
                .set_len(MAX_MODEL_FILE_BYTES + 1)
                .unwrap();
            assert_ne!(
                ene_validate_plan_file(c_path.as_ptr(), false, diag.as_mut_ptr(), diag.len()),
                0
            );
            let msg = CStr::from_ptr(diag.as_ptr()).to_str().unwrap();
            assert!(msg.contains("maximum model size"), "{msg}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cabi_end_to_end_open_plan_dual_stop_paired_render_mute_and_aed() {
        let dir = std::env::temp_dir().join(format!("ene_cabi_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop
        let mic_path = dir.join("mic.onnx");
        fs::write(&mic_path, build_synthetic_single_plan(&mic_spec)).unwrap();

        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0];
        let pb_path = dir.join("pb.onnx");
        fs::write(&pb_path, build_synthetic_single_plan(&pb_spec)).unwrap();

        let mut aed_logits = [-6.0_f32; AED_NUM_CLASSES];
        aed_logits[2] = 6.0; // glassBreak
        let aed_path = dir.join("aed.onnx");
        fs::write(&aed_path, build_synthetic_aed_plan(&aed_logits)).unwrap();

        let tflite_path = dir.join("bad.tflite");
        fs::write(&tflite_path, b"\x1c\x00\x00\x00TFL3\x00\x00\x00\x00").unwrap();

        let c_mic = CString::new(mic_path.to_str().unwrap()).unwrap();
        let c_pb = CString::new(pb_path.to_str().unwrap()).unwrap();
        let c_aed = CString::new(aed_path.to_str().unwrap()).unwrap();
        let c_tfl = CString::new(tflite_path.to_str().unwrap()).unwrap();
        let c_word = CString::new("COMPUTER").unwrap();

        unsafe {
            // 1. Validate ONNX and diagnose an unsupported TFLite model.
            let mut diag = [0 as c_char; 256];
            assert_eq!(
                ene_validate_plan_file(c_mic.as_ptr(), true, diag.as_mut_ptr(), diag.len()),
                0
            );
            assert_ne!(
                ene_validate_plan_file(c_tfl.as_ptr(), false, diag.as_mut_ptr(), diag.len()),
                0
            );
            let msg = CStr::from_ptr(diag.as_ptr()).to_str().unwrap();
            assert!(msg.contains("TFLite"), "unexpected diag: {msg}");

            // 2. Open data-driven plan with AED attached (OFF by default!).
            let spec = EchoEnePlanSpec {
                primary_model_path: c_mic.as_ptr(),
                aed_model_path: c_aed.as_ptr(),
                wake_word: c_word.as_ptr(),
                require_stop: 1,
                aed_enabled: 0,
                suppression_mode: ECHO_ENE_SUPPRESS_STRICT_SHOW,
                playback_ref_status: PlaybackReferenceStatus::Qualified as u8,
                aed_batch_size: 6,
                playback_window_ms: 1100,
                ..EchoEnePlanSpec::default()
            };
            let handle = ene_open_plan(&spec);
            assert!(!handle.is_null());
            assert!(ene_stop_configured(handle));

            // Open paired-render filter.
            let pb_plan_spec = EchoEnePlanSpec {
                primary_model_path: c_pb.as_ptr(),
                wake_word: c_word.as_ptr(),
                require_stop: 1,
                suppression_mode: ECHO_ENE_SUPPRESS_STRICT_SHOW,
                playback_window_ms: 1100,
                ..EchoEnePlanSpec::default()
            };
            let show_ref = ene_show_open_plan(&pb_plan_spec);
            assert!(!show_ref.is_null());

            // Enable StandaloneStop (reply active).
            ene_set_context(handle, ECHO_ENE_CTX_STANDALONE_STOP);
            let pcm: [i16; 320] =
                core::array::from_fn(|i| (((i as f32) * 0.08).sin() * 3500.0) as i16);
            let mut saw_veto = false;
            for blk in 0..8u64 {
                let mut res = EchoEneResult::default();
                let rc = ene_feed_dual(handle, pcm.as_ptr(), &mut res);
                assert!(rc >= 0);
                let age = ene_show_filter(
                    show_ref,
                    handle,
                    &pcm,
                    blk * 320,
                    false,
                    false,
                    0.8,
                    &mut res,
                );
                if rc == 1 && (res.flags & ECHO_ENE_FLAG_STOP_ACCEPTED) != 0 {
                    assert_ne!(res.flags & ECHO_ENE_FLAG_RENDER_HIT, 0);
                    assert_ne!(res.flags & ECHO_ENE_FLAG_STOP_VETO, 0);
                    assert_eq!(age, 0);
                    saw_veto = true;
                    break;
                }
            }
            assert!(saw_veto, "expected simultaneous paired-render Stop veto");

            // 3. AED is OFF by default -> feed_ambient returns 0.
            let mut aed_out = EchoEneAedResult::default();
            for _ in 0..6 {
                assert_eq!(
                    ene_feed_ambient(handle, pcm.as_ptr(), pcm.len(), &mut aed_out),
                    0
                );
            }
            // Enable AED -> detects class 2 (glassBreak).
            assert!(ene_set_aed_enabled(handle, true));
            let mut saw_aed = false;
            for _ in 0..8 {
                let rc = ene_feed_ambient(handle, pcm.as_ptr(), pcm.len(), &mut aed_out);
                assert!(rc >= 0);
                if rc == 1 && (aed_out.detected_mask & (1u32 << 2)) != 0 {
                    saw_aed = true;
                    break;
                }
            }
            assert!(
                saw_aed,
                "expected glassBreak AED detection once explicitly enabled"
            );

            // 4. Mute halts inference cleanly.
            ene_set_muted(handle, true);
            let mut muted_res = EchoEneResult::default();
            for _ in 0..6 {
                assert_eq!(ene_feed_dual(handle, pcm.as_ptr(), &mut muted_res), 0);
            }

            ene_show_close(show_ref);
            ene_close(handle);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rev_a2_cabi_lag_remains_valid_after_32k_samples_mute_and_discontinuity() {
        let dir = std::env::temp_dir().join(format!("ene_cabi_rev_a2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut spec_s = SyntheticSingleSpec::default();
        spec_s.class_logits = [-5.0, 5.0, -5.0]; // strong wake (alignment outputs [0.25, 0.75])
        let plan_path = dir.join("wake.onnx");
        fs::write(&plan_path, build_synthetic_single_plan(&spec_s)).unwrap();

        let c_plan = CString::new(plan_path.to_str().unwrap()).unwrap();
        let c_word = CString::new("COMPUTER").unwrap();
        let spec = EchoEnePlanSpec {
            primary_model_path: c_plan.as_ptr(),
            wake_word: c_word.as_ptr(),
            require_stop: 1,
            ..EchoEnePlanSpec::default()
        };
        let pcm: [i16; 320] = core::array::from_fn(|i| (((i as f32) * 0.08).sin() * 3500.0) as i16);

        unsafe {
            let handle = ene_open_plan(&spec);
            assert!(!handle.is_null());

            // Feed > 32,000 samples (110 * 320 = 35,200 samples > 2.2 s).
            let mut res = EchoEneResult::default();
            for _ in 0..110 {
                assert!(ene_feed_dual(handle, pcm.as_ptr(), &mut res) >= 0);
            }
            assert!((*handle).samples == 35_200);

            // Mute and feed 50 muted blocks (16,000 samples): sample counter MUST stay 0 while muted!
            ene_set_muted(handle, true);
            assert_eq!((*handle).samples, 0);
            for _ in 0..50 {
                assert_eq!(ene_feed_dual(handle, pcm.as_ptr(), &mut res), 0);
            }
            assert_eq!(
                (*handle).samples,
                0,
                "muted frames must not advance samples"
            );

            // Unmute, then trigger XRUN discontinuity after 120 blocks (38,400 samples).
            ene_set_muted(handle, false);
            for _ in 0..120 {
                assert!(ene_feed_dual(handle, pcm.as_ptr(), &mut res) >= 0);
            }
            assert_eq!((*handle).samples, 38_400);
            ene_notify_discontinuity(handle);
            assert_eq!(
                (*handle).samples,
                0,
                "discontinuity must reset C ABI sample clock in lockstep with session"
            );

            // Feed fresh active audio past the 100-hop alignment window (75 blocks = 150 hops):
            // the post-lockout wake (hop >= 118) has unclamped alignment status=0 and valid lag >= 0!
            // (Without resetting `s.samples`, `total_samples - start_sample > 32_000` yields lag = -1.)
            let mut saw_valid_lag = false;
            for _ in 0..75 {
                let rc = ene_feed_dual(handle, pcm.as_ptr(), &mut res);
                assert!(rc >= 0);
                if rc == 1
                    && (res.flags & ECHO_ENE_FLAG_WAKE_ACCEPTED) != 0
                    && res.decision_hop >= 100
                {
                    assert!(
                        res.wake_lag_samples >= 0,
                        "wake_lag_samples broke after >32k + mute + discontinuity (hop={}): {}",
                        res.decision_hop,
                        res.wake_lag_samples
                    );
                    saw_valid_lag = true;
                    break;
                }
            }
            assert!(
                saw_valid_lag,
                "expected unclamped wake acceptance with valid lag after recovery"
            );
            ene_close(handle);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rev_b3_ene_show_open_plan_window_zero_never_invents_1100ms() {
        let dir = std::env::temp_dir().join(format!("ene_cabi_rev_b3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop
        let mic_path = dir.join("mic.onnx");
        fs::write(&mic_path, build_synthetic_single_plan(&mic_spec)).unwrap();

        let c_mic = CString::new(mic_path.to_str().unwrap()).unwrap();
        let c_word = CString::new("COMPUTER").unwrap();

        let spec_zero = EchoEnePlanSpec {
            primary_model_path: c_mic.as_ptr(),
            wake_word: c_word.as_ptr(),
            require_stop: 1,
            suppression_mode: ECHO_ENE_SUPPRESS_STRICT_SHOW,
            playback_window_ms: 0, // MUST disable time-window suppression, NEVER invent 1100 ms!
            ..EchoEnePlanSpec::default()
        };
        let pcm: [i16; 320] = core::array::from_fn(|i| (((i as f32) * 0.08).sin() * 3500.0) as i16);

        unsafe {
            let mic = ene_open_plan(&spec_zero);
            let show_ref = ene_show_open_plan(&spec_zero);
            assert!(!mic.is_null() && !show_ref.is_null());
            assert!(!(*show_ref).filter.tracker().is_window_enabled());
            ene_set_context(mic, ECHO_ENE_CTX_STANDALONE_STOP);

            let mut saw_render_hit_and_unvetoed_stop = false;
            for blk in 0..10u64 {
                let mut res = EchoEneResult::default();
                let rc = ene_feed_dual(mic, pcm.as_ptr(), &mut res);
                assert!(rc >= 0);
                let age =
                    ene_show_filter(show_ref, mic, &pcm, blk * 320, false, false, 0.8, &mut res);
                assert_eq!(
                    res.flags & ECHO_ENE_FLAG_STOP_VETO,
                    0,
                    "playback_window_ms=0 must NEVER veto Stop (invented 1100ms bug)"
                );
                assert_eq!(age, -1);
                if rc == 1
                    && (res.flags & ECHO_ENE_FLAG_STOP_ACCEPTED) != 0
                    && (res.flags & ECHO_ENE_FLAG_RENDER_HIT) != 0
                {
                    saw_render_hit_and_unvetoed_stop = true;
                    break;
                }
            }
            assert!(saw_render_hit_and_unvetoed_stop);
            ene_show_close(show_ref);
            ene_close(mic);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave7_ene_show_set_timing_retrospective_hold_release_veto_alarm_and_mute() {
        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, -5.0, 5.0]; // strong STOP
        let mic_plan = build_synthetic_single_plan(&mic_spec);

        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0]; // strong STOP render hit
        let pb_plan = build_synthetic_single_plan(&pb_spec);

        let dir = std::env::temp_dir().join(format!("ene_cabi_w7_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mic_p = dir.join("mic.onnx");
        let pb_p = dir.join("pb.onnx");
        fs::write(&mic_p, &mic_plan).unwrap();
        fs::write(&pb_p, &pb_plan).unwrap();
        let mic_c = CString::new(mic_p.to_str().unwrap()).unwrap();
        let pb_c = CString::new(pb_p.to_str().unwrap()).unwrap();
        let word_c = CString::new("COMPUTER").unwrap();

        let make_spec = |p: &CString| EchoEnePlanSpec {
            primary_model_path: p.as_ptr(),
            wake_word: word_c.as_ptr(),
            require_stop: 1,
            playback_window_ms: 1100,
            suppression_mode: ECHO_ENE_SUPPRESS_STRICT_SHOW,
            playback_ref_status: PlaybackReferenceStatus::Qualified as u8,
            ..EchoEnePlanSpec::default()
        };

        let pcm: [i16; 320] = core::array::from_fn(|i| (((i as f32) * 0.08).sin() * 3500.0) as i16);

        unsafe {
            assert_eq!(ene_show_set_timing(ptr::null_mut(), 240, -80, 80), -1);
            let mic = ene_open_plan(&make_spec(&mic_c));
            let show_ref = ene_show_open_plan(&make_spec(&pb_c));
            assert!(!mic.is_null() && !show_ref.is_null());

            // 1. Bounds checks fail closed (-2) and valid (240, -80, 80) succeeds (0).
            assert_eq!(ene_show_set_timing(show_ref, 240, 1, 80), -2);
            assert_eq!(ene_show_set_timing(show_ref, 240, -501, 80), -2);
            assert_eq!(ene_show_set_timing(show_ref, 240, -80, 301), -2);
            assert_eq!(ene_show_set_timing(show_ref, 0, -80, 80), -2);
            assert_eq!(ene_show_set_timing(show_ref, 0, 0, 0), 0);
            assert_eq!(ene_show_set_timing(show_ref, 240, -80, 80), 0);

            // 2. External Stop (render == NULL) held at t=1000 ms, then released off-step at t=1080 ms!
            (*mic).samples = 16_320;
            let mut r0 = EchoEneResult::default();
            r0.flags =
                ECHO_ENE_FLAG_STEP | ECHO_ENE_FLAG_STOP_CONFIGURED | ECHO_ENE_FLAG_STOP_ACCEPTED;
            r0.stop_score = 0.88;
            r0.stop_raw_score = 0.94;
            r0.stop_threshold = 0.573;
            r0.stop_spotter_id = 11;
            r0.decision_hop = 100;
            r0.decision_sample = 16_000;
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000,
                false,
                false,
                0.8,
                &mut r0,
            );
            assert_eq!(
                r0.flags & ECHO_ENE_FLAG_STOP_ACCEPTED,
                0,
                "Stop must be held on accept block"
            );
            assert_eq!(r0.flags & ECHO_ENE_FLAG_STOP_VETO, 0);

            // 3 blocks (60 ms) -> still held, off-step result stays empty.
            for b in 1..=3u64 {
                (*mic).samples = 16_320 + b * 320;
                let mut r = EchoEneResult::default();
                let _ = ene_show_filter(
                    show_ref,
                    mic,
                    ptr::null(),
                    16_000 + b * 320,
                    false,
                    false,
                    0.8,
                    &mut r,
                );
                assert_eq!(
                    r.flags & (ECHO_ENE_FLAG_STOP_ACCEPTED | ECHO_ENE_FLAG_STOP_VETO),
                    0
                );
            }
            // 4th block (+80 ms, off-step rc==0): released with full Stop metadata and wake_score untouched!
            (*mic).samples = 16_320 + 4 * 320;
            let mut r_rel = EchoEneResult::default();
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000 + 4 * 320,
                false,
                false,
                0.8,
                &mut r_rel,
            );
            assert_eq!(
                r_rel.flags & ECHO_ENE_FLAG_STEP,
                0,
                "off-step flag remains clear"
            );
            assert_ne!(
                r_rel.flags & ECHO_ENE_FLAG_STOP_ACCEPTED,
                0,
                "held Stop must release at +80 ms"
            );
            assert_ne!(r_rel.flags & ECHO_ENE_FLAG_STOP_CONFIGURED, 0);
            assert_eq!(r_rel.stop_spotter_id, 11);
            assert!((r_rel.stop_score - 0.88).abs() < 1e-6);
            assert_eq!(r_rel.decision_hop, 100);
            assert_eq!(
                r_rel.wake_score, 0.0,
                "off-step release must not modify wake_score"
            );
            assert_eq!(r_rel.stop_lag_samples, (16_320 + 4 * 320 - 16_000) as i32);

            // 3. Alarm / clean playback-end (!muted && disabled) flushes held Stop immediately!
            let mut r_h2 = r0;
            r_h2.flags =
                ECHO_ENE_FLAG_STEP | ECHO_ENE_FLAG_STOP_CONFIGURED | ECHO_ENE_FLAG_STOP_ACCEPTED;
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000 + 5 * 320,
                false,
                false,
                0.8,
                &mut r_h2,
            );
            assert_eq!(r_h2.flags & ECHO_ENE_FLAG_STOP_ACCEPTED, 0);
            let mut r_flush = EchoEneResult::default();
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000 + 6 * 320,
                false,
                true,
                0.8,
                &mut r_flush,
            );
            assert_ne!(
                r_flush.flags & ECHO_ENE_FLAG_STOP_ACCEPTED,
                0,
                "alarm/clean-end must flush held Stop"
            );

            // 4. Muted (ene_set_muted(true) + disabled) drops held Stop cleanly (zero stale leak)!
            let mut r_h3 = r0;
            r_h3.flags =
                ECHO_ENE_FLAG_STEP | ECHO_ENE_FLAG_STOP_CONFIGURED | ECHO_ENE_FLAG_STOP_ACCEPTED;
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000 + 7 * 320,
                false,
                false,
                0.8,
                &mut r_h3,
            );
            assert_eq!(r_h3.flags & ECHO_ENE_FLAG_STOP_ACCEPTED, 0);
            ene_set_muted(mic, true);
            let mut r_mute = EchoEneResult::default();
            let _ = ene_show_filter(
                show_ref,
                mic,
                ptr::null(),
                16_000 + 8 * 320,
                false,
                true,
                0.8,
                &mut r_mute,
            );
            assert_eq!(
                r_mute.flags & (ECHO_ENE_FLAG_STOP_ACCEPTED | ECHO_ENE_FLAG_STOP_VETO),
                0
            );
            ene_set_muted(mic, false);

            // 5. Late render hit within 80 ms retroactively vetoes held Stop off-step!
            let pos = 32_000u64;
            for b in 0..3u64 {
                let mut r = EchoEneResult::default();
                let _ = ene_show_filter(
                    show_ref,
                    mic,
                    &pcm,
                    pos + b * 320,
                    false,
                    false,
                    0.8,
                    &mut r,
                );
            }
            let mut r_h4 = r0;
            r_h4.flags =
                ECHO_ENE_FLAG_STEP | ECHO_ENE_FLAG_STOP_CONFIGURED | ECHO_ENE_FLAG_STOP_ACCEPTED;
            let _ = ene_show_filter(
                show_ref,
                mic,
                &pcm,
                pos + 3 * 320,
                false,
                false,
                0.8,
                &mut r_h4,
            );
            assert_eq!(r_h4.flags & ECHO_ENE_FLAG_STOP_ACCEPTED, 0);
            let mut saw_retro_veto = false;
            for b in 4..=8u64 {
                let mut r = EchoEneResult::default();
                let _ = ene_show_filter(
                    show_ref,
                    mic,
                    &pcm,
                    pos + b * 320,
                    false,
                    false,
                    0.8,
                    &mut r,
                );
                if (r.flags & ECHO_ENE_FLAG_STOP_VETO) != 0 {
                    // STOP_ACCEPTED stays set alongside STOP_VETO (matching sync veto).
                    assert_ne!(r.flags & ECHO_ENE_FLAG_STOP_ACCEPTED, 0);
                    assert_ne!(r.flags & ECHO_ENE_FLAG_STOP_CONFIGURED, 0);
                    assert_eq!(r.stop_spotter_id, 11);
                    assert_eq!(
                        r.stop_rejection,
                        ene_runtime::RejectionReason::PlaybackSuppressed as u8
                    );
                    saw_retro_veto = true;
                    break;
                }
            }
            assert!(
                saw_retro_veto,
                "late render hit within 80 ms must retroactively veto via C ABI"
            );

            ene_show_close(show_ref);
            ene_close(mic);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
