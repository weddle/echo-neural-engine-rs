//! Unified, data-driven, zero-allocation-in-audio-loop streaming inference session.
//!
//! Coordinates:
//! - Primary microphone wake + native Stop inference ([`SpotterEngine`])
//! - Independent speaker-reference inference + [`PlaybackTracker`] self-speech suppression
//! - Optional 12-class Acoustic Event Detection ([`AedPipeline`], **off by default**) on an
//!   independent ambient tap or optional shared mic FFT tap
//! - Explicit mute, reset, and stream-discontinuity semantics
//! - Opt-in bounded RAM-only [`DiagnosticRing`]
//! - Typed zero-allocation [`DetectionEvent`] emission
//!
//! Zero board names appear anywhere in this module; all behavior is parameterized by
//! validated `.ene` plans and [`UniversalStreamConfig`].

use ene_frontend::{SharedAudioFrontEnd, AED_NUM_BINS, FRAME_LEN, FRAME_SHIFT};
use ene_kernels::EneBackend;

use crate::aed::{
    AedCmnSilenceGuard, AedEmissionMode, AedFrameSummary, AedPipeline, AED_NUM_CLASSES,
};
use crate::odyssey::{KeywordAlignment, SpotterClientState, WakeMachineState};
use crate::playback::{
    DiagnosticEntry, DiagnosticRing, OwnerTag, PlaybackPolicyConfig, PlaybackReferenceStatus,
    PlaybackTracker, SpeechMark, SuppressionDecision, SuppressionMode,
};
use crate::profile::{
    BundleProfile, ClientPropertySet, ProfileError, ServiceContext, SpotterId, StopOverride,
    StreamRole,
};
use crate::reducer::{
    CandidateEvidence, ModelCapabilities, RejectionReason, SpotterEngine, StepDecision,
    StopEligibilityMode, WakeReducer,
};
use crate::session::RuntimeError;

/// Typed event category emitted by [`UniversalStreamSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DetectionEventKind {
    WakeAccepted = 1,
    WakeNotified = 2,
    WakeSuppressed = 3,
    StopAccepted = 4,
    StopNotified = 5,
    StopSuppressed = 6,
    AwakeExpired = 7,
    PlaybackReferenceHit = 8,
    AedDetected = 9,
    AedNearMiss = 10,
}

impl DetectionEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WakeAccepted => "wake_accepted",
            Self::WakeNotified => "wake_notified",
            Self::WakeSuppressed => "wake_suppressed",
            Self::StopAccepted => "stop_accepted",
            Self::StopNotified => "stop_notified",
            Self::StopSuppressed => "stop_suppressed",
            Self::AwakeExpired => "awake_expired",
            Self::PlaybackReferenceHit => "playback_reference_hit",
            Self::AedDetected => "aed_detected",
            Self::AedNearMiss => "aed_near_miss",
        }
    }
}

/// Explicit per-step outcome attribution separating playback vetoes from subthreshold misses
/// (required to diagnose Checkers external Stop recall vs playback-reference vetoes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CandidateAttribution {
    /// Candidate exceeded threshold, passed eligibility/lockout, and was not vetoed.
    Accepted = 0,
    /// Candidate passed classifier threshold but was vetoed by `< window_ms` playback detection.
    VetoedByPlaybackWindow = 1,
    /// Candidate passed classifier threshold but was vetoed by a preceding suppressed wake cascade.
    VetoedBySuppressedWakeCascade = 2,
    /// Candidate fell below accept threshold but reached notify threshold.
    SubthresholdNearMiss = 3,
    /// Candidate fell below accept (and notify) threshold.
    SubthresholdSilent = 4,
    /// Candidate exceeded threshold but spotter lockout was active.
    LockedOut = 5,
    /// Spotter was inactive in the current grammar/eligibility state (e.g. Stop in Sleep).
    InactiveState = 6,
    /// Stop tried to piggyback on the same hop that woke from Sleep.
    SameHopPiggyback = 7,
    /// Spotter is configured in the model but disabled by policy (`stop_enabled = false`).
    DisabledByPolicy = 8,
    /// Model bundle does not declare this spotter.
    NotConfigured = 9,
}

impl CandidateAttribution {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::VetoedByPlaybackWindow => "vetoed_playback_window",
            Self::VetoedBySuppressedWakeCascade => "vetoed_suppressed_wake_cascade",
            Self::SubthresholdNearMiss => "subthreshold_near_miss",
            Self::SubthresholdSilent => "subthreshold_silent",
            Self::LockedOut => "locked_out",
            Self::InactiveState => "inactive_state",
            Self::SameHopPiggyback => "same_hop_piggyback",
            Self::DisabledByPolicy => "disabled_by_policy",
            Self::NotConfigured => "not_configured",
        }
    }
}

/// Classifies a wake or Stop candidate's exact outcome (accepted vs vetoed vs subthreshold).
pub fn classify_attribution(
    ev: &CandidateEvidence,
    sup: &SuppressionDecision,
) -> CandidateAttribution {
    if ev.spotter_id.is_none() || ev.rejection == RejectionReason::NotConfigured {
        return CandidateAttribution::NotConfigured;
    }
    if ev.rejection == RejectionReason::DisabledByPolicy {
        return CandidateAttribution::DisabledByPolicy;
    }
    if ev.accepted {
        if sup.veto_full {
            return match sup.reason {
                RejectionReason::SuppressedWakeCascade => {
                    CandidateAttribution::VetoedBySuppressedWakeCascade
                }
                _ => CandidateAttribution::VetoedByPlaybackWindow,
            };
        }
        return CandidateAttribution::Accepted;
    }
    match ev.rejection {
        RejectionReason::NotifyOnly => {
            if sup.veto_speculative {
                CandidateAttribution::VetoedByPlaybackWindow
            } else {
                CandidateAttribution::SubthresholdNearMiss
            }
        }
        RejectionReason::BelowThreshold => CandidateAttribution::SubthresholdSilent,
        RejectionReason::LockedOut => CandidateAttribution::LockedOut,
        RejectionReason::InactiveState | RejectionReason::NotSelected => {
            CandidateAttribution::InactiveState
        }
        RejectionReason::SameHopPiggyback => CandidateAttribution::SameHopPiggyback,
        RejectionReason::PlaybackSuppressed => CandidateAttribution::VetoedByPlaybackWindow,
        RejectionReason::SuppressedWakeCascade => {
            CandidateAttribution::VetoedBySuppressedWakeCascade
        }
        RejectionReason::DisabledByPolicy => CandidateAttribution::DisabledByPolicy,
        RejectionReason::NotConfigured => CandidateAttribution::NotConfigured,
        RejectionReason::None => CandidateAttribution::SubthresholdSilent,
    }
}

/// Fixed-size, zero-allocation per-reply / per-stream veto vs subthreshold telemetry counters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplyTelemetry {
    pub steps: u64,
    pub render_hits: u64,
    pub wake_accepted: u64,
    pub wake_vetoed: u64,
    pub wake_subthreshold: u64,
    pub stop_accepted: u64,
    pub stop_vetoed_window: u64,
    pub stop_vetoed_cascade: u64,
    pub stop_subthreshold: u64,
    pub peak_wake_score: f32,
    pub peak_stop_accepted: f32,
    pub peak_stop_vetoed: f32,
    pub peak_stop_subthreshold: f32,
    /// Closest `score - accept_threshold` margin observed on subthreshold Stop frames (`<= 0`).
    pub best_stop_subthreshold_margin: f32,
}

impl Default for ReplyTelemetry {
    fn default() -> Self {
        Self {
            steps: 0,
            render_hits: 0,
            wake_accepted: 0,
            wake_vetoed: 0,
            wake_subthreshold: 0,
            stop_accepted: 0,
            stop_vetoed_window: 0,
            stop_vetoed_cascade: 0,
            stop_subthreshold: 0,
            peak_wake_score: 0.0,
            peak_stop_accepted: 0.0,
            peak_stop_vetoed: 0.0,
            peak_stop_subthreshold: 0.0,
            best_stop_subthreshold_margin: f32::NEG_INFINITY,
        }
    }
}

/// Fixed-size, zero-allocation typed event emitted on the streaming audio hot path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectionEvent {
    pub kind: DetectionEventKind,
    pub epoch: u64,
    pub reply_generation: u64,
    pub decision_hop: u64,
    pub decision_sample: u64,
    pub timestamp_ms: u64,
    /// Spotter index for wake/Stop/playback events, or AED class index (`0..12`) for AED events.
    pub spotter_or_class_id: u32,
    pub score: f32,
    pub raw_score: f32,
    pub threshold: f32,
    pub rejection: RejectionReason,
    pub reference_status: PlaybackReferenceStatus,
    pub playback_age_ms: Option<u64>,
    pub alignment: Option<KeywordAlignment>,
}

/// Fixed-size, zero-allocation combined output for one microphone inference step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniversalStepOutput {
    pub decision: StepDecision,
    pub wake_suppression: SuppressionDecision,
    pub stop_suppression: SuppressionDecision,
    pub wake_attribution: CandidateAttribution,
    pub stop_attribution: CandidateAttribution,
    /// `decision.stop.score - decision.stop.accept_threshold` (or `-inf` if Stop unconfigured).
    pub stop_margin: f32,
    pub effective_wake_accepted: bool,
    pub effective_stop_accepted: bool,
    /// True iff an independent playback-reference decoder is actively attached.
    pub render_decoder_attached: bool,
    /// True iff an attached render decoder is actively capable of time-window suppression.
    pub render_veto_active: bool,
    pub epoch: u64,
    pub reply_generation: u64,
    pub timestamp_ms: u64,
    pub muted: bool,
}

/// Data-driven startup configuration for [`UniversalStreamSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniversalStreamConfig {
    pub playback_policy: PlaybackPolicyConfig,
    pub playback_reference_status: PlaybackReferenceStatus,
    /// Optional AED is strictly OFF by default (`false`).
    pub aed_enabled: bool,
    /// Whether AED applies decaying CMN to incoming 20-bin LFBE frames (default `true`).
    pub aed_apply_cmn: bool,
    /// When `true` and AED is attached + enabled, reuse the mic stream's shared-FFT 20-bin tap
    /// instead of requiring separate [`UniversalStreamSession::feed_ambient_pcm_each`] calls.
    /// Defaults to `false` so enhanced speech and un-enhanced ambient paths stay independent.
    pub aed_use_shared_mic_tap: bool,
    /// AED batch size (1 or 6; default 6 for branch-major execution).
    pub aed_batch_size: usize,
}

impl Default for UniversalStreamConfig {
    fn default() -> Self {
        Self {
            playback_policy: PlaybackPolicyConfig::unconfigured_window(SuppressionMode::ForkSafety),
            playback_reference_status: PlaybackReferenceStatus::Unavailable,
            aed_enabled: false,
            aed_apply_cmn: true,
            aed_use_shared_mic_tap: false,
            aed_batch_size: 6,
        }
    }
}

/// Unified portable Rust streaming inference session combining wake, native Stop,
/// playback-aware self-speech suppression, optional off-by-default AED, and
/// mute/reset/discontinuity semantics with zero heap allocations in the audio loop.
pub struct UniversalStreamSession<B: EneBackend> {
    mic: SpotterEngine<B>,
    playback_ref: Option<SpotterEngine<B>>,
    playback_tracker: PlaybackTracker,
    aed: Option<AedPipeline<B>>,
    aed_enabled: bool,
    aed_apply_cmn: bool,
    aed_use_shared_mic_tap: bool,
    ambient: AmbientFrames,
    // Per-epoch mic sample counter and dedup for off-step AwakeExpired events.
    mic_samples_fed: u64,
    last_emitted_expired_hop: Option<u64>,
    // Runtime state, context & per-reply veto/subthreshold telemetry.
    client_state: SpotterClientState,
    muted: bool,
    aec_active: bool,
    dropped_frames: u32,
    diagnostics: DiagnosticRing,
    active_diag_session: u64,
    telemetry: ReplyTelemetry,
    /// Optional bounded retrospective Stop hold slot (independent local engineering control,
    /// NOT Amazon WWM behavior; only active when `retrospective_hold_ms > 0`).
    pending_held_stop: Option<HeldStopMetadata>,
}

impl<B: EneBackend> UniversalStreamSession<B> {
    /// Creates a unified streaming session from an already-constructed microphone [`SpotterEngine`].
    pub fn new(mic: SpotterEngine<B>, config: UniversalStreamConfig) -> Self {
        let playback_tracker =
            PlaybackTracker::new(config.playback_policy, config.playback_reference_status);
        Self {
            mic,
            playback_ref: None,
            playback_tracker,
            aed: None,
            aed_enabled: config.aed_enabled,
            aed_apply_cmn: config.aed_apply_cmn,
            aed_use_shared_mic_tap: config.aed_use_shared_mic_tap,
            ambient: AmbientFrames::new(),
            mic_samples_fed: 0,
            last_emitted_expired_hop: None,
            client_state: SpotterClientState::default(),
            muted: false,
            aec_active: false,
            dropped_frames: 0,
            diagnostics: DiagnosticRing::new(),
            active_diag_session: 0,
            telemetry: ReplyTelemetry::default(),
            pending_held_stop: None,
        }
    }

    /// Constructs a unified streaming session from an in-memory single-stage `.ene` plan slice.
    pub fn from_single_bytes(
        model_bytes: &[u8],
        backend: B,
        wake_word: &str,
        require_stop: bool,
        config: UniversalStreamConfig,
    ) -> Result<Self, RuntimeError> {
        config
            .playback_policy
            .validate()
            .map_err(RuntimeError::Pipeline)?;
        let mic = SpotterEngine::from_single_bytes(model_bytes, backend, wake_word, require_stop)?;
        Ok(Self::new(mic, config))
    }

    /// Constructs a unified streaming session from in-memory two-stage (encoder + head) `.ene` plan slices.
    pub fn from_odyssey_bytes(
        encoder_bytes: &[u8],
        head_bytes: &[u8],
        backend: B,
        wake_word: &str,
        require_stop: bool,
        config: UniversalStreamConfig,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        config
            .playback_policy
            .validate()
            .map_err(RuntimeError::Pipeline)?;
        let mic = SpotterEngine::from_odyssey_bytes(
            encoder_bytes,
            head_bytes,
            backend,
            wake_word,
            require_stop,
        )?;
        Ok(Self::new(mic, config))
    }

    /// Constructs a unified streaming session sharing ONE Odyssey encoder across multiple
    /// compatible wake/Stop heads. Executes ONLY the active head per step (zero idle head
    /// inference, zero rebuild when switching words via [`select_wake_word`]).
    pub fn from_odyssey_multi_head_bytes(
        encoder_bytes: &[u8],
        head_bytes_list: &[&[u8]],
        backend: B,
        wake_word: &str,
        require_stop: bool,
        config: UniversalStreamConfig,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        config
            .playback_policy
            .validate()
            .map_err(RuntimeError::Pipeline)?;
        let mic = SpotterEngine::from_odyssey_multi_head_bytes(
            encoder_bytes,
            head_bytes_list,
            backend,
            wake_word,
            require_stop,
        )?;
        Ok(Self::new(mic, config))
    }

    /// Attaches an additional compatible spotter head to a shared-encoder session at setup time.
    /// The head remains dormant (zero inference cost) until selected via [`select_wake_word`].
    pub fn attach_odyssey_head_bytes(
        &mut self,
        head_bytes: &[u8],
        backend: B,
        require_stop: bool,
    ) -> Result<usize, RuntimeError> {
        self.mic
            .attach_odyssey_head_bytes(head_bytes, backend, require_stop)
    }

    #[inline]
    pub fn head_count(&self) -> usize {
        self.mic.head_count()
    }

    #[inline]
    pub fn active_head_index(&self) -> usize {
        self.mic.active_head_index()
    }

    #[inline]
    pub fn head_step_count(&self, head_idx: usize) -> Option<u64> {
        self.mic.head_step_count(head_idx)
    }

    #[inline]
    pub fn encoder_step_count(&self) -> u64 {
        self.mic.encoder_step_count()
    }

    /// Attaches an independent single-stage playback-reference decoder from in-memory `.ene` bytes.
    ///
    /// Automatically marks playback reference status as [`PlaybackReferenceStatus::Qualified`]
    /// if the plan declares `role == "playback"`, or [`PlaybackReferenceStatus::ApproximateModel`]
    /// if a microphone-role model is reused as an approximation.
    pub fn attach_playback_single_bytes(
        &mut self,
        model_bytes: &[u8],
        backend: B,
        wake_word: &str,
    ) -> Result<(), RuntimeError> {
        let pb = SpotterEngine::from_single_bytes(model_bytes, backend, wake_word, false)?;
        self.attach_playback_engine(pb);
        Ok(())
    }

    /// Attaches an independent two-stage playback-reference decoder from in-memory `.ene` bytes.
    pub fn attach_playback_odyssey_bytes(
        &mut self,
        encoder_bytes: &[u8],
        head_bytes: &[u8],
        backend: B,
        wake_word: &str,
    ) -> Result<(), RuntimeError>
    where
        B: Clone,
    {
        let pb = SpotterEngine::from_odyssey_bytes(
            encoder_bytes,
            head_bytes,
            backend,
            wake_word,
            false,
        )?;
        self.attach_playback_engine(pb);
        Ok(())
    }

    /// Attaches an independent playback-reference [`SpotterEngine`].
    /// Never shares recurrent state with the microphone engine.
    /// Sets `StopEligibilityMode::Standalone { active: true }` on the reference decoder so
    /// bare speaker-spoken Stop utterances are detected even without a preceding wake word.
    pub fn attach_playback_engine(&mut self, mut pb: SpotterEngine<B>) {
        let status = match pb.profile().role {
            StreamRole::Playback => PlaybackReferenceStatus::Qualified,
            StreamRole::Input => PlaybackReferenceStatus::ApproximateModel,
        };
        pb.reducer_mut()
            .set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        self.playback_tracker.set_reference_status(status);
        self.playback_ref = Some(pb);
    }

    /// Attaches an optional 12-class AED model from in-memory `.ene` bytes.
    /// Does NOT automatically enable AED unless `aed_enabled` was explicitly set.
    pub fn attach_aed_bytes(
        &mut self,
        aed_bytes: &[u8],
        backend: B,
        batch_size: usize,
    ) -> Result<(), RuntimeError> {
        let aed = AedPipeline::from_bytes(aed_bytes, backend, batch_size)?;
        self.aed = Some(aed);
        Ok(())
    }

    /// Attaches an optional [`AedPipeline`]. Remains disabled until [`set_aed_enabled(true)`](Self::set_aed_enabled).
    pub fn attach_aed_pipeline(&mut self, aed: AedPipeline<B>) {
        self.aed = Some(aed);
    }

    #[inline]
    pub fn stop_configured(&self) -> bool {
        self.mic.stop_configured()
    }

    #[inline]
    pub fn playback_ref_status(&self) -> PlaybackReferenceStatus {
        self.playback_tracker.reference_status()
    }

    #[inline]
    pub fn set_playback_ref_status(&mut self, status: PlaybackReferenceStatus) {
        self.playback_tracker.set_reference_status(status);
    }

    #[inline]
    pub fn has_playback_ref_engine(&self) -> bool {
        self.playback_ref.is_some()
    }

    /// Returns true iff an independent playback-reference decoder is actively attached.
    #[inline]
    pub fn has_active_playback_ref(&self) -> bool {
        self.playback_ref.is_some()
    }

    /// Returns true iff BOTH an independent playback-reference decoder is actively attached AND
    /// a non-zero playback suppression window is configured. Never returns true merely because a
    /// policy window or status was configured without an attached render decoder.
    #[inline]
    pub fn is_render_veto_active(&self) -> bool {
        !self.muted && !self.client_state.alarm_active
            && self.playback_ref.as_ref().is_some_and(|pb| pb.reducer().has_active_heads())
            && has_veto_consumer(&self.mic, self.playback_tracker.policy())
    }

    #[inline]
    pub fn is_stop_enabled(&self) -> bool {
        self.mic.is_stop_enabled()
    }

    /// Gate individual classifiers. A completely idle decoder retains no signal history.
    pub fn set_heads(&mut self, wake: bool, stop: bool) -> Result<(), RuntimeError> {
        let was_active = self.mic.reducer().has_active_heads();
        self.mic.set_heads(wake, stop)?;
        if let Some(pb) = &mut self.playback_ref {
            let render_wake = wake && pb.reducer().wake_id().is_some();
            let render_stop = stop && pb.stop_configured();
            pb.set_heads(render_wake, render_stop)?;
        }
        if !stop {
            self.pending_held_stop = None;
        }
        if was_active != (wake || stop) {
            self.mic_samples_fed = 0;
            self.last_emitted_expired_hop = None;
            self.playback_tracker.advance_epoch();
        }
        Ok(())
    }

    /// Explicitly enables or disables native Stop evaluation on the microphone reducer.
    /// Fails closed with [`ProfileError::StopNotAvailable`] if `enabled == true` on a wake-only plan.
    pub fn set_stop_enabled(&mut self, enabled: bool) -> Result<(), ProfileError> {
        if enabled && !self.stop_configured() {
            return Err(ProfileError::StopNotAvailable);
        }
        self.set_heads(self.mic.reducer().is_wake_enabled(), enabled)
            .map_err(|_| ProfileError::StopNotAvailable)
    }

    /// Applies an explicit runtime threshold override for a named spotter (wake word or `"STOP"`).
    /// Fails closed on unknown spotter names or non-finite thresholds.
    pub fn set_spotter_threshold_override(
        &mut self,
        label: &str,
        accept: f32,
        notify: Option<f32>,
    ) -> Result<SpotterId, ProfileError> {
        self.mic
            .reducer_mut()
            .set_spotter_threshold_override(label, accept, notify)
    }

    /// Clears all per-spotter runtime threshold overrides.
    pub fn clear_spotter_threshold_overrides(&mut self) {
        self.mic.reducer_mut().clear_spotter_threshold_overrides();
    }

    /// Returns a complete capability/threshold snapshot for startup inspection and diagnostics.
    pub fn capabilities(&self) -> ModelCapabilities {
        self.mic.capabilities()
    }

    /// Returns the zero-allocation veto-vs-subthreshold telemetry counters for the current reply/stream.
    #[inline]
    pub fn reply_telemetry(&self) -> ReplyTelemetry {
        self.telemetry
    }

    /// Resets per-reply veto-vs-subthreshold telemetry counters.
    #[inline]
    pub fn reset_reply_telemetry(&mut self) {
        self.telemetry = ReplyTelemetry::default();
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.playback_tracker.epoch()
    }

    #[inline]
    pub fn reply_generation(&self) -> u64 {
        self.playback_tracker.reply_generation()
    }

    #[inline]
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    #[inline]
    pub fn is_aed_attached(&self) -> bool {
        self.aed.is_some()
    }

    #[inline]
    pub fn is_aed_enabled(&self) -> bool {
        self.aed_enabled && self.aed.is_some()
    }

    /// Enables or disables optional AED. Returns `true` iff AED is now active (attached & enabled).
    /// Disabling AED resets AED state so re-enabling never leaks stale recurrent/CMN history.
    pub fn set_aed_enabled(&mut self, enabled: bool) -> bool {
        if !enabled {
            self.aed_enabled = false;
            if let Some(ref mut aed) = self.aed {
                aed.reset();
            }
            self.ambient.reset();
            return false;
        }
        if self.aed.is_some() {
            self.aed_enabled = true;
            true
        } else {
            self.aed_enabled = false;
            false
        }
    }

    /// Sets per-class AED opt-in bitmask (`bit i => class i`) when AED is attached.
    /// Fails closed if AED is not attached.
    pub fn set_aed_class_mask(&mut self, mask: u32) -> Result<(), RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED class mask: no AED model attached".into(),
            ));
        };
        aed.set_enabled_class_mask(mask);
        Ok(())
    }

    /// Configures per-class AED opt-in by exact class names (case-insensitive).
    /// Fails closed if no AED model is attached or if any class name is unknown.
    pub fn set_aed_enabled_class_names(&mut self, names: &[&str]) -> Result<u32, RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED class names: no AED model attached".into(),
            ));
        };
        aed.set_enabled_class_names(names)
    }

    /// Sets the AED detection emission mode (`Immediate` default vs `IntervalEnd`).
    /// Fails closed if no AED model is attached.
    pub fn set_aed_emission_mode(&mut self, mode: AedEmissionMode) -> Result<(), RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED emission mode: no AED model attached".into(),
            ));
        };
        aed.set_emission_mode(mode);
        Ok(())
    }

    /// Sets a per-class AED re-emission cooldown in milliseconds by class name (case-insensitive).
    /// Fails closed if no AED model is attached or if `class_name` is unknown.
    pub fn set_aed_class_cooldown_ms(
        &mut self,
        class_name: &str,
        cooldown_ms: u32,
    ) -> Result<usize, RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED class cooldown: no AED model attached".into(),
            ));
        };
        aed.set_class_cooldown_by_name_ms(class_name, cooldown_ms)
    }

    /// Sets a uniform AED re-emission cooldown in milliseconds across all 12 classes.
    /// Fails closed if no AED model is attached.
    pub fn set_aed_all_class_cooldowns_ms(&mut self, cooldown_ms: u32) -> Result<(), RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED cooldown: no AED model attached".into(),
            ));
        };
        aed.set_all_class_cooldowns_ms(cooldown_ms);
        Ok(())
    }

    /// Configures the explicit opt-in cold-start digital-silence CMN floor guard (`None` = off).
    /// Fails closed if no AED model is attached or if guard parameters are invalid.
    pub fn set_aed_cmn_silence_guard(
        &mut self,
        guard: Option<AedCmnSilenceGuard>,
    ) -> Result<(), RuntimeError> {
        let Some(ref mut aed) = self.aed else {
            return Err(RuntimeError::Pipeline(
                "cannot set AED CMN silence guard: no AED model attached".into(),
            ));
        };
        aed.set_cmn_silence_guard(guard)
    }

    #[inline]
    pub fn set_aed_use_shared_mic_tap(&mut self, shared: bool) {
        self.aed_use_shared_mic_tap = shared;
    }

    #[inline]
    pub fn mic_profile(&self) -> &BundleProfile {
        self.mic.profile()
    }

    #[inline]
    pub fn mic_reducer(&self) -> &WakeReducer {
        self.mic.reducer()
    }

    #[inline]
    pub fn mic_reducer_mut(&mut self) -> &mut WakeReducer {
        self.mic.reducer_mut()
    }

    #[inline]
    pub fn mic_step_hops(&self) -> usize {
        self.mic.step_hops()
    }

    #[inline]
    pub fn selected_wake_name(&self) -> &str {
        self.mic.selected_wake_name()
    }

    /// Switches the active wake word on the mic (and playback-ref if matching) and resets state.
    pub fn select_wake_word(&mut self, label: &str) -> Result<SpotterId, ProfileError> {
        let id = self.mic.select_wake_word(label)?;
        if let Some(ref mut pb) = self.playback_ref {
            if pb.has_wake_word(label) {
                pb.select_wake_word(label)?;
            } else {
                pb.reset();
            }
        }
        self.mic_samples_fed = 0;
        self.last_emitted_expired_hop = None;
        self.pending_held_stop = None;
        self.playback_tracker.advance_epoch();
        Ok(id)
    }

    pub fn set_client_state(&mut self, state: SpotterClientState) {
        let entering_alarm = state.alarm_active && !self.client_state.alarm_active;
        self.client_state = state;
        if entering_alarm {
            if let Some(ref mut pb) = self.playback_ref {
                pb.reset();
            }
            self.playback_tracker.advance_epoch();
        }
    }

    #[inline]
    pub fn client_state(&self) -> SpotterClientState {
        self.client_state
    }

    /// Reconciles an external [`PairedRenderVerdict`] (from [`PairedRenderFilter`]) onto a
    /// [`UniversalStepOutput`] and updates [`ReplyTelemetry`] atomically (zero heap allocations).
    ///
    /// Keeps `effective_wake_accepted`, `effective_stop_accepted`, `wake_suppression`,
    /// `stop_suppression` (preserving exact `SuppressedWakeCascade` vs `PlaybackSuppressed`),
    /// `wake_attribution`, `stop_attribution`, and `reply_telemetry()` 100% synchronized,
    /// including bounded retrospective Stop hold (`stop_held`, `released_stop`,
    /// `retroactively_vetoed_stop`).
    pub fn apply_paired_render_verdict(
        &mut self,
        out: &mut UniversalStepOutput,
        verdict: PairedRenderVerdict,
        ref_status: PlaybackReferenceStatus,
    ) {
        if verdict.render_hit {
            self.telemetry.render_hits = self.telemetry.render_hits.saturating_add(1);
        }
        if verdict.wake_veto {
            let was_accepted = out.effective_wake_accepted;
            out.wake_suppression = SuppressionDecision {
                veto_full: true,
                veto_speculative: true,
                reason: RejectionReason::PlaybackSuppressed,
                reference_status: ref_status,
                playback_age_ms: verdict.age_ms,
                playback_delta_ms: verdict.delta_ms,
            };
            out.effective_wake_accepted = false;
            out.wake_attribution = classify_attribution(&out.decision.wake, &out.wake_suppression);
            if was_accepted {
                self.telemetry.wake_accepted = self.telemetry.wake_accepted.saturating_sub(1);
                self.telemetry.wake_vetoed = self.telemetry.wake_vetoed.saturating_add(1);
            }
        }
        if verdict.stop_held {
            // Stop is deferred pending retrospective_hold_ms: do NOT count as accepted or vetoed yet.
            if out.effective_stop_accepted {
                self.telemetry.stop_accepted = self.telemetry.stop_accepted.saturating_sub(1);
            }
            out.effective_stop_accepted = false;
        }
        if let Some(released) = verdict.released_stop {
            self.telemetry.stop_accepted = self.telemetry.stop_accepted.saturating_add(1);
            if released.score > self.telemetry.peak_stop_accepted {
                self.telemetry.peak_stop_accepted = released.score;
            }
        }
        if let Some(vetoed) = verdict.retroactively_vetoed_stop {
            self.telemetry.stop_vetoed_window = self.telemetry.stop_vetoed_window.saturating_add(1);
            if vetoed.score > self.telemetry.peak_stop_vetoed {
                self.telemetry.peak_stop_vetoed = vetoed.score;
            }
        }
        if verdict.stop_veto && (verdict.retroactively_vetoed_stop.is_none() || out.effective_stop_accepted) {
            let was_accepted = out.effective_stop_accepted;
            let reason = match verdict.stop_reason {
                RejectionReason::SuppressedWakeCascade => RejectionReason::SuppressedWakeCascade,
                _ => RejectionReason::PlaybackSuppressed,
            };
            out.stop_suppression = SuppressionDecision {
                veto_full: true,
                veto_speculative: true,
                reason,
                reference_status: ref_status,
                playback_age_ms: verdict.age_ms,
                playback_delta_ms: verdict.delta_ms,
            };
            out.effective_stop_accepted = false;
            out.stop_attribution = classify_attribution(&out.decision.stop, &out.stop_suppression);
            if was_accepted {
                self.telemetry.stop_accepted = self.telemetry.stop_accepted.saturating_sub(1);
                match reason {
                    RejectionReason::SuppressedWakeCascade => {
                        self.telemetry.stop_vetoed_cascade =
                            self.telemetry.stop_vetoed_cascade.saturating_add(1);
                    }
                    _ => {
                        self.telemetry.stop_vetoed_window =
                            self.telemetry.stop_vetoed_window.saturating_add(1);
                    }
                }
                if out.decision.stop.score > self.telemetry.peak_stop_vetoed {
                    self.telemetry.peak_stop_vetoed = out.decision.stop.score;
                }
            }
        }
    }

    /// Reconciles an off-step [`PairedRenderVerdict`] (on 20 ms frames where the mic decoder did
    /// not emit a neural step) onto [`ReplyTelemetry`] with zero heap allocations.
    ///
    /// Keeps `render_hits`, `stop_accepted`, `stop_vetoed_window`, `peak_stop_accepted`, and
    /// `peak_stop_vetoed` accurate when a held Stop releases or is retroactively vetoed off-step.
    pub fn record_off_step_paired_render_verdict(
        &mut self,
        verdict: PairedRenderVerdict,
        _ref_status: PlaybackReferenceStatus,
    ) {
        if verdict.render_hit {
            self.telemetry.render_hits = self.telemetry.render_hits.saturating_add(1);
        }
        if let Some(released) = verdict.released_stop {
            self.telemetry.stop_accepted = self.telemetry.stop_accepted.saturating_add(1);
            if released.score > self.telemetry.peak_stop_accepted {
                self.telemetry.peak_stop_accepted = released.score;
            }
        }
        if let Some(vetoed) = verdict.retroactively_vetoed_stop {
            self.telemetry.stop_vetoed_window = self.telemetry.stop_vetoed_window.saturating_add(1);
            if vetoed.score > self.telemetry.peak_stop_vetoed {
                self.telemetry.peak_stop_vetoed = vetoed.score;
            }
        }
    }

    #[inline]
    pub fn set_stop_eligibility(&mut self, mode: StopEligibilityMode) {
        self.mic.reducer_mut().set_stop_eligibility(mode);
    }

    #[inline]
    pub fn set_service_context(&mut self, ctx: ServiceContext) {
        self.mic.reducer_mut().set_service_context(ctx);
    }

    pub fn set_owner_stop_override(&mut self, ov: Option<StopOverride>) -> Result<(), ProfileError> {
        self.mic.reducer_mut().set_owner_stop_override(ov)
    }

    #[inline]
    pub fn set_aec_telemetry(&mut self, aec_active: bool, dropped_frames: u32) {
        self.aec_active = aec_active;
        self.dropped_frames = dropped_frames;
    }

    /// Starts a new reply playback generation, invalidating stale playback detections
    /// and resetting per-reply veto/subthreshold telemetry counters.
    pub fn start_reply(&mut self) -> u64 {
        if let Some(ref mut pb) = self.playback_ref {
            pb.reset();
        }
        self.telemetry = ReplyTelemetry::default();
        self.pending_held_stop = None;
        self.playback_tracker.start_reply()
    }

    /// Ends the current reply playback generation and clears playback speech marks.
    pub fn end_reply(&mut self) {
        if let Some(ref mut pb) = self.playback_ref {
            pb.reset();
        }
        // No callback here: deliver on the next mic feed unless inhibited first.
        if let Some(held) = &mut self.pending_held_stop {
            held.deadline_ms = 0;
        }
        self.playback_tracker.end_reply();
    }

    /// Records a real synthesizer-supplied TTS speech mark aligned to the input sample timeline.
    pub fn record_speech_mark(&mut self, mark: SpeechMark) {
        let ep = self.playback_tracker.epoch();
        self.playback_tracker.record_speech_mark(ep, mark);
    }

    /// Manually records an external playback-reference detection (e.g. from host paired-render).
    pub fn record_external_playback_detection(&mut self, timestamp_ms: u64) {
        let ep = self.playback_tracker.epoch();
        let gen = self.playback_tracker.reply_generation();
        self.playback_tracker
            .record_playback_detection(ep, gen, timestamp_ms);
    }

    /// Arms the opt-in RAM-only diagnostic ring (`ttl_ms = None` defaults to 10 minutes).
    pub fn arm_diagnostics(&mut self, now_ms: u64, ttl_ms: Option<u64>) -> u64 {
        let sid = self.diagnostics.arm(now_ms, ttl_ms);
        self.active_diag_session = sid;
        sid
    }

    /// Disables and wipes the RAM-only diagnostic ring immediately.
    pub fn clear_diagnostics(&mut self) {
        self.diagnostics.clear();
        self.active_diag_session = 0;
    }

    /// Tags the latest diagnostic entry with a manual owner tag.
    pub fn tag_latest_diagnostic(&mut self, now_ms: u64, tag: OwnerTag) -> bool {
        self.diagnostics
            .tag_latest(self.active_diag_session, now_ms, tag)
    }

    /// Copies current RAM-only diagnostic entries in chronological order into `out`.
    pub fn diagnostics_snapshot(&self, out: &mut Vec<DiagnosticEntry>) {
        self.diagnostics.snapshot(out);
    }

    /// Applies physical mute / privacy transition semantics:
    /// resets all recurrent/frontend states, advances the timeline epoch, and wipes RAM diagnostics.
    /// While muted, all audio feed methods return immediately without running inference.
    pub fn set_muted(&mut self, muted: bool) {
        if self.muted == muted {
            return;
        }
        self.muted = muted;
        self.reset();
    }

    /// Handles a stream discontinuity (e.g. XRUN gap, route change, clock jump):
    /// resets mic, playback-reference, and ambient recurrent/framing states and advances the epoch.
    pub fn notify_discontinuity(&mut self) {
        self.reset();
    }

    /// Full session reset (recurrent states, frontend buffers, reducer, playback epoch, diagnostics).
    pub fn reset(&mut self) {
        self.playback_tracker.advance_epoch();
        self.clear_diagnostics();
        self.telemetry = ReplyTelemetry::default();
        self.mic.reset();
        if let Some(ref mut pb) = self.playback_ref {
            pb.reset();
        }
        if let Some(ref mut aed) = self.aed {
            aed.reset();
        }
        self.ambient.reset();
        self.mic_samples_fed = 0;
        self.last_emitted_expired_hop = None;
        self.pending_held_stop = None;
    }

    /// Maps a [`DetectionEvent`] to its human-readable spotter or AED class label (control plane).
    pub fn event_label(&self, ev: &DetectionEvent) -> &str {
        match ev.kind {
            DetectionEventKind::AedDetected | DetectionEventKind::AedNearMiss => self
                .aed
                .as_ref()
                .and_then(|a| a.class_name(ev.spotter_or_class_id as usize))
                .unwrap_or("unknown_aed"),
            DetectionEventKind::PlaybackReferenceHit => self
                .playback_ref
                .as_ref()
                .and_then(|pb| pb.profile().spotters.get(ev.spotter_or_class_id as usize))
                .map(|s| s.name.as_str())
                .unwrap_or("playback_ref"),
            DetectionEventKind::AwakeExpired => "AWAKE_TIMEOUT",
            _ => self
                .mic
                .profile()
                .spotters
                .get(ev.spotter_or_class_id as usize)
                .map(|s| s.name.as_str())
                .unwrap_or("unknown_spotter"),
        }
    }

    /// Feeds aligned post-processing 16 kHz mono `i16` speaker-reference PCM into the independent
    /// playback-reference decoder (zero heap allocations).
    ///
    /// Playback detections NEVER trigger user wake/Stop commands; they only update
    /// [`PlaybackTracker`] and emit [`DetectionEventKind::PlaybackReferenceHit`].
    /// If an opt-in bounded retrospective Stop hold (`retrospective_hold_ms > 0`, an independent
    /// local engineering control, NOT Amazon WWM behavior) is active and
    /// `timestamp_ms <= held.deadline_ms`, a render hit retroactively vetoes the held Stop.
    /// Skipped whenever muted or a ringing alarm (`alarm_active == true`) is active.
    /// Returns the number of playback-reference hits recorded.
    pub fn feed_playback_ref<F>(
        &mut self,
        samples: &[i16],
        timestamp_ms: u64,
        mut on_event: F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(DetectionEvent),
    {
        // This explicit feed also serves v1 reference-hit diagnostics and
        // speculative suppression, even when there is no full-accept veto.
        if self.muted || self.client_state.alarm_active || !self.mic.reducer().has_active_heads() {
            return Ok(0);
        }
        let Some(ref mut pb) = self.playback_ref else {
            return Ok(0);
        };
        let props = ClientPropertySet::from_client_state(self.client_state);
        let epoch = self.playback_tracker.epoch();
        let gen = self.playback_tracker.reply_generation();
        let ref_status = self.playback_tracker.reference_status();
        let window_enabled = self.playback_tracker.policy().mode == SuppressionMode::StrictShow
            && self.playback_tracker.policy().effective_window_ms("STOP").unwrap_or(0) > 0;
        let mut hits = 0usize;
        let origin_ms = timestamp_ms.saturating_sub(pb.samples_fed() / 16);
        pb.push_pcm_i16_each(samples, props.as_slice(), |dec| {
            let timestamp_ms = origin_ms.saturating_add(dec.decision_sample / 16);
            let wake_hit = dec.wake.accepted;
            let stop_hit = dec.stop.accepted;
            if wake_hit || stop_hit {
                hits += 1;
                self.telemetry.render_hits = self.telemetry.render_hits.saturating_add(1);
                self.playback_tracker
                    .record_playback_detection(epoch, gen, timestamp_ms);
                let cand = if stop_hit { dec.stop } else { dec.wake };
                on_event(DetectionEvent {
                    kind: DetectionEventKind::PlaybackReferenceHit,
                    epoch,
                    reply_generation: gen,
                    decision_hop: dec.decision_hop,
                    decision_sample: dec.decision_sample,
                    timestamp_ms,
                    spotter_or_class_id: cand.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                    score: cand.score,
                    raw_score: cand.raw_score,
                    threshold: cand.accept_threshold,
                    rejection: RejectionReason::None,
                    reference_status: ref_status,
                    playback_age_ms: Some(0),
                    alignment: cand.alignment,
                });
                if window_enabled {
                    if let Some(held) = self.pending_held_stop {
                        if timestamp_ms <= held.deadline_ms {
                            self.pending_held_stop = None;
                            self.telemetry.stop_vetoed_window =
                                self.telemetry.stop_vetoed_window.saturating_add(1);
                            if held.score > self.telemetry.peak_stop_vetoed {
                                self.telemetry.peak_stop_vetoed = held.score;
                            }
                            on_event(DetectionEvent {
                                kind: DetectionEventKind::StopSuppressed,
                                epoch,
                                reply_generation: gen,
                                decision_hop: held.decision_hop,
                                decision_sample: held.decision_sample,
                                timestamp_ms: held.timestamp_ms,
                                spotter_or_class_id: held.spotter_id,
                                score: held.score,
                                raw_score: held.raw_score,
                                threshold: held.threshold,
                                rejection: RejectionReason::PlaybackSuppressed,
                                reference_status: ref_status,
                                playback_age_ms: Some(0),
                                alignment: None,
                            });
                        }
                    }
                }
            }
        })?;
        Ok(hits)
    }

    /// Feeds 16 kHz mono `i16` processed microphone PCM with zero heap allocations.
    ///
    /// - `now_ms`: timestamp in milliseconds at the start of `samples`.
    /// - Evaluates wake + Stop in one neural pass, preserves exact off-step `AwakeExpired`
    ///   transitions regardless of chunking, applies [`PlaybackTracker`] suppression,
    ///   classifies veto vs subthreshold attribution, updates [`ReplyTelemetry`], optionally
    ///   drives AED via the shared 20-bin LFBE tap, and records opt-in RAM diagnostics.
    pub fn feed_mic_pcm_each<S, E>(
        &mut self,
        samples: &[i16],
        now_ms: u64,
        mut on_step: S,
        mut on_event: E,
    ) -> Result<(), RuntimeError>
    where
        S: FnMut(UniversalStepOutput),
        E: FnMut(DetectionEvent),
    {
        if self.muted {
            return Ok(());
        }
        let props = ClientPropertySet::from_client_state(self.client_state);
        let is_alert = self.client_state.alarm_active;
        let run_shared_aed = self.aed_enabled && self.aed_use_shared_mic_tap
            && self.aed.as_ref().is_some_and(|aed| aed.enabled_class_mask() != 0);
        if !run_shared_aed && !self.mic.reducer().has_active_heads() {
            return Ok(());
        }
        let aed_apply_cmn = self.aed_apply_cmn;
        let epoch = self.playback_tracker.epoch();
        let gen = self.playback_tracker.reply_generation();
        let aec_active = self.aec_active;
        let dropped_frames = self.dropped_frames;
        let diag_sid = self.active_diag_session;
        let render_decoder_attached = self.playback_ref.is_some();
        let render_veto_active = self.is_render_veto_active();
        let hold_ms = self.playback_tracker.policy().retrospective_hold_ms;
        let hold_armed = hold_ms > 0 && render_veto_active
            && self.playback_tracker.policy().effective_window_ms("STOP").unwrap_or(0) > 0;
        let ref_status_now = self.playback_tracker.reference_status();

        // Check both feed boundaries and intermediate hops: a long feed may
        // create and expire a hold in the same call.
        let release_due = |time: u64, pending: &mut Option<HeldStopMetadata>,
                           telemetry: &mut ReplyTelemetry, on_event: &mut E| {
            if let Some(held) = pending.filter(|h| is_alert || time >= h.deadline_ms) {
                *pending = None;
                telemetry.stop_accepted = telemetry.stop_accepted.saturating_add(1);
                telemetry.peak_stop_accepted = telemetry.peak_stop_accepted.max(held.score);
                on_event(DetectionEvent {
                    kind: DetectionEventKind::StopAccepted,
                    epoch,
                    reply_generation: gen,
                    decision_hop: held.decision_hop,
                    decision_sample: held.decision_sample,
                    timestamp_ms: held.timestamp_ms,
                    spotter_or_class_id: held.spotter_id,
                    score: held.score,
                    raw_score: held.raw_score,
                    threshold: held.threshold,
                    rejection: RejectionReason::None,
                    reference_status: ref_status_now,
                    playback_age_ms: None,
                    alignment: None,
                });
            }
        };
        release_due(now_ms, &mut self.pending_held_stop, &mut self.telemetry, &mut on_event);

        let spf = self.mic.profile().samples_per_hop();
        let hop_ms = self.mic.profile().hop_ms as u64;
        let samples_per_ms = (self.mic.profile().sample_rate as u64 / 1000).max(1);
        let epoch_origin_ms = now_ms.saturating_sub(self.mic_samples_fed / samples_per_ms);

        let mic = &mut self.mic;
        let tracker = &mut self.playback_tracker;
        let aed_opt = &mut self.aed;
        let diagnostics = &mut self.diagnostics;
        let telemetry = &mut self.telemetry;
        let pending_held_stop = &mut self.pending_held_stop;
        let last_emitted_expired_hop = &mut self.last_emitted_expired_hop;

        // Avoid borrowing `mic` immutably inside the closure by copying wake word stack-locally.
        let mut wake_name_buf = [0u8; 32];
        let wake_name_len = {
            let b = mic.selected_wake_name().as_bytes();
            let n = b.len().min(wake_name_buf.len());
            wake_name_buf[..n].copy_from_slice(&b[..n]);
            n
        };
        let wake_word = core::str::from_utf8(&wake_name_buf[..wake_name_len]).unwrap_or("WAKE");

        let mut hop = mic.total_hops();
        let res = mic.push_pcm_hops(
            samples,
            props.as_slice(),
            run_shared_aed,
            |hop_pcm, lfbe20, off_step_expired, maybe_dec| {
                hop += 1;
                let now_ms = epoch_origin_ms.saturating_add(hop.saturating_mul(hop_ms));
                release_due(now_ms, pending_held_stop, telemetry, &mut on_event);
                if let Some(lfbe20) = lfbe20 {
                    if let Some(aed_pipe) = aed_opt.as_mut() {
                        aed_pipe.push_pcm_i16_frame_energy(hop_pcm);
                        if let Some(summary) =
                            aed_pipe.push_lfbe20_zero_alloc(lfbe20, aed_apply_cmn)?
                        {
                            emit_aed_events(
                                &summary,
                                epoch,
                                gen,
                                now_ms,
                                tracker.reference_status(),
                                &mut on_event,
                            );
                        }
                    }
                }

                // Case 6: emit exact off-step AwakeExpired immediately on its exact hop regardless of chunking.
                if let Some(exp_hop) = off_step_expired {
                    let exp_sample = exp_hop.saturating_mul(spf);
                    let exp_ts = epoch_origin_ms.saturating_add(exp_hop.saturating_mul(hop_ms));
                    *last_emitted_expired_hop = Some(exp_hop);
                    on_event(DetectionEvent {
                        kind: DetectionEventKind::AwakeExpired,
                        epoch,
                        reply_generation: gen,
                        decision_hop: exp_hop,
                        decision_sample: exp_sample,
                        timestamp_ms: exp_ts,
                        spotter_or_class_id: u32::MAX,
                        score: 0.0,
                        raw_score: 0.0,
                        threshold: 0.0,
                        rejection: RejectionReason::None,
                        reference_status: tracker.reference_status(),
                        playback_age_ms: None,
                        alignment: None,
                    });
                }

                let Some(dec) = maybe_dec else {
                    return Ok(());
                };

                // Emit AwakeExpired on-step if it fired on this step (skip if already emitted off-step).
                if let Some(exp_hop) = dec.expired_at_hop {
                    if *last_emitted_expired_hop != Some(exp_hop) {
                        let exp_sample = exp_hop.saturating_mul(spf);
                        let exp_ts =
                            epoch_origin_ms.saturating_add(exp_hop.saturating_mul(hop_ms));
                        *last_emitted_expired_hop = Some(exp_hop);
                        on_event(DetectionEvent {
                            kind: DetectionEventKind::AwakeExpired,
                            epoch,
                            reply_generation: gen,
                            decision_hop: exp_hop,
                            decision_sample: exp_sample,
                            timestamp_ms: exp_ts,
                            spotter_or_class_id: u32::MAX,
                            score: 0.0,
                            raw_score: 0.0,
                            threshold: 0.0,
                            rejection: RejectionReason::None,
                            reference_status: tracker.reference_status(),
                            playback_age_ms: None,
                            alignment: None,
                        });
                    }
                }

                // Evaluate playback suppression only when a candidate reached accept or notify.
                let wake_sup = if dec.wake.accepted || dec.wake.notified {
                    tracker.evaluate_wake(
                        wake_word,
                        dec.decision_hop,
                        now_ms,
                        dec.decision_sample,
                        dec.wake.accepted,
                    )
                } else {
                    SuppressionDecision {
                        veto_full: false,
                        veto_speculative: false,
                        reason: RejectionReason::None,
                        reference_status: tracker.reference_status(),
                        playback_age_ms: None,
                        playback_delta_ms: None,
                    }
                };

                let stop_sup = if dec.stop.accepted || dec.stop.notified {
                    tracker.evaluate_stop(
                        dec.decision_hop,
                        now_ms,
                        dec.decision_sample,
                        dec.stop.accepted,
                        is_alert,
                    )
                } else {
                    SuppressionDecision {
                        veto_full: false,
                        veto_speculative: false,
                        reason: RejectionReason::None,
                        reference_status: tracker.reference_status(),
                        playback_age_ms: None,
                        playback_delta_ms: None,
                    }
                };

                let eff_wake_accepted = dec.wake.accepted && !wake_sup.veto_full;
                let raw_eff_stop_accepted = dec.stop.accepted && !stop_sup.veto_full;
                let defer_stop = raw_eff_stop_accepted && !is_alert && hold_armed;
                let eff_stop_accepted = raw_eff_stop_accepted && !defer_stop;
                let wake_attribution = classify_attribution(&dec.wake, &wake_sup);
                let stop_attribution = classify_attribution(&dec.stop, &stop_sup);
                let stop_margin = if dec.stop.spotter_id.is_some()
                    && dec.stop.score.is_finite()
                    && dec.stop.accept_threshold.is_finite()
                {
                    dec.stop.score - dec.stop.accept_threshold
                } else {
                    f32::NEG_INFINITY
                };

                // Update zero-allocation veto-vs-subthreshold telemetry counters.
                telemetry.steps = telemetry.steps.saturating_add(1);
                if dec.wake.score.is_finite() && dec.wake.score > telemetry.peak_wake_score {
                    telemetry.peak_wake_score = dec.wake.score;
                }
                match wake_attribution {
                    CandidateAttribution::Accepted => {
                        telemetry.wake_accepted = telemetry.wake_accepted.saturating_add(1);
                    }
                    CandidateAttribution::VetoedByPlaybackWindow
                    | CandidateAttribution::VetoedBySuppressedWakeCascade => {
                        telemetry.wake_vetoed = telemetry.wake_vetoed.saturating_add(1);
                    }
                    CandidateAttribution::SubthresholdNearMiss
                    | CandidateAttribution::SubthresholdSilent => {
                        telemetry.wake_subthreshold = telemetry.wake_subthreshold.saturating_add(1);
                    }
                    _ => {}
                }
                if defer_stop {
                    pending_held_stop.get_or_insert(HeldStopMetadata {
                        spotter_id: dec.stop.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                        decision_hop: dec.decision_hop,
                        decision_sample: dec.decision_sample,
                        timestamp_ms: now_ms,
                        score: dec.stop.score,
                        raw_score: dec.stop.raw_score,
                        threshold: dec.stop.accept_threshold,
                        deadline_ms: now_ms.saturating_add(hold_ms as u64),
                    });
                } else {
                    match stop_attribution {
                        CandidateAttribution::Accepted => {
                            telemetry.stop_accepted = telemetry.stop_accepted.saturating_add(1);
                            if dec.stop.score > telemetry.peak_stop_accepted {
                                telemetry.peak_stop_accepted = dec.stop.score;
                            }
                        }
                        CandidateAttribution::VetoedByPlaybackWindow => {
                            telemetry.stop_vetoed_window =
                                telemetry.stop_vetoed_window.saturating_add(1);
                            if dec.stop.score > telemetry.peak_stop_vetoed {
                                telemetry.peak_stop_vetoed = dec.stop.score;
                            }
                        }
                        CandidateAttribution::VetoedBySuppressedWakeCascade => {
                            telemetry.stop_vetoed_cascade =
                                telemetry.stop_vetoed_cascade.saturating_add(1);
                            if dec.stop.score > telemetry.peak_stop_vetoed {
                                telemetry.peak_stop_vetoed = dec.stop.score;
                            }
                        }
                        CandidateAttribution::SubthresholdNearMiss
                        | CandidateAttribution::SubthresholdSilent => {
                            telemetry.stop_subthreshold =
                                telemetry.stop_subthreshold.saturating_add(1);
                            if dec.stop.score > telemetry.peak_stop_subthreshold {
                                telemetry.peak_stop_subthreshold = dec.stop.score;
                            }
                            if stop_margin > telemetry.best_stop_subthreshold_margin {
                                telemetry.best_stop_subthreshold_margin = stop_margin;
                            }
                        }
                        _ => {}
                    }
                }

                if diagnostics.is_active()
                    && (dec.wake.accepted
                        || dec.wake.notified
                        || dec.stop.accepted
                        || dec.stop.notified)
                {
                    let _ = diagnostics.record(
                        diag_sid,
                        now_ms,
                        &dec,
                        &stop_sup,
                        aec_active,
                        dropped_frames,
                    );
                }

                // Emit typed wake event.
                if dec.wake.accepted {
                    let kind = if eff_wake_accepted {
                        DetectionEventKind::WakeAccepted
                    } else {
                        DetectionEventKind::WakeSuppressed
                    };
                    on_event(DetectionEvent {
                        kind,
                        epoch,
                        reply_generation: gen,
                        decision_hop: dec.decision_hop,
                        decision_sample: dec.decision_sample,
                        timestamp_ms: now_ms,
                        spotter_or_class_id: dec.wake.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                        score: dec.wake.score,
                        raw_score: dec.wake.raw_score,
                        threshold: dec.wake.accept_threshold,
                        rejection: if eff_wake_accepted {
                            RejectionReason::None
                        } else {
                            wake_sup.reason
                        },
                        reference_status: wake_sup.reference_status,
                        playback_age_ms: wake_sup.playback_age_ms,
                        alignment: dec.wake.alignment,
                    });
                } else if dec.wake.notified && !dec.wake.locked_out {
                    let kind = if wake_sup.veto_speculative {
                        DetectionEventKind::WakeSuppressed
                    } else {
                        DetectionEventKind::WakeNotified
                    };
                    on_event(DetectionEvent {
                        kind,
                        epoch,
                        reply_generation: gen,
                        decision_hop: dec.decision_hop,
                        decision_sample: dec.decision_sample,
                        timestamp_ms: now_ms,
                        spotter_or_class_id: dec.wake.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                        score: dec.wake.score,
                        raw_score: dec.wake.raw_score,
                        threshold: dec.wake.notify_threshold.unwrap_or(dec.wake.accept_threshold),
                        rejection: if wake_sup.veto_speculative {
                            wake_sup.reason
                        } else {
                            RejectionReason::NotifyOnly
                        },
                        reference_status: wake_sup.reference_status,
                        playback_age_ms: wake_sup.playback_age_ms,
                        alignment: None,
                    });
                }

                // Emit typed Stop event (deferred if `defer_stop == true` under retrospective_hold_ms).
                if dec.stop.accepted && !defer_stop {
                    let kind = if eff_stop_accepted {
                        DetectionEventKind::StopAccepted
                    } else {
                        DetectionEventKind::StopSuppressed
                    };
                    on_event(DetectionEvent {
                        kind,
                        epoch,
                        reply_generation: gen,
                        decision_hop: dec.decision_hop,
                        decision_sample: dec.decision_sample,
                        timestamp_ms: now_ms,
                        spotter_or_class_id: dec.stop.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                        score: dec.stop.score,
                        raw_score: dec.stop.raw_score,
                        threshold: dec.stop.accept_threshold,
                        rejection: if eff_stop_accepted {
                            RejectionReason::None
                        } else {
                            stop_sup.reason
                        },
                        reference_status: stop_sup.reference_status,
                        playback_age_ms: stop_sup.playback_age_ms,
                        alignment: dec.stop.alignment,
                    });
                } else if !defer_stop && dec.stop.notified && !dec.stop.locked_out {
                    let kind = if stop_sup.veto_speculative {
                        DetectionEventKind::StopSuppressed
                    } else {
                        DetectionEventKind::StopNotified
                    };
                    on_event(DetectionEvent {
                        kind,
                        epoch,
                        reply_generation: gen,
                        decision_hop: dec.decision_hop,
                        decision_sample: dec.decision_sample,
                        timestamp_ms: now_ms,
                        spotter_or_class_id: dec.stop.spotter_id.map_or(u32::MAX, |id| id.0 as u32),
                        score: dec.stop.score,
                        raw_score: dec.stop.raw_score,
                        threshold: dec.stop.notify_threshold.unwrap_or(dec.stop.accept_threshold),
                        rejection: if stop_sup.veto_speculative {
                            stop_sup.reason
                        } else {
                            RejectionReason::NotifyOnly
                        },
                        reference_status: stop_sup.reference_status,
                        playback_age_ms: stop_sup.playback_age_ms,
                        alignment: None,
                    });
                }

                on_step(UniversalStepOutput {
                    decision: dec,
                    wake_suppression: wake_sup,
                    stop_suppression: stop_sup,
                    wake_attribution,
                    stop_attribution,
                    stop_margin,
                    effective_wake_accepted: eff_wake_accepted,
                    effective_stop_accepted: eff_stop_accepted,
                    render_decoder_attached,
                    render_veto_active,
                    epoch,
                    reply_generation: gen,
                    timestamp_ms: now_ms,
                    muted: false,
                });
                Ok(())
            },
        );
        self.mic_samples_fed = self.mic_samples_fed.saturating_add(samples.len() as u64);
        res
    }

    /// Feeds un-enhanced 16 kHz mono `i16` ambient PCM into the independent optional AED tap
    /// with zero heap allocations.
    ///
    /// When AED is disabled (the default) or unattached, or when muted, returns immediately
    /// without running any FFT or neural inference.
    pub fn feed_ambient_pcm_each<A, E>(
        &mut self,
        samples: &[i16],
        now_ms: u64,
        mut on_summary: A,
        mut on_event: E,
    ) -> Result<(), RuntimeError>
    where
        A: FnMut(AedFrameSummary),
        E: FnMut(DetectionEvent),
    {
        if self.muted || !self.aed_enabled {
            return Ok(());
        }
        let Some(ref mut aed_pipe) = self.aed else {
            return Ok(());
        };
        let epoch = self.playback_tracker.epoch();
        let gen = self.playback_tracker.reply_generation();
        let ref_status = self.playback_tracker.reference_status();
        self.ambient.feed(aed_pipe, self.aed_apply_cmn, samples, now_ms, |summary, time| {
            emit_aed_events(&summary, epoch, gen, time, ref_status, &mut on_event);
            on_summary(summary);
        })
    }

    #[inline]
    pub fn machine_state(&self) -> WakeMachineState {
        self.mic.reducer().machine_state()
    }
}

/// Independent acoustic event detector. No wake or Stop network is loaded.
/// Starts disabled; enable classes with [`Self::set_aed_class_mask`].
pub struct AedStream<B: EneBackend> {
    pipeline: AedPipeline<B>,
    ambient: AmbientFrames,
    epoch: u64,
}

impl<B: EneBackend> AedStream<B> {
    pub fn from_bytes(plan: &[u8], backend: B, batch_size: usize) -> Result<Self, RuntimeError> {
        let mut pipeline = AedPipeline::from_bytes(plan, backend, batch_size)?;
        pipeline.set_enabled_class_mask(0);
        Ok(Self { pipeline, ambient: AmbientFrames::new(), epoch: 1 })
    }

    /// Disabling all classes drops pending batches and any retained signal.
    pub fn set_aed_class_mask(&mut self, mask: u32) -> Result<(), RuntimeError> {
        if mask >> AED_NUM_CLASSES != 0 {
            return Err(RuntimeError::Pipeline("unsupported AED class mask".into()));
        }
        if mask == 0 && self.pipeline.enabled_class_mask() != 0 {
            self.reset();
        }
        self.pipeline.set_enabled_class_mask(mask);
        Ok(())
    }

    /// Forget the audio timeline and decision state, keeping the selected classes.
    pub fn reset(&mut self) {
        self.ambient.reset();
        self.pipeline.reset();
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Feed 16 kHz mono PCM with the timestamp of the first sample in the slice.
    pub fn feed_ambient_pcm_each<A, E>(
        &mut self,
        samples: &[i16],
        now_ms: u64,
        mut on_summary: A,
        mut on_event: E,
    ) -> Result<(), RuntimeError>
    where
        A: FnMut(AedFrameSummary),
        E: FnMut(DetectionEvent),
    {
        let epoch = self.epoch;
        self.ambient.feed(&mut self.pipeline, true, samples, now_ms, |summary, time| {
            emit_aed_events(
                &summary, epoch, 0, time, PlaybackReferenceStatus::Unavailable, &mut on_event,
            );
            on_summary(summary);
        })
    }
}

struct AmbientFrames {
    frontend: SharedAudioFrontEnd,
    pcm: [i16; FRAME_LEN + 320],
    used: usize,
    hops: u64,
}

impl AmbientFrames {
    fn new() -> Self {
        Self {
            frontend: SharedAudioFrontEnd::new(),
            pcm: [0; FRAME_LEN + 320],
            used: 0,
            hops: 0,
        }
    }

    fn reset(&mut self) {
        self.frontend.reset_signal();
        self.pcm.fill(0);
        self.used = 0;
        self.hops = 0;
    }

    fn feed<B: EneBackend>(
        &mut self,
        pipeline: &mut AedPipeline<B>,
        apply_cmn: bool,
        mut samples: &[i16],
        now_ms: u64,
        mut emit: impl FnMut(AedFrameSummary, u64),
    ) -> Result<(), RuntimeError> {
        if pipeline.enabled_class_mask() == 0 {
            return Ok(());
        }
        let fed = self.hops * FRAME_SHIFT as u64 + self.used as u64;
        let origin_ms = now_ms.saturating_sub(fed / 16);
        let mut out_20 = [0.0_f32; AED_NUM_BINS];
        while !samples.is_empty() {
            let take = samples.len().min(self.pcm.len() - self.used);
            self.pcm[self.used..self.used + take].copy_from_slice(&samples[..take]);
            self.used += take;
            samples = &samples[take..];

            let mut consumed = 0;
            while consumed + FRAME_LEN <= self.used {
                let frame = &self.pcm[consumed..consumed + FRAME_LEN];
                self.frontend.process_aed_i16(frame, &mut out_20);
                self.hops += 1;
                pipeline.push_pcm_i16_frame_energy(&frame[..FRAME_SHIFT]);
                if let Some(summary) = pipeline.push_lfbe20_zero_alloc(&out_20, apply_cmn)? {
                    emit(summary, origin_ms.saturating_add(self.hops * 10));
                }
                consumed += FRAME_SHIFT;
            }
            if consumed > 0 {
                self.pcm.copy_within(consumed..self.used, 0);
                self.used -= consumed;
            }
        }
        Ok(())
    }
}

fn emit_aed_events<E: FnMut(DetectionEvent)>(
    summary: &AedFrameSummary,
    epoch: u64,
    reply_generation: u64,
    timestamp_ms: u64,
    reference_status: PlaybackReferenceStatus,
    on_event: &mut E,
) {
    let hop = summary.frame_index.saturating_add(1);
    let sample = hop.saturating_mul(FRAME_SHIFT as u64);
    for c in 0..AED_NUM_CLASSES {
        let bit = 1u32 << c;
        if (summary.detected_mask & bit) != 0 {
            on_event(DetectionEvent {
                kind: DetectionEventKind::AedDetected,
                epoch,
                reply_generation,
                decision_hop: hop,
                decision_sample: sample,
                timestamp_ms,
                spotter_or_class_id: c as u32,
                score: summary.confidences[c],
                raw_score: summary.probs[c],
                threshold: 0.0,
                rejection: RejectionReason::None,
                reference_status,
                playback_age_ms: None,
                alignment: None,
            });
        } else if (summary.near_miss_mask & bit) != 0 {
            on_event(DetectionEvent {
                kind: DetectionEventKind::AedNearMiss,
                epoch,
                reply_generation,
                decision_hop: hop,
                decision_sample: sample,
                timestamp_ms,
                spotter_or_class_id: c as u32,
                score: summary.confidences[c],
                raw_score: summary.probs[c],
                threshold: 0.0,
                rejection: RejectionReason::NotifyOnly,
                reference_status,
                playback_age_ms: None,
                alignment: None,
            });
        }
    }
}

fn has_veto_consumer<B: EneBackend>(decoder: &SpotterEngine<B>, policy: &PlaybackPolicyConfig) -> bool {
    policy.mode == SuppressionMode::StrictShow
        && ((decoder.is_stop_enabled() && policy.effective_window_ms("STOP").unwrap_or(0) > 0)
            || (decoder.reducer().is_wake_enabled()
                && policy.effective_window_ms(decoder.selected_wake_name()).unwrap_or(0) > 0))
}

/// Fixed 20 ms 16 kHz capture-aligned block size used by [`PairedRenderFilter`].
pub const PAIRED_RENDER_BLOCK_SAMPLES: usize = 320;

/// Bounded silent-tail length in 20 ms blocks (`60 * 20 ms = 1.2 s`) run after render audio
/// stops before resetting and skipping idle inference.
pub const PAIRED_RENDER_SILENT_TAIL_BLOCKS: u32 = 60;

const ZERO_RENDER_BLOCK: [i16; PAIRED_RENDER_BLOCK_SAMPLES] = [0; PAIRED_RENDER_BLOCK_SAMPLES];

/// Metadata of an accepted non-alarm microphone Stop temporarily held by
/// `PlaybackPolicyConfig::retrospective_hold_ms`.
///
/// **Provenance note:** Bounded retrospective Stop hold is an independent local engineering
/// control (default `0 ms` = off) for matched-phase self-speech where the microphone accepts
/// Stop slightly before the clean render decoder; it is **NOT** Amazon `libWakeWordManager.so`
/// behavior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldStopMetadata {
    pub spotter_id: u32,
    pub decision_hop: u64,
    pub decision_sample: u64,
    pub timestamp_ms: u64,
    pub score: f32,
    pub raw_score: f32,
    pub threshold: f32,
    pub deadline_ms: u64,
}

/// Fixed-size, zero-allocation verdict produced by [`PairedRenderFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedRenderVerdict {
    /// True if the independent render decoder detected wake or Stop on this block.
    pub render_hit: bool,
    /// True if a microphone wake decision on this block is vetoed by the playback window.
    pub wake_veto: bool,
    /// True if a microphone Stop decision on this block (or a previously held Stop) is vetoed.
    pub stop_veto: bool,
    /// Exact suppression reason when `stop_veto == true` (`PlaybackSuppressed` vs
    /// `SuppressedWakeCascade`), or `RejectionReason::None` otherwise.
    pub stop_reason: RejectionReason,
    /// Non-negative age of the latest render detection in milliseconds, if applicable.
    pub age_ms: Option<u64>,
    /// Signed `mic_ms - playback_ms` delta in milliseconds when matched (may be negative under
    /// `min_playback_delta_ms < 0` or retrospective Stop hold).
    pub delta_ms: Option<i64>,
    /// True when the current block's accepted non-alarm mic Stop is held pending
    /// `retrospective_hold_ms` (host MUST NOT emit `StopAccepted` yet).
    pub stop_held: bool,
    /// Populated when a previously held Stop expires without a late render hit OR is flushed
    /// immediately by a ringing alarm -> host MUST emit `StopAccepted` for this metadata now.
    pub released_stop: Option<HeldStopMetadata>,
    /// Populated when a previously held Stop is retroactively vetoed by a late render hit
    /// before `deadline_ms` -> host MUST emit `StopSuppressed` (`PlaybackSuppressed`) now.
    pub retroactively_vetoed_stop: Option<HeldStopMetadata>,
}

impl Default for PairedRenderVerdict {
    fn default() -> Self {
        Self {
            render_hit: false,
            wake_veto: false,
            stop_veto: false,
            stop_reason: RejectionReason::None,
            age_ms: None,
            delta_ms: None,
            stop_held: false,
            released_stop: None,
            retroactively_vetoed_stop: None,
        }
    }
}

/// Independent paired-render reference filter.
///
/// Runs a completely independent [`SpotterEngine`] and [`PlaybackTracker`] on capture-aligned
/// 320-sample (20 ms) 16 kHz mono speaker-reference blocks:
/// - Can ONLY veto a command (sets `wake_veto` / `stop_veto` / `render_hit`), never emits commands.
/// - Phase-aligns to the microphone's batch cadence after idle without scoring idle silence.
/// - Runs a bounded 60-block (1.2 s) silent tail after playback ceases, then resets and skips inference.
/// - Automatically clears and advances epoch on capture sample-position discontinuities, explicit
///   `reset`, or privacy/alarm `disabled` transitions.
/// - Optionally supports bounded retrospective Stop hold (`retrospective_hold_ms > 0`, an
///   independent local engineering control, default `0 ms` = immediate synchronous dispatch).
/// - Zero board names: derives `batch_blocks` directly from `decoder.step_hops()`.
pub struct PairedRenderFilter<B: EneBackend> {
    decoder: SpotterEngine<B>,
    tracker: PlaybackTracker,
    report_render_hits: bool,
    next_sample_pos: Option<u64>,
    silent_tail_blocks: u32,
    batch_blocks: u64,
    pending_held_stop: Option<HeldStopMetadata>,
}

impl<B: EneBackend> PairedRenderFilter<B> {
    /// Veto-only consumer: skip the render network when no full command can be vetoed.
    pub fn for_veto(decoder: SpotterEngine<B>, policy: PlaybackPolicyConfig) -> Self {
        Self { report_render_hits: false, ..Self::new(decoder, policy) }
    }

    /// Creates a [`PairedRenderFilter`] from an independent [`SpotterEngine`] and playback policy.
    ///
    /// Reports diagnostic render hits even without a veto window (v1 behavior).
    /// Automatically marks `PlaybackReferenceStatus::Qualified` for `StreamRole::Playback` plans
    /// and `PlaybackReferenceStatus::ApproximateModel` for reused microphone-role plans.
    pub fn new(decoder: SpotterEngine<B>, policy: PlaybackPolicyConfig) -> Self {
        let status = match decoder.profile().role {
            StreamRole::Playback => PlaybackReferenceStatus::Qualified,
            StreamRole::Input => PlaybackReferenceStatus::ApproximateModel,
        };
        let batch_blocks = (decoder.step_hops() as u64).div_ceil(2).max(1);
        Self {
            decoder,
            tracker: PlaybackTracker::new(policy, status),
            report_render_hits: true,
            next_sample_pos: None,
            silent_tail_blocks: 0,
            batch_blocks,
            pending_held_stop: None,
        }
    }

    /// Creates an independent single-stage [`PairedRenderFilter`] directly from in-memory `.ene` bytes.
    pub fn from_single_bytes(
        model_bytes: &[u8],
        backend: B,
        wake_word: &str,
        require_stop: bool,
        policy: PlaybackPolicyConfig,
    ) -> Result<Self, RuntimeError> {
        policy.validate().map_err(RuntimeError::Pipeline)?;
        let decoder = SpotterEngine::from_single_bytes(model_bytes, backend, wake_word, require_stop)?;
        Ok(Self::new(decoder, policy))
    }

    /// Creates an independent two-stage Odyssey (encoder + head) [`PairedRenderFilter`] directly
    /// from in-memory `.ene` bytes with completely separate recurrent state from the mic path.
    pub fn from_odyssey_bytes(
        encoder_bytes: &[u8],
        head_bytes: &[u8],
        backend: B,
        wake_word: &str,
        require_stop: bool,
        policy: PlaybackPolicyConfig,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        policy.validate().map_err(RuntimeError::Pipeline)?;
        let decoder = SpotterEngine::from_odyssey_bytes(
            encoder_bytes,
            head_bytes,
            backend,
            wake_word,
            require_stop,
        )?;
        Ok(Self::new(decoder, policy))
    }

    #[inline]
    pub fn decoder(&self) -> &SpotterEngine<B> {
        &self.decoder
    }

    #[inline]
    pub fn tracker(&self) -> &PlaybackTracker {
        &self.tracker
    }

    #[inline]
    pub fn batch_blocks(&self) -> u64 {
        self.batch_blocks
    }

    #[inline]
    pub fn silent_tail_remaining(&self) -> u32 {
        self.silent_tail_blocks
    }

    #[inline]
    pub fn reference_status(&self) -> PlaybackReferenceStatus {
        self.tracker.reference_status()
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.tracker.epoch()
    }

    #[inline]
    pub fn pending_held_stop(&self) -> Option<HeldStopMetadata> {
        self.pending_held_stop
    }

    /// Release the prior Stop at a contiguous, clean playback end. Unlike
    /// disabling the reference, a valid idle block still drains the decoder
    /// tail and can veto new commands using the existing playback window.
    /// Call immediately before stepping that block; a gap is handled by step.
    pub fn release_at_playback_end(&mut self, sample_position: u64) -> Option<HeldStopMetadata> {
        if self.next_sample_pos == Some(sample_position) {
            self.pending_held_stop.take()
        } else {
            None
        }
    }

    /// Selects a matching playback decoder and discards evidence from the previous word.
    pub fn select_wake_word(&mut self, label: &str) -> Result<SpotterId, ProfileError> {
        let id = self.decoder.select_wake_word(label)?;
        self.clear();
        Ok(id)
    }

    /// Match enabled render classifiers to actual microphone consumers.
    pub fn set_heads(&mut self, wake: bool, stop: bool) -> Result<(), RuntimeError> {
        let changed = self.decoder.reducer().is_wake_enabled() != wake
            || self.decoder.is_stop_enabled() != stop;
        self.decoder.set_heads(wake, stop)?;
        if changed {
            // Changing just the wake classifier must not cancel an eligible Stop.
            let held = self.pending_held_stop.filter(|_| stop);
            let next = self.next_sample_pos;
            self.clear();
            self.pending_held_stop = held;
            self.next_sample_pos = next;
        }
        Ok(())
    }

    /// Validate before updating. Re-time any outstanding hold from its original decision.
    pub fn set_timing(
        &mut self,
        window_ms: Option<u64>,
        min_playback_delta_ms: i64,
        retrospective_hold_ms: u32,
    ) -> Result<(), RuntimeError> {
        self.tracker
            .set_timing(window_ms, min_playback_delta_ms, retrospective_hold_ms)
            .map_err(RuntimeError::Pipeline)?;
        if let Some(held) = &mut self.pending_held_stop {
            held.deadline_ms = held.timestamp_ms.saturating_add(retrospective_hold_ms as u64);
        }
        Ok(())
    }

    /// Resets the independent render decoder (if active), zeroes the silent tail, drops
    /// continuity tracking and any pending held Stop, and advances the [`PlaybackTracker`] epoch.
    pub fn clear(&mut self) {
        if self.silent_tail_blocks != 0 {
            self.decoder.reset();
        }
        self.silent_tail_blocks = 0;
        self.next_sample_pos = None;
        self.pending_held_stop = None;
        self.tracker.advance_epoch();
    }

    fn run_render_block(&mut self, frame: &[i16; PAIRED_RENDER_BLOCK_SAMPLES]) -> Result<bool, RuntimeError> {
        let mut hit = false;
        self.decoder.push_pcm_i16_each(frame, &[], |step| {
            hit |= step.wake.accepted || step.stop.accepted;
        })?;
        Ok(hit)
    }

    /// Processes one capture-aligned 20 ms block alongside microphone decision metadata and
    /// optional full [`HeldStopMetadata`] for bounded retrospective Stop hold.
    ///
    /// - `flush_held_on_disable`: pass `true` for normal playback end or a ringing alarm (immediately
    ///   releases any held Stop in `verdict.released_stop` while clearing render state); pass
    ///   `false` on mute/privacy/discontinuity/invalid-ref (drops any held Stop cleanly).
    /// - Evaluates `mic_stop_accepted` BEFORE `mic_wake_accepted` so a same-hop wake can never
    ///   falsely arm and immediately consume `SuppressedWakeCascade` on a same-hop Stop.
    #[allow(clippy::too_many_arguments)]
    pub fn step_gated_with_stop_meta(
        &mut self,
        render_audio: Option<&[i16; PAIRED_RENDER_BLOCK_SAMPLES]>,
        sample_position: u64,
        mic_phase_blocks: u64,
        reset: bool,
        disabled: bool,
        flush_held_on_disable: bool,
        mic_step_ran: bool,
        mic_wake_accepted: bool,
        mic_stop_accepted: bool,
        mic_decision_hop: u64,
        mic_decision_sample: u64,
        mic_stop_meta: Option<HeldStopMetadata>,
    ) -> Result<PairedRenderVerdict, RuntimeError> {
        let mut verdict = PairedRenderVerdict::default();
        let Some(next) = sample_position.checked_add(PAIRED_RENDER_BLOCK_SAMPLES as u64) else {
            self.clear();
            return Err(RuntimeError::Pipeline("render sample position overflow".into()));
        };
        if reset || self.next_sample_pos.is_some_and(|expected| expected != sample_position) {
            self.clear();
        }
        if disabled {
            if flush_held_on_disable {
                verdict.released_stop = self.pending_held_stop.take();
            }
            if self.next_sample_pos.is_some() {
                self.clear();
            }
            // Playback end clears acoustic history, not the capture clock.
            // Detect a jump on the first subsequent render block.
            if flush_held_on_disable {
                self.next_sample_pos = Some(next);
            }
            return Ok(verdict);
        }
        // This filter receives full accepts only. ForkSafety has no speculative
        // attenuation consumer here, so a render pass could never affect output.
        if !self.decoder.reducer().has_active_heads()
            || (!self.report_render_hits && !has_veto_consumer(&self.decoder, self.tracker.policy()))
        {
            verdict.released_stop = self.pending_held_stop.take();
            if self.next_sample_pos.is_some() {
                self.clear();
            }
            return Ok(verdict);
        }
        self.next_sample_pos = Some(next);

        let now_ms = sample_position / 16;

        if let Some(frame) = render_audio {
            if self.silent_tail_blocks == 0 {
                // Match mic batch boundary after idle without scoring idle silence.
                self.decoder
                    .reducer_mut()
                    .set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
                for _ in 0..(mic_phase_blocks % self.batch_blocks) {
                    self.run_render_block(&ZERO_RENDER_BLOCK)?;
                }
            }
            self.silent_tail_blocks = PAIRED_RENDER_SILENT_TAIL_BLOCKS;
            if self.run_render_block(frame)? {
                verdict.render_hit = true;
            }
        } else if self.silent_tail_blocks != 0 {
            if self.run_render_block(&ZERO_RENDER_BLOCK)? {
                verdict.render_hit = true;
            }
            self.silent_tail_blocks -= 1;
            if self.silent_tail_blocks == 0 {
                self.decoder.reset();
            }
        }

        if verdict.render_hit {
            self.tracker.record_playback_detection(
                self.tracker.epoch(),
                self.tracker.reply_generation(),
                now_ms,
            );
        }

        let strict_show_window = self.tracker.policy().mode == SuppressionMode::StrictShow
            && self.tracker.policy().effective_window_ms("STOP").unwrap_or(0) > 0;

        // Resolve any previously held Stop BEFORE evaluating new mic candidates on this block.
        if let Some(held) = self.pending_held_stop {
            if verdict.render_hit && strict_show_window && now_ms <= held.deadline_ms {
                self.pending_held_stop = None;
                verdict.retroactively_vetoed_stop = Some(held);
                verdict.stop_veto = true;
                verdict.stop_reason = RejectionReason::PlaybackSuppressed;
                verdict.delta_ms = Some((held.timestamp_ms as i64) - (now_ms as i64));
                verdict.age_ms = Some(0);
            } else if now_ms >= held.deadline_ms || !strict_show_window {
                self.pending_held_stop = None;
                verdict.released_stop = Some(held);
            }
        }

        if !mic_step_ran {
            return Ok(verdict);
        }

        // Evaluate Stop BEFORE wake so a same-hop wake cannot arm & consume SuppressedWakeCascade
        // on a Stop decision from the same hop.
        if mic_stop_accepted && self.decoder.is_stop_enabled() {
            let d = self.tracker.evaluate_stop(
                mic_decision_hop,
                now_ms,
                mic_decision_sample,
                true,
                false,
            );
            if d.veto_full {
                verdict.stop_veto = true;
                verdict.stop_reason = d.reason;
                verdict.age_ms = d.playback_age_ms;
                verdict.delta_ms = d.playback_delta_ms;
            } else {
                let hold_ms = self.tracker.policy().retrospective_hold_ms;
                if hold_ms > 0 && strict_show_window {
                    let mut meta = mic_stop_meta.unwrap_or(HeldStopMetadata {
                        spotter_id: u32::MAX,
                        decision_hop: mic_decision_hop,
                        decision_sample: mic_decision_sample,
                        timestamp_ms: now_ms,
                        score: 0.0,
                        raw_score: 0.0,
                        threshold: 0.0,
                        deadline_ms: 0,
                    });
                    meta.timestamp_ms = now_ms;
                    meta.deadline_ms = now_ms.saturating_add(hold_ms as u64);
                    self.pending_held_stop.get_or_insert(meta);
                    verdict.stop_held = true;
                }
                verdict.age_ms = verdict.age_ms.or(d.playback_age_ms);
                verdict.delta_ms = verdict.delta_ms.or(d.playback_delta_ms);
            }
        }
        if mic_wake_accepted && self.decoder.reducer().is_wake_enabled() {
            let label = self.decoder.selected_wake_name();
            let d = self.tracker.evaluate_wake(
                label,
                mic_decision_hop,
                now_ms,
                mic_decision_sample,
                true,
            );
            if d.veto_full {
                verdict.wake_veto = true;
            }
            verdict.age_ms = verdict.age_ms.or(d.playback_age_ms);
            verdict.delta_ms = verdict.delta_ms.or(d.playback_delta_ms);
        }
        Ok(verdict)
    }

    /// Processes one capture-aligned 20 ms block alongside microphone decision metadata,
    /// gating wake veto and suppressed-wake cascade strictly on actual microphone wake acceptance
    /// (`mic_wake_accepted`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_gated(
        &mut self,
        render_audio: Option<&[i16; PAIRED_RENDER_BLOCK_SAMPLES]>,
        sample_position: u64,
        mic_phase_blocks: u64,
        reset: bool,
        disabled: bool,
        mic_step_ran: bool,
        mic_wake_accepted: bool,
        mic_stop_accepted: bool,
        mic_decision_hop: u64,
        mic_decision_sample: u64,
    ) -> Result<PairedRenderVerdict, RuntimeError> {
        self.step_gated_with_stop_meta(
            render_audio,
            sample_position,
            mic_phase_blocks,
            reset,
            disabled,
            false,
            mic_step_ran,
            mic_wake_accepted,
            mic_stop_accepted,
            mic_decision_hop,
            mic_decision_sample,
            None,
        )
    }

    /// Processes one capture-aligned 20 ms block using `mic_wake_score >= wake_cutoff`
    /// (C ABI compatibility wrapper). Prefer [`step_gated`](Self::step_gated)
    /// in Rust hosts so locked-out wakes cannot arm `SuppressedWakeCascade`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        render_audio: Option<&[i16; PAIRED_RENDER_BLOCK_SAMPLES]>,
        sample_position: u64,
        mic_phase_blocks: u64,
        reset: bool,
        disabled: bool,
        mic_step_ran: bool,
        mic_wake_score: f32,
        wake_cutoff: f32,
        mic_stop_accepted: bool,
        mic_decision_hop: u64,
        mic_decision_sample: u64,
    ) -> Result<PairedRenderVerdict, RuntimeError> {
        let wake_triggered = mic_wake_score.is_finite() && mic_wake_score >= wake_cutoff;
        self.step_gated(
            render_audio,
            sample_position,
            mic_phase_blocks,
            reset,
            disabled,
            mic_step_ran,
            wake_triggered,
            mic_stop_accepted,
            mic_decision_hop,
            mic_decision_sample,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{
        build_synthetic_aed_plan, build_synthetic_odyssey_plans, build_synthetic_single_plan,
        SyntheticSingleSpec,
    };
    use ene_kernels::ScalarRefBackend;

    fn tone_pcm(samples: usize, amp: f32) -> Vec<i16> {
        (0..samples)
            .map(|i| (((i as f32) * 0.08).sin() * amp) as i16)
            .collect()
    }

    #[test]
    fn universal_session_single_and_odyssey_wake_stop_and_playback_suppression() {
        // 1. Single-stage 6-hop plan configured to emit strong wake + Stop scores when eligible.
        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, 5.0, -5.0]; // softmax -> wake ~ 0.9999
        let mic_wake_plan = build_synthetic_single_plan(&mic_spec);

        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, 5.0, -5.0];
        let pb_plan = build_synthetic_single_plan(&pb_spec);

        let cfg = UniversalStreamConfig {
            playback_policy: PlaybackPolicyConfig::show_strict(),
            playback_reference_status: PlaybackReferenceStatus::Unqualified,
            ..UniversalStreamConfig::default()
        };
        let mut sess = UniversalStreamSession::from_single_bytes(
            &mic_wake_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            cfg,
        )
        .unwrap();
        assert!(sess.stop_configured());
        assert_eq!(sess.mic_step_hops(), 6);
        assert_eq!(sess.playback_ref_status(), PlaybackReferenceStatus::Unqualified);
        assert!(!sess.is_aed_enabled());

        // Attach qualified playback-role plan -> upgrades status to Qualified.
        sess.attach_playback_single_bytes(&pb_plan, ScalarRefBackend, "COMPUTER")
            .unwrap();
        assert_eq!(sess.playback_ref_status(), PlaybackReferenceStatus::Qualified);

        // Start reply generation and feed speaker-reference audio at t = 1000 ms.
        let gen = sess.start_reply();
        assert_eq!(gen, 1);
        let pcm = tone_pcm(3_200, 3000.0); // 200 ms -> multiple 60 ms steps
        let mut pb_events = Vec::new();
        let pb_hits = sess
            .feed_playback_ref(&pcm, 1_000, |ev| pb_events.push(ev))
            .unwrap();
        assert!(pb_hits >= 1);
        assert!(pb_events
            .iter()
            .all(|e| e.kind == DetectionEventKind::PlaybackReferenceHit));
        // Playback reference NEVER wakes the microphone state machine!
        assert_eq!(sess.machine_state(), WakeMachineState::Sleep);

        // Feed mic audio at t = 1500 ms (delta = 500 ms < 1100 ms -> StrictShow suppresses wake!).
        let mut mic_events = Vec::new();
        let mut mic_steps = Vec::new();
        sess.feed_mic_pcm_each(
            &pcm,
            1_500,
            |st| mic_steps.push(st),
            |ev| mic_events.push(ev),
        )
        .unwrap();
        assert!(!mic_steps.is_empty());
        assert!(mic_events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeSuppressed));
        assert!(!mic_events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeAccepted));

        // Feed mic audio at t = 2200 ms (delta = 1200 ms >= 1100 ms -> accepted after lockout/reset).
        sess.notify_discontinuity();
        let ep_after_disc = sess.epoch();
        assert_eq!(ep_after_disc, 2);
        mic_events.clear();
        sess.feed_mic_pcm_each(&pcm, 2_200, |_| {}, |ev| mic_events.push(ev))
            .unwrap();
        assert!(mic_events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeAccepted && e.epoch == ep_after_disc));
        assert_eq!(sess.machine_state(), WakeMachineState::Awake);
    }

    #[test]
    fn universal_session_mute_and_discontinuity_halt_and_wipe_diagnostics() {
        let mut spec = SyntheticSingleSpec::default();
        spec.class_logits = [-5.0, 5.0, -5.0];
        let plan = build_synthetic_single_plan(&spec);

        let mut sess = UniversalStreamSession::from_single_bytes(
            &plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();

        let _sid = sess.arm_diagnostics(100, None);
        let pcm = tone_pcm(2_400, 3000.0);
        let mut evs = Vec::new();
        sess.feed_mic_pcm_each(&pcm, 200, |_| {}, |e| evs.push(e))
            .unwrap();
        assert!(!evs.is_empty());
        let mut diag_snap = Vec::new();
        sess.diagnostics_snapshot(&mut diag_snap);
        assert!(!diag_snap.is_empty());

        // Muting resets state, advances epoch, wipes RAM diagnostics, and suppresses all steps.
        let ep_before = sess.epoch();
        sess.set_muted(true);
        assert!(sess.is_muted());
        assert_eq!(sess.epoch(), ep_before + 1);
        assert_eq!(sess.machine_state(), WakeMachineState::Sleep);
        sess.diagnostics_snapshot(&mut diag_snap);
        assert!(diag_snap.is_empty());

        let mut muted_steps = 0usize;
        let mut muted_events = 0usize;
        sess.feed_mic_pcm_each(&pcm, 500, |_| muted_steps += 1, |_| muted_events += 1)
            .unwrap();
        assert_eq!(muted_steps, 0);
        assert_eq!(muted_events, 0);

        // Unmuting advances epoch again and resumes cleanly.
        sess.set_muted(false);
        assert_eq!(sess.epoch(), ep_before + 2);
        let mut resumed_steps = 0usize;
        sess.feed_mic_pcm_each(&pcm, 700, |_| resumed_steps += 1, |_| {})
            .unwrap();
        assert!(resumed_steps > 0);
    }

    #[test]
    fn universal_session_aed_is_off_by_default_and_runs_independent_ambient_tap() {
        let mut logits = [-6.0_f32; 15];
        logits[7] = 4.0; // COMPUTER
        let (enc, head) = build_synthetic_odyssey_plans(StreamRole::Input, &logits);
        let mut aed_logits = [-6.0_f32; AED_NUM_CLASSES];
        aed_logits[2] = 6.0; // glassBreak -> sigmoid ~ 0.9975 > 0.80
        let aed_plan = build_synthetic_aed_plan(&aed_logits);

        let mut sess = UniversalStreamSession::from_odyssey_bytes(
            &enc,
            &head,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        assert_eq!(sess.mic_step_hops(), 8);
        sess.attach_aed_bytes(&aed_plan, ScalarRefBackend, 6)
            .unwrap();
        // Attached, still OFF by default!
        assert!(sess.is_aed_attached());
        assert!(!sess.is_aed_enabled());

        let pcm = tone_pcm(2_400, 4000.0);
        let mut aed_events = Vec::new();
        sess.feed_ambient_pcm_each(&pcm, 100, |_| {}, |e| aed_events.push(e))
            .unwrap();
        assert!(aed_events.is_empty(), "AED must produce zero events when disabled");

        // Explicitly enable AED -> runs on independent ambient tap without disturbing mic state!
        assert!(sess.set_aed_enabled(true));
        sess.feed_ambient_pcm_each(&pcm, 200, |_| {}, |e| aed_events.push(e))
            .unwrap();
        assert!(aed_events
            .iter()
            .any(|e| e.kind == DetectionEventKind::AedDetected
                && sess.event_label(e) == "glassBreak"));
        assert_eq!(sess.machine_state(), WakeMachineState::Sleep);
    }

    #[test]
    fn wake_only_plan_fails_closed_when_stop_required() {
        let mut spec = SyntheticSingleSpec::default();
        spec.include_stop = false;
        let wake_only = build_synthetic_single_plan(&spec);
        assert!(UniversalStreamSession::from_single_bytes(
            &wake_only,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .is_err());

        let ok = UniversalStreamSession::from_single_bytes(
            &wake_only,
            ScalarRefBackend,
            "COMPUTER",
            false,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        assert!(!ok.stop_configured());
    }

    #[test]
    fn paired_render_filter_veto_silent_tail_discontinuity_and_disabled() {
        // 6-hop model -> batch_blocks = 3; 8-hop model -> batch_blocks = 4 (data-driven).
        let mut spec = SyntheticSingleSpec::default();
        spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop
        let plan_6 = build_synthetic_single_plan(&spec);
        let dec_6 =
            SpotterEngine::from_single_bytes(&plan_6, ScalarRefBackend, "COMPUTER", true).unwrap();
        let mut filter = PairedRenderFilter::new(dec_6, PlaybackPolicyConfig::show_strict());
        assert_eq!(filter.batch_blocks(), 3);
        assert_eq!(
            filter.reference_status(),
            PlaybackReferenceStatus::ApproximateModel
        );

        let (enc, head) = build_synthetic_odyssey_plans(StreamRole::Playback, &[-5.0; 15]);
        let dec_8 =
            SpotterEngine::from_odyssey_bytes(&enc, &head, ScalarRefBackend, "COMPUTER", true)
                .unwrap();
        let f8 = PairedRenderFilter::new(dec_8, PlaybackPolicyConfig::show_strict());
        assert_eq!(f8.batch_blocks(), 4);
        assert_eq!(f8.reference_status(), PlaybackReferenceStatus::Qualified);

        // Feed active render blocks until a render_hit fires and check simultaneous + 160ms echo veto.
        let active_block: [i16; 320] = tone_pcm(320, 3000.0).try_into().unwrap();
        let mut pos = 0u64;
        let mut hit_pos = None;
        for blk in 0..8u64 {
            let v = filter
                .step(
                    Some(&active_block),
                    pos,
                    blk,
                    false,
                    false,
                    true,
                    0.0,
                    0.8,
                    true,
                    blk * 2 + 2,
                    pos + 320,
                )
                .unwrap();
            if v.render_hit {
                assert!(v.stop_veto, "simultaneous echo must be vetoed");
                assert_eq!(v.age_ms, Some(0));
                hit_pos = Some(pos);
                break;
            }
            pos += 320;
        }
        let hit_pos = hit_pos.expect("expected synthetic render hit");
        assert_eq!(filter.silent_tail_remaining(), PAIRED_RENDER_SILENT_TAIL_BLOCKS);

        // 160 ms later (8 blocks of null silence): still inside 1100 ms window -> Stop vetoed, tail counts down.
        let mut last_hit_pos = hit_pos;
        for i in 1..=8u64 {
            pos += 320;
            let v = filter
                .step(
                    None,
                    pos,
                    i,
                    false,
                    false,
                    i == 8,
                    0.0,
                    0.8,
                    i == 8,
                    100 + i * 2,
                    pos + 320,
                )
                .unwrap();
            if v.render_hit {
                last_hit_pos = pos;
            }
            if i == 8 {
                assert!(v.stop_veto, "160 ms echo must be vetoed");
                assert!(v.age_ms.unwrap() < 1100);
            }
        }
        assert_eq!(
            filter.silent_tail_remaining(),
            PAIRED_RENDER_SILENT_TAIL_BLOCKS - 8
        );

        // Drain remaining 52 silent blocks -> tail reaches 0 and decoder resets; idle silence skips inference.
        for i in 9..=60u64 {
            pos += 320;
            let v = filter
                .step(None, pos, i, false, false, false, 0.0, 0.8, false, 0, 0)
                .unwrap();
            if v.render_hit {
                last_hit_pos = pos;
            }
        }
        assert_eq!(filter.silent_tail_remaining(), 0);

        // Advance continuously past last_hit_pos + 1100 ms (17_600 samples) -> external Stop NOT vetoed!
        let expiry_pos = last_hit_pos + 17_600;
        while pos < expiry_pos {
            pos += 320;
            let v = filter
                .step(None, pos, 0, false, false, false, 0.0, 0.8, false, 0, 0)
                .unwrap();
            assert!(!v.render_hit, "idle silence after 60-block tail must skip inference");
        }
        pos += 320;
        let v_after = filter
            .step(None, pos, 0, false, false, true, 0.0, 0.8, true, 400, pos + 320)
            .unwrap();
        assert!(!v_after.stop_veto, "external Stop after 1100 ms expiry must NOT be vetoed");

        // Discontinuity jump clears tracker epoch cleanly.
        let ep_before = filter.epoch();
        let _ = filter
            .step(Some(&active_block), pos + 32_000, 0, false, false, false, 0.0, 0.8, false, 0, 0)
            .unwrap();
        assert!(filter.epoch() > ep_before);

        // Disabled (alarm/privacy) clears state and never vetoes.
        let v_dis = filter
            .step(
                Some(&active_block),
                pos + 32_320,
                1,
                false,
                true,
                true,
                0.99,
                0.8,
                true,
                500,
                pos + 32_640,
            )
            .unwrap();
        assert!(!v_dis.render_hit && !v_dis.wake_veto && !v_dis.stop_veto);
        assert_eq!(filter.silent_tail_remaining(), 0);
    }

    #[test]
    fn case6_off_step_awake_expired_odyssey_104_to_279_and_crown_114_to_289() {
        // Reproduce Case 6:
        // - Odyssey (8-hop steps): wake at hop 104 -> deadline 104 + 175 = 279 (off-step: 279 % 8 == 7).
        // - Crown (6-hop steps): wake at hop 114 -> deadline 114 + 175 = 289 (off-step: 289 % 6 == 1).
        // Test across chunk sizes [160], [320], and irregular [73, 411, 19, 640, 128, 37].
        let quiet_pcm = vec![0i16; 48_000]; // 3.0 s -> 298+ hops

        let mut single_spec = SyntheticSingleSpec::default();
        single_spec.class_logits = [5.0, -5.0, -5.0]; // quiet (never re-wakes)
        let crown_plan = build_synthetic_single_plan(&single_spec);

        let mut ody_logits = [-5.0_f32; 15];
        ody_logits[0] = 5.0; // quiet (never re-wakes)
        let (ody_enc, ody_head) = build_synthetic_odyssey_plans(StreamRole::Input, &ody_logits);

        let chunk_schedules: &[&[usize]] = &[&[160], &[320], &[73, 411, 19, 640, 128, 37]];

        // 1. Odyssey: wake at hop 104 -> exact expiry at hop 279 (sample 44_640, t = 2790 ms).
        for chunks in chunk_schedules {
            let mut sess = UniversalStreamSession::from_odyssey_bytes(
                &ody_enc,
                &ody_head,
                ScalarRefBackend,
                "COMPUTER",
                true,
                UniversalStreamConfig::default(),
            )
            .unwrap();
            let mut expired_events = Vec::new();
            let mut step_expired_hops = Vec::new();
            let mut armed = false;
            let mut pos = 0usize;
            let mut ci = 0usize;
            while pos < quiet_pcm.len() {
                let n = chunks[ci % chunks.len()].min(quiet_pcm.len() - pos);
                ci += 1;
                let now_ms = (pos as u64) / 16;
                sess.feed_mic_pcm_each(
                    &quiet_pcm[pos..pos + n],
                    now_ms,
                    |st| {
                        if let Some(h) = st.decision.expired_at_hop {
                            step_expired_hops.push(h);
                        }
                    },
                    |ev| {
                        if ev.kind == DetectionEventKind::AwakeExpired {
                            expired_events.push((
                                ev.decision_hop,
                                ev.decision_sample,
                                ev.timestamp_ms,
                            ));
                        }
                    },
                )
                .unwrap();
                pos += n;
                if !armed && sess.mic_reducer().last_hop() >= 104 {
                    // Inject exact wake at hop 104 via reducer (deadline = 104 + 175 = 279).
                    let d = sess
                        .mic_reducer_mut()
                        .reduce_scores(104, 0.99, Some(0.0), None, None, &[])
                        .unwrap();
                    assert!(d.wake.accepted);
                    assert_eq!(d.deadline_hop, Some(279));
                    armed = true;
                }
            }
            assert_eq!(
                expired_events,
                vec![(279, 279 * 160, 2790)],
                "Odyssey off-step expiry mismatch for chunks={chunks:?}"
            );
            assert_eq!(
                step_expired_hops,
                vec![279],
                "Odyssey StepDecision.expired_at_hop must preserve 279 for chunks={chunks:?}"
            );
        }

        // 2. Crown (6-hop): wake at hop 114 -> exact expiry at hop 289 (sample 46_240, t = 2890 ms).
        for chunks in chunk_schedules {
            let mut sess = UniversalStreamSession::from_single_bytes(
                &crown_plan,
                ScalarRefBackend,
                "COMPUTER",
                true,
                UniversalStreamConfig::default(),
            )
            .unwrap();
            let mut expired_events = Vec::new();
            let mut step_expired_hops = Vec::new();
            let mut armed = false;
            let mut pos = 0usize;
            let mut ci = 0usize;
            while pos < quiet_pcm.len() {
                let n = chunks[ci % chunks.len()].min(quiet_pcm.len() - pos);
                ci += 1;
                let now_ms = (pos as u64) / 16;
                sess.feed_mic_pcm_each(
                    &quiet_pcm[pos..pos + n],
                    now_ms,
                    |st| {
                        if let Some(h) = st.decision.expired_at_hop {
                            step_expired_hops.push(h);
                        }
                    },
                    |ev| {
                        if ev.kind == DetectionEventKind::AwakeExpired {
                            expired_events.push((
                                ev.decision_hop,
                                ev.decision_sample,
                                ev.timestamp_ms,
                            ));
                        }
                    },
                )
                .unwrap();
                pos += n;
                if !armed && sess.mic_reducer().last_hop() >= 114 {
                    let d = sess
                        .mic_reducer_mut()
                        .reduce_scores(114, 0.99, Some(0.0), None, None, &[])
                        .unwrap();
                    assert!(d.wake.accepted);
                    assert_eq!(d.deadline_hop, Some(289));
                    armed = true;
                }
            }
            assert_eq!(
                expired_events,
                vec![(289, 289 * 160, 2890)],
                "Crown off-step expiry mismatch for chunks={chunks:?}"
            );
            assert_eq!(
                step_expired_hops,
                vec![289],
                "Crown StepDecision.expired_at_hop must preserve 289 for chunks={chunks:?}"
            );
        }
    }

    #[test]
    fn audit30_odyssey_paired_render_isolated_state_and_no_false_active_veto() {
        // 1. Without an attached render decoder, configuring a 1100 ms playback window MUST NOT
        // report `is_render_veto_active() == true` and MUST NOT veto microphone detections.
        let mut mic_logits = [-5.0_f32; 15];
        mic_logits[2] = 5.0; // STOP strong
        let (enc, head) = build_synthetic_odyssey_plans(StreamRole::Input, &mic_logits);
        let cfg = UniversalStreamConfig {
            playback_policy: PlaybackPolicyConfig::show_strict(),
            playback_reference_status: PlaybackReferenceStatus::Unqualified,
            ..UniversalStreamConfig::default()
        };
        let mut sess = UniversalStreamSession::from_odyssey_bytes(
            &enc,
            &head,
            ScalarRefBackend,
            "COMPUTER",
            true,
            cfg,
        )
        .unwrap();
        assert!(!sess.has_active_playback_ref());
        assert!(!sess.is_render_veto_active());
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        let pcm = tone_pcm(2_560, 3000.0);
        let mut saw_step = false;
        let mut saw_stop = false;
        sess.feed_mic_pcm_each(
            &pcm,
            1_000,
            |st| {
                saw_step = true;
                assert!(!st.render_decoder_attached);
                assert!(!st.render_veto_active);
                if st.effective_stop_accepted {
                    saw_stop = true;
                }
            },
            |_| {},
        )
        .unwrap();
        assert!(saw_step && saw_stop);

        // 2. Attach an independent Odyssey (encoder + head) paired-render decoder -> completely
        // separate recurrent state from mic!
        let mut pb_logits = [-5.0_f32; 15];
        pb_logits[2] = 5.0; // STOP strong on render
        let (pb_enc, pb_head) = build_synthetic_odyssey_plans(StreamRole::Playback, &pb_logits);
        sess.attach_playback_odyssey_bytes(&pb_enc, &pb_head, ScalarRefBackend, "COMPUTER")
            .unwrap();
        assert!(sess.has_active_playback_ref());
        assert!(sess.is_render_veto_active());
        assert_eq!(sess.playback_ref_status(), PlaybackReferenceStatus::Qualified);

        // Stepping render decoder advances render hops WITHOUT disturbing mic total_hops or state!
        let mic_hops_before = sess.mic_reducer().last_hop();
        let _ = sess.start_reply();
        let pb_hits = sess.feed_playback_ref(&pcm, 2_000, |_| {}).unwrap();
        assert!(pb_hits >= 1);
        assert_eq!(
            sess.mic_reducer().last_hop(),
            mic_hops_before,
            "render inference must never mutate mic reducer state"
        );

        // PairedRenderFilter::from_odyssey_bytes works identically for standalone paired filtering.
        let mut pf = PairedRenderFilter::from_odyssey_bytes(
            &pb_enc,
            &pb_head,
            ScalarRefBackend,
            "COMPUTER",
            true,
            PlaybackPolicyConfig::show_strict(),
        )
        .unwrap();
        assert_eq!(pf.batch_blocks(), 4);
        assert_eq!(pf.reference_status(), PlaybackReferenceStatus::Qualified);
        let blk: [i16; 320] = tone_pcm(320, 3000.0).try_into().unwrap();
        let mut pf_hit = false;
        for b in 0..8u64 {
            let v = pf
                .step(Some(&blk), b * 320, b, false, false, true, 0.0, 0.5, true, b * 2, b * 320)
                .unwrap();
            if v.render_hit {
                assert!(v.stop_veto);
                pf_hit = true;
                break;
            }
        }
        assert!(pf_hit);
    }

    #[test]
    fn audit30_no_silent_accept_stop_enabled_threshold_overrides_and_aed_class_names() {
        let mut spec = SyntheticSingleSpec::default();
        spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop (~0.9999)
        let plan = build_synthetic_single_plan(&spec);
        let mut sess = UniversalStreamSession::from_single_bytes(
            &plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });

        // 1. stop_enabled = false MUST block Stop with DisabledByPolicy (never silently ignored).
        assert!(sess.is_stop_enabled());
        sess.set_stop_enabled(false).unwrap();
        assert!(!sess.is_stop_enabled());
        let pcm = tone_pcm(2_400, 3000.0);
        let mut saw_disabled = false;
        sess.feed_mic_pcm_each(
            &pcm,
            0,
            |st| {
                assert!(!st.effective_stop_accepted);
                assert_eq!(st.decision.stop.rejection, RejectionReason::DisabledByPolicy);
                assert_eq!(st.stop_attribution, CandidateAttribution::DisabledByPolicy);
                saw_disabled = true;
            },
            |ev| assert_ne!(ev.kind, DetectionEventKind::StopAccepted),
        )
        .unwrap();
        assert!(saw_disabled);

        // Re-enabling Stop restores acceptance.
        sess.set_stop_enabled(true).unwrap();
        sess.reset();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        let mut saw_accepted = false;
        sess.feed_mic_pcm_each(
            &pcm,
            0,
            |st| {
                if st.effective_stop_accepted {
                    saw_accepted = true;
                }
            },
            |_| {},
        )
        .unwrap();
        assert!(saw_accepted);

        // 2. threshold_overrides MUST fail closed on unknown spotters / NaN and take effect when valid!
        assert!(sess
            .set_spotter_threshold_override("NONEXISTENT_WORD", 0.5, None)
            .is_err());
        assert!(sess
            .set_spotter_threshold_override("STOP", f32::NAN, None)
            .is_err());
        // Raising STOP threshold to 1.5 blocks even a 0.9999 synthetic score!
        sess.set_spotter_threshold_override("STOP", 1.5, None).unwrap();
        let caps = sess.capabilities();
        let stop_cap = caps.spotters.iter().find(|s| s.is_stop).unwrap();
        assert_eq!(stop_cap.effective_accept_override, Some(1.5));
        sess.reset();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        sess.feed_mic_pcm_each(
            &pcm,
            0,
            |st| {
                assert!(!st.effective_stop_accepted);
                assert_eq!(st.decision.stop.accept_threshold, 1.5);
                assert_eq!(st.stop_attribution, CandidateAttribution::SubthresholdSilent);
            },
            |_| {},
        )
        .unwrap();

        // 3. AED class mask & class names MUST fail closed when AED unattached or class unknown!
        assert!(sess.set_aed_class_mask(1 << 2).is_err());
        assert!(sess.set_aed_enabled_class_names(&["glassBreak"]).is_err());
        let mut aed_logits = [-6.0_f32; AED_NUM_CLASSES];
        aed_logits[2] = 6.0; // glassBreak
        aed_logits[3] = 6.0; // dogBark
        let aed_plan = build_synthetic_aed_plan(&aed_logits);
        sess.attach_aed_bytes(&aed_plan, ScalarRefBackend, 6).unwrap();
        assert!(sess.set_aed_enabled_class_names(&["not_a_real_class"]).is_err());
        // Allow ONLY dogBark -> glassBreak MUST NOT fire!
        let mask = sess.set_aed_enabled_class_names(&["dogBark"]).unwrap();
        assert_eq!(mask, 1u32 << 3);
        assert!(sess.set_aed_enabled(true));
        let mut labels = Vec::new();
        sess.feed_ambient_pcm_each(&pcm, 0, |_| {}, |ev| {
            if ev.kind == DetectionEventKind::AedDetected {
                labels.push(ev.spotter_or_class_id);
            }
        })
        .unwrap();
        assert_eq!(labels, vec![3], "only enabled class dogBark(3) must emit");
    }

    #[test]
    fn veto_vs_subthreshold_attribution_and_reply_telemetry() {
        // Test subthreshold Stop attribution vs playback-window veto attribution in ReplyTelemetry.
        let mut sub_spec = SyntheticSingleSpec::default();
        sub_spec.stop_accept = 0.80;
        sub_spec.class_logits = [1.0, -5.0, 0.5]; // Stop softmax ~ 0.377 < 0.80 (subthreshold!)
        let sub_plan = build_synthetic_single_plan(&sub_spec);

        let mut sess = UniversalStreamSession::from_single_bytes(
            &sub_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig {
                playback_policy: PlaybackPolicyConfig::show_strict(),
                ..UniversalStreamConfig::default()
            },
        )
        .unwrap();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        let pcm = tone_pcm(2_400, 3000.0);
        sess.feed_mic_pcm_each(&pcm, 100, |_| {}, |_| {}).unwrap();
        let t1 = sess.reply_telemetry();
        assert!(t1.stop_subthreshold > 0);
        assert_eq!(t1.stop_accepted, 0);
        assert_eq!(t1.stop_vetoed_window, 0);
        assert!(t1.peak_stop_subthreshold > 0.1 && t1.peak_stop_subthreshold < 0.80);
        assert!(t1.best_stop_subthreshold_margin < 0.0 && t1.best_stop_subthreshold_margin > -0.7);

        // Now lower STOP override to 0.20 (so 0.377 passes!) and inject a render hit -> vetoed_window!
        sess.set_spotter_threshold_override("STOP", 0.20, None).unwrap();
        let _ = sess.start_reply();
        sess.record_external_playback_detection(500);
        sess.feed_mic_pcm_each(&pcm, 700, |_| {}, |_| {}).unwrap();
        let t2 = sess.reply_telemetry();
        assert!(t2.stop_vetoed_window > 0);
        assert_eq!(t2.stop_accepted, 0);
        assert!(t2.peak_stop_vetoed >= 0.20);
    }

    #[test]
    fn rev_a1_alarm_never_vetoed_in_strict_show_and_clears_stale_render_state() {
        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop
        let mic_plan = build_synthetic_single_plan(&mic_spec);

        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0];
        let pb_plan = build_synthetic_single_plan(&pb_spec);

        let mut sess = UniversalStreamSession::from_single_bytes(
            &mic_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig {
                playback_policy: PlaybackPolicyConfig::show_strict(),
                ..UniversalStreamConfig::default()
            },
        )
        .unwrap();
        sess.attach_playback_single_bytes(&pb_plan, ScalarRefBackend, "COMPUTER")
            .unwrap();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });

        let pcm = tone_pcm(2_400, 3000.0);
        let _ = sess.start_reply();
        // Record a real playback hit at t = 1000 ms.
        let hits = sess.feed_playback_ref(&pcm, 1_000, |_| {}).unwrap();
        assert!(hits >= 1);

        // 20 ms later, alarm transitions active! Must clear stale playback state AND skip render scoring.
        let ep_before = sess.epoch();
        sess.set_client_state(SpotterClientState {
            alarm_active: true,
            ..SpotterClientState::default()
        });
        assert!(sess.epoch() > ep_before, "alarm entry must advance epoch and clear stale render");
        assert_eq!(
            sess.feed_playback_ref(&pcm, 1_020, |_| {}).unwrap(),
            0,
            "playback_ref scoring must be skipped while alarm_active"
        );

        // Even if an external playback hit were manually injected under StrictShow, is_alert_active
        // MUST bypass suppression completely!
        sess.record_external_playback_detection(1_020);
        let mut saw_alarm_stop = false;
        sess.feed_mic_pcm_each(
            &pcm,
            1_040,
            |st| {
                if st.decision.stop.accepted {
                    assert!(
                        st.effective_stop_accepted,
                        "ringing alarm Stop must NEVER be vetoed in StrictShow"
                    );
                    assert!(!st.stop_suppression.veto_full);
                    assert!(!st.stop_suppression.veto_speculative);
                    assert_eq!(st.stop_attribution, CandidateAttribution::Accepted);
                    saw_alarm_stop = true;
                }
            },
            |_| {},
        )
        .unwrap();
        assert!(saw_alarm_stop);
    }

    #[test]
    fn rev_a4_paired_render_gated_cascade_attribution_and_telemetry_sync() {
        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop render hit
        let pb_plan = build_synthetic_single_plan(&pb_spec);

        let mut pf = PairedRenderFilter::from_single_bytes(
            &pb_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            PlaybackPolicyConfig::show_strict(),
        )
        .unwrap();
        let blk: [i16; 320] = tone_pcm(320, 3000.0).try_into().unwrap();

        // 1. Trigger a render hit without mic wake acceptance (locked-out wake).
        let mut hit_pos = None;
        let mut pos = 0u64;
        for b in 0..10u64 {
            let v = pf
                .step_gated(
                    Some(&blk),
                    pos,
                    b,
                    false,
                    false,
                    true,
                    false, // mic_wake_accepted == false (e.g. locked out) -> MUST NOT arm cascade!
                    false,
                    b * 2 + 2,
                    pos + 320,
                )
                .unwrap();
            assert!(!v.wake_veto);
            if v.render_hit {
                hit_pos = Some(pos);
                break;
            }
            pos += 320;
        }
        assert!(hit_pos.is_some());
        assert!(
            !pf.tracker().suppressed_wake_active(),
            "non-accepted/locked-out wake must NEVER arm suppressed_wake_active"
        );

        // 2. Now accept a wake inside <1100 ms window -> arms suppressed_wake_active!
        pos += 320;
        let v_wake = pf
            .step_gated(None, pos, 1, false, false, true, true, false, 20, pos + 320)
            .unwrap();
        assert!(v_wake.wake_veto);
        assert!(pf.tracker().suppressed_wake_active());

        // Drain silent tail + advance past 1100 ms window, then evaluate Stop within 175 hops
        // -> Stop is vetoed specifically by SuppressedWakeCascade (NOT PlaybackSuppressed)!
        let mut last_hit = pos;
        for i in 0..65u64 {
            pos += 320;
            let v = pf
                .step_gated(None, pos, i, false, false, false, false, false, 0, 0)
                .unwrap();
            if v.render_hit {
                last_hit = pos;
            }
        }
        while pos <= last_hit + 17_600 {
            pos += 320;
            let _ = pf
                .step_gated(None, pos, 0, false, false, false, false, false, 0, 0)
                .unwrap();
        }
        pos += 320;
        let v_casc = pf
            .step_gated(None, pos, 0, false, false, true, false, true, 120, pos + 320)
            .unwrap();
        assert!(v_casc.stop_veto);
        assert_eq!(
            v_casc.stop_reason,
            RejectionReason::SuppressedWakeCascade,
            "cascade veto must preserve SuppressedWakeCascade in PairedRenderVerdict"
        );

        // 3. Verify apply_paired_render_verdict keeps UniversalStepOutput & ReplyTelemetry in sync!
        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [-5.0, -5.0, 5.0];
        let mic_plan = build_synthetic_single_plan(&mic_spec);
        let mut sess = UniversalStreamSession::from_single_bytes(
            &mic_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        let pcm = tone_pcm(2_400, 3000.0);
        let mut captured_step = None;
        sess.feed_mic_pcm_each(
            &pcm,
            0,
            |st| {
                if st.effective_stop_accepted && captured_step.is_none() {
                    captured_step = Some(st);
                }
            },
            |_| {},
        )
        .unwrap();
        let mut st = captured_step.expect("expected accepted mic Stop before paired filter");
        let acc_before = sess.reply_telemetry().stop_accepted;
        sess.apply_paired_render_verdict(&mut st, v_casc, PlaybackReferenceStatus::Qualified);
        assert!(!st.effective_stop_accepted);
        assert_eq!(
            st.stop_suppression.reason,
            RejectionReason::SuppressedWakeCascade
        );
        assert_eq!(
            st.stop_attribution,
            CandidateAttribution::VetoedBySuppressedWakeCascade
        );
        let tel = sess.reply_telemetry();
        assert_eq!(tel.stop_accepted, acc_before - 1);
        assert_eq!(tel.stop_vetoed_cascade, 1);
        assert!(tel.peak_stop_vetoed > 0.5);
    }

    #[test]
    fn wave4_aed_cooldowns_interval_end_and_cmn_silence_guard() {
        let mut mic_spec = SyntheticSingleSpec::default();
        mic_spec.class_logits = [5.0, -5.0, -5.0];
        let mic_plan = build_synthetic_single_plan(&mic_spec);

        let mut sess = UniversalStreamSession::from_single_bytes(
            &mic_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();

        // 1. Fail closed when no AED model is attached.
        assert!(sess.set_aed_emission_mode(AedEmissionMode::IntervalEnd).is_err());
        assert!(sess.set_aed_class_cooldown_ms("glassBreak", 500).is_err());
        assert!(sess.set_aed_all_class_cooldowns_ms(500).is_err());
        assert!(sess
            .set_aed_cmn_silence_guard(Some(AedCmnSilenceGuard::digital_silence_default()))
            .is_err());

        // 2. Attach synthetic AED with strong glassBreak(2) and dogBark(3).
        let mut aed_logits = [-6.0_f32; AED_NUM_CLASSES];
        aed_logits[2] = 6.0;
        aed_logits[3] = 6.0;
        let aed_plan = build_synthetic_aed_plan(&aed_logits);

        // 2a. IntervalEnd emission mode: buffers crossings and emits ONLY at interval_reset!
        let mut aed = AedPipeline::from_bytes(&aed_plan, ScalarRefBackend, 1).unwrap();
        aed.set_reset_interval_frames(10);
        aed.set_emission_mode(AedEmissionMode::IntervalEnd);
        let lfbe = [5.0_f32; AED_NUM_BINS];
        let mut non_reset_emissions = 0usize;
        let mut reset_emissions = Vec::new();
        for i in 0..20u64 {
            let sum = aed.push_lfbe20_zero_alloc(&lfbe, false).unwrap().unwrap();
            if sum.interval_reset {
                reset_emissions.push((i, sum.detected_mask));
            } else if sum.detected_mask != 0 {
                non_reset_emissions += 1;
            }
        }
        assert_eq!(non_reset_emissions, 0, "IntervalEnd must never emit mid-interval");
        assert_eq!(reset_emissions.len(), 2);
        let both = (1u32 << 2) | (1u32 << 3);
        assert_eq!(reset_emissions[0].1, both);
        assert_eq!(reset_emissions[1].1, both);

        // 2b. Per-class cooldowns: 250 ms (25 frames) cooldown on glassBreak(2) suppresses second
        // interval at frame 19 while dogBark(3) (cooldown=0) STILL emits, then glassBreak recovers
        // once cooldown expires at frame 39!
        aed.reset();
        aed.set_reset_interval_frames(10);
        aed.set_emission_mode(AedEmissionMode::IntervalEnd);
        assert!(aed.set_class_cooldown_by_name_ms("unknown_class", 500).is_err());
        assert_eq!(aed.set_class_cooldown_by_name_ms("glassBreak", 250).unwrap(), 2);
        assert_eq!(aed.class_cooldown_ms(2), Some(250));
        assert_eq!(aed.class_cooldown_ms(3), Some(0));

        let mut masks = Vec::new();
        for _ in 0..40 {
            let sum = aed.push_lfbe20_zero_alloc(&lfbe, false).unwrap().unwrap();
            if sum.interval_reset {
                masks.push(sum.detected_mask);
            }
        }
        assert_eq!(masks.len(), 4);
        assert_eq!(masks[0], both, "interval 0 (frame 9): both emit");
        assert_eq!(masks[1], 1u32 << 3, "interval 1 (frame 19): glassBreak in cooldown, dogBark emits");
        assert_eq!(masks[2], 1u32 << 3, "interval 2 (frame 29, dt=20<25): glassBreak still in cooldown");
        assert_eq!(masks[3], both, "interval 3 (frame 39, dt=30>=25): glassBreak cooldown expired");

        // 2c. Opt-in cold-start digital-silence CMN floor guard:
        // Without guard, 20 digital-zero frames (-15.94) poison CMN mean to -15.94;
        // WITH guard, CMN count stays 0 and frozen_frames == 20, then real acoustic frames (+8.0)
        // warm CMN cleanly to +8.0 without any -15.94 contamination!
        let mut aed_unguarded = AedPipeline::from_bytes(&aed_plan, ScalarRefBackend, 1).unwrap();
        let mut aed_guarded = AedPipeline::from_bytes(&aed_plan, ScalarRefBackend, 1).unwrap();
        assert!(aed_guarded
            .set_cmn_silence_guard(Some(AedCmnSilenceGuard {
                min_lfbe_mean: f32::NAN,
                min_pcm_peak: 0
            }))
            .is_err());
        aed_guarded
            .set_cmn_silence_guard(Some(AedCmnSilenceGuard::digital_silence_default()))
            .unwrap();
        let silent_lfbe = [-15.9424_f32; AED_NUM_BINS];
        let zero_pcm = [0_i16; 160];
        for _ in 0..20 {
            aed_unguarded.push_pcm_i16_frame_energy(&zero_pcm);
            let _ = aed_unguarded.push_lfbe20_zero_alloc(&silent_lfbe, true).unwrap();
            aed_guarded.push_pcm_i16_frame_energy(&zero_pcm);
            let _ = aed_guarded.push_lfbe20_zero_alloc(&silent_lfbe, true).unwrap();
        }
        assert!(aed_unguarded.cmn_state().mean[0] < -15.0);
        assert_eq!(aed_guarded.cmn_state().count, 0);
        assert_eq!(aed_guarded.cmn_guard_frozen_frames(), 20);
        let acoustic_lfbe = [8.0_f32; AED_NUM_BINS];
        let loud_pcm = [2000_i16; 160];
        aed_guarded.push_pcm_i16_frame_energy(&loud_pcm);
        let _ = aed_guarded.push_lfbe20_zero_alloc(&acoustic_lfbe, true).unwrap();
        assert_eq!(aed_guarded.cmn_state().count, 1);
        assert!((aed_guarded.cmn_state().mean[0] - 8.0).abs() < 1e-5);

        // 2d. Verify UniversalStreamSession wiring & fail-closed unknown class check.
        sess.attach_aed_bytes(&aed_plan, ScalarRefBackend, 6).unwrap();
        assert!(sess.set_aed_class_cooldown_ms("not_a_class", 100).is_err());
        assert_eq!(sess.set_aed_class_cooldown_ms("dogBark", 250).unwrap(), 3);
        sess.set_aed_emission_mode(AedEmissionMode::IntervalEnd).unwrap();
        sess.set_aed_cmn_silence_guard(Some(AedCmnSilenceGuard::digital_silence_default()))
            .unwrap();
    }

    #[test]
    fn wave4_multi_locale_wake_words_and_two_stage_split_head_streaming() {
        let pcm = tone_pcm(3_200, 3000.0);
        for word in ["ALEXA", "ECHO", "AMAZON", "COMPUTER"] {
            let mut spec = SyntheticSingleSpec::default();
            spec.wake_label = word.to_string();
            spec.class_logits = [-5.0, 5.0, -5.0];
            let plan = build_synthetic_single_plan(&spec);
            let mut sess = UniversalStreamSession::from_single_bytes(
                &plan,
                ScalarRefBackend,
                word,
                true,
                UniversalStreamConfig::default(),
            )
            .unwrap();
            assert_eq!(sess.selected_wake_name(), word);
            let mut woke = false;
            sess.feed_mic_pcm_each(
                &pcm,
                0,
                |st| {
                    if st.effective_wake_accepted {
                        woke = true;
                    }
                },
                |_| {},
            )
            .unwrap();
            assert!(woke, "multi-locale wake word {word} must accept cleanly");
        }
    }

    #[test]
    fn wave6_min_playback_delta_lookahead_and_retrospective_stop_hold_lifecycle() {
        // 1. Policy validation bounds ([-500, 0] and [0, 300]).
        let mut bad_pos = PlaybackPolicyConfig::show_strict();
        bad_pos.min_playback_delta_ms = 1;
        assert!(bad_pos.validate().is_err());
        let mut bad_neg = PlaybackPolicyConfig::show_strict();
        bad_neg.min_playback_delta_ms = -501;
        assert!(bad_neg.validate().is_err());
        let mut bad_hold = PlaybackPolicyConfig::show_strict();
        bad_hold.retrospective_hold_ms = 301;
        assert!(bad_hold.validate().is_err());

        // 2. min_playback_delta_ms lookahead boundary:
        //    - Default (0): render hit at t=1080 ms does NOT suppress mic Stop at t=1000 ms (-80 ms).
        //    - Lookahead (-120): render hit at t=1080 ms DOES suppress mic Stop at t=1000 ms (-80 ms),
        //      reporting playback_delta_ms == Some(-80), while t=959 ms (-121 ms) does NOT suppress!
        let mut tr_default = PlaybackTracker::new(
            PlaybackPolicyConfig::show_strict(),
            PlaybackReferenceStatus::Qualified,
        );
        let gen = tr_default.start_reply();
        tr_default.record_playback_detection(tr_default.epoch(), gen, 1_080);
        let d_def = tr_default.evaluate_stop(100, 1_000, 16_000, true, false);
        assert!(!d_def.veto_full, "default min_playback_delta_ms=0 must NOT suppress -80 ms");
        assert_eq!(d_def.playback_delta_ms, Some(-80));

        let mut pol_la = PlaybackPolicyConfig::show_strict();
        pol_la.min_playback_delta_ms = -120;
        let mut tr_la = PlaybackTracker::new(pol_la, PlaybackReferenceStatus::Qualified);
        let gen_la = tr_la.start_reply();
        tr_la.record_playback_detection(tr_la.epoch(), gen_la, 1_080);
        let d_hit = tr_la.evaluate_stop(100, 1_000, 16_000, true, false);
        assert!(d_hit.veto_full, "min_playback_delta_ms=-120 must suppress -80 ms");
        assert_eq!(d_hit.reason, RejectionReason::PlaybackSuppressed);
        assert_eq!(d_hit.playback_delta_ms, Some(-80));
        assert_eq!(d_hit.playback_age_ms, Some(0));
        let d_miss = tr_la.evaluate_stop(96, 959, 15_344, true, false);
        assert!(!d_miss.veto_full, "-121 ms < -120 ms must NOT suppress");
        assert_eq!(d_miss.playback_delta_ms, Some(-121));
        // Ringing alarm STILL bypasses even with negative lookahead!
        let d_alarm = tr_la.evaluate_stop(100, 1_000, 16_000, true, true);
        assert!(!d_alarm.veto_full);

        // 3. Bounded retrospective Stop hold (retrospective_hold_ms=100) on PairedRenderFilter:
        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop render hit
        let pb_plan = build_synthetic_single_plan(&pb_spec);
        let blk: [i16; 320] = tone_pcm(320, 3000.0).try_into().unwrap();

        let mut pol_hold = PlaybackPolicyConfig::show_strict();
        pol_hold.retrospective_hold_ms = 100;
        let mut pf = PairedRenderFilter::from_single_bytes(
            &pb_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            pol_hold.clone(),
        )
        .unwrap();

        // 3a. External Stop with NO render hit -> held for 100 ms, then released cleanly!
        let meta = HeldStopMetadata {
            spotter_id: 1,
            decision_hop: 100,
            decision_sample: 16_000,
            timestamp_ms: 0,
            score: 0.91,
            raw_score: 0.95,
            threshold: 0.50,
            deadline_ms: 0,
        };
        let mut pos = 16_000u64; // t = 1000 ms
        let v0 = pf
            .step_gated_with_stop_meta(
                None,
                pos,
                0,
                false,
                false,
                false,
                true,
                false,
                true,
                100,
                16_000,
                Some(meta),
            )
            .unwrap();
        assert!(v0.stop_held && !v0.stop_veto && v0.released_stop.is_none());
        // Advance 4 blocks (80 ms, t=1080 ms < 1100 ms): still held!
        for i in 1..=4u64 {
            pos += 320;
            let v = pf
                .step_gated_with_stop_meta(None, pos, i, false, false, false, false, false, false, 0, 0, None)
                .unwrap();
            assert!(v.released_stop.is_none() && v.retroactively_vetoed_stop.is_none());
        }
        // 5th block (t = 1100 ms == deadline_ms): released!
        pos += 320;
        let v_rel = pf
            .step_gated_with_stop_meta(None, pos, 5, false, false, false, false, false, false, 0, 0, None)
            .unwrap();
        assert_eq!(v_rel.released_stop.map(|h| h.decision_hop), Some(100));
        assert!(pf.pending_held_stop().is_none());

        // 3b. Matched-phase -80 ms mic-before-render Stop: render hits 80 ms later -> retroactively vetoed!
        let mut pf2 = PairedRenderFilter::from_single_bytes(
            &pb_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            pol_hold.clone(),
        )
        .unwrap();
        // Warm render 3 blocks (60 ms, before first render hit at block 7 = 140 ms).
        let mut p2 = 0u64;
        for b in 0..3u64 {
            let v = pf2
                .step_gated_with_stop_meta(Some(&blk), p2, b, false, false, false, false, false, false, 0, 0, None)
                .unwrap();
            assert!(!v.render_hit);
            p2 += 320;
        }
        // Block 3 (t = 60 ms): mic accepts Stop 80 ms BEFORE render will hit at t = 140 ms!
        let v_hold = pf2
            .step_gated_with_stop_meta(Some(&blk), p2, 3, false, false, false, true, false, true, 6, 960, Some(meta))
            .unwrap();
        assert!(v_hold.stop_held && !v_hold.stop_veto);
        let mut saw_retro_veto = false;
        for b in 4..=9u64 {
            p2 += 320;
            let v = pf2
                .step_gated_with_stop_meta(Some(&blk), p2, b, false, false, false, false, false, false, 0, 0, None)
                .unwrap();
            if let Some(vetoed) = v.retroactively_vetoed_stop {
                assert_eq!(vetoed.decision_hop, 100);
                assert!(v.stop_veto && v.stop_reason == RejectionReason::PlaybackSuppressed);
                assert!(v.delta_ms.is_some_and(|d| d < 0 && d >= -100));
                saw_retro_veto = true;
                break;
            }
        }
        assert!(saw_retro_veto, "late render hit within 100 ms must retroactively veto held Stop");

        // 3c. Alarm bypass while Stop is held -> immediately flushes released_stop!
        let v_h2 = pf
            .step_gated_with_stop_meta(None, pos + 320, 6, false, false, false, true, false, true, 120, 19_200, Some(meta))
            .unwrap();
        assert!(v_h2.stop_held);
        let v_alarm = pf
            .step_gated_with_stop_meta(None, pos + 640, 7, false, true, true, false, false, false, 0, 0, None)
            .unwrap();
        assert!(v_alarm.released_stop.is_some(), "ringing alarm must flush held Stop immediately");
        assert!(pf.pending_held_stop().is_none());

        // 3d. Mute/discontinuity while Stop is held -> drops held Stop cleanly (zero stale leak)!
        let v_h3 = pf
            .step_gated_with_stop_meta(None, pos + 960, 8, false, false, false, true, false, true, 140, 22_400, Some(meta))
            .unwrap();
        assert!(v_h3.stop_held);
        let v_mute = pf
            .step_gated_with_stop_meta(None, pos + 1280, 9, false, true, false, false, false, false, 0, 0, None)
            .unwrap();
        assert!(v_mute.released_stop.is_none() && v_mute.retroactively_vetoed_stop.is_none());
        assert!(pf.pending_held_stop().is_none());

        // 4. Multi-spotter selection executes ONE neural pass per step (zero idle duplicate inference).
        let mut od_logits = [-6.0_f32; 15];
        od_logits[7] = 4.0; // COMPUTER
        od_logits[11] = 4.0; // STOP
        let (enc_b, head_b) = build_synthetic_odyssey_plans(StreamRole::Input, &od_logits);
        let mut od_sess = UniversalStreamSession::from_odyssey_bytes(
            &enc_b,
            &head_b,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        let pcm_240ms = tone_pcm(3_840, 2500.0); // 22 hops -> exactly 2 steps of 8 hops!
        let mut steps_run = 0u64;
        od_sess
            .feed_mic_pcm_each(&pcm_240ms, 0, |_| steps_run += 1, |_| {})
            .unwrap();
        assert_eq!(steps_run, 2, "multi-spotter Odyssey must execute exactly 1 pass per 8-hop step");
        assert_eq!(od_sess.reply_telemetry().steps, 2);

        // 5. off-step PairedRenderVerdict telemetry reconciliation (zero drift on non-step frames).
        let base_acc = od_sess.reply_telemetry().stop_accepted;
        let base_veto = od_sess.reply_telemetry().stop_vetoed_window;
        let base_rh = od_sess.reply_telemetry().render_hits;
        od_sess.record_off_step_paired_render_verdict(
            PairedRenderVerdict {
                render_hit: true,
                released_stop: Some(meta),
                ..PairedRenderVerdict::default()
            },
            PlaybackReferenceStatus::ApproximateModel,
        );
        od_sess.record_off_step_paired_render_verdict(
            PairedRenderVerdict {
                render_hit: true,
                retroactively_vetoed_stop: Some(meta),
                stop_veto: true,
                stop_reason: RejectionReason::PlaybackSuppressed,
                ..PairedRenderVerdict::default()
            },
            PlaybackReferenceStatus::ApproximateModel,
        );
        let tel = od_sess.reply_telemetry();
        assert_eq!(tel.render_hits, base_rh + 2);
        assert_eq!(tel.stop_accepted, base_acc + 1);
        assert_eq!(tel.stop_vetoed_window, base_veto + 1);
        assert!((tel.peak_stop_accepted - 0.91).abs() < 1e-6);
        assert!((tel.peak_stop_vetoed - 0.91).abs() < 1e-6);
    }

    #[test]
    fn wave7_rev_material2_fork_safety_never_holds_or_retroactively_vetoes_stop() {
        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        pb_spec.class_logits = [-5.0, -5.0, 5.0]; // strong Stop render hit
        let pb_plan = build_synthetic_single_plan(&pb_spec);
        let blk: [i16; 320] = tone_pcm(320, 3000.0).try_into().unwrap();

        let mut pol_fork = PlaybackPolicyConfig::show_fork_safety();
        pol_fork.min_playback_delta_ms = -80;
        pol_fork.retrospective_hold_ms = 100;

        let mut pf = PairedRenderFilter::from_single_bytes(
            &pb_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            pol_fork,
        )
        .unwrap();

        let meta = HeldStopMetadata {
            spotter_id: 1,
            decision_hop: 10,
            decision_sample: 1_600,
            timestamp_ms: 0,
            score: 0.92,
            raw_score: 0.96,
            threshold: 0.50,
            deadline_ms: 0,
        };

        // Warm 3 blocks before render hit, then accept mic Stop on block 3:
        // under ForkSafety, full-accept Stop must NEVER be held OR retroactively vetoed!
        for b in 0..3u64 {
            let _ = pf
                .step_gated_with_stop_meta(Some(&blk), b * 320, b, false, false, false, false, false, false, 0, 0, None)
                .unwrap();
        }
        let v_stop = pf
            .step_gated_with_stop_meta(Some(&blk), 3 * 320, 3, false, false, false, true, false, true, 6, 960, Some(meta))
            .unwrap();
        assert!(!v_stop.stop_held, "ForkSafety must NEVER hold full-accept Stop");
        assert!(!v_stop.stop_veto, "ForkSafety must NEVER veto full-accept Stop");
        assert!(pf.pending_held_stop().is_none());

        // Subsequent late render hits must NOT produce any retroactive veto.
        let mut saw_render_hit = false;
        for b in 4..=9u64 {
            let v = pf
                .step_gated_with_stop_meta(Some(&blk), b * 320, b, false, false, false, false, false, false, 0, 0, None)
                .unwrap();
            saw_render_hit |= v.render_hit;
            assert!(!v.stop_veto && v.retroactively_vetoed_stop.is_none());
        }
        assert!(saw_render_hit, "render decoder should still run and observe hit");

        let decoder = SpotterEngine::from_stop_only_single_bytes(&pb_plan, ScalarRefBackend).unwrap();
        let mut veto_only = PairedRenderFilter::for_veto(decoder, PlaybackPolicyConfig::show_fork_safety());
        for i in 0..10 {
            let verdict = veto_only.step_gated(
                Some(&blk), i * 320, i, false, false, true, false, true, i, i * 320,
            ).unwrap();
            assert!(!verdict.stop_veto && !verdict.stop_held);
        }
        assert_eq!(veto_only.decoder().encoder_step_count(), 0);
    }

    #[test]
    fn standalone_aed_masks_classes_and_wipes_partial_batches() {
        let mut logits = [-6.0; AED_NUM_CLASSES];
        logits[2] = 6.0; // glassBreak
        logits[3] = 6.0; // dogBark
        let plan = build_synthetic_aed_plan(&logits);
        let mut stream = AedStream::from_bytes(&plan, ScalarRefBackend, 6).unwrap();
        let pcm = tone_pcm(2400, 4000.0);
        stream.feed_ambient_pcm_each(&pcm, 0, |_| panic!(), |_| panic!()).unwrap();
        stream.set_aed_class_mask(1 << 3).unwrap();
        assert!(stream.set_aed_class_mask(1 << AED_NUM_CLASSES).is_err());
        stream.feed_ambient_pcm_each(&pcm[..960], 150, |_| panic!(), |_| panic!()).unwrap();
        stream.reset();
        let mut events = Vec::new();
        for (i, chunk) in pcm.chunks(320).enumerate() {
            stream.feed_ambient_pcm_each(chunk, 300 + i as u64 * 20, |_| {}, |event| {
                if event.kind == DetectionEventKind::AedDetected {
                    events.push((event.spotter_or_class_id, event.decision_sample, event.timestamp_ms));
                }
            }).unwrap();
        }
        assert_eq!(events, [(3, 960, 360)]);
        stream.set_aed_class_mask(0).unwrap();
        stream.feed_ambient_pcm_each(&pcm, 450, |_| panic!(), |_| panic!()).unwrap();
    }

    #[test]
    fn stop_only_has_no_wake_and_preserves_sample_time() {
        let plan = crate::synth::stop_only_plan();
        let decoder = SpotterEngine::from_stop_only_single_bytes(&plan, ScalarRefBackend).unwrap();
        assert!(decoder.profile().spotters.iter().all(|s| s.is_stop));
        assert_eq!(decoder.reducer().wake_id(), None);
        let mut session = UniversalStreamSession::new(decoder, UniversalStreamConfig::default());
        assert!(session.set_heads(true, false).is_err());
        assert!(session.is_stop_enabled());
        let mut stops = Vec::new();
        let mut steps = Vec::new();
        session.feed_mic_pcm_each(&[0; 3840], 1000, |step| {
            assert_eq!(step.wake_attribution, CandidateAttribution::NotConfigured);
            steps.push(step.timestamp_ms);
        }, |event| {
            assert_eq!(event.kind, DetectionEventKind::StopAccepted);
            stops.push(event.decision_sample);
        }).unwrap();
        assert_eq!(steps, [1060, 1120, 1180]);
        assert_eq!(stops.len(), 1);
        assert!(stops[0] > 0);

        let wake_only = build_synthetic_single_plan(&SyntheticSingleSpec {
            include_stop: false,
            ..SyntheticSingleSpec::default()
        });
        assert!(SpotterEngine::from_stop_only_single_bytes(&wake_only, ScalarRefBackend).is_err());
    }

    #[test]
    fn shared_encoder_skips_disabled_consumers_and_restarts_cleanly() {
        let mut logits = [-5.0; 15];
        logits[2] = 5.0;
        let (enc, head) = build_synthetic_odyssey_plans(StreamRole::Input, &logits);
        let decoder = SpotterEngine::from_stop_only_odyssey_bytes(
            &enc, &head, ScalarRefBackend,
        ).unwrap();
        let mut session = UniversalStreamSession::new(decoder, UniversalStreamConfig::default());
        let mut samples = Vec::new();
        for _ in 0..2 {
            session.set_heads(false, false).unwrap();
            let steps = session.encoder_step_count();
            session.feed_mic_pcm_each(&[0; 3840], 0, |_| panic!(), |_| panic!()).unwrap();
            assert_eq!(session.encoder_step_count(), steps);
            session.set_heads(false, true).unwrap();
            session.feed_mic_pcm_each(&[0; 3840], 0, |step| {
                assert_eq!(step.decision.wake.spotter_id, None);
            }, |event| {
                assert_eq!(event.kind, DetectionEventKind::StopAccepted);
                samples.push(event.decision_sample);
            }).unwrap();
            assert_eq!(session.encoder_step_count(), steps + 2);
            assert_eq!(session.head_step_count(0), Some(steps + 2));
        }
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0], samples[1]);
    }

    #[test]
    fn integrated_stop_hold_releases_on_end_but_not_after_mute() {
        let plan = crate::synth::stop_only_plan();
        let mut playback_policy = PlaybackPolicyConfig::show_strict();
        playback_policy.retrospective_hold_ms = 300;
        let config = UniversalStreamConfig { playback_policy, ..UniversalStreamConfig::default() };
        let decoder = || SpotterEngine::from_stop_only_single_bytes(&plan, ScalarRefBackend).unwrap();
        let mut session = UniversalStreamSession::new(decoder(), config);
        session.attach_playback_engine(decoder());
        for mute in [true, false] {
            session.reset();
            session.start_reply();
            session.feed_mic_pcm_each(&[1; 3000], 0, |_| {}, |ev| {
                assert_ne!(ev.kind, DetectionEventKind::StopAccepted);
            }).unwrap();
            let held = session.pending_held_stop.expect("Stop deferred until reply ends");
            session.end_reply();
            if mute {
                session.set_muted(true);
                session.set_muted(false);
            }
            let mut events = Vec::new();
            session.feed_mic_pcm_each(&[], 190, |_| {}, |event| {
                if event.kind == DetectionEventKind::StopAccepted {
                    events.push(event.decision_sample);
                }
            }).unwrap();
            if mute {
                assert!(events.is_empty());
            } else {
                assert_eq!(events, [held.decision_sample]);
            }
        }
    }

    #[test]
    fn partial_gating_never_arms_wake_state_and_does_not_restart_encoder() {
        let spec = SyntheticSingleSpec { class_logits: [-5.0, 5.0, -5.0], ..Default::default() };
        let plan = build_synthetic_single_plan(&spec);
        let mut session = UniversalStreamSession::from_single_bytes(
            &plan, ScalarRefBackend, "COMPUTER", true, UniversalStreamConfig::default(),
        ).unwrap();
        session.set_heads(false, true).unwrap();
        session.feed_mic_pcm_each(&[1; 2400], 0, |step| {
            assert_eq!(step.wake_attribution, CandidateAttribution::DisabledByPolicy);
            assert_eq!(step.decision.wake.raw_score, 0.0);
            assert_eq!(step.decision.state_after, WakeMachineState::Sleep);
        }, |_| panic!()).unwrap();
        assert_eq!(session.encoder_step_count(), 2);
        session.set_heads(true, false).unwrap();
        let mut wakes = Vec::new();
        // The 0.5 smoother needs three active steps to exceed 0.8. The
        // decoder's first two (gated) steps must not contribute to its history.
        session.feed_mic_pcm_each(&[1; 2880], 150, |_| {}, |event| {
            if event.kind == DetectionEventKind::WakeAccepted {
                wakes.push(event.decision_sample);
            }
        }).unwrap();
        assert_eq!(wakes, [5 * 6 * 160]);
    }

    #[test]
    fn held_stop_release_requires_continuity_and_normal_end() {
        let plan = crate::synth::stop_only_plan();
        let decoder = SpotterEngine::from_stop_only_single_bytes(&plan, ScalarRefBackend).unwrap();
        let mut policy = PlaybackPolicyConfig::show_strict();
        policy.retrospective_hold_ms = 100;
        let mut filter = PairedRenderFilter::new(decoder, policy);
        for (position, flush, reset, release) in [
            (640, true, false, true),
            (640, false, false, false),
            (960, true, false, false),
            (640, true, true, false),
        ] {
            for i in 0..2 {
                let verdict = filter.step_gated(
                    None, i * 320, i, false, false, true, false, true, 10 + i, 1600 + i * 320,
                ).unwrap();
                assert!(verdict.stop_held);
            }
            assert_eq!(filter.pending_held_stop().unwrap().decision_hop, 10);
            let end = filter.step_gated_with_stop_meta(
                None, position, 2, reset, true, flush, false, false, false, 0, 0, None,
            ).unwrap();
            assert_eq!(end.released_stop.map(|s| s.decision_hop), release.then_some(10));
            assert!(filter.pending_held_stop().is_none());
        }
    }

    #[test]
    fn disabled_window_never_scores_render_and_timing_updates_are_atomic() {
        let plan = crate::synth::stop_only_plan();
        let decoder = SpotterEngine::from_stop_only_single_bytes(&plan, ScalarRefBackend).unwrap();
        let mut filter = PairedRenderFilter::for_veto(
            decoder, PlaybackPolicyConfig::unconfigured_window(SuppressionMode::StrictShow),
        );
        for i in 0..10 {
            let verdict = filter.step_gated(
                Some(&[1; 320]), 320 * i, i, false, false, true, false, true, i, i * 320,
            ).unwrap();
            assert!(!verdict.stop_held && !verdict.stop_veto);
        }
        assert_eq!(filter.decoder().encoder_step_count(), 0);
        filter.set_timing(Some(250), -40, 100).unwrap();
        let held = filter.step_gated(None, 3200, 10, false, false, true, false, true, 20, 3200).unwrap();
        assert!(held.stop_held);
        assert!(filter.set_timing(None, -40, 0).is_err());
        assert_eq!(filter.pending_held_stop().unwrap().deadline_ms, 300);
        filter.set_timing(Some(250), 0, 20).unwrap();
        let next = filter.step_gated(None, 3520, 11, false, false, false, false, false, 0, 0).unwrap();
        assert_eq!(next.released_stop.unwrap().decision_sample, 3200);
    }

    #[test]
    fn absent_stop_is_not_an_explicit_disable_when_switching_heads() {
        let (enc, _) = build_synthetic_odyssey_plans(StreamRole::Input, &[-6.0; 15]);
        let wake = crate::synth::build_odyssey_head("FIRST", StreamRole::Input, &[-5.0, 5.0, -5.0], false);
        let both = crate::synth::build_odyssey_head("NEXT", StreamRole::Input, &[-5.0, -5.0, 5.0], true);
        let mut engine = SpotterEngine::from_odyssey_multi_head_bytes(
            &enc, &[&wake, &both], ScalarRefBackend, "FIRST", false,
        ).unwrap();
        assert!(!engine.stop_configured());
        engine.reducer_mut().set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
        engine.select_wake_word("NEXT").unwrap();
        let mut accepted = false;
        engine.push_pcm_i16_each(&[0; 3840], &[], |d| accepted |= d.stop.accepted).unwrap();
        assert!(accepted);
        engine.set_heads(true, false).unwrap();
        engine.select_wake_word("FIRST").unwrap();
        engine.select_wake_word("NEXT").unwrap();
        assert!(!engine.is_stop_enabled());
    }

    #[test]
    fn wave9_shared_encoder_multi_head_selection_zero_idle_inference() {
        use crate::synth::build_synthetic_odyssey_single_word_head;

        let (enc_b, _default_head) =
            build_synthetic_odyssey_plans(StreamRole::Input, &[-6.0_f32; 15]);
        // Two distinct single-word+Stop heads sharing the ONE 100-dim encoder:
        //   head 0: ALEXA (high wake logit) + STOP
        //   head 1: ECHO  (high wake logit) + STOP
        let head_alexa =
            build_synthetic_odyssey_single_word_head("ALEXA", StreamRole::Input, &[-5.0, 5.0, -5.0]);
        let head_echo =
            build_synthetic_odyssey_single_word_head("ECHO", StreamRole::Input, &[-5.0, 5.0, -5.0]);

        let mut sess = UniversalStreamSession::from_odyssey_multi_head_bytes(
            &enc_b,
            &[&head_alexa, &head_echo],
            ScalarRefBackend,
            "ALEXA",
            true,
            UniversalStreamConfig::default(),
        )
        .expect("build multi-head shared-encoder session");

        // Attach an independent playback-reference decoder and standalone Stop eligibility to verify
        // switching wake words preserves Stop/render configuration cleanly without rebuilding.
        let mut pb_spec = SyntheticSingleSpec::default();
        pb_spec.role = StreamRole::Playback;
        let pb_plan = build_synthetic_single_plan(&pb_spec);
        sess.attach_playback_single_bytes(&pb_plan, ScalarRefBackend, "COMPUTER")
            .unwrap();
        sess.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });

        assert_eq!(sess.head_count(), 2);
        assert_eq!(sess.active_head_index(), 0);
        assert_eq!(sess.selected_wake_name(), "ALEXA");
        assert_eq!(sess.head_step_count(0), Some(0));
        assert_eq!(sess.head_step_count(1), Some(0));

        // 1. Run 320 ms (30 hops -> 3 Odyssey steps) with ALEXA active -> head 1 MUST run 0 steps!
        let pcm = tone_pcm(5_120, 3000.0);
        let mut events = Vec::new();
        sess.feed_mic_pcm_each(&pcm, 0, |_| {}, |e| events.push(e))
            .unwrap();
        assert_eq!(sess.encoder_step_count(), 3);
        assert_eq!(sess.head_step_count(0), Some(3));
        assert_eq!(
            sess.head_step_count(1),
            Some(0),
            "unselected head 1 MUST execute ZERO inference steps"
        );
        assert!(events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeAccepted && sess.event_label(e) == "ALEXA"));

        // 2. Switch to ECHO via select_wake_word (NO encoder rebuild!) -> preserves render & Stop mode!
        sess.feed_playback_ref(&pcm, 0, |_| {}).unwrap();
        assert!(sess.playback_ref.as_ref().unwrap().total_hops() > 0);
        sess.select_wake_word("ECHO")
            .expect("switch to ECHO head");
        assert_eq!(sess.active_head_index(), 1);
        assert_eq!(sess.selected_wake_name(), "ECHO");
        let pb = sess.playback_ref.as_ref().unwrap();
        assert_eq!(pb.selected_wake_name(), "COMPUTER");
        assert_eq!(pb.total_hops(), 0);
        assert_eq!(
            sess.playback_tracker.reference_status(),
            PlaybackReferenceStatus::Qualified
        );
        assert!(sess.stop_configured());

        events.clear();
        sess.feed_mic_pcm_each(&pcm, 1_000, |_| {}, |e| events.push(e))
            .unwrap();
        assert_eq!(sess.encoder_step_count(), 6);
        assert_eq!(
            sess.head_step_count(0),
            Some(3),
            "previously active head 0 MUST remain frozen (zero idle inference)"
        );
        assert_eq!(sess.head_step_count(1), Some(3));
        assert!(events
            .iter()
            .any(|e| e.kind == DetectionEventKind::WakeAccepted && sess.event_label(e) == "ECHO"));

        // 3. Unknown wake word fails closed without mutating active_head_index.
        assert!(sess.select_wake_word("NONEXISTENT_WORD").is_err());
        assert_eq!(sess.active_head_index(), 1);

        // 4. Attach a 3rd head dynamically at setup time (COMPUTER) and switch cleanly.
        let head_comp = build_synthetic_odyssey_single_word_head(
            "COMPUTER",
            StreamRole::Input,
            &[-5.0, 5.0, -5.0],
        );
        let idx = sess
            .attach_odyssey_head_bytes(&head_comp, ScalarRefBackend, true)
            .expect("attach 3rd head");
        assert_eq!(idx, 2);
        assert_eq!(sess.head_count(), 3);
        assert_eq!(sess.head_step_count(2), Some(0));

        sess.select_wake_word("COMPUTER").unwrap();
        assert_eq!(sess.active_head_index(), 2);
        sess.feed_mic_pcm_each(&pcm, 2_000, |_| {}, |_| {}).unwrap();
        assert_eq!(sess.encoder_step_count(), 9);
        assert_eq!(sess.head_step_count(0), Some(3));
        assert_eq!(sess.head_step_count(1), Some(3));
        assert_eq!(sess.head_step_count(2), Some(3));

        // 5. Attaching a shared-encoder head to a single-stage session fails closed.
        let single_plan = build_synthetic_single_plan(&SyntheticSingleSpec::default());
        let mut single_sess = UniversalStreamSession::from_single_bytes(
            &single_plan,
            ScalarRefBackend,
            "COMPUTER",
            true,
            UniversalStreamConfig::default(),
        )
        .unwrap();
        assert!(single_sess
            .attach_odyssey_head_bytes(&head_alexa, ScalarRefBackend, true)
            .is_err());
    }
}
