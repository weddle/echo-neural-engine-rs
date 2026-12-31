//! Measured 10 ms hop clock, shared Rust wake/Stop state reducer, and unified streaming engine.
//!
//! All hot-path evaluation uses preallocated state and returns fixed-size `Copy` structures
//! (`StepDecision`, `CandidateEvidence`) with zero steady-state heap allocation.

use ene_frontend::{SharedAudioFrontEnd, AED_NUM_BINS, FRAME_LEN, FRAME_SHIFT, ODYSSEY_NUM_BINS};
use ene_kernels::EneBackend;

use crate::odyssey::{
    ExponentialDecaySmoother, KeywordAlignment, PredictedIndexCalculator, WakeMachineState,
    WeightedGeometricAverageAggregator, ODYSSEY_EMB_DIM, ODYSSEY_FRAMES_PER_STEP,
};
use crate::profile::{
    BundleProfile, ClassifierKind, ClientProperty, ProfileError, ServiceContext, SpotterId,
    SpotterProfile, StopOverride, ThresholdSource,
};
use crate::session::{EneSession, RuntimeError};

/// Standard 6-hop cadence used by Crown and standalone Biscuit neural wake models (60 ms).
pub const STANDALONE_FRAMES_PER_STEP: usize = 6;

/// Why a candidate was not accepted as a user action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RejectionReason {
    /// Candidate was accepted (no rejection).
    None = 0,
    /// Post-classifier score was below accept threshold (or non-finite).
    BelowThreshold = 1,
    /// Spotter was within its independent lock period.
    LockedOut = 2,
    /// Spotter is inactive in the current state (e.g. Stop in Sleep under strict mode).
    InactiveState = 3,
    /// Multi-word head spotter is not the owner-selected wake word.
    NotSelected = 4,
    /// Stop cannot piggyback on the same hop that woke the machine from Sleep.
    SameHopPiggyback = 5,
    /// Vetoed by playback reference or speech-mark suppression.
    PlaybackSuppressed = 6,
    /// Stop suppressed because its preceding wake was playback-suppressed.
    SuppressedWakeCascade = 7,
    /// Reached notify threshold only; never triggers a user command.
    NotifyOnly = 8,
    /// Profile does not declare this spotter (e.g. wake-only bundle with no Stop).
    NotConfigured = 9,
    /// Spotter is configured in the model but explicitly disabled by runtime policy (`stop_enabled = false`).
    DisabledByPolicy = 10,
}

/// Controls whether bare Stop is eligible outside the factory `wake -> STOP` grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopEligibilityMode {
    /// Firmware-faithful reference mode: Stop is eligible only while the reducer is `Awake`.
    StrictReference,
    /// Fork mode: Stop is independently eligible whenever the host service lifecycle
    /// (active reply, ringing alarm, or media) marks `standalone_active = true`, without
    /// synthesizing a fake wake. Raw grammar state remains separate.
    Standalone { active: bool },
}

/// Fixed-size, zero-allocation evidence for one wake or Stop candidate on a logical hop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateEvidence {
    pub spotter_id: Option<SpotterId>,
    pub raw_score: f32,
    pub score: f32,
    pub accept_threshold: f32,
    pub notify_threshold: Option<f32>,
    pub threshold_source: ThresholdSource,
    pub notified: bool,
    pub accepted: bool,
    pub locked_out: bool,
    pub rejection: RejectionReason,
    pub alignment: Option<KeywordAlignment>,
    pub decision_hop: u64,
    pub decision_sample: u64,
}

impl CandidateEvidence {
    pub const fn not_configured(decision_hop: u64, decision_sample: u64) -> Self {
        Self {
            spotter_id: None,
            raw_score: 0.0,
            score: 0.0,
            accept_threshold: 0.0,
            notify_threshold: None,
            threshold_source: ThresholdSource::FirmwareBase,
            notified: false,
            accepted: false,
            locked_out: false,
            rejection: RejectionReason::NotConfigured,
            alignment: None,
            decision_hop,
            decision_sample,
        }
    }
}

/// Fixed-size, zero-allocation result of evaluating one logical hop in [`WakeReducer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepDecision {
    pub decision_hop: u64,
    pub decision_sample: u64,
    pub state_before: WakeMachineState,
    pub state_after: WakeMachineState,
    /// Set to the exact deadline hop when an awake timeout fired before evaluation.
    pub expired_at_hop: Option<u64>,
    pub deadline_hop: Option<u64>,
    pub wake: CandidateEvidence,
    pub stop: CandidateEvidence,
}

/// Sliding max-history ring buffer (preallocated, zero-alloc on hot path).
#[derive(Clone, Debug)]
struct ScoreHistory {
    buf: Vec<f32>,
    head: usize,
    filled: usize,
}

impl ScoreHistory {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0.0_f32; size.max(1)],
            head: 0,
            filled: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.head = 0;
        self.filled = 0;
    }

    fn push_and_max(&mut self, val: f32) -> f32 {
        if self.buf.len() == 1 {
            self.buf[0] = val;
            self.filled = 1;
            return val;
        }
        self.buf[self.head] = val;
        self.head = (self.head + 1) % self.buf.len();
        if self.filled < self.buf.len() {
            self.filled += 1;
        }
        let mut m = f32::NEG_INFINITY;
        for &v in &self.buf[..self.filled] {
            if v > m {
                m = v;
            }
        }
        m
    }
}

/// Moving-average max-pool classifier (`moving-average-max-pool`, e.g. `en-US`/`en-GB`/`es-ES` ALEXA).
///
/// Matches `libpryon.so`: retains a preallocated circular score history, trims the
/// newest `trim_tail` entries (`n = filled - trim_tail`), computes sliding box averages of
/// width `window_size`, and returns the maximum across all untrimmed windows (zero allocations).
#[derive(Clone, Debug)]
struct MovingAverageMaxPool {
    window_size: usize,
    trim_tail: usize,
    ring: Vec<f32>,
    head: usize,
    filled: usize,
}

impl MovingAverageMaxPool {
    fn new(window_size: usize, trim_tail: usize, history_steps: usize) -> Self {
        let win = window_size.max(1);
        let cap = history_steps.max(win.saturating_add(trim_tail).saturating_add(1));
        Self {
            window_size: win,
            trim_tail,
            ring: vec![0.0_f32; cap],
            head: 0,
            filled: 0,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.head = 0;
        self.filled = 0;
    }

    #[inline]
    fn sample_at(&self, chrono_idx: usize) -> f32 {
        let cap = self.ring.len();
        let start = if self.filled == cap { self.head } else { 0 };
        self.ring[(start + chrono_idx) % cap]
    }

    fn update(&mut self, val: f32) -> f32 {
        let cap = self.ring.len();
        self.ring[self.head] = val;
        self.head = (self.head + 1) % cap;
        if self.filled < cap {
            self.filled += 1;
        }
        let n = self.filled.saturating_sub(self.trim_tail);
        if n == 0 {
            return 0.0;
        }
        if n < self.window_size {
            let mut sum = 0.0_f32;
            for i in 0..n {
                sum += self.sample_at(i);
            }
            return sum / (n as f32);
        }
        let inv_w = 1.0_f32 / (self.window_size as f32);
        let mut window_sum = 0.0_f32;
        for i in 0..self.window_size {
            window_sum += self.sample_at(i);
        }
        let mut best = window_sum * inv_w;
        for i in self.window_size..n {
            window_sum += self.sample_at(i) - self.sample_at(i - self.window_size);
            let avg = window_sum * inv_w;
            if avg > best {
                best = avg;
            }
        }
        best
    }
}

#[derive(Clone, Debug)]
enum ClassifierRuntime {
    ExponentialDecay(ExponentialDecaySmoother),
    MovingAverageMaxPool(MovingAverageMaxPool),
    WeightedGeometricAverage {
        smoothers: Vec<Option<ExponentialDecaySmoother>>,
        histories: Vec<ScoreHistory>,
        aggregator: WeightedGeometricAverageAggregator,
    },
}

impl ClassifierRuntime {
    fn from_profile(profile: &SpotterProfile, step_hops: usize) -> Self {
        match &profile.classifier {
            ClassifierKind::ExponentialDecay { decay_rate } => {
                Self::ExponentialDecay(ExponentialDecaySmoother::new(*decay_rate))
            }
            ClassifierKind::MovingAverageMaxPool {
                window_size,
                trim_tail,
            } => {
                let hist_hops = profile
                    .components
                    .first()
                    .map_or(1, |c| c.history_size_hops);
                let hist_steps = hist_hops.max(1).div_ceil(step_hops.max(1));
                Self::MovingAverageMaxPool(MovingAverageMaxPool::new(
                    *window_size,
                    *trim_tail,
                    hist_steps,
                ))
            }
            ClassifierKind::WeightedGeometricAverage { weights } => {
                let smoothers = profile
                    .components
                    .iter()
                    .map(|c| c.smoother_decay.map(ExponentialDecaySmoother::new))
                    .collect();
                let histories = profile
                    .components
                    .iter()
                    .map(|c| {
                        let steps = c.history_size_hops.max(1).div_ceil(step_hops.max(1));
                        ScoreHistory::new(steps)
                    })
                    .collect();
                Self::WeightedGeometricAverage {
                    smoothers,
                    histories,
                    aggregator: WeightedGeometricAverageAggregator::new(weights.clone()),
                }
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::ExponentialDecay(s) => s.reset(),
            Self::MovingAverageMaxPool(p) => p.reset(),
            Self::WeightedGeometricAverage {
                smoothers,
                histories,
                ..
            } => {
                for s in smoothers.iter_mut().flatten() {
                    s.reset();
                }
                for h in histories.iter_mut() {
                    h.reset();
                }
            }
        }
    }

    /// Evaluates one model step and returns `(raw_score, post_classifier_score)`.
    fn update(&mut self, comp_raw: &[f32]) -> (f32, f32) {
        let raw0 = comp_raw.first().copied().unwrap_or(0.0);
        if !comp_raw.iter().all(|v| v.is_finite()) {
            return (raw0, f32::NAN);
        }
        match self {
            Self::ExponentialDecay(s) => (raw0, s.update(raw0)),
            Self::MovingAverageMaxPool(p) => (raw0, p.update(raw0)),
            Self::WeightedGeometricAverage {
                smoothers,
                histories,
                aggregator,
            } => {
                let mut scores = [0.0_f32; 8];
                let n = comp_raw.len().min(scores.len());
                for i in 0..n {
                    let mut v = comp_raw[i];
                    if let Some(Some(sm)) = smoothers.get_mut(i) {
                        v = sm.update(v);
                    }
                    if let Some(h) = histories.get_mut(i) {
                        v = h.push_and_max(v);
                    }
                    scores[i] = v;
                }
                let agg = if n == 1 {
                    scores[0]
                } else {
                    aggregator.score(&scores[..n])
                };
                (raw0, agg)
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SpotterRuntime {
    classifier: ClassifierRuntime,
    /// Exclusive hop at which the independent spotter lockout clears (`hop >= lockout_until_hop`).
    lockout_until_hop: Option<u64>,
}

impl SpotterRuntime {
    fn new(profile: &SpotterProfile, step_hops: usize) -> Self {
        Self {
            classifier: ClassifierRuntime::from_profile(profile, step_hops),
            lockout_until_hop: None,
        }
    }

    fn reset(&mut self) {
        self.classifier.reset();
        self.lockout_until_hop = None;
    }

    #[inline]
    fn is_locked_out(&self, hop: u64) -> bool {
        self.lockout_until_hop.is_some_and(|until| hop < until)
    }
}

/// Capability summary for one declared spotter in a validated model bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct SpotterCapability {
    pub id: SpotterId,
    pub name: String,
    pub is_stop: bool,
    pub base_accept_threshold: f32,
    pub base_notify_threshold: Option<f32>,
    pub effective_accept_override: Option<f32>,
    pub effective_notify_override: Option<f32>,
    pub lock_period_hops: u64,
    pub classifier: ClassifierKind,
}

/// Complete introspectable capability summary for a loaded [`SpotterEngine`] / [`UniversalStreamSession`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCapabilities {
    pub role: crate::profile::StreamRole,
    pub bundle_sha256: String,
    pub keyword_config: String,
    pub sample_rate: u32,
    pub hop_ms: u32,
    pub step_hops: usize,
    pub awake_timeout_hops: Option<u64>,
    pub selected_wake: String,
    pub stop_configured: bool,
    pub stop_enabled: bool,
    pub spotters: Vec<SpotterCapability>,
}

/// Shared Rust state-machine reducer with exact 10 ms hop clock.
///
/// Tracks:
/// - `deadline_hop: Option<u64>` bound from `op.cfg.json`'s `awake.timeout.duration` (never hard-coded)
/// - `pending_expired_hop: Option<u64>` preserving exact off-step expirations across neural step cadence
/// - Independent per-spotter classifiers and lockouts
/// - Single selected wake word + optional native Stop (with explicit `stop_enabled` policy gate)
/// - Validated per-spotter threshold overrides (zero-alloc on hot path)
/// - Separate `StrictReference` vs `Standalone` Stop eligibility
#[derive(Clone, Debug)]
pub struct WakeReducer {
    profile: BundleProfile,
    selected_wake: Option<SpotterId>,
    wake_enabled: bool,
    stop_id: Option<SpotterId>,
    stop_enabled: bool,
    spotters: Vec<SpotterRuntime>,
    /// Preallocated per-spotter `(accept, notify)` runtime threshold overrides (zero-alloc hot path).
    spotter_overrides: Vec<Option<(f32, Option<f32>)>>,
    machine_state: WakeMachineState,
    awake_timeout_hops: Option<u64>,
    deadline_hop: Option<u64>,
    /// Exact hop at which an off-step `advance_clock` timeout fired, preserved until consumed by
    /// the next `reduce_scores` step so `StepDecision.expired_at_hop` never drops off-step expiries.
    pending_expired_hop: Option<u64>,
    last_hop: u64,
    cooldown_hops: u64,
    stop_mode: StopEligibilityMode,
    service_context: ServiceContext,
    owner_stop_override: Option<StopOverride>,
    align_calc: PredictedIndexCalculator,
}

impl WakeReducer {
    /// Creates a new [`WakeReducer`] for a validated [`BundleProfile`].
    ///
    /// If `require_stop` is true and the profile does not declare a Stop spotter, returns
    /// [`ProfileError::StopNotAvailable`] (fail closed).
    pub fn new(
        profile: BundleProfile,
        selected_wake_label: &str,
        require_stop: bool,
        step_hops: usize,
    ) -> Result<Self, ProfileError> {
        let id = profile.resolve_wake_id(selected_wake_label)?;
        Self::with_selection(profile, Some(id), require_stop, step_hops)
    }

    fn with_selection(
        profile: BundleProfile,
        selected_wake: Option<SpotterId>,
        require_stop: bool,
        step_hops: usize,
    ) -> Result<Self, ProfileError> {
        let stop_id = profile.stop_id();
        if require_stop && stop_id.is_none() {
            return Err(ProfileError::StopNotAvailable);
        }

        let (initial_state, awake_timeout_hops) = match &profile.state_machine {
            Some(sm) => (sm.initial, sm.awake_timeout_hops),
            None => (WakeMachineState::Sleep, None),
        };

        let spotter_count = profile.spotters.len();
        let spotters = profile
            .spotters
            .iter()
            .map(|sp| SpotterRuntime::new(sp, step_hops))
            .collect();

        let align_calc = PredictedIndexCalculator {
            window_frames: 100,
            frame_shift_msec: profile.hop_ms,
            sample_rate: profile.sample_rate,
            client_preroll_enabled: true,
        };

        Ok(Self {
            profile,
            selected_wake,
            wake_enabled: selected_wake.is_some(),
            stop_id,
            stop_enabled: stop_id.is_some(),
            spotters,
            spotter_overrides: vec![None; spotter_count],
            machine_state: initial_state,
            awake_timeout_hops,
            deadline_hop: None,
            pending_expired_hop: None,
            last_hop: 0,
            cooldown_hops: 0,
            stop_mode: if selected_wake.is_some() {
                StopEligibilityMode::StrictReference
            } else {
                StopEligibilityMode::Standalone { active: true }
            },
            service_context: ServiceContext::WakeFollowing,
            owner_stop_override: None,
            align_calc,
        })
    }

    #[inline]
    pub fn profile(&self) -> &BundleProfile {
        &self.profile
    }

    #[inline]
    /// Wake-session accessor retained for v1 users. For optional heads use `wake_id`.
    /// Panics if called on a Stop-only session without selecting a wake word.
    pub fn selected_wake_id(&self) -> SpotterId {
        self.selected_wake.expect("Stop-only session has no wake word")
    }

    pub fn wake_id(&self) -> Option<SpotterId> {
        self.selected_wake
    }

    pub fn is_wake_enabled(&self) -> bool {
        self.wake_enabled
    }

    pub(crate) fn has_active_heads(&self) -> bool {
        self.wake_enabled || self.stop_enabled
    }

    fn set_heads(&mut self, wake: bool, stop: bool) -> Result<(), RuntimeError> {
        if wake && self.selected_wake.is_none() {
            return Err(RuntimeError::Pipeline("no wake selected for Stop-only engine".into()));
        }
        self.set_stop_enabled(stop)
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        if self.wake_enabled != wake {
            self.wake_enabled = wake;
            if let Some(id) = self.selected_wake {
                self.spotters[id.0].reset();
            }
            self.machine_state = WakeMachineState::Sleep;
            self.deadline_hop = None;
            self.pending_expired_hop = None;
        }
        Ok(())
    }

    #[inline]
    pub fn stop_id(&self) -> Option<SpotterId> {
        self.stop_id
    }

    #[inline]
    pub fn is_stop_enabled(&self) -> bool {
        self.stop_id.is_some() && self.stop_enabled
    }

    /// Explicitly enables or disables native Stop evaluation.
    /// Fails closed with [`ProfileError::StopNotAvailable`] if `enabled == true` when the
    /// loaded model declares no Stop spotter.
    pub fn set_stop_enabled(&mut self, enabled: bool) -> Result<(), ProfileError> {
        if enabled && self.stop_id.is_none() {
            return Err(ProfileError::StopNotAvailable);
        }
        if enabled != self.stop_enabled {
            if let Some(id) = self.stop_id {
                self.spotters[id.0].reset();
            }
            self.stop_enabled = enabled;
        }
        Ok(())
    }

    #[inline]
    pub fn machine_state(&self) -> WakeMachineState {
        self.machine_state
    }

    #[inline]
    pub fn deadline_hop(&self) -> Option<u64> {
        self.deadline_hop
    }

    #[inline]
    pub fn pending_expired_hop(&self) -> Option<u64> {
        self.pending_expired_hop
    }

    #[inline]
    pub fn last_hop(&self) -> u64 {
        self.last_hop
    }

    pub fn set_cooldown_hops(&mut self, hops: u64) {
        self.cooldown_hops = hops;
    }

    pub fn set_stop_eligibility(&mut self, mode: StopEligibilityMode) {
        self.stop_mode = mode;
    }

    pub fn set_service_context(&mut self, ctx: ServiceContext) {
        self.service_context = ctx;
    }

    pub fn set_align_calculator(&mut self, calc: PredictedIndexCalculator) {
        self.align_calc = calc;
    }

    pub fn align_calculator(&self) -> PredictedIndexCalculator {
        self.align_calc
    }

    #[inline]
    pub fn selected_wake_name(&self) -> &str {
        self.selected_wake.map_or("", |id| &self.profile.spotter(id).name)
    }

    /// Switches the active wake spotter to `label` (case-insensitive), clears stale threshold
    /// overrides, and resets reducer state.
    pub fn select_wake_word(&mut self, label: &str) -> Result<SpotterId, ProfileError> {
        let id = self.profile.resolve_wake_id(label)?;
        self.selected_wake = Some(id);
        self.clear_spotter_threshold_overrides();
        self.reset();
        Ok(id)
    }

    /// Sets an explicit runtime threshold override for a named spotter (case-insensitive,
    /// covering both wake words and `"STOP"`).
    ///
    /// Fails closed on unknown spotter names or non-finite thresholds; never silently accepts
    /// an unsupported override.
    pub fn set_spotter_threshold_override(
        &mut self,
        label: &str,
        accept: f32,
        notify: Option<f32>,
    ) -> Result<SpotterId, ProfileError> {
        if !accept.is_finite() {
            return Err(ProfileError::InvalidSpotter(format!(
                "{label}: non-finite threshold override accept={accept}"
            )));
        }
        if let Some(n) = notify {
            if !n.is_finite() {
                return Err(ProfileError::InvalidSpotter(format!(
                    "{label}: non-finite threshold override notify={n}"
                )));
            }
        }
        let Some(sp) = self.profile.spotters.iter().find(|s| s.name.eq_ignore_ascii_case(label)) else {
            return Err(ProfileError::UnknownSpotter(label.to_string()));
        };
        self.spotter_overrides[sp.id.0] = Some((accept, notify));
        Ok(sp.id)
    }

    /// Clears all per-spotter runtime threshold overrides set via [`set_spotter_threshold_override`].
    pub fn clear_spotter_threshold_overrides(&mut self) {
        self.spotter_overrides.fill(None);
    }

    /// Returns the active runtime threshold override `(accept, notify)` for `id`, if any.
    #[inline]
    pub fn spotter_threshold_override(&self, id: SpotterId) -> Option<(f32, Option<f32>)> {
        self.spotter_overrides.get(id.0).copied().flatten()
    }

    /// Builds a complete capability/threshold snapshot for diagnostics and startup reporting.
    pub fn capabilities(&self, step_hops: usize) -> ModelCapabilities {
        let spotters = self
            .profile
            .spotters
            .iter()
            .map(|sp| {
                let ov = self.spotter_overrides.get(sp.id.0).copied().flatten();
                SpotterCapability {
                    id: sp.id,
                    name: sp.name.clone(),
                    is_stop: sp.is_stop,
                    base_accept_threshold: sp.thresholds.accept,
                    base_notify_threshold: sp.thresholds.notify,
                    effective_accept_override: ov.map(|(a, _)| a),
                    effective_notify_override: ov.and_then(|(_, n)| n),
                    lock_period_hops: sp.lock_period_hops,
                    classifier: sp.classifier.clone(),
                }
            })
            .collect();
        ModelCapabilities {
            role: self.profile.role,
            bundle_sha256: self.profile.bundle_sha256.clone(),
            keyword_config: self.profile.keyword_config.clone(),
            sample_rate: self.profile.sample_rate,
            hop_ms: self.profile.hop_ms,
            step_hops,
            awake_timeout_hops: self.awake_timeout_hops,
            selected_wake: self.selected_wake_name().to_string(),
            stop_configured: self.stop_id.is_some(),
            stop_enabled: self.is_stop_enabled(),
            spotters,
        }
    }

    /// Sets or clears a scoped owner-mode Stop override.
    /// Rejects non-finite thresholds or scope mismatch with the active bundle/role.
    pub fn set_owner_stop_override(
        &mut self,
        ov: Option<StopOverride>,
    ) -> Result<(), ProfileError> {
        if let Some(ref o) = ov {
            o.validate()?;
            if o.bundle_sha256 != self.profile.bundle_sha256 || o.role != self.profile.role {
                return Err(ProfileError::InvalidOverrideScope);
            }
        }
        self.owner_stop_override = ov;
        Ok(())
    }

    /// Resets all classifier, lockout, and state-machine state (e.g. on mute, stream reset,
    /// or profile/selection change).
    pub fn reset(&mut self) {
        for sp in &mut self.spotters {
            sp.reset();
        }
        self.machine_state = self
            .profile
            .state_machine
            .as_ref()
            .map_or(WakeMachineState::Sleep, |sm| sm.initial);
        self.deadline_hop = None;
        self.pending_expired_hop = None;
        self.last_hop = 0;
    }

    /// Advances the 10 ms hop clock to `hop` without running any neural scoring, firing
    /// expiry if `hop >= deadline_hop`. Preserves the expired deadline hop in
    /// `pending_expired_hop` so off-step expirations are never dropped before the next step.
    pub fn advance_clock(&mut self, hop: u64) -> Option<u64> {
        let mut expired = None;
        if self.machine_state == WakeMachineState::Awake {
            if let Some(deadline) = self.deadline_hop {
                if hop >= deadline {
                    self.machine_state = WakeMachineState::Sleep;
                    self.deadline_hop = None;
                    if self.pending_expired_hop.is_none() {
                        self.pending_expired_hop = Some(deadline);
                    }
                    expired = Some(deadline);
                }
            }
        }
        if hop > self.last_hop {
            self.last_hop = hop;
        }
        expired
    }

    /// Evaluates pre-computed post-classifier scores on logical hop `hop` (1-indexed).
    /// Useful for deterministic golden-timer replay tests independent of neural execution.
    pub fn reduce_scores(
        &mut self,
        hop: u64,
        wake_score: f32,
        stop_score: Option<f32>,
        wake_alignment: Option<KeywordAlignment>,
        stop_alignment: Option<KeywordAlignment>,
        client_props: &[ClientProperty<'_>],
    ) -> Result<StepDecision, ProfileError> {
        let spf = self.profile.samples_per_hop();
        let decision_sample = hop.saturating_mul(spf);

        // 1. Advance 10 ms clock and take timeout edge BEFORE evaluating detections on `hop`,
        // preserving any off-step expiry that fired between the previous neural step and `hop`.
        let fired_now = self.advance_clock(hop);
        let expired_at_hop = self.pending_expired_hop.take().or(fired_now);
        let state_before = self.machine_state;

        // 2. Evaluate selected wake candidate against post-expiry state snapshot.
        let mut wake_ev = CandidateEvidence::not_configured(hop, decision_sample);
        if let Some(id) = self.selected_wake {
            wake_ev.spotter_id = Some(id);
            if self.wake_enabled {
                let prof = self.profile.spotter(id);
                let thresholds = if let Some((accept, notify)) = self.spotter_overrides[id.0] {
                    crate::profile::ResolvedThresholds {
                        accept,
                        notify: notify.or(prof.thresholds.notify),
                        source: ThresholdSource::OwnerOverride,
                    }
                } else {
                    prof.resolve_thresholds(client_props)?
                };
                let finite = wake_score.is_finite();
                wake_ev.score = wake_score;
                wake_ev.raw_score = wake_score;
                wake_ev.accept_threshold = thresholds.accept;
                wake_ev.notify_threshold = thresholds.notify;
                wake_ev.threshold_source = thresholds.source;
                wake_ev.locked_out = self.spotters[id.0].is_locked_out(hop);
                wake_ev.notified = finite && thresholds.notify.is_some_and(|nt| wake_score >= nt);
                wake_ev.rejection = if !finite || wake_score < thresholds.accept {
                    if wake_ev.notified {
                        RejectionReason::NotifyOnly
                    } else {
                        RejectionReason::BelowThreshold
                    }
                } else if wake_ev.locked_out {
                    RejectionReason::LockedOut
                } else {
                    RejectionReason::None
                };
            } else {
                wake_ev.rejection = RejectionReason::DisabledByPolicy;
            }
        }
        let wake_can_accept = wake_ev.rejection == RejectionReason::None;

        // 3. Evaluate Stop candidate (if present in profile).
        let (stop_ev, stop_can_accept) = if let Some(sid) = self.stop_id.filter(|_| self.stop_enabled) {
            let stop_prof = self.profile.spotter(sid);
            let stop_thresh = if let Some((acc, not)) = self.spotter_overrides[sid.0] {
                crate::profile::ResolvedThresholds {
                    accept: acc,
                    notify: not.or(stop_prof.thresholds.notify),
                    source: ThresholdSource::OwnerOverride,
                }
            } else {
                stop_prof.resolve_thresholds_with_owner_override(
                    &self.profile.bundle_sha256,
                    self.profile.role,
                    self.service_context,
                    client_props,
                    self.owner_stop_override.as_ref(),
                )?
            };
            let s_score = stop_score.unwrap_or(0.0);
            let s_finite = s_score.is_finite();
            let s_locked = self.spotters[sid.0].is_locked_out(hop);
            let standalone_active = matches!(
                self.stop_mode,
                StopEligibilityMode::Standalone { active: true }
            );
            let stop_eligible = state_before == WakeMachineState::Awake || standalone_active;
            let s_notified =
                stop_eligible && s_finite && stop_thresh.notify.is_some_and(|nt| s_score >= nt);
            let s_meets_accept = s_finite && s_score >= stop_thresh.accept;

            let (accepted, rejection) = if !s_meets_accept {
                (
                    false,
                    if s_notified {
                        RejectionReason::NotifyOnly
                    } else {
                        RejectionReason::BelowThreshold
                    },
                )
            } else if !stop_eligible {
                if wake_can_accept && state_before == WakeMachineState::Sleep {
                    (false, RejectionReason::SameHopPiggyback)
                } else {
                    (false, RejectionReason::InactiveState)
                }
            } else if s_locked {
                (false, RejectionReason::LockedOut)
            } else {
                (true, RejectionReason::None)
            };

            let ev = CandidateEvidence {
                spotter_id: Some(sid),
                raw_score: s_score,
                score: s_score,
                accept_threshold: stop_thresh.accept,
                notify_threshold: stop_thresh.notify,
                threshold_source: stop_thresh.source,
                notified: s_notified,
                accepted,
                locked_out: s_locked,
                rejection,
                alignment: if accepted { stop_alignment } else { None },
                decision_hop: hop,
                decision_sample,
            };
            (ev, accepted)
        } else {
            let mut ev = CandidateEvidence::not_configured(hop, decision_sample);
            if self.stop_id.is_some() {
                ev.spotter_id = self.stop_id;
                ev.rejection = RejectionReason::DisabledByPolicy;
            }
            (ev, false)
        };

        // 4. Same-hop precedence: if already Awake and both wake and Stop fire, prefer Stop
        // From Sleep, Stop cannot piggyback (handled above).
        if wake_can_accept {
            if state_before == WakeMachineState::Awake && stop_can_accept {
                wake_ev.rejection = RejectionReason::InactiveState;
            } else {
                wake_ev.accepted = true;
                wake_ev.alignment = wake_alignment;
            }
        }

        // 5. Commit independent per-spotter lockouts and state transition.
        if let (Some(id), true) = (self.selected_wake, wake_ev.accepted) {
            let lock = self.profile.spotter(id).lock_period_hops.max(self.cooldown_hops);
            if lock > 0 {
                self.spotters[id.0].lockout_until_hop = Some(hop.saturating_add(lock));
            }
        }
        if let (Some(sid), true) = (self.stop_id, stop_can_accept) {
            let lock = self
                .profile
                .spotter(sid)
                .lock_period_hops
                .max(self.cooldown_hops);
            if lock > 0 {
                self.spotters[sid.0].lockout_until_hop = Some(hop.saturating_add(lock));
            }
        }

        // Playback role never mutates user wake/Stop command state if caller inspects it,
        // but the grammar transition itself still tracks Awake/Sleep faithfully.
        if stop_can_accept {
            self.machine_state = WakeMachineState::Sleep;
            self.deadline_hop = None;
        } else if wake_ev.accepted {
            self.machine_state = WakeMachineState::Awake;
            self.deadline_hop = match self.awake_timeout_hops {
                Some(dur) if dur > 0 => Some(hop.saturating_add(dur)),
                _ => None,
            };
        }

        Ok(StepDecision {
            decision_hop: hop,
            decision_sample,
            state_before,
            state_after: self.machine_state,
            expired_at_hop,
            deadline_hop: self.deadline_hop,
            wake: wake_ev,
            stop: stop_ev,
        })
    }

    /// Evaluates raw neural output tensors from a loaded `EneSession` on logical hop `hop`.
    /// Updates classifiers for the selected wake and Stop (sharing one inference pass),
    /// computes alignments from named alignment outputs, and commits the state transition.
    pub fn step_outputs(
        &mut self,
        hop: u64,
        outputs: &[&[f32]],
        client_props: &[ClientProperty<'_>],
    ) -> Result<StepDecision, ProfileError> {
        // Score selected wake spotter.
        let (wake_raw, wake_score, wake_align) = match self.selected_wake {
            Some(id) if self.wake_enabled => self.score_spotter(id, hop, outputs),
            _ => (0.0, 0.0, None),
        };

        // Score Stop spotter if present.
        let (stop_raw, stop_score, stop_align) = if let Some(sid) = self.stop_id.filter(|_| self.stop_enabled) {
            let (r, s, a) = self.score_spotter(sid, hop, outputs);
            (Some(r), Some(s), a)
        } else {
            (None, None, None)
        };

        let mut dec = self.reduce_scores(
            hop,
            wake_score,
            stop_score,
            wake_align,
            stop_align,
            client_props,
        )?;
        dec.wake.raw_score = wake_raw;
        if let Some(sr) = stop_raw {
            dec.stop.raw_score = sr;
        }
        Ok(dec)
    }

    fn score_spotter(
        &mut self,
        id: SpotterId,
        hop: u64,
        outputs: &[&[f32]],
    ) -> (f32, f32, Option<KeywordAlignment>) {
        let prof = &self.profile.spotters[id.0];
        let mut comp_raw = [0.0_f32; 8];
        let n = prof.components.len().min(comp_raw.len());
        for i in 0..n {
            let c = &prof.components[i];
            comp_raw[i] = outputs
                .get(c.scorer_output_idx)
                .and_then(|o| o.get(c.scorer_index))
                .copied()
                .unwrap_or(f32::NAN);
        }
        let (raw0, score) = self.spotters[id.0].classifier.update(&comp_raw[..n]);

        // Extract alignment from the first component that declares an alignment output.
        let alignment = prof.components.iter().find_map(|c| {
            let out_idx = c.alignment_output_idx?;
            let out = outputs.get(out_idx)?;
            let raw_start = *out.get(c.alignment_start_index)?;
            let raw_end = *out.get(c.alignment_end_index)?;
            Some(self.align_calc.calculate(hop as i64, raw_start, raw_end))
        });

        (raw0, score, alignment)
    }
}

/// Maximum supported 10 ms feature hops per streaming inference step (covers 6-hop, 8-hop, etc.).
pub const MAX_STEP_HOPS: usize = 16;
/// Maximum supported intermediate embedding dimension for two-stage encoder+head topologies.
pub const MAX_EMB_DIM: usize = 256;

/// One spotter head sharing a compatible two-stage encoder in [`SpotterEngine`].
struct SharedEncoderHead<B: EneBackend> {
    head: EneSession<B>,
    reducer: WakeReducer,
    steps: u64,
}

/// Model topology backed by [`SpotterEngine`].
enum EngineModel<B: EneBackend> {
    /// Two-stage shared encoder (`step_hops * 64 -> emb_dim`) + one or more compatible spotter
    /// heads. Only `heads[active_head]` executes per step (zero idle head inference).
    Odyssey {
        encoder: EneSession<B>,
        heads: Vec<SharedEncoderHead<B>>,
        active_head: usize,
        encoder_steps: u64,
        emb_dim: usize,
        lfbe_batch: [f32; MAX_STEP_HOPS * ODYSSEY_NUM_BINS],
    },
    /// Single-stage model (`step_hops * 64 -> posteriors + optional alignment`).
    Single {
        net: EneSession<B>,
        reducer: WakeReducer,
        steps: u64,
        lfbe_batch: [f32; MAX_STEP_HOPS * ODYSSEY_NUM_BINS],
    },
}

fn derive_step_hops(input_len: usize, fallback_hops: usize) -> Result<usize, RuntimeError> {
    if input_len == 0 {
        return Ok(fallback_hops);
    }
    if input_len % ODYSSEY_NUM_BINS != 0 {
        return Err(RuntimeError::Pipeline(format!(
            "model input length {input_len} is not a multiple of {ODYSSEY_NUM_BINS} LFBE bins"
        )));
    }
    let hops = input_len / ODYSSEY_NUM_BINS;
    if hops == 0 || hops > MAX_STEP_HOPS {
        return Err(RuntimeError::Pipeline(format!(
            "unsupported model step cadence {hops} hops (supported: 1..={MAX_STEP_HOPS})"
        )));
    }
    Ok(hops)
}

/// Unified streaming wake + Stop engine sharing one frontend, one neural pass, and one active
/// [`WakeReducer`] across two-stage shared-encoder and single-stage models.
pub struct SpotterEngine<B: EneBackend> {
    frontend: SharedAudioFrontEnd,
    model: EngineModel<B>,
    step_hops: usize,
    lfbe_frames_filled: usize,
    total_hops: u64,
    pcm_buf: [i16; FRAME_LEN + 320],
    pcm_used: usize,
    last_lfbe20: [f32; AED_NUM_BINS],
    has_lfbe20: bool,
    last_off_step_expired_hop: Option<u64>,
}

impl<B: EneBackend> SpotterEngine<B> {
    /// Create an independent decoder with the same models and selected word.
    /// Only immutable plans are shared. History, overrides and policy start at
    /// their model defaults, as for a newly opened render reference.
    pub fn fresh_decoder(&self) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        let wake = self.reducer().wake_id().map(|_| self.selected_wake_name());
        match &self.model {
            EngineModel::Odyssey { encoder, heads, .. } => Self::build_odyssey(
                encoder.fresh_session(),
                heads.iter().map(|h| h.head.fresh_session()).collect(),
                wake,
                wake.is_none(),
            ),
            EngineModel::Single { net, .. } => {
                Self::build_single(net.fresh_session(), wake, wake.is_none())
            }
        }
    }

    /// Creates a two-stage (encoder + head) streaming engine bound to `selected_wake_label`.
    /// Derives `step_hops` and `emb_dim` directly from the validated `.ene` plans.
    pub fn from_odyssey_sessions(
        encoder: EneSession<B>,
        head: EneSession<B>,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        Self::from_odyssey_multi_head_sessions(encoder, vec![head], selected_wake_label, require_stop)
    }

    /// Creates a two-stage streaming engine with ONE shared encoder and multiple compatible
    /// wake/Stop heads. Selects the first head supporting `selected_wake_label` and executes
    /// ONLY the active head on each inference step (zero idle head inference).
    pub fn from_odyssey_multi_head_sessions(
        encoder: EneSession<B>,
        head_sessions: Vec<EneSession<B>>,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        Self::build_odyssey(encoder, head_sessions, Some(selected_wake_label), require_stop)
    }

    fn build_odyssey(
        encoder: EneSession<B>,
        head_sessions: Vec<EneSession<B>>,
        wake: Option<&str>,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        if head_sessions.is_empty() {
            return Err(RuntimeError::Pipeline(
                "shared-encoder engine requires at least 1 head session".into(),
            ));
        }
        if encoder.input_count() < 1 || encoder.output_count() < 1 {
            return Err(RuntimeError::Pipeline(
                "two-stage encoder plan must declare at least 1 input and 1 output".into(),
            ));
        }
        let step_hops = derive_step_hops(encoder.input_len(0), ODYSSEY_FRAMES_PER_STEP)?;
        let emb_dim = encoder.output_len(0);
        if emb_dim == 0 || emb_dim > MAX_EMB_DIM {
            return Err(RuntimeError::ShapeMismatch {
                context: "encoder embedding dim out of supported bounds",
                expected: ODYSSEY_EMB_DIM,
                actual: emb_dim,
            });
        }

        let mut heads = Vec::with_capacity(head_sessions.len());
        let mut active_head: Option<usize> = None;

        for (idx, head) in head_sessions.into_iter().enumerate() {
            if head.input_count() < 1 || head.output_count() < 1 {
                return Err(RuntimeError::Pipeline(format!(
                    "shared-encoder head[{idx}] must declare at least 1 input and 1 output"
                )));
            }
            if head.input_len(0) != emb_dim {
                return Err(RuntimeError::ShapeMismatch {
                    context: "head input dim vs encoder embedding dim",
                    expected: emb_dim,
                    actual: head.input_len(0),
                });
            }
            let profile = BundleProfile::from_session(&head)
                .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;

            let selection = if let Some(label) = wake {
                if let Some(id) = profile.find_wake_id(label).filter(|_| active_head.is_none()) {
                    active_head = Some(idx);
                    Some(id)
                } else {
                    Some(profile.spotters.iter().find(|s| !s.is_stop)
                        .ok_or_else(|| RuntimeError::Pipeline(format!(
                            "shared-encoder head[{idx}] declares no wake spotters"
                        )))?.id)
                }
            } else {
                active_head = Some(idx);
                None
            };
            let reducer = WakeReducer::with_selection(profile, selection, require_stop, step_hops)
                .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
            heads.push(SharedEncoderHead {
                head,
                reducer,
                steps: 0,
            });
        }

        let active_head = active_head.ok_or_else(|| {
            RuntimeError::Pipeline(format!(
                "no attached head supports wake word '{}'", wake.unwrap_or_default()
            ))
        })?;

        Ok(Self {
            frontend: SharedAudioFrontEnd::new(),
            model: EngineModel::Odyssey {
                encoder,
                heads,
                active_head,
                encoder_steps: 0,
                emb_dim,
                lfbe_batch: [0.0_f32; MAX_STEP_HOPS * ODYSSEY_NUM_BINS],
            },
            step_hops,
            lfbe_frames_filled: 0,
            total_hops: 0,
            pcm_buf: [0_i16; FRAME_LEN + 320],
            pcm_used: 0,
            last_lfbe20: [0.0_f32; AED_NUM_BINS],
            has_lfbe20: false,
            last_off_step_expired_hop: None,
        })
    }

    /// Creates a two-stage streaming engine directly from in-memory `.ene` plan slices.
    pub fn from_odyssey_bytes(
        encoder_bytes: &[u8],
        head_bytes: &[u8],
        backend: B,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        Self::from_odyssey_multi_head_bytes(
            encoder_bytes,
            &[head_bytes],
            backend,
            selected_wake_label,
            require_stop,
        )
    }

    /// Creates a shared-encoder multi-head streaming engine directly from in-memory `.ene` slices.
    pub fn from_odyssey_multi_head_bytes(
        encoder_bytes: &[u8],
        head_bytes_list: &[&[u8]],
        backend: B,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        let encoder = EneSession::from_bytes(encoder_bytes, backend.clone())?;
        let mut heads = Vec::with_capacity(head_bytes_list.len());
        for &hb in head_bytes_list {
            heads.push(EneSession::from_bytes(hb, backend.clone())?);
        }
        Self::from_odyssey_multi_head_sessions(encoder, heads, selected_wake_label, require_stop)
    }

    /// Attaches an additional compatible spotter head to a shared-encoder engine at control-plane
    /// setup time (remains dormant with zero inference cost until selected via [`select_wake_word`]).
    /// Returns the new head's index; fails closed on single-stage engines or embedding dim mismatch.
    pub fn attach_odyssey_head_bytes(
        &mut self,
        head_bytes: &[u8],
        backend: B,
        require_stop: bool,
    ) -> Result<usize, RuntimeError> {
        let EngineModel::Odyssey { heads, emb_dim, .. } = &mut self.model else {
            return Err(RuntimeError::Pipeline(
                "cannot attach shared-encoder head to a single-stage engine".into(),
            ));
        };
        let head = EneSession::from_bytes(head_bytes, backend)?;
        if head.input_count() < 1 || head.output_count() < 1 {
            return Err(RuntimeError::Pipeline(
                "shared-encoder head must declare at least 1 input and 1 output".into(),
            ));
        }
        if head.input_len(0) != *emb_dim {
            return Err(RuntimeError::ShapeMismatch {
                context: "head input dim vs encoder embedding dim",
                expected: *emb_dim,
                actual: head.input_len(0),
            });
        }
        let profile = BundleProfile::from_session(&head)
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        let first_wake = profile
            .spotters
            .iter()
            .find(|s| !s.is_stop)
            .map(|s| s.name.as_str())
            .ok_or_else(|| {
                RuntimeError::Pipeline("attached head declares no wake spotters".into())
            })?
            .to_string();
        let reducer = WakeReducer::new(profile, &first_wake, require_stop, self.step_hops)
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        let idx = heads.len();
        heads.push(SharedEncoderHead {
            head,
            reducer,
            steps: 0,
        });
        Ok(idx)
    }

    /// Creates a single-stage streaming engine from a loaded [`EneSession`].
    /// Derives `step_hops` directly from the model's input tensor width (`input_len(0) / 64`).
    pub fn from_single_session(
        net: EneSession<B>,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        Self::build_single(net, Some(selected_wake_label), require_stop)
    }

    /// Runs native Stop directly without resolving or evaluating any wake word.
    pub fn from_stop_only_single_bytes(plan: &[u8], backend: B) -> Result<Self, RuntimeError> {
        Self::from_stop_only_single_session(EneSession::from_bytes(plan, backend)?)
    }

    /// Stop-only equivalent of [`Self::from_single_session`].
    pub fn from_stop_only_single_session(net: EneSession<B>) -> Result<Self, RuntimeError> {
        Self::build_single(net, None, true)
    }

    /// Runs one encoder and its Stop head, including heads with no wake labels.
    pub fn from_stop_only_odyssey_bytes(
        encoder: &[u8],
        head: &[u8],
        backend: B,
    ) -> Result<Self, RuntimeError>
    where
        B: Clone,
    {
        Self::from_stop_only_odyssey_sessions(
            EneSession::from_bytes(encoder, backend.clone())?,
            EneSession::from_bytes(head, backend)?,
        )
    }

    /// Stop-only equivalent of [`Self::from_odyssey_sessions`].
    pub fn from_stop_only_odyssey_sessions(
        encoder: EneSession<B>,
        head: EneSession<B>,
    ) -> Result<Self, RuntimeError> {
        Self::build_odyssey(encoder, vec![head], None, true)
    }

    fn build_single(
        net: EneSession<B>,
        wake: Option<&str>,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        if net.input_count() < 1 || net.output_count() < 1 {
            return Err(RuntimeError::Pipeline(
                "single-stage plan must declare at least 1 input and 1 output".into(),
            ));
        }
        let step_hops = derive_step_hops(net.input_len(0), STANDALONE_FRAMES_PER_STEP)?;
        let profile = BundleProfile::from_session(&net)
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        let selection = wake.map(|label| profile.resolve_wake_id(label)).transpose()
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        let reducer = WakeReducer::with_selection(profile, selection, require_stop, step_hops)
            .map_err(|e| RuntimeError::Pipeline(e.to_string()))?;
        Ok(Self {
            frontend: SharedAudioFrontEnd::new(),
            model: EngineModel::Single {
                net,
                reducer,
                steps: 0,
                lfbe_batch: [0.0_f32; MAX_STEP_HOPS * ODYSSEY_NUM_BINS],
            },
            step_hops,
            lfbe_frames_filled: 0,
            total_hops: 0,
            pcm_buf: [0_i16; FRAME_LEN + 320],
            pcm_used: 0,
            last_lfbe20: [0.0_f32; AED_NUM_BINS],
            has_lfbe20: false,
            last_off_step_expired_hop: None,
        })
    }

    /// Creates a single-stage streaming engine directly from an in-memory `.ene` plan slice.
    pub fn from_single_bytes(
        model_bytes: &[u8],
        backend: B,
        selected_wake_label: &str,
        require_stop: bool,
    ) -> Result<Self, RuntimeError> {
        let net = EneSession::from_bytes(model_bytes, backend)?;
        Self::from_single_session(net, selected_wake_label, require_stop)
    }

    #[inline]
    pub fn reducer(&self) -> &WakeReducer {
        match &self.model {
            EngineModel::Odyssey {
                heads, active_head, ..
            } => &heads[*active_head].reducer,
            EngineModel::Single { reducer, .. } => reducer,
        }
    }

    #[inline]
    pub fn reducer_mut(&mut self) -> &mut WakeReducer {
        match &mut self.model {
            EngineModel::Odyssey {
                heads, active_head, ..
            } => &mut heads[*active_head].reducer,
            EngineModel::Single { reducer, .. } => reducer,
        }
    }

    /// Number of spotter heads attached to this engine (`>= 1`).
    #[inline]
    pub fn head_count(&self) -> usize {
        match &self.model {
            EngineModel::Odyssey { heads, .. } => heads.len(),
            EngineModel::Single { .. } => 1,
        }
    }

    /// Loaded capabilities, including unselected heads, without changing decoder state.
    pub fn head_profile(&self, index: usize) -> Option<&BundleProfile> {
        match &self.model {
            EngineModel::Odyssey { heads, .. } => heads.get(index).map(|h| h.reducer.profile()),
            EngineModel::Single { reducer, .. } => (index == 0).then_some(reducer.profile()),
        }
    }

    /// Index of the currently active spotter head (`0` for single-stage/single-head engines).
    #[inline]
    pub fn active_head_index(&self) -> usize {
        match &self.model {
            EngineModel::Odyssey { active_head, .. } => *active_head,
            EngineModel::Single { .. } => 0,
        }
    }

    /// Total inference steps executed by head `head_idx` (unselected heads remain frozen at `0`
    /// or their prior count — proving zero idle duplicate head inference).
    #[inline]
    pub fn head_step_count(&self, head_idx: usize) -> Option<u64> {
        match &self.model {
            EngineModel::Odyssey { heads, .. } => heads.get(head_idx).map(|h| h.steps),
            EngineModel::Single { steps, .. } => (head_idx == 0).then_some(*steps),
        }
    }

    /// Total inference steps executed by the shared encoder (or single-stage network).
    #[inline]
    pub fn encoder_step_count(&self) -> u64 {
        match &self.model {
            EngineModel::Odyssey { encoder_steps, .. } => *encoder_steps,
            EngineModel::Single { steps, .. } => *steps,
        }
    }

    #[inline]
    pub fn profile(&self) -> &BundleProfile {
        self.reducer().profile()
    }

    /// Returns a complete capability/threshold snapshot for startup validation and diagnostics.
    pub fn capabilities(&self) -> ModelCapabilities {
        self.reducer().capabilities(self.step_hops)
    }

    #[inline]
    pub fn step_hops(&self) -> usize {
        self.step_hops
    }

    #[inline]
    pub fn stop_configured(&self) -> bool {
        self.reducer().stop_id().is_some()
    }

    #[inline]
    pub fn is_stop_enabled(&self) -> bool {
        self.reducer().is_stop_enabled()
    }

    #[inline]
    pub fn selected_wake_name(&self) -> &str {
        self.reducer().selected_wake_name()
    }

    /// Query all loaded heads without allocating an error for an absent playback label.
    pub(crate) fn has_wake_word(&self, label: &str) -> bool {
        match &self.model {
            EngineModel::Single { reducer, .. } => reducer.profile().find_wake_id(label).is_some(),
            EngineModel::Odyssey { heads, .. } => heads.iter()
                .any(|head| head.reducer.profile().find_wake_id(label).is_some()),
        }
    }

    /// Switches the selected wake word (and active shared-encoder head if another attached head
    /// owns `label`) without rebuilding the encoder or allocating on the heap, carrying forward
    /// Stop eligibility/service context and resetting signal state cleanly.
    pub fn select_wake_word(&mut self, label: &str) -> Result<SpotterId, ProfileError> {
        let id = match &mut self.model {
            EngineModel::Single { reducer, .. } => reducer.select_wake_word(label)?,
            EngineModel::Odyssey {
                heads, active_head, ..
            } => {
                let target_idx = if heads[*active_head]
                    .reducer
                    .profile()
                    .find_wake_id(label)
                    .is_some()
                {
                    *active_head
                } else {
                    heads
                        .iter()
                        .position(|h| h.reducer.profile().find_wake_id(label).is_some())
                        .ok_or_else(|| ProfileError::UnknownSpotter(label.to_string()))?
                };
                if target_idx != *active_head {
                    let prev_mode = heads[*active_head].reducer.stop_mode;
                    let prev_ctx = heads[*active_head].reducer.service_context;
                    let prev_cd = heads[*active_head].reducer.cooldown_hops;
                    let prev_ov = heads[*active_head].reducer.owner_stop_override.take();
                    // Absence of a Stop classifier is not a user choice to disable Stop.
                    let prev_has_stop = heads[*active_head].reducer.stop_id.is_some();
                    let prev_stop_en = heads[*active_head].reducer.stop_enabled;
                    let prev_wake_en = heads[*active_head].reducer.wake_enabled;
                    *active_head = target_idx;
                    let next_r = &mut heads[*active_head].reducer;
                    next_r.stop_mode = prev_mode;
                    next_r.wake_enabled = prev_wake_en;
                    next_r.service_context = prev_ctx;
                    next_r.cooldown_hops = prev_cd;
                    next_r.owner_stop_override = prev_ov;
                    if prev_has_stop && next_r.stop_id.is_some() {
                        next_r.stop_enabled = prev_stop_en;
                    }
                }
                heads[*active_head].reducer.select_wake_word(label)?
            }
        };
        self.reset();
        Ok(id)
    }

    #[inline]
    pub fn set_heads(&mut self, wake: bool, stop: bool) -> Result<(), RuntimeError> {
        let was_active = self.reducer().has_active_heads();
        self.reducer_mut().set_heads(wake, stop)?;
        // A shared AED tap can advance the frontend while both spotters sleep.
        if was_active != (wake || stop) && (was_active || self.pcm_used != 0 || self.total_hops != 0) {
            self.reset();
        }
        Ok(())
    }

    #[inline]
    pub fn total_hops(&self) -> u64 {
        self.total_hops
    }

    #[inline]
    pub fn last_lfbe20(&self) -> Option<&[f32; AED_NUM_BINS]> {
        self.has_lfbe20.then_some(&self.last_lfbe20)
    }

    /// Takes the exact hop at which an off-step `advance_clock` timeout fired on the most recent
    /// hop (if any). Used by streaming hosts to emit exact-hop `AwakeExpired` events immediately.
    #[inline]
    pub fn take_off_step_expired_hop(&mut self) -> Option<u64> {
        self.last_off_step_expired_hop.take()
    }

    pub fn reset(&mut self) {
        self.frontend.reset_signal();
        self.pcm_buf.fill(0);
        self.last_lfbe20.fill(0.0);
        match &mut self.model {
            EngineModel::Odyssey { encoder, heads, lfbe_batch, .. } => {
                encoder.reset_state();
                lfbe_batch.fill(0.0);
                for slot in heads {
                    slot.head.reset_state();
                    slot.reducer.reset();
                }
            }
            EngineModel::Single { net, reducer, lfbe_batch, .. } => {
                lfbe_batch.fill(0.0);
                net.reset_state();
                reducer.reset();
            }
        }
        self.lfbe_frames_filled = 0;
        self.total_hops = 0;
        self.pcm_used = 0;
        self.has_lfbe20 = false;
        self.last_off_step_expired_hop = None;
    }

    /// Feeds one 64-bin LFBE frame (10 ms). Runs inference every `step_hops` frames
    /// (executing ONLY the active head on shared-encoder models) and advances the 10 ms expiry
    /// clock on every hop. Zero heap allocations.
    pub fn push_lfbe64(
        &mut self,
        frame_64: &[f32; ODYSSEY_NUM_BINS],
        client_props: &[ClientProperty<'_>],
    ) -> Result<Option<StepDecision>, RuntimeError> {
        if !self.reducer().has_active_heads() {
            self.total_hops += 1;
            return Ok(None);
        }
        let base = self.lfbe_frames_filled * ODYSSEY_NUM_BINS;
        match &mut self.model {
            EngineModel::Odyssey { lfbe_batch, .. } => {
                lfbe_batch[base..base + ODYSSEY_NUM_BINS].copy_from_slice(frame_64);
            }
            EngineModel::Single { lfbe_batch, .. } => {
                lfbe_batch[base..base + ODYSSEY_NUM_BINS].copy_from_slice(frame_64);
            }
        }
        self.lfbe_frames_filled += 1;
        self.total_hops += 1;
        let current_hop = self.total_hops;
        self.last_off_step_expired_hop = None;

        if self.lfbe_frames_filled < self.step_hops {
            // Advance expiry clock even between neural steps so awake never extends to next batch,
            // and preserve the exact off-step expiry hop both here and in `reducer.pending_expired_hop`.
            self.last_off_step_expired_hop = self.reducer_mut().advance_clock(current_hop);
            return Ok(None);
        }
        self.lfbe_frames_filled = 0;

        let batch_len = self.step_hops * ODYSSEY_NUM_BINS;
        let mut out_slices: [&[f32]; 8] = [&[]; 8];
        let decision = match &mut self.model {
            EngineModel::Odyssey {
                encoder,
                heads,
                active_head,
                encoder_steps,
                emb_dim,
                lfbe_batch,
            } => {
                encoder.step(&[&lfbe_batch[..batch_len]])?;
                *encoder_steps = encoder_steps.saturating_add(1);
                let emb = encoder.output(0);
                if emb.len() != *emb_dim {
                    return Err(RuntimeError::ShapeMismatch {
                        context: "encoder embedding dim",
                        expected: *emb_dim,
                        actual: emb.len(),
                    });
                }
                let slot = &mut heads[*active_head];
                slot.head.step(&[emb])?;
                slot.steps = slot.steps.saturating_add(1);
                let out_count = slot.head.output_count().min(out_slices.len());
                for (i, out_s) in out_slices.iter_mut().enumerate().take(out_count) {
                    *out_s = slot.head.output(i);
                }
                slot.reducer
                    .step_outputs(current_hop, &out_slices[..out_count], client_props)
                    .map_err(|e| RuntimeError::Pipeline(e.to_string()))?
            }
            EngineModel::Single {
                net,
                reducer,
                steps,
                lfbe_batch,
            } => {
                net.step(&[&lfbe_batch[..batch_len]])?;
                *steps = steps.saturating_add(1);
                let out_count = net.output_count().min(out_slices.len());
                for (i, out_s) in out_slices.iter_mut().enumerate().take(out_count) {
                    *out_s = net.output(i);
                }
                reducer
                    .step_outputs(current_hop, &out_slices[..out_count], client_props)
                    .map_err(|e| RuntimeError::Pipeline(e.to_string()))?
            }
        };

        Ok(Some(decision))
    }

    pub(crate) fn samples_fed(&self) -> u64 {
        self.total_hops * FRAME_SHIFT as u64 + self.pcm_used as u64
    }

    /// Feeds an arbitrary slice of 16 kHz mono `i16` PCM samples with zero heap allocations,
    /// invoking `on_decision` for each completed model step.
    pub fn push_pcm_i16_each<F>(
        &mut self,
        samples: &[i16],
        client_props: &[ClientProperty<'_>],
        mut on_decision: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(StepDecision),
    {
        if !self.reducer().has_active_heads() {
            return Ok(());
        }
        self.push_pcm_i16_with_hop_expiry(samples, client_props, |_, _, _, dec| {
            if let Some(d) = dec {
                on_decision(d);
            }
            Ok(())
        })
    }

    /// Feeds 16 kHz mono `i16` PCM samples with zero heap allocations, exposing each 10 ms hop's
    /// raw PCM (`FRAME_SHIFT` = 160 samples), shared-FFT 20-bin LFBE, and optional completed
    /// [`StepDecision`] to a single callback.
    pub fn push_pcm_i16_with_tap<F>(
        &mut self,
        samples: &[i16],
        client_props: &[ClientProperty<'_>],
        mut on_hop: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(&[i16], &[f32; AED_NUM_BINS], Option<StepDecision>) -> Result<(), RuntimeError>,
    {
        self.push_pcm_i16_with_hop_expiry(samples, client_props, |hop_pcm, lfbe20, _, dec| {
            on_hop(hop_pcm, lfbe20, dec)
        })
    }

    /// Feeds 16 kHz mono `i16` PCM samples with zero heap allocations, exposing each 10 ms hop's
    /// raw PCM, shared-FFT 20-bin LFBE, exact off-step expiry hop (if an awake deadline fired on
    /// this non-step hop), and optional completed [`StepDecision`].
    pub fn push_pcm_i16_with_hop_expiry<F>(
        &mut self,
        samples: &[i16],
        client_props: &[ClientProperty<'_>],
        mut on_hop: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(
            &[i16],
            &[f32; AED_NUM_BINS],
            Option<u64>,
            Option<StepDecision>,
        ) -> Result<(), RuntimeError>,
    {
        self.push_pcm_hops(samples, client_props, true, |pcm, tap, expiry, decision| {
            on_hop(pcm, tap.expect("requested AED tap"), expiry, decision)
        })
    }

    pub(crate) fn push_pcm_hops<F>(
        &mut self,
        mut samples: &[i16],
        client_props: &[ClientProperty<'_>],
        aed_tap: bool,
        mut on_hop: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(
            &[i16],
            Option<&[f32; AED_NUM_BINS]>,
            Option<u64>,
            Option<StepDecision>,
        ) -> Result<(), RuntimeError>,
    {
        let mut out_64 = [0.0_f32; ODYSSEY_NUM_BINS];
        let mut out_20 = [0.0_f32; AED_NUM_BINS];
        while !samples.is_empty() {
            let space = self.pcm_buf.len() - self.pcm_used;
            let take = samples.len().min(space);
            self.pcm_buf[self.pcm_used..self.pcm_used + take].copy_from_slice(&samples[..take]);
            self.pcm_used += take;
            samples = &samples[take..];

            let mut consumed = 0usize;
            while consumed + FRAME_LEN <= self.pcm_used {
                let frame = &self.pcm_buf[consumed..consumed + FRAME_LEN];
                let tap = if aed_tap {
                    self.frontend.process_frame_i16(frame, &mut out_64, &mut out_20);
                    self.last_lfbe20 = out_20;
                    Some(&out_20)
                } else {
                    self.frontend.process_speech_i16(frame, &mut out_64);
                    None
                };
                self.has_lfbe20 = aed_tap;
                let dec = self.push_lfbe64(&out_64, client_props)?;
                let off_step_expired = self.take_off_step_expired_hop();
                let hop_pcm = &self.pcm_buf[consumed..consumed + FRAME_SHIFT];
                on_hop(hop_pcm, tap, off_step_expired, dec)?;
                consumed += FRAME_SHIFT;
            }
            if consumed > 0 {
                let rem = self.pcm_used - consumed;
                self.pcm_buf.copy_within(consumed..self.pcm_used, 0);
                self.pcm_used = rem;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod reset_tests {
    use super::*;
    use crate::profile::StreamRole;
    use crate::synth::{build_synthetic_odyssey_plans, build_synthetic_odyssey_single_word_head};
    use ene_kernels::ScalarRefBackend;

    #[test]
    fn fresh_render_does_not_inherit_or_reset_mic_lockout() {
        let (enc, _) = build_synthetic_odyssey_plans(StreamRole::Input, &[-5.0; 15]);
        let head = build_synthetic_odyssey_single_word_head(
            "FIRST", StreamRole::Input, &[-5.0, 5.0, -5.0],
        );
        let mut mic = SpotterEngine::from_odyssey_multi_head_bytes(
            &enc, &[&head], ScalarRefBackend, "FIRST", true,
        ).unwrap();
        // Three steps carry the 0.5 decay past 0.80; include frontend overlap.
        let pcm = [123; 3 * ODYSSEY_FRAMES_PER_STEP * FRAME_SHIFT + FRAME_LEN - FRAME_SHIFT];
        let mut first = Vec::new();
        mic.push_pcm_i16_each(&pcm, &[], |d| first.push(d)).unwrap();
        assert!(first.iter().any(|d| d.wake.accepted));
        let mut render = mic.fresh_decoder().unwrap();
        let mut replay = Vec::new();
        render.push_pcm_i16_each(&pcm, &[], |d| replay.push(d)).unwrap();
        assert_eq!(replay, first);
        render.reset();
        let mut next = Vec::new();
        mic.push_pcm_i16_each(&pcm, &[], |d| next.push(d)).unwrap();
        assert!(next[0].decision_hop > first.last().unwrap().decision_hop);
        assert!(next[0].wake.locked_out);
    }

    #[test]
    fn reset_wipes_inactive_head_logits_and_lockout() {
        let (enc, _) = build_synthetic_odyssey_plans(StreamRole::Input, &[-5.0; 15]);
        let first = build_synthetic_odyssey_single_word_head("FIRST", StreamRole::Input, &[-5.0, 5.0, -5.0]);
        let next = build_synthetic_odyssey_single_word_head("NEXT", StreamRole::Input, &[-5.0, 5.0, -5.0]);
        let mut engine = SpotterEngine::from_odyssey_multi_head_bytes(
            &enc, &[&first, &next], ScalarRefBackend, "FIRST", true,
        ).unwrap();
        engine.push_pcm_i16_each(&[123; 3840], &[], |_| {}).unwrap();
        let EngineModel::Odyssey { heads, .. } = &engine.model else { unreachable!() };
        assert!(heads[0].head.output(0).iter().any(|&x| x > 0.0));
        assert!(heads[0].reducer.last_hop() > 0);
        engine.select_wake_word("NEXT").unwrap();
        let EngineModel::Odyssey { heads, .. } = &engine.model else { unreachable!() };
        assert!(heads[0].head.output(0).iter().all(|&x| x == 0.0));
        assert_eq!(heads[0].reducer.last_hop(), 0);
        assert!(heads[0].reducer.spotters.iter().all(|sp| sp.lockout_until_hop.is_none()));
    }
}
