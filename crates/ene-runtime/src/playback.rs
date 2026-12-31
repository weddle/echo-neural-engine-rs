//! Playback-reference suppression policy and bounded RAM-only diagnostics.
//!
//! Keeps input and rendered playback timelines independent, distinguishes missing/approximate
//! references from genuine low scores, separates the 1,100 ms Show playback veto from the
//! 175-hop wake grammar and TECHO5's 4-second retention buffer, and never invents speech marks
//! or Biscuit-specific intervals.

use crate::reducer::{RejectionReason, StepDecision};

/// Observed default Show playback suppression window in milliseconds.
/// This is a Show-specific constant (strict `<`), NOT a Biscuit constant and NOT the 175-hop
/// wake grammar or 4-second render history.
pub const SHOW_DEFAULT_PLAYBACK_WINDOW_MS: u64 = 1_100;

/// Maximum entries retained in the RAM-only local diagnostic ring.
pub const DIAGNOSTIC_RING_CAPACITY: usize = 64;

/// Default diagnostic session expiry in milliseconds (10 minutes).
pub const DIAGNOSTIC_SESSION_TTL_MS: u64 = 10 * 60 * 1_000;

/// Explicit status of the playback reference scorer — never collapsed to a low score `0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PlaybackReferenceStatus {
    /// Qualified matching playback reference model scored the render stream.
    Qualified = 0,
    /// Same-model or mismatched-role reference (labeled approximation, not factory parity).
    ApproximateModel = 1,
    /// Playback reference decoder is not available or not qualified for this bundle.
    Unavailable = 2,
    /// Speech marks were not supplied by the TTS engine (e.g. raw HA audio).
    MissingMarks = 3,
    /// Reference decoder encountered a runtime/input scoring error.
    ScoringError = 4,
    /// Reference evidence belonged to an older epoch or reply generation and was dropped.
    StaleGeneration = 5,
    /// Playback reference graph exists in firmware but is not yet qualified (e.g. deferred vector-space decoder).
    Unqualified = 6,
}

impl PlaybackReferenceStatus {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Qualified),
            1 => Some(Self::ApproximateModel),
            2 => Some(Self::Unavailable),
            3 => Some(Self::MissingMarks),
            4 => Some(Self::ScoringError),
            5 => Some(Self::StaleGeneration),
            6 => Some(Self::Unqualified),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qualified => "qualified",
            Self::ApproximateModel => "approximate",
            Self::Unavailable => "unavailable",
            Self::MissingMarks => "missing_marks",
            Self::ScoringError => "scoring_error",
            Self::StaleGeneration => "stale_generation",
            Self::Unqualified => "unqualified",
        }
    }
}

/// Suppression enforcement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuppressionMode {
    /// Firmware-faithful Show policy: vetoes detections within the strict `<` playback window
    /// (and suppresses a Stop following a suppressed wake).
    StrictShow,
    /// Fork safety variant: suppresses speculative attenuation (low-confidence near-miss ducking)
    /// first while preserving genuine full interruptions and all alarm/alert Stop actions.
    ForkSafety,
}

/// Minimum allowed value for `PlaybackPolicyConfig::min_playback_delta_ms` (`-500 ms`).
pub const MIN_PLAYBACK_DELTA_MS_FLOOR: i64 = -500;
/// Maximum allowed value for `PlaybackPolicyConfig::retrospective_hold_ms` (`300 ms`).
pub const MAX_RETROSPECTIVE_HOLD_MS: u32 = 300;

/// Configuration for [`PlaybackTracker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaybackPolicyConfig {
    /// Suppression exclusion window in milliseconds (strict `<`).
    /// `None` disables time-based playback suppression (e.g. on unverified headless devices).
    pub window_ms: Option<u64>,
    /// Per-word window overrides `(UPPERCASE_WORD, window_ms)`.
    pub word_window_overrides: Vec<(String, u64)>,
    pub mode: SuppressionMode,
    /// Awake window duration in 10 ms hops used to bound `suppressed_wake_active` expiry.
    pub suppressed_wake_ttl_hops: u64,
    /// Signed lower bound on `mic_ms - playback_ms` in milliseconds (`[-500, 0]`, default `0`).
    /// `0` enforces strict causal `[0, window_ms)`; negative values (e.g. `-120`) permit pre-DAC
    /// lookahead render hits timestamped slightly after the microphone keyword end to suppress.
    pub min_playback_delta_ms: i64,
    /// Optional bounded retrospective hold for accepted non-alarm mic Stop in milliseconds
    /// (`[0, 300]`, default `0` = immediate synchronous dispatch).
    pub retrospective_hold_ms: u32,
}

impl Default for PlaybackPolicyConfig {
    fn default() -> Self {
        Self::unconfigured_window(SuppressionMode::StrictShow)
    }
}

impl PlaybackPolicyConfig {
    /// Observed Show reference policy: 1,100 ms strict `<`, `StrictShow` mode.
    pub fn show_strict() -> Self {
        Self {
            window_ms: Some(SHOW_DEFAULT_PLAYBACK_WINDOW_MS),
            word_window_overrides: Vec::new(),
            mode: SuppressionMode::StrictShow,
            suppressed_wake_ttl_hops: 175,
            min_playback_delta_ms: 0,
            retrospective_hold_ms: 0,
        }
    }

    /// Fork safety policy: 1,100 ms window for speculative attenuation, preserving full interrupts
    /// and alarms.
    pub fn show_fork_safety() -> Self {
        Self {
            window_ms: Some(SHOW_DEFAULT_PLAYBACK_WINDOW_MS),
            word_window_overrides: Vec::new(),
            mode: SuppressionMode::ForkSafety,
            suppressed_wake_ttl_hops: 175,
            min_playback_delta_ms: 0,
            retrospective_hold_ms: 0,
        }
    }

    /// Unconfigured / headless-safe policy: does not invent an exclusion window until verified.
    pub fn unconfigured_window(mode: SuppressionMode) -> Self {
        Self {
            window_ms: None,
            word_window_overrides: Vec::new(),
            mode,
            suppressed_wake_ttl_hops: 175,
            min_playback_delta_ms: 0,
            retrospective_hold_ms: 0,
        }
    }

    /// Validates `min_playback_delta_ms` (`[-500, 0]`) and `retrospective_hold_ms` (`[0, 300]`).
    pub fn validate(&self) -> Result<(), String> {
        self.validate_timing(self.window_ms, self.min_playback_delta_ms, self.retrospective_hold_ms)
    }

    fn validate_timing(&self, window: Option<u64>, delta: i64, hold: u32) -> Result<(), String> {
        if !(MIN_PLAYBACK_DELTA_MS_FLOOR..=0).contains(&delta) {
            return Err(format!(
                "min_playback_delta_ms={} out of range [{}..=0]",
                delta, MIN_PLAYBACK_DELTA_MS_FLOOR
            ));
        }
        if hold > MAX_RETROSPECTIVE_HOLD_MS {
            return Err(format!(
                "retrospective_hold_ms={} exceeds maximum {} ms",
                hold, MAX_RETROSPECTIVE_HOLD_MS
            ));
        }
        if (delta != 0 || hold != 0)
            && window.unwrap_or(0) == 0
            && !self.word_window_overrides.iter().any(|(_, ms)| *ms != 0)
        {
            return Err("non-zero delta or hold requires a playback window".into());
        }
        Ok(())
    }

    pub fn effective_window_ms(&self, word: &str) -> Option<u64> {
        for (w, ms) in &self.word_window_overrides {
            if w.eq_ignore_ascii_case(word) {
                return Some(*ms);
            }
        }
        self.window_ms
    }

    #[inline]
    pub fn is_window_enabled(&self) -> bool {
        self.window_ms.is_some_and(|w| w > 0)
            || self.word_window_overrides.iter().any(|(_, w)| *w > 0)
    }
}

/// Optional synthesizer-supplied TTS speech mark on the input sample timeline.
/// Never fabricated from transcript text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechMark {
    pub word: String,
    pub start_sample: u64,
    pub end_sample: u64,
    pub generation: u64,
}

/// Result of evaluating playback suppression for one input candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuppressionDecision {
    /// True if a full user command (wake or full Stop) is vetoed.
    pub veto_full: bool,
    /// True if speculative reply attenuation (e.g. near-miss ducking) is vetoed.
    pub veto_speculative: bool,
    /// Rejection reason when vetoed, or [`RejectionReason::None`] when allowed.
    pub reason: RejectionReason,
    /// Status of the playback reference at evaluation time.
    pub reference_status: PlaybackReferenceStatus,
    /// Non-negative age of the latest playback detection in milliseconds, if applicable.
    pub playback_age_ms: Option<u64>,
    /// Signed `input_ms - playback_ms` delta in milliseconds (may be negative when
    /// `min_playback_delta_ms < 0` or under retrospective Stop hold).
    pub playback_delta_ms: Option<i64>,
}

/// Tracks playback-reference detections, optional speech marks, epoch/generation boundaries,
/// and suppressed-wake cascade state independently of the microphone neural decoder.
#[derive(Clone, Debug)]
pub struct PlaybackTracker {
    config: PlaybackPolicyConfig,
    reference_status: PlaybackReferenceStatus,
    epoch: u64,
    reply_generation: u64,
    last_playback_ms: Option<u64>,
    last_playback_generation: u64,
    speech_marks: Vec<SpeechMark>,
    /// True when a microphone wake was vetoed by playback suppression, so its following Stop
    /// can be suppressed without creating a phantom accepted turn.
    suppressed_wake_active: bool,
    suppressed_wake_deadline_hop: Option<u64>,
}

impl PlaybackTracker {
    pub fn new(config: PlaybackPolicyConfig, reference_status: PlaybackReferenceStatus) -> Self {
        Self {
            config,
            reference_status,
            epoch: 1,
            reply_generation: 0,
            last_playback_ms: None,
            last_playback_generation: 0,
            speech_marks: Vec::new(),
            suppressed_wake_active: false,
            suppressed_wake_deadline_hop: None,
        }
    }

    #[inline]
    pub fn policy(&self) -> &PlaybackPolicyConfig {
        &self.config
    }

    /// Updates local suppression timing bounds in place after validating `[-500, 0]` / `[0, 300]`.
    /// Fails closed if `window_ms` is `None` while `min_playback_delta_ms != 0` or
    /// `retrospective_hold_ms != 0`.
    pub fn set_timing(
        &mut self,
        window_ms: Option<u64>,
        min_playback_delta_ms: i64,
        retrospective_hold_ms: u32,
    ) -> Result<(), String> {
        self.config.validate_timing(window_ms, min_playback_delta_ms, retrospective_hold_ms)?;
        self.config.window_ms = window_ms.filter(|&w| w > 0);
        self.config.min_playback_delta_ms = min_playback_delta_ms;
        self.config.retrospective_hold_ms = retrospective_hold_ms;
        Ok(())
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn reply_generation(&self) -> u64 {
        self.reply_generation
    }

    #[inline]
    pub fn reference_status(&self) -> PlaybackReferenceStatus {
        self.reference_status
    }

    pub fn set_reference_status(&mut self, status: PlaybackReferenceStatus) {
        self.reference_status = status;
    }

    #[inline]
    pub fn suppressed_wake_active(&self) -> bool {
        self.suppressed_wake_active
    }

    #[inline]
    pub fn is_window_enabled(&self) -> bool {
        self.config.is_window_enabled()
    }

    /// Starts a new audio timeline epoch (e.g. after unaccounted gaps, route change, mute,
    /// or restart), dropping all stale playback timestamps, speech marks, and cascade flags.
    pub fn advance_epoch(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
        self.last_playback_ms = None;
        self.last_playback_generation = 0;
        self.speech_marks.clear();
        self.suppressed_wake_active = false;
        self.suppressed_wake_deadline_hop = None;
    }

    /// Starts a new reply playback generation, invalidating stale detections from prior replies.
    pub fn start_reply(&mut self) -> u64 {
        self.reply_generation = self.reply_generation.saturating_add(1);
        self.last_playback_ms = None;
        self.speech_marks.clear();
        self.reply_generation
    }

    /// Ends the current reply playback generation.
    pub fn end_reply(&mut self) {
        self.reply_generation = self.reply_generation.saturating_add(1);
        self.speech_marks.clear();
    }

    /// Records a normal detection from the playback-reference decoder.
    /// Playback detections are consumed here and NEVER trigger user commands.
    /// Detections from a stale epoch or reply generation are dropped.
    pub fn record_playback_detection(&mut self, epoch: u64, generation: u64, timestamp_ms: u64) {
        if epoch != self.epoch || generation != self.reply_generation {
            return;
        }
        self.last_playback_ms = Some(timestamp_ms);
        self.last_playback_generation = generation;
    }

    /// Records a synthesizer-supplied speech mark aligned to the input sample clock.
    pub fn record_speech_mark(&mut self, epoch: u64, mark: SpeechMark) {
        if epoch != self.epoch || mark.generation != self.reply_generation {
            return;
        }
        if self.speech_marks.len() >= 64 {
            self.speech_marks.remove(0);
        }
        self.speech_marks.push(mark);
    }

    fn expire_suppressed_wake(&mut self, hop: u64) {
        if self.suppressed_wake_active {
            if let Some(deadline) = self.suppressed_wake_deadline_hop {
                if hop >= deadline {
                    self.suppressed_wake_active = false;
                    self.suppressed_wake_deadline_hop = None;
                }
            }
        }
    }

    fn check_window_hit(&self, word: &str, input_ms: u64) -> (bool, Option<u64>, Option<i64>) {
        let Some(window_ms) = self.config.effective_window_ms(word).filter(|&ms| ms > 0) else {
            return (false, None, None);
        };
        let Some(last_pb) = self.last_playback_ms else {
            return (false, None, None);
        };
        if self.last_playback_generation != self.reply_generation {
            return (false, None, None);
        }
        let diff_i128 = (input_ms as i128) - (last_pb as i128);
        if diff_i128 < (i64::MIN as i128) || diff_i128 > (i64::MAX as i128) {
            return (false, None, None);
        }
        let delta_ms = diff_i128 as i64;
        // Strict upper bound `< window_ms`; lower bound defaults to `0` (strict causal) and may
        // be configured negative (e.g. `-120`) for pre-DAC lookahead references.
        let min_delta = self.config.min_playback_delta_ms.min(0);
        let matched = delta_ms >= min_delta && (delta_ms < 0 || (delta_ms as u64) < window_ms);
        let age_ms = if delta_ms >= 0 {
            Some(delta_ms as u64)
        } else if matched {
            Some(0)
        } else {
            None
        };
        (matched, age_ms, Some(delta_ms))
    }

    fn check_speech_mark_hit(&self, word: &str, input_sample: u64) -> bool {
        self.speech_marks.iter().any(|m| {
            m.generation == self.reply_generation
                && m.word.eq_ignore_ascii_case(word)
                && input_sample >= m.start_sample
                && input_sample <= m.end_sample
        })
    }

    /// Evaluates playback suppression for an input wake candidate.
    pub fn evaluate_wake(
        &mut self,
        word: &str,
        hop: u64,
        input_ms: u64,
        input_sample: u64,
        is_full_accept: bool,
    ) -> SuppressionDecision {
        self.expire_suppressed_wake(hop);

        let (window_hit, age_ms, delta_ms) = self.check_window_hit(word, input_ms);
        let mark_hit = self.check_speech_mark_hit(word, input_sample);
        let suppressed = window_hit || mark_hit;

        if !suppressed {
            if is_full_accept {
                // An unsuppressed accepted wake clears any prior suppressed-wake cascade.
                self.suppressed_wake_active = false;
                self.suppressed_wake_deadline_hop = None;
            }
            return SuppressionDecision {
                veto_full: false,
                veto_speculative: false,
                reason: RejectionReason::None,
                reference_status: self.reference_status,
                playback_age_ms: age_ms,
                playback_delta_ms: delta_ms,
            };
        }

        // Track suppressed wake so a following Stop does not create a phantom action.
        if is_full_accept {
            self.suppressed_wake_active = true;
            self.suppressed_wake_deadline_hop =
                Some(hop.saturating_add(self.config.suppressed_wake_ttl_hops));
        }

        match self.config.mode {
            SuppressionMode::StrictShow => SuppressionDecision {
                veto_full: true,
                veto_speculative: true,
                reason: RejectionReason::PlaybackSuppressed,
                reference_status: self.reference_status,
                playback_age_ms: age_ms,
                playback_delta_ms: delta_ms,
            },
            SuppressionMode::ForkSafety => SuppressionDecision {
                veto_full: false,
                veto_speculative: true,
                reason: RejectionReason::PlaybackSuppressed,
                reference_status: self.reference_status,
                playback_age_ms: age_ms,
                playback_delta_ms: delta_ms,
            },
        }
    }

    /// Evaluates playback suppression for an input Stop candidate.
    ///
    /// - `is_alert_active`: ringing alarms/timers are NEVER vetoed across any mode
    ///   and immediately clear any stale suppressed-wake cascade.
    /// - `is_full_accept`: distinguishes full Stop acceptance from speculative near-miss ducking.
    pub fn evaluate_stop(
        &mut self,
        hop: u64,
        input_ms: u64,
        input_sample: u64,
        is_full_accept: bool,
        is_alert_active: bool,
    ) -> SuppressionDecision {
        self.expire_suppressed_wake(hop);

        if is_alert_active {
            self.suppressed_wake_active = false;
            self.suppressed_wake_deadline_hop = None;
            return SuppressionDecision {
                veto_full: false,
                veto_speculative: false,
                reason: RejectionReason::None,
                reference_status: self.reference_status,
                playback_age_ms: None,
                playback_delta_ms: None,
            };
        }

        // 1. Check suppressed-wake cascade first.
        if self.suppressed_wake_active {
            // Consuming one Stop clears the cascade flag so rejection does not cascade indefinitely.
            self.suppressed_wake_active = false;
            self.suppressed_wake_deadline_hop = None;
            let veto_full = match self.config.mode {
                SuppressionMode::StrictShow => true,
                SuppressionMode::ForkSafety => !is_full_accept,
            };
            return SuppressionDecision {
                veto_full,
                veto_speculative: true,
                reason: RejectionReason::SuppressedWakeCascade,
                reference_status: self.reference_status,
                playback_age_ms: None,
                playback_delta_ms: None,
            };
        }

        // 2. Check playback window and speech marks.
        let (window_hit, age_ms, delta_ms) = self.check_window_hit("STOP", input_ms);
        let mark_hit = self.check_speech_mark_hit("STOP", input_sample);
        if !(window_hit || mark_hit) {
            return SuppressionDecision {
                veto_full: false,
                veto_speculative: false,
                reason: RejectionReason::None,
                reference_status: self.reference_status,
                playback_age_ms: age_ms,
                playback_delta_ms: delta_ms,
            };
        }

        match self.config.mode {
            SuppressionMode::StrictShow => SuppressionDecision {
                veto_full: true,
                veto_speculative: true,
                reason: RejectionReason::PlaybackSuppressed,
                reference_status: self.reference_status,
                playback_age_ms: age_ms,
                playback_delta_ms: delta_ms,
            },
            SuppressionMode::ForkSafety => {
                // Preserve genuine full interruptions; suppress speculative attenuation first.
                SuppressionDecision {
                    veto_full: false,
                    veto_speculative: true,
                    reason: if is_full_accept {
                        RejectionReason::None
                    } else {
                        RejectionReason::PlaybackSuppressed
                    },
                    reference_status: self.reference_status,
                    playback_age_ms: age_ms,
                    playback_delta_ms: delta_ms,
                }
            }
        }
    }
}

/// Manual owner tag for one RAM-only diagnostic entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OwnerTag {
    Unknown = 0,
    ISaidStop = 1,
    SpeakerOnly = 2,
    OtherSound = 3,
    Unsure = 4,
    MissedStop = 5,
}

/// Sanitized, numeric-only diagnostic entry stored in RAM (no audio, transcripts, or IDs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiagnosticEntry {
    pub seq: u64,
    pub session_id: u64,
    pub offset_ms: u64,
    pub decision_hop: u64,
    pub wake_score: f32,
    pub wake_cutoff: f32,
    pub stop_score: f32,
    pub stop_cutoff: f32,
    pub stop_accepted: bool,
    pub stop_notified: bool,
    pub stop_rejection: RejectionReason,
    pub reference_status: PlaybackReferenceStatus,
    pub playback_age_ms: Option<u64>,
    pub aec_active: bool,
    pub dropped_frames: u32,
    pub owner_tag: OwnerTag,
}

/// Opt-in, time-limited (10 min), bounded RAM-only diagnostic ring.
/// Retains nothing when disabled; clears immediately on expiry, disable, mute, call,
/// intercom, camera talk, or reboot; rejects stale session callbacks.
#[derive(Clone, Debug)]
pub struct DiagnosticRing {
    active: bool,
    session_id: u64,
    started_at_ms: u64,
    ttl_ms: u64,
    next_seq: u64,
    entries: [Option<DiagnosticEntry>; DIAGNOSTIC_RING_CAPACITY],
    head: usize,
    len: usize,
}

impl Default for DiagnosticRing {
    fn default() -> Self {
        Self::new()
    }
}

impl DiagnosticRing {
    pub const fn new() -> Self {
        Self {
            active: false,
            session_id: 0,
            started_at_ms: 0,
            ttl_ms: DIAGNOSTIC_SESSION_TTL_MS,
            next_seq: 0,
            entries: [None; DIAGNOSTIC_RING_CAPACITY],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Arms a new bounded diagnostic session starting at `now_ms`.
    pub fn arm(&mut self, now_ms: u64, ttl_ms: Option<u64>) -> u64 {
        self.clear();
        self.active = true;
        self.session_id = self.session_id.saturating_add(1);
        self.started_at_ms = now_ms;
        self.ttl_ms = ttl_ms.unwrap_or(DIAGNOSTIC_SESSION_TTL_MS);
        self.next_seq = 0;
        self.session_id
    }

    /// Disables and wipes all entries (call on disable, mute, call, intercom, camera talk, reboot).
    pub fn clear(&mut self) {
        self.active = false;
        self.entries = [None; DIAGNOSTIC_RING_CAPACITY];
        self.head = 0;
        self.len = 0;
    }

    /// Checks session expiry and wipes the ring if expired.
    pub fn check_expiry(&mut self, now_ms: u64) -> bool {
        if !self.active {
            return true;
        }
        if now_ms.saturating_sub(self.started_at_ms) >= self.ttl_ms {
            self.clear();
            return true;
        }
        false
    }

    /// Records a decision event if the session is armed, non-expired, and `session_id` matches.
    pub fn record(
        &mut self,
        session_id: u64,
        now_ms: u64,
        decision: &StepDecision,
        suppression: &SuppressionDecision,
        aec_active: bool,
        dropped_frames: u32,
    ) -> bool {
        if !self.active || session_id != self.session_id || self.check_expiry(now_ms) {
            return false;
        }
        self.next_seq = self.next_seq.saturating_add(1);
        let entry = DiagnosticEntry {
            seq: self.next_seq,
            session_id,
            offset_ms: now_ms.saturating_sub(self.started_at_ms),
            decision_hop: decision.decision_hop,
            wake_score: decision.wake.score,
            wake_cutoff: decision.wake.accept_threshold,
            stop_score: decision.stop.score,
            stop_cutoff: decision.stop.accept_threshold,
            stop_accepted: decision.stop.accepted && !suppression.veto_full,
            stop_notified: decision.stop.notified,
            stop_rejection: if suppression.veto_full || suppression.veto_speculative {
                suppression.reason
            } else {
                decision.stop.rejection
            },
            reference_status: suppression.reference_status,
            playback_age_ms: suppression.playback_age_ms,
            aec_active,
            dropped_frames,
            owner_tag: OwnerTag::Unknown,
        };
        let slot = (self.head + self.len) % DIAGNOSTIC_RING_CAPACITY;
        if self.len == DIAGNOSTIC_RING_CAPACITY {
            self.entries[self.head] = Some(entry);
            self.head = (self.head + 1) % DIAGNOSTIC_RING_CAPACITY;
        } else {
            self.entries[slot] = Some(entry);
            self.len += 1;
        }
        true
    }

    /// Applies an owner tag to the most recent event if the session is active and matches.
    pub fn tag_latest(&mut self, session_id: u64, now_ms: u64, tag: OwnerTag) -> bool {
        if !self.active || session_id != self.session_id || self.check_expiry(now_ms) || self.len == 0 {
            return false;
        }
        let last = (self.head + self.len - 1) % DIAGNOSTIC_RING_CAPACITY;
        if let Some(ref mut e) = self.entries[last] {
            e.owner_tag = tag;
            return true;
        }
        false
    }

    /// Copies current entries in chronological order into `out`.
    pub fn snapshot(&self, out: &mut Vec<DiagnosticEntry>) {
        out.clear();
        for i in 0..self.len {
            let idx = (self.head + i) % DIAGNOSTIC_RING_CAPACITY;
            if let Some(e) = self.entries[idx] {
                out.push(e);
            }
        }
    }
}
