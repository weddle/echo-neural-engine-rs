//! Validated manifest-driven wake and Stop profiles.
//!
//! Resolves `MetadataJson.spotter_bundle` (schema v1) once at model load, validates every
//! named output tensor, index, classifier, threshold and state-machine rule against the
//! packed graph, and exposes typed fields for zero-allocation hot-path execution.

use core::fmt;

use ene_kernels::EneBackend;

use crate::meta::JsonValue;
use crate::odyssey::{SpotterClientState, WakeMachineState};
use crate::session::EneSession;

/// Schema version supported by [`BundleProfile`].
pub const PROFILE_SCHEMA_VERSION: u64 = 1;

/// Immutable index of a spotter inside a loaded [`BundleProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpotterId(pub usize);

/// Stream role bound to a compiled `.ene` plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamRole {
    /// Microphone input decoder (`pryon`).
    Input,
    /// Loudspeaker playback-reference decoder (`playback`).
    Playback,
}

impl StreamRole {
    pub fn parse(s: &str) -> Result<Self, ProfileError> {
        match s {
            "pryon" => Ok(Self::Input),
            "playback" => Ok(Self::Playback),
            other => Err(ProfileError::InvalidRole(other.to_string())),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Input => "pryon",
            Self::Playback => "playback",
        }
    }
}

/// Service context for scoped owner-mode Stop overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServiceContext {
    WakeFollowing,
    Reply,
    Alert,
    Media,
}

/// Provenance of an effective operating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdSource {
    FirmwareBase,
    FirmwareClientOverride,
    OwnerOverride,
}

/// Errors produced when validating a `spotter_bundle` or resolving operating points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileError {
    MissingBundle,
    UnsupportedSchemaVersion(u64),
    InvalidRole(String),
    InvalidDigest,
    InvalidCadence { sample_rate: u32, hop_ms: u32 },
    UnsupportedBlocker(String),
    EmptySpotters,
    DuplicateSpotter(String),
    InvalidSpotter(String),
    OutputNotFound { spotter: String, output: String },
    OutputIndexOutOfBounds {
        spotter: String,
        output: String,
        index: usize,
        width: usize,
    },
    InvalidStateMachine(String),
    AmbiguousOverride { spotter: String, field: &'static str },
    UnknownSpotter(String),
    StopNotAvailable,
    InvalidOverrideScope,
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBundle => write!(f, "missing spotter_bundle in MetadataJson"),
            Self::UnsupportedSchemaVersion(v) => {
                write!(f, "unsupported spotter_bundle schema_version {v}")
            }
            Self::InvalidRole(r) => write!(f, "invalid stream role '{r}'"),
            Self::InvalidDigest => write!(f, "invalid or missing bundle_sha256"),
            Self::InvalidCadence {
                sample_rate,
                hop_ms,
            } => write!(
                f,
                "invalid cadence: sample_rate={sample_rate}, hop_ms={hop_ms}"
            ),
            Self::UnsupportedBlocker(b) => write!(f, "blocked profile: {b}"),
            Self::EmptySpotters => write!(f, "spotter_bundle declares zero spotters"),
            Self::DuplicateSpotter(n) => write!(f, "duplicate spotter '{n}'"),
            Self::InvalidSpotter(msg) => write!(f, "invalid spotter: {msg}"),
            Self::OutputNotFound { spotter, output } => {
                write!(f, "{spotter}: output tensor '{output}' not in packed graph")
            }
            Self::OutputIndexOutOfBounds {
                spotter,
                output,
                index,
                width,
            } => write!(
                f,
                "{spotter}: output {output}[{index}] out of bounds for width {width}"
            ),
            Self::InvalidStateMachine(msg) => write!(f, "invalid state machine: {msg}"),
            Self::AmbiguousOverride { spotter, field } => {
                write!(f, "{spotter}: conflicting client overrides for {field}")
            }
            Self::UnknownSpotter(name) => write!(f, "unknown spotter '{name}'"),
            Self::StopNotAvailable => write!(f, "native Stop requested but absent from profile"),
            Self::InvalidOverrideScope => {
                write!(f, "owner Stop override does not match active bundle/role/context")
            }
        }
    }
}

impl std::error::Error for ProfileError {}

/// One client property predicate (`{"name": "AlarmState", "equals": 1}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientPredicate {
    pub name: String,
    pub equals: i64,
}

/// Borrowed runtime client property passed during threshold resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClientProperty<'a> {
    pub name: &'a str,
    pub value: i64,
}

/// Helper converting [`SpotterClientState`] into borrowed [`ClientProperty`] pairs.
/// Unknown or false properties are only asserted when explicitly set.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClientPropertySet<'a> {
    props: [ClientProperty<'a>; 3],
    len: usize,
}

impl<'a> ClientPropertySet<'a> {
    pub const fn empty() -> Self {
        Self {
            props: [
                ClientProperty { name: "", value: 0 },
                ClientProperty { name: "", value: 0 },
                ClientProperty { name: "", value: 0 },
            ],
            len: 0,
        }
    }

    pub fn from_client_state(state: SpotterClientState) -> Self {
        let mut set = Self::empty();
        if state.alarm_active {
            set.push("AlarmState", 1);
        }
        if state.audio_player_active {
            set.push("AudioPlayerState", 1);
        }
        if state.audio_playback {
            set.push("audio_playback", 1);
        }
        set
    }

    pub fn push(&mut self, name: &'a str, value: i64) {
        if self.len < self.props.len() {
            self.props[self.len] = ClientProperty { name, value };
            self.len += 1;
        }
    }

    pub fn as_slice(&self) -> &[ClientProperty<'a>] {
        &self.props[..self.len]
    }
}

/// Ordered client-property threshold override entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdOverride {
    pub predicates: Vec<ClientPredicate>,
    pub accept: Option<f32>,
    pub notify: Option<f32>,
}

/// Base thresholds and client overrides for a spotter.
/// Preserves missing `notify` as `None` and preserves sentinel values (e.g. `1e37`) verbatim.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdSpec {
    pub accept: f32,
    pub notify: Option<f32>,
    pub overrides: Vec<ThresholdOverride>,
}

/// Effective thresholds resolved for the current client properties / owner override.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedThresholds {
    pub accept: f32,
    pub notify: Option<f32>,
    pub source: ThresholdSource,
}

/// Versioned owner-mode Stop override, strictly scoped to exact bundle digest, role and context.
#[derive(Clone, Debug, PartialEq)]
pub struct StopOverride {
    pub bundle_sha256: String,
    pub role: StreamRole,
    pub context: ServiceContext,
    pub accept: f32,
    pub notify: Option<f32>,
    pub version: u32,
}

impl StopOverride {
    pub fn matches(&self, bundle_sha256: &str, role: StreamRole, context: ServiceContext) -> bool {
        self.bundle_sha256 == bundle_sha256 && self.role == role && self.context == context
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if !self.accept.is_finite() {
            return Err(ProfileError::InvalidSpotter(
                "non-finite owner Stop accept threshold".to_string(),
            ));
        }
        if let Some(n) = self.notify {
            if !n.is_finite() {
                return Err(ProfileError::InvalidSpotter(
                    "non-finite owner Stop notify threshold".to_string(),
                ));
            }
        }
        Ok(())
    }
}

impl ThresholdSpec {
    /// Resolves base thresholds plus only explicitly matching client predicates.
    /// Rejects conflicting matching overrides; preserves omitted `notify` as `None`.
    pub fn resolve(
        &self,
        spotter_name: &str,
        props: &[ClientProperty<'_>],
    ) -> Result<ResolvedThresholds, ProfileError> {
        let mut matched_accept: Option<f32> = None;
        let mut matched_notify: Option<f32> = None;

        for ov in &self.overrides {
            let matches = ov.predicates.iter().all(|pred| {
                props
                    .iter()
                    .any(|p| p.name == pred.name && p.value == pred.equals)
            });
            if !matches {
                continue;
            }
            if let Some(val) = ov.accept {
                if let Some(prev) = matched_accept {
                    if prev.to_bits() != val.to_bits() {
                        return Err(ProfileError::AmbiguousOverride {
                            spotter: spotter_name.to_string(),
                            field: "accept-threshold",
                        });
                    }
                }
                matched_accept = Some(val);
            }
            if let Some(val) = ov.notify {
                if let Some(prev) = matched_notify {
                    if prev.to_bits() != val.to_bits() {
                        return Err(ProfileError::AmbiguousOverride {
                            spotter: spotter_name.to_string(),
                            field: "notify-threshold",
                        });
                    }
                }
                matched_notify = Some(val);
            }
        }

        let overridden = matched_accept.is_some() || matched_notify.is_some();
        Ok(ResolvedThresholds {
            accept: matched_accept.unwrap_or(self.accept),
            notify: matched_notify.or(self.notify),
            source: if overridden {
                ThresholdSource::FirmwareClientOverride
            } else {
                ThresholdSource::FirmwareBase
            },
        })
    }
}

/// Supported neural post-classifier families.
#[derive(Clone, Debug, PartialEq)]
pub enum ClassifierKind {
    ExponentialDecay {
        decay_rate: f32,
    },
    MovingAverageMaxPool {
        window_size: usize,
        trim_tail: usize,
    },
    WeightedGeometricAverage {
        weights: Vec<f32>,
    },
}

/// Resolved output-tensor binding for one word component.
#[derive(Clone, Debug, PartialEq)]
pub struct SpotterComponentProfile {
    pub scorer_output_name: String,
    pub scorer_output_idx: usize,
    pub scorer_index: usize,
    pub alignment_output_name: Option<String>,
    pub alignment_output_idx: Option<usize>,
    pub alignment_start_index: usize,
    pub alignment_end_index: usize,
    pub history_size_hops: usize,
    pub smoother_decay: Option<f32>,
}

/// Validated profile for one named wake or Stop spotter.
#[derive(Clone, Debug, PartialEq)]
pub struct SpotterProfile {
    pub id: SpotterId,
    pub name: String,
    pub is_stop: bool,
    pub classifier: ClassifierKind,
    pub components: Vec<SpotterComponentProfile>,
    pub thresholds: ThresholdSpec,
    pub lock_period_hops: u64,
}

impl SpotterProfile {
    /// Resolves effective thresholds in firmware reference mode.
    pub fn resolve_thresholds(
        &self,
        props: &[ClientProperty<'_>],
    ) -> Result<ResolvedThresholds, ProfileError> {
        self.thresholds.resolve(&self.name, props)
    }

    /// Resolves effective thresholds, applying an owner Stop override only when digest,
    /// role, and service context match exactly.
    pub fn resolve_thresholds_with_owner_override(
        &self,
        bundle_sha256: &str,
        role: StreamRole,
        context: ServiceContext,
        props: &[ClientProperty<'_>],
        owner_override: Option<&StopOverride>,
    ) -> Result<ResolvedThresholds, ProfileError> {
        if self.is_stop {
            if let Some(ov) = owner_override {
                ov.validate()?;
                if ov.matches(bundle_sha256, role, context) {
                    return Ok(ResolvedThresholds {
                        accept: ov.accept,
                        notify: ov.notify,
                        source: ThresholdSource::OwnerOverride,
                    });
                }
            }
        }
        self.resolve_thresholds(props)
    }
}

/// Validated wake/Stop state machine compiled from `op.cfg.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateMachineConfig {
    pub initial: WakeMachineState,
    /// Duration of `awake` state in 10 ms feature hops (e.g. `175` = 1.750 s).
    /// `None` or `Some(0)` means no automatic timeout edge.
    pub awake_timeout_hops: Option<u64>,
    /// Spotters permitted to transition `sleep -> awake` or refresh `awake -> awake`.
    pub wake_spotters: Vec<SpotterId>,
    /// Spotters permitted to transition `awake -> sleep`.
    pub stop_spotters: Vec<SpotterId>,
}

/// Complete validated profile for a packed `.ene` model bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleProfile {
    pub schema_version: u64,
    pub role: StreamRole,
    pub bundle_sha256: String,
    pub keyword_config: String,
    pub sample_rate: u32,
    pub hop_ms: u32,
    pub spotters: Vec<SpotterProfile>,
    pub state_machine: Option<StateMachineConfig>,
}

impl BundleProfile {
    /// Samples per feature hop (`sample_rate * hop_ms / 1000`, e.g. `160` for 16 kHz / 10 ms).
    #[inline]
    pub const fn samples_per_hop(&self) -> u64 {
        ((self.sample_rate as u64) * (self.hop_ms as u64)) / 1000
    }

    /// Parses and validates `MetadataJson.spotter_bundle` against a loaded [`EneSession`].
    pub fn from_session<B: EneBackend>(session: &EneSession<B>) -> Result<Self, ProfileError> {
        let meta = session.metadata().ok_or(ProfileError::MissingBundle)?;
        let outputs_meta = meta
            .get("outputs")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                ProfileError::InvalidSpotter("missing outputs array in MetadataJson".to_string())
            })?;
        let mut outputs = Vec::with_capacity(outputs_meta.len());
        for (idx, item) in outputs_meta.iter().enumerate() {
            let name = item
                .get("name")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("output[{idx}] missing name"))
                })?;
            let width = session.output_len(idx);
            outputs.push((name.to_string(), width));
        }
        Self::from_metadata(meta, &outputs)
    }

    /// Parses and validates `MetadataJson.spotter_bundle` against explicit `(name, width)` outputs.
    pub fn from_metadata(
        meta: &JsonValue,
        outputs: &[(String, usize)],
    ) -> Result<Self, ProfileError> {
        let bundle = meta
            .get("spotter_bundle")
            .ok_or(ProfileError::MissingBundle)?;
        Self::from_bundle_json(bundle, outputs)
    }

    /// Parses and validates a standalone `spotter_bundle` JSON object against `(name, width)` outputs.
    pub fn from_bundle_json(
        bundle: &JsonValue,
        outputs: &[(String, usize)],
    ) -> Result<Self, ProfileError> {
        let schema_version = bundle
            .get("schema_version")
            .and_then(JsonValue::as_usize)
            .map(|v| v as u64)
            .ok_or(ProfileError::UnsupportedSchemaVersion(0))?;
        if schema_version != PROFILE_SCHEMA_VERSION {
            return Err(ProfileError::UnsupportedSchemaVersion(schema_version));
        }

        let role = bundle
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| ProfileError::InvalidRole(String::new()))
            .and_then(StreamRole::parse)?;

        let bundle_sha256 = bundle
            .get("bundle_sha256")
            .and_then(JsonValue::as_str)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or(ProfileError::InvalidDigest)?
            .to_string();

        let keyword_config = bundle
            .get("keyword_config")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let sample_rate = bundle
            .get("sample_rate")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0) as u32;
        let hop_ms = bundle
            .get("hop_ms")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0) as u32;
        if sample_rate == 0 || hop_ms == 0 || (sample_rate as u64 * hop_ms as u64) % 1000 != 0 {
            return Err(ProfileError::InvalidCadence {
                sample_rate,
                hop_ms,
            });
        }

        if let Some(blockers) = bundle.get("blockers").and_then(JsonValue::as_array) {
            if let Some(first) = blockers.first() {
                let reason = first.as_str().unwrap_or("unsupported profile").to_string();
                return Err(ProfileError::UnsupportedBlocker(reason));
            }
        }

        // Check for duplicate output names.
        for i in 0..outputs.len() {
            for j in (i + 1)..outputs.len() {
                if outputs[i].0 == outputs[j].0 {
                    return Err(ProfileError::InvalidSpotter(format!(
                        "duplicate output name '{}'",
                        outputs[i].0
                    )));
                }
            }
        }

        let spotters_obj = bundle
            .get("spotters")
            .and_then(JsonValue::as_object)
            .ok_or(ProfileError::EmptySpotters)?;
        if spotters_obj.is_empty() {
            return Err(ProfileError::EmptySpotters);
        }

        let mut spotters = Vec::with_capacity(spotters_obj.len());
        for (key, entry) in spotters_obj {
            let name = entry
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or(key.as_str());
            if name.is_empty() || name != key.as_str() {
                return Err(ProfileError::InvalidSpotter(format!(
                    "mismatched spotter key '{key}' vs name '{name}'"
                )));
            }
            let id = SpotterId(spotters.len());
            let parsed = parse_spotter(id, name, entry, outputs)?;
            spotters.push(parsed);
        }

        let state_machine = match bundle.get("state_machine") {
            None | Some(JsonValue::Null) => None,
            Some(sm_val) => Some(parse_state_machine(sm_val, &spotters)?),
        };

        // Mark Stop spotters from the state machine (or explicit "STOP" name when no state machine).
        if let Some(ref sm) = state_machine {
            for sp in &mut spotters {
                sp.is_stop = sm.stop_spotters.contains(&sp.id);
            }
        } else {
            for sp in &mut spotters {
                sp.is_stop = sp.name == "STOP";
            }
        }

        Ok(Self {
            schema_version,
            role,
            bundle_sha256,
            keyword_config,
            sample_rate,
            hop_ms,
            spotters,
            state_machine,
        })
    }

    /// Resolves a requested wake label (case-insensitive) to an immutable [`SpotterId`].
    /// Never resolves a Stop spotter as a wake word.
    /// Zero-allocation case-insensitive lookup of a wake spotter ID.
    #[inline]
    pub fn find_wake_id(&self, label: &str) -> Option<SpotterId> {
        self.spotters
            .iter()
            .find(|s| !s.is_stop && s.name.eq_ignore_ascii_case(label))
            .map(|s| s.id)
    }

    pub fn resolve_wake_id(&self, label: &str) -> Result<SpotterId, ProfileError> {
        self.find_wake_id(label)
            .ok_or_else(|| ProfileError::UnknownSpotter(label.to_string()))
    }

    /// Returns the Stop spotter ID if declared in this profile.
    pub fn stop_id(&self) -> Option<SpotterId> {
        self.spotters.iter().find(|s| s.is_stop).map(|s| s.id)
    }

    /// Returns the [`SpotterProfile`] for an immutable [`SpotterId`].
    #[inline]
    pub fn spotter(&self, id: SpotterId) -> &SpotterProfile {
        &self.spotters[id.0]
    }
}

fn find_output(
    spotter: &str,
    outputs: &[(String, usize)],
    name: &str,
    index: usize,
) -> Result<usize, ProfileError> {
    let Some((out_idx, (_, width))) = outputs.iter().enumerate().find(|(_, (n, _))| n == name)
    else {
        return Err(ProfileError::OutputNotFound {
            spotter: spotter.to_string(),
            output: name.to_string(),
        });
    };
    if index >= *width {
        return Err(ProfileError::OutputIndexOutOfBounds {
            spotter: spotter.to_string(),
            output: name.to_string(),
            index,
            width: *width,
        });
    }
    Ok(out_idx)
}

fn parse_finite_f32(val: &JsonValue, context: &str) -> Result<f32, ProfileError> {
    let v = val
        .as_f64()
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{context}: expected number")))?;
    let f = v as f32;
    if !f.is_finite() {
        return Err(ProfileError::InvalidSpotter(format!(
            "{context}: non-finite value"
        )));
    }
    Ok(f)
}

fn parse_exact_i64(val: &JsonValue, context: &str) -> Result<i64, ProfileError> {
    let v = val
        .as_f64()
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{context}: expected integer")))?;
    if !v.is_finite() || v.fract() != 0.0 || v < (i64::MIN as f64) || v > (i64::MAX as f64) {
        return Err(ProfileError::InvalidSpotter(format!(
            "{context}: non-integer predicate value"
        )));
    }
    Ok(v as i64)
}

fn parse_thresholds(spotter_name: &str, spec: &JsonValue) -> Result<ThresholdSpec, ProfileError> {
    let ct = spec
        .get("classification-thresholds")
        .ok_or_else(|| {
            ProfileError::InvalidSpotter(format!(
                "{spotter_name}: missing classification-thresholds"
            ))
        })?;
    let accept = ct
        .get("accept-threshold")
        .ok_or_else(|| {
            ProfileError::InvalidSpotter(format!("{spotter_name}: missing accept-threshold"))
        })
        .and_then(|v| parse_finite_f32(v, spotter_name))?;
    let notify = match ct.get("notify-threshold") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(parse_finite_f32(v, spotter_name)?),
    };

    let mut overrides = Vec::new();
    if let Some(ov_arr) = ct.get("overrides").and_then(JsonValue::as_array) {
        for ov in ov_arr {
            let preds_arr = ov
                .get("clientProperties")
                .and_then(JsonValue::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!(
                        "{spotter_name}: override missing clientProperties"
                    ))
                })?;
            let mut predicates = Vec::with_capacity(preds_arr.len());
            for p in preds_arr {
                let obj = p.as_object().ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!(
                        "{spotter_name}: predicate must be object"
                    ))
                })?;
                if obj.len() != 2 || !obj.contains_key("name") || !obj.contains_key("equals") {
                    return Err(ProfileError::InvalidSpotter(format!(
                        "{spotter_name}: unsupported client predicate keys"
                    )));
                }
                let pname = obj
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        ProfileError::InvalidSpotter(format!(
                            "{spotter_name}: predicate name must be string"
                        ))
                    })?
                    .to_string();
                let equals = parse_exact_i64(obj.get("equals").unwrap(), spotter_name)?;
                predicates.push(ClientPredicate {
                    name: pname,
                    equals,
                });
            }
            let ov_accept = match ov.get("accept-threshold") {
                None | Some(JsonValue::Null) => None,
                Some(v) => Some(parse_finite_f32(v, spotter_name)?),
            };
            let ov_notify = match ov.get("notify-threshold") {
                None | Some(JsonValue::Null) => None,
                Some(v) => Some(parse_finite_f32(v, spotter_name)?),
            };
            overrides.push(ThresholdOverride {
                predicates,
                accept: ov_accept,
                notify: ov_notify,
            });
        }
    }

    Ok(ThresholdSpec {
        accept,
        notify,
        overrides,
    })
}

fn parse_spotter(
    id: SpotterId,
    name: &str,
    entry: &JsonValue,
    outputs: &[(String, usize)],
) -> Result<SpotterProfile, ProfileError> {
    let spec = entry
        .get("spotter")
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{name}: missing spotter section")))?;
    let thresholds = parse_thresholds(name, spec)?;
    let lock_period_hops = spec
        .get("lock-period")
        .and_then(|v| parse_exact_i64(v, name).ok())
        .filter(|&v| v >= 0)
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{name}: invalid lock-period")))?
        as u64;

    let parts = spec
        .get("word-component-array")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| {
            ProfileError::InvalidSpotter(format!("{name}: missing word-component-array"))
        })?;

    let classifier_obj = entry
        .get("classifier")
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{name}: missing classifier")))?;
    let classifier_type = classifier_obj
        .get("type")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| ProfileError::InvalidSpotter(format!("{name}: missing classifier.type")))?;

    let classifier = match classifier_type {
        "exponential-decay" => {
            let decay_rate = classifier_obj
                .get("decay-rate")
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("{name}: missing decay-rate"))
                })
                .and_then(|v| parse_finite_f32(v, name))?;
            if !(0.0..=1.0).contains(&decay_rate) || parts.len() != 1 {
                return Err(ProfileError::InvalidSpotter(format!(
                    "{name}: invalid exponential-decay parameters"
                )));
            }
            ClassifierKind::ExponentialDecay { decay_rate }
        }
        "moving-average-max-pool" => {
            let window_size = classifier_obj
                .get("window-size")
                .and_then(|v| parse_exact_i64(v, name).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("{name}: invalid window-size"))
                })? as usize;
            let trim_tail = classifier_obj
                .get("trim-tail")
                .and_then(|v| parse_exact_i64(v, name).ok())
                .filter(|&v| v >= 0)
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("{name}: invalid trim-tail"))
                })? as usize;
            if parts.len() != 1 {
                return Err(ProfileError::InvalidSpotter(format!(
                    "{name}: moving-average-max-pool requires 1 component"
                )));
            }
            ClassifierKind::MovingAverageMaxPool {
                window_size,
                trim_tail,
            }
        }
        "weighted-geometric-average-aggregator" => {
            let weights_arr = classifier_obj
                .get("weights")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("{name}: missing aggregator weights"))
                })?;
            if weights_arr.len() != parts.len() {
                return Err(ProfileError::InvalidSpotter(format!(
                    "{name}: aggregator weight count mismatch"
                )));
            }
            let mut weights = Vec::with_capacity(weights_arr.len());
            for wv in weights_arr {
                let w = parse_finite_f32(wv, name)?;
                if w <= 0.0 {
                    return Err(ProfileError::InvalidSpotter(format!(
                        "{name}: aggregator weights must be > 0"
                    )));
                }
                weights.push(w);
            }
            ClassifierKind::WeightedGeometricAverage { weights }
        }
        other => {
            return Err(ProfileError::UnsupportedBlocker(format!(
                "{other}: separate decoder required"
            )));
        }
    };

    let smoothers = spec
        .get("posterior-smoothers")
        .and_then(JsonValue::as_array);
    if let Some(sm) = smoothers {
        if sm.len() != parts.len() {
            return Err(ProfileError::InvalidSpotter(format!(
                "{name}: posterior-smoothers count differs from word-component-array"
            )));
        }
    }

    let mut components = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let scorer_out_name = part
            .get("scorer-output-component")
            .and_then(|c| c.get("name"))
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                ProfileError::InvalidSpotter(format!("{name}: missing scorer-output-component"))
            })?;
        let scorer_index = part
            .get("scorer-index")
            .and_then(|v| parse_exact_i64(v, name).ok())
            .filter(|&v| v >= 0)
            .ok_or_else(|| ProfileError::InvalidSpotter(format!("{name}: invalid scorer-index")))?
            as usize;
        let scorer_output_idx = find_output(name, outputs, scorer_out_name, scorer_index)?;

        let (alignment_output_name, alignment_output_idx, alignment_start_index, alignment_end_index) =
            if let Some(se_comp) = part.get("keyword-start-end-component") {
                let se_name = se_comp
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        ProfileError::InvalidSpotter(format!(
                            "{name}: missing keyword-start-end-component.name"
                        ))
                    })?;
                let start_idx = part
                    .get("keyword-start-scorer-index")
                    .and_then(|v| parse_exact_i64(v, name).ok())
                    .filter(|&v| v >= 0)
                    .ok_or_else(|| {
                        ProfileError::InvalidSpotter(format!(
                            "{name}: invalid keyword-start-scorer-index"
                        ))
                    })? as usize;
                let end_idx = part
                    .get("keyword-end-scorer-index")
                    .and_then(|v| parse_exact_i64(v, name).ok())
                    .filter(|&v| v >= 0)
                    .ok_or_else(|| {
                        ProfileError::InvalidSpotter(format!(
                            "{name}: invalid keyword-end-scorer-index"
                        ))
                    })? as usize;
                let out_idx = find_output(name, outputs, se_name, start_idx)?;
                let out_idx_end = find_output(name, outputs, se_name, end_idx)?;
                debug_assert_eq!(out_idx, out_idx_end);
                (Some(se_name.to_string()), Some(out_idx), start_idx, end_idx)
            } else {
                (None, None, 0, 0)
            };

        let history_size_hops = part
            .get("word-score-history-size")
            .and_then(|v| parse_exact_i64(v, name).ok())
            .filter(|&v| v >= 1)
            .unwrap_or(1) as usize;

        let smoother_decay = if let Some(sm_arr) = smoothers {
            let sm = &sm_arr[i];
            let sm_type = sm.get("type").and_then(JsonValue::as_str).unwrap_or("");
            if sm_type != "exponential-decay" {
                return Err(ProfileError::UnsupportedBlocker(format!(
                    "unsupported smoother: {sm_type}"
                )));
            }
            let rate = sm
                .get("decay-rate")
                .ok_or_else(|| {
                    ProfileError::InvalidSpotter(format!("{name}: smoother missing decay-rate"))
                })
                .and_then(|v| parse_finite_f32(v, name))?;
            if !(0.0..=1.0).contains(&rate) {
                return Err(ProfileError::InvalidSpotter(format!(
                    "{name}: invalid smoother decay-rate"
                )));
            }
            Some(rate)
        } else {
            None
        };

        components.push(SpotterComponentProfile {
            scorer_output_name: scorer_out_name.to_string(),
            scorer_output_idx,
            scorer_index,
            alignment_output_name,
            alignment_output_idx,
            alignment_start_index,
            alignment_end_index,
            history_size_hops,
            smoother_decay,
        });
    }

    Ok(SpotterProfile {
        id,
        name: name.to_string(),
        is_stop: false,
        classifier,
        components,
        thresholds,
        lock_period_hops,
    })
}

fn parse_state_name(s: &str) -> Result<WakeMachineState, ProfileError> {
    match s {
        "sleep" => Ok(WakeMachineState::Sleep),
        "awake" => Ok(WakeMachineState::Awake),
        other => Err(ProfileError::InvalidStateMachine(format!(
            "unsupported state '{other}'"
        ))),
    }
}

fn parse_state_machine(
    sm: &JsonValue,
    spotters: &[SpotterProfile],
) -> Result<StateMachineConfig, ProfileError> {
    let obj = sm
        .as_object()
        .ok_or_else(|| ProfileError::InvalidStateMachine("state_machine must be object".into()))?;
    let initial_str = obj
        .get("initial")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| ProfileError::InvalidStateMachine("missing initial state".into()))?;
    let initial = parse_state_name(initial_str)?;

    // Reject unknown extra states rather than silently ignoring them.
    for (k, v) in obj {
        if k == "initial" {
            continue;
        }
        if v.get("rules").is_some() {
            parse_state_name(k)?;
        }
    }

    let lookup = |name: &str| -> Result<SpotterId, ProfileError> {
        spotters
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.id)
            .ok_or_else(|| {
                ProfileError::InvalidStateMachine(format!("rule references unknown spotter '{name}'"))
            })
    };

    let mut wake_spotters = Vec::new();
    let mut stop_spotters = Vec::new();

    if let Some(sleep) = obj.get("sleep") {
        let rules = sleep
            .get("rules")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| ProfileError::InvalidStateMachine("sleep missing rules".into()))?;
        for r in rules {
            let rname = r.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
                ProfileError::InvalidStateMachine("sleep rule missing name".into())
            })?;
            let next = r
                .get("next")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| ProfileError::InvalidStateMachine("sleep rule missing next".into()))
                .and_then(parse_state_name)?;
            let id = lookup(rname)?;
            if next == WakeMachineState::Awake && !wake_spotters.contains(&id) {
                wake_spotters.push(id);
            }
        }
        if let Some(timeout) = sleep.get("timeout") {
            if !matches!(timeout, JsonValue::Null) {
                return Err(ProfileError::InvalidStateMachine(
                    "sleep state timeout is unsupported".into(),
                ));
            }
        }
    } else if initial == WakeMachineState::Sleep {
        return Err(ProfileError::InvalidStateMachine(
            "initial state 'sleep' not defined".into(),
        ));
    }

    let mut awake_timeout_hops = None;
    if let Some(awake) = obj.get("awake") {
        let rules = awake
            .get("rules")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| ProfileError::InvalidStateMachine("awake missing rules".into()))?;
        for r in rules {
            let rname = r.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
                ProfileError::InvalidStateMachine("awake rule missing name".into())
            })?;
            let next = r
                .get("next")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| ProfileError::InvalidStateMachine("awake rule missing next".into()))
                .and_then(parse_state_name)?;
            let id = lookup(rname)?;
            match next {
                WakeMachineState::Sleep => {
                    if !stop_spotters.contains(&id) {
                        stop_spotters.push(id);
                    }
                }
                WakeMachineState::Awake => {
                    if !wake_spotters.contains(&id) {
                        wake_spotters.push(id);
                    }
                }
            }
        }
        if let Some(timeout) = awake.get("timeout") {
            if !matches!(timeout, JsonValue::Null) {
                let next = timeout
                    .get("next")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        ProfileError::InvalidStateMachine("awake timeout missing next".into())
                    })
                    .and_then(parse_state_name)?;
                if next != WakeMachineState::Sleep {
                    return Err(ProfileError::InvalidStateMachine(
                        "awake timeout must transition to sleep".into(),
                    ));
                }
                let dur = timeout
                    .get("duration")
                    .and_then(|v| parse_exact_i64(v, "awake.timeout").ok())
                    .filter(|&v| v >= 0)
                    .ok_or_else(|| {
                        ProfileError::InvalidStateMachine("invalid awake timeout duration".into())
                    })? as u64;
                awake_timeout_hops = Some(dur);
            }
        }
    } else if initial == WakeMachineState::Awake {
        return Err(ProfileError::InvalidStateMachine(
            "initial state 'awake' not defined".into(),
        ));
    }

    Ok(StateMachineConfig {
        initial,
        awake_timeout_hops,
        wake_spotters,
        stop_spotters,
    })
}
