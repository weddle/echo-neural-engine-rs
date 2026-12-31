//! Comprehensive tests for manifest-driven profiles, measured 10 ms hop timer parity,
//! WakeReducer state transitions, Hey Disney aggregation, Stop operating points,
//! playback suppression, and RAM-only diagnostics.

use crate::{
    BundleProfile, ClientProperty, DiagnosticRing, JsonValue, OwnerTag, PlaybackPolicyConfig,
    PlaybackReferenceStatus, PlaybackTracker, ProfileError, RejectionReason, ServiceContext,
    SpeechMark, StopEligibilityMode, StopOverride, StreamRole, SuppressionMode, ThresholdSource,
    WakeMachineState, WakeReducer,
};

const TEST_DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn odyssey_bundle(timeout: u64) -> BundleProfile {
    let json = format!(
        r#"{{
          "schema_version": 1,
          "role": "pryon",
          "bundle_sha256": "{TEST_DIGEST}",
          "keyword_config": "BDPGeneratedFiles/kw.cfg.json",
          "sample_rate": 16000,
          "hop_ms": 10,
          "blockers": [],
          "spotters": {{
            "AMAZON": {{
              "name": "AMAZON",
              "classifier": {{"type": "exponential-decay", "decay-rate": 0.6}},
              "spotter": {{
                "lock-period": 100,
                "classification-thresholds": {{
                  "accept-threshold": 0.576,
                  "notify-threshold": 0.203,
                  "overrides": [
                    {{"clientProperties": [{{"name": "AlarmState", "equals": 1}}], "accept-threshold": 0.375}}
                  ]
                }},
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
                "classification-thresholds": {{
                  "accept-threshold": 0.523,
                  "notify-threshold": 0.12,
                  "overrides": [
                    {{"clientProperties": [{{"name": "AlarmState", "equals": 1}}], "accept-threshold": 0.321}},
                    {{"clientProperties": [{{"name": "AudioPlayerState", "equals": 1}}], "accept-threshold": 0.470}}
                  ]
                }},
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
              "timeout": {{"duration": {timeout}, "next": "sleep"}}
            }}
          }}
        }}"#
    );
    let val = JsonValue::parse(&json).unwrap();
    // Reordered outputs: alignment at 0, posteriors at 1.
    let outputs = vec![
        ("mww/start_end".to_string(), 2),
        ("msww/posteriors".to_string(), 15),
    ];
    BundleProfile::from_bundle_json(&val, &outputs).unwrap()
}

fn crown_bundle(timeout: u64, stop_accept: f32, stop_notify: Option<f32>) -> BundleProfile {
    let notify_json = match stop_notify {
        Some(n) => format!(r#", "notify-threshold": {n:e}"#),
        None => String::new(),
    };
    let json = format!(
        r#"{{
          "schema_version": 1,
          "role": "pryon",
          "bundle_sha256": "{TEST_DIGEST}",
          "keyword_config": "kw.cfg.json",
          "sample_rate": 16000,
          "hop_ms": 10,
          "blockers": [],
          "spotters": {{
            "COMPUTER": {{
              "name": "COMPUTER",
              "classifier": {{"type": "exponential-decay", "decay-rate": 0.8}},
              "spotter": {{
                "lock-period": 100,
                "classification-thresholds": {{"accept-threshold": 0.925, "notify-threshold": 0.5}},
                "word-component-array": [{{
                  "scorer-output-component": {{"name": "output_ww_score"}},
                  "scorer-index": 1,
                  "keyword-start-end-component": {{"name": "output_se"}},
                  "keyword-start-scorer-index": 0,
                  "keyword-end-scorer-index": 1
                }}]
              }}
            }},
            "STOP": {{
              "name": "STOP",
              "classifier": {{"type": "exponential-decay", "decay-rate": 0.8}},
              "spotter": {{
                "lock-period": 100,
                "classification-thresholds": {{"accept-threshold": {stop_accept:e}{notify_json}}},
                "word-component-array": [{{
                  "scorer-output-component": {{"name": "output_ww_score"}},
                  "scorer-index": 2,
                  "keyword-start-end-component": {{"name": "output_se"}},
                  "keyword-start-scorer-index": 0,
                  "keyword-end-scorer-index": 1
                }}]
              }}
            }}
          }},
          "state_machine": {{
            "initial": "sleep",
            "sleep": {{"rules": [{{"name": "COMPUTER", "next": "awake"}}]}},
            "awake": {{
              "rules": [
                {{"name": "COMPUTER", "next": "awake"}},
                {{"name": "STOP", "next": "sleep"}}
              ],
              "timeout": {{"duration": {timeout}, "next": "sleep"}}
            }}
          }}
        }}"#
    );
    let val = JsonValue::parse(&json).unwrap();
    let outputs = vec![
        ("output_ww_score".to_string(), 3),
        ("output_se".to_string(), 2),
    ];
    BundleProfile::from_bundle_json(&val, &outputs).unwrap()
}

#[test]
fn golden_timer_odyssey_and_crown_exact_175_and_plus_minus_1_boundaries() {
    // 1. Odyssey: wake at 104 -> expires at 279 (W+175), active at 278.
    let mut r = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
    let d1 = r.reduce_scores(104, 0.9, Some(0.0), None, None, &[]).unwrap();
    assert!(d1.wake.accepted);
    assert_eq!(d1.state_after, WakeMachineState::Awake);
    assert_eq!(d1.deadline_hop, Some(279));
    assert_eq!(d1.decision_sample, 104 * 160);

    // At 278 (W+174): still Awake.
    assert_eq!(r.advance_clock(278), None);
    assert_eq!(r.machine_state(), WakeMachineState::Awake);

    // At 279 (W+175): expires BEFORE evaluating Stop on 279.
    let d_exp = r.reduce_scores(279, 0.0, Some(0.95), None, None, &[]).unwrap();
    assert_eq!(d_exp.expired_at_hop, Some(279));
    assert_eq!(d_exp.state_before, WakeMachineState::Sleep);
    assert!(!d_exp.stop.accepted);
    assert_eq!(d_exp.stop.rejection, RejectionReason::InactiveState);

    // 2. Odyssey refresh: 104 -> 224 -> 399 (old deadline 279 must NOT fire).
    r.reset();
    r.reduce_scores(104, 0.9, Some(0.0), None, None, &[]).unwrap();
    let d_ref = r.reduce_scores(224, 0.9, Some(0.0), None, None, &[]).unwrap();
    assert!(d_ref.wake.accepted);
    assert_eq!(d_ref.deadline_hop, Some(399));
    assert_eq!(r.advance_clock(279), None);
    assert_eq!(r.machine_state(), WakeMachineState::Awake);
    assert_eq!(r.advance_clock(398), None);
    assert_eq!(r.advance_clock(399), Some(399));
    assert_eq!(r.machine_state(), WakeMachineState::Sleep);

    // 3. Controlled ±1-hop Stop cutoff: Odyssey wake=104, Stop=224 (W+120).
    // Durations 119 and 120 reject; 121 accepts!
    for (dur, expect_accept) in [(119, false), (120, false), (121, true)] {
        let mut r = WakeReducer::new(odyssey_bundle(dur), "COMPUTER", true, 8).unwrap();
        r.reduce_scores(104, 0.9, Some(0.0), None, None, &[]).unwrap();
        let d = r.reduce_scores(224, 0.0, Some(0.95), None, None, &[]).unwrap();
        assert_eq!(d.stop.accepted, expect_accept, "odyssey dur={dur}");
        if expect_accept {
            assert_eq!(d.state_after, WakeMachineState::Sleep);
            assert_eq!(d.deadline_hop, None);
        }
    }

    // 4. Crown: wake=114 -> 289, refresh 114 -> 222 -> 397; Stop at 252 with 137/138/139.
    let mut rc = WakeReducer::new(crown_bundle(175, 0.25, None), "COMPUTER", true, 6).unwrap();
    rc.reduce_scores(114, 0.99, Some(0.0), None, None, &[]).unwrap();
    assert_eq!(rc.deadline_hop(), Some(289));
    rc.reduce_scores(222, 0.99, Some(0.0), None, None, &[]).unwrap();
    assert_eq!(rc.deadline_hop(), Some(397));
    assert_eq!(rc.advance_clock(396), None);
    assert_eq!(rc.advance_clock(397), Some(397));

    for (dur, expect_accept) in [(137, false), (138, false), (139, true)] {
        let mut r = WakeReducer::new(crown_bundle(dur, 0.25, None), "COMPUTER", true, 6).unwrap();
        r.reduce_scores(114, 0.99, Some(0.0), None, None, &[]).unwrap();
        let d = r.reduce_scores(252, 0.0, Some(0.9), None, None, &[]).unwrap();
        assert_eq!(d.stop.accepted, expect_accept, "crown dur={dur}");
    }

    // 5. Standalone (108->283), Alexa (168->343), Checkers (113->288) timer-only fixtures.
    for (w, exp) in [(108_u64, 283_u64), (168, 343), (113, 288)] {
        let mut r = WakeReducer::new(crown_bundle(175, 0.25, None), "COMPUTER", true, 6).unwrap();
        r.reduce_scores(w, 0.99, Some(0.0), None, None, &[]).unwrap();
        assert_eq!(r.deadline_hop(), Some(exp));
        assert_eq!(r.advance_clock(exp - 1), None);
        assert_eq!(r.advance_clock(exp), Some(exp));
    }
}

#[test]
fn hey_disney_weighted_geometric_aggregation_and_cross_word_isolation() {
    // Select HEY_DISNEY: components [3, 11], weights [1, 1], base accept 0.35.
    // Strong=0.9, Weak=0.1 -> geometric mean = sqrt(0.09) = 0.30 < 0.35 (REJECT!).
    // Arithmetic mean would be 0.50 and max would be 0.90 — must NOT substitute those.
    let mut r = WakeReducer::new(odyssey_bundle(175), "HEY_DISNEY", true, 8).unwrap();
    let mut post = [0.0_f32; 15];
    post[3] = 0.9;
    post[11] = 0.1;
    // Also put high score on COMPUTER (7) and AMAZON (5) — unselected words MUST NOT wake.
    post[7] = 0.99;
    post[5] = 0.99;
    let se = [0.2_f32, 0.8_f32];
    let d1 = r.step_outputs(8, &[&se, &post], &[]).unwrap();
    assert!((d1.wake.score - 0.30).abs() < 1e-5, "got {}", d1.wake.score);
    assert!(!d1.wake.accepted);
    assert_eq!(d1.state_after, WakeMachineState::Sleep);

    // Now strong=0.9, weak=0.2 -> geometric mean = sqrt(0.18) = 0.42426 >= 0.35 (ACCEPT!).
    post[11] = 0.2;
    let d2 = r.step_outputs(16, &[&se, &post], &[]).unwrap();
    assert!((d2.wake.score - (0.9_f32 * 0.2_f32).sqrt()).abs() < 1e-5);
    assert!(d2.wake.accepted);
    assert_eq!(d2.state_after, WakeMachineState::Awake);
}

#[test]
fn threshold_boundaries_missing_notify_sentinel_and_scoped_owner_override() {
    // 1. World Alexa playback sentinel 1e37 must be preserved verbatim, never clamped to 1.0.
    let prof = crown_bundle(175, 1e37, Some(1e37));
    let stop = prof.spotter(prof.stop_id().unwrap());
    let res = stop.resolve_thresholds(&[]).unwrap();
    assert_eq!(res.accept, 1e37_f32);
    assert_eq!(res.notify, Some(1e37_f32));

    // 2. Missing notify stays None (Odyssey STOP has accept 0.573, notify absent).
    let ody = odyssey_bundle(175);
    let ostop = ody.spotter(ody.stop_id().unwrap());
    let ores = ostop.resolve_thresholds(&[]).unwrap();
    assert_eq!(ores.accept, 0.573);
    assert_eq!(ores.notify, None);

    // 3. Adjacent representable floats around accept threshold (below / equal / above).
    let cutoff = 0.573_f32;
    let below = f32::from_bits(cutoff.to_bits() - 1);
    let above = f32::from_bits(cutoff.to_bits() + 1);
    for (score, expect) in [(below, false), (cutoff, true), (above, true)] {
        let mut r = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
        r.reduce_scores(10, 0.9, Some(0.0), None, None, &[]).unwrap();
        let d = r.reduce_scores(20, 0.0, Some(score), None, None, &[]).unwrap();
        assert_eq!(d.stop.accepted, expect, "score={score}");
    }

    // 4. Conflicting client overrides must be rejected; unknown properties must not match.
    let comp = ody.spotter(ody.resolve_wake_id("COMPUTER").unwrap());
    let unknown = [ClientProperty { name: "UnknownProp", value: 1 }];
    assert_eq!(comp.resolve_thresholds(&unknown).unwrap().accept, 0.523);
    let alarm = [ClientProperty { name: "AlarmState", value: 1 }];
    let r_alarm = comp.resolve_thresholds(&alarm).unwrap();
    assert_eq!(r_alarm.accept, 0.321);
    assert_eq!(r_alarm.source, ThresholdSource::FirmwareClientOverride);
    let conflict = [
        ClientProperty { name: "AlarmState", value: 1 },
        ClientProperty { name: "AudioPlayerState", value: 1 },
    ];
    assert!(matches!(
        comp.resolve_thresholds(&conflict),
        Err(ProfileError::AmbiguousOverride { field: "accept-threshold", .. })
    ));

    // 5. Scoped owner Stop override: applies only to matching digest + role + context.
    let mut r = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
    let bad_digest = StopOverride {
        bundle_sha256: "f".repeat(64),
        role: StreamRole::Input,
        context: ServiceContext::Reply,
        accept: 0.40,
        notify: None,
        version: 1,
    };
    assert_eq!(r.set_owner_stop_override(Some(bad_digest)), Err(ProfileError::InvalidOverrideScope));

    let good_ov = StopOverride {
        bundle_sha256: TEST_DIGEST.to_string(),
        role: StreamRole::Input,
        context: ServiceContext::Reply,
        accept: 0.40,
        notify: None,
        version: 1,
    };
    r.set_owner_stop_override(Some(good_ov)).unwrap();
    r.reduce_scores(10, 0.9, Some(0.0), None, None, &[]).unwrap();
    // WakeFollowing context: override does not apply (still 0.573).
    r.set_service_context(ServiceContext::WakeFollowing);
    let d_wf = r.reduce_scores(20, 0.0, Some(0.45), None, None, &[]).unwrap();
    assert!(!d_wf.stop.accepted);
    assert_eq!(d_wf.stop.threshold_source, ThresholdSource::FirmwareBase);
    // Reply context: override applies (0.40).
    r.set_service_context(ServiceContext::Reply);
    let d_rep = r.reduce_scores(28, 0.0, Some(0.45), None, None, &[]).unwrap();
    assert!(d_rep.stop.accepted);
    assert_eq!(d_rep.stop.threshold_source, ThresholdSource::OwnerOverride);
}

#[test]
fn standalone_stop_beyond_175_hops_and_same_hop_precedence() {
    let mut r = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
    // Same-hop wake + Stop from Sleep: Stop cannot piggyback!
    let d_same = r.reduce_scores(10, 0.9, Some(0.95), None, None, &[]).unwrap();
    assert!(d_same.wake.accepted);
    assert!(!d_same.stop.accepted);
    assert_eq!(d_same.stop.rejection, RejectionReason::SameHopPiggyback);
    assert_eq!(d_same.state_after, WakeMachineState::Awake);

    // Expire well past 175 hops (45 seconds = 4500 hops).
    assert_eq!(r.advance_clock(4500), Some(185));
    assert_eq!(r.machine_state(), WakeMachineState::Sleep);

    // Strict reference mode rejects bare Stop in Sleep.
    let d_strict = r.reduce_scores(4510, 0.0, Some(0.95), None, None, &[]).unwrap();
    assert!(!d_strict.stop.accepted);
    assert_eq!(d_strict.stop.rejection, RejectionReason::InactiveState);

    // Standalone Stop mode accepts bare Stop during active long reply without synthetic wake.
    r.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
    let d_long = r.reduce_scores(4520, 0.0, Some(0.95), None, None, &[]).unwrap();
    assert!(d_long.stop.accepted);
    assert_eq!(d_long.state_before, WakeMachineState::Sleep);
    assert_eq!(d_long.state_after, WakeMachineState::Sleep);
}

#[test]
fn playback_suppression_1100ms_strict_boundary_cascade_and_fork_safety() {
    // 1. StrictShow: 1099 ms suppressed, 1100 ms NOT suppressed, 1101 ms NOT suppressed.
    let mut pb = PlaybackTracker::new(
        PlaybackPolicyConfig::show_strict(),
        PlaybackReferenceStatus::Qualified,
    );
    let gen = pb.start_reply();
    let epoch = pb.epoch();
    pb.record_playback_detection(epoch, gen, 5_000);

    let s1099 = pb.evaluate_stop(610, 6_099, 610 * 160, true, false);
    assert!(s1099.veto_full && s1099.veto_speculative);
    assert_eq!(s1099.reason, RejectionReason::PlaybackSuppressed);
    assert_eq!(s1099.playback_age_ms, Some(1099));

    let s1100 = pb.evaluate_stop(610, 6_100, 610 * 160, true, false);
    assert!(!s1100.veto_full && !s1100.veto_speculative);
    assert_eq!(s1100.playback_age_ms, Some(1100));

    let s1101 = pb.evaluate_stop(610, 6_101, 610 * 160, true, false);
    assert!(!s1101.veto_full && !s1101.veto_speculative);

    // Reversed event order (input_ms < last_playback_ms) must NOT wrap or suppress.
    let s_rev = pb.evaluate_stop(400, 4_900, 400 * 160, true, false);
    assert!(!s_rev.veto_full && s_rev.playback_age_ms.is_none());

    // 2. Suppressed wake cascades to following Stop, then clears cleanly.
    let w_sup = pb.evaluate_wake("COMPUTER", 550, 5_500, 550 * 160, true);
    assert!(w_sup.veto_full);
    assert!(pb.suppressed_wake_active());
    // Stop arrives 1500 ms later (outside 1100 ms window) -> still suppressed by cascade!
    let stop_cas = pb.evaluate_stop(700, 7_000, 700 * 160, true, false);
    assert!(stop_cas.veto_full);
    assert_eq!(stop_cas.reason, RejectionReason::SuppressedWakeCascade);
    assert!(!pb.suppressed_wake_active());
    // Next Stop is no longer cascaded.
    let stop_next = pb.evaluate_stop(720, 7_200, 720 * 160, true, false);
    assert!(!stop_next.veto_full);

    // 3. Stale generation / epoch drops old playback detections.
    let gen2 = pb.start_reply();
    pb.record_playback_detection(epoch, gen, 8_000); // stale generation!
    let s_stale = pb.evaluate_stop(810, 8_100, 810 * 160, true, false);
    assert!(!s_stale.veto_full);
    pb.record_playback_detection(epoch, gen2, 8_000);
    pb.advance_epoch(); // mute/route change clears everything
    let s_ep = pb.evaluate_stop(810, 8_100, 810 * 160, true, false);
    assert!(!s_ep.veto_full);

    // 4. ForkSafety: suppresses speculative near-miss ducking, preserves genuine full Stop & alarms.
    let mut safe = PlaybackTracker::new(
        PlaybackPolicyConfig::show_fork_safety(),
        PlaybackReferenceStatus::ApproximateModel,
    );
    let g = safe.start_reply();
    let ep = safe.epoch();
    safe.record_playback_detection(ep, g, 1_000);
    // Low-confidence speculative near-miss during playback -> veto_speculative = true.
    let spec = safe.evaluate_stop(150, 1_500, 150 * 160, false, false);
    assert!(spec.veto_speculative && !spec.veto_full);
    // Genuine full Stop during playback -> NOT veto_full!
    let full = safe.evaluate_stop(150, 1_500, 150 * 160, true, false);
    assert!(!full.veto_full);
    // Active alarm -> NEVER suppressed even speculatively.
    let alarm = safe.evaluate_stop(150, 1_500, 150 * 160, false, true);
    assert!(!alarm.veto_full && !alarm.veto_speculative);

    // 5. Speech mark suppression (input sample-relative) only when supplied.
    let mut sm = PlaybackTracker::new(
        PlaybackPolicyConfig::unconfigured_window(SuppressionMode::StrictShow),
        PlaybackReferenceStatus::Qualified,
    );
    let g_sm = sm.start_reply();
    let ep_sm = sm.epoch();
    sm.record_speech_mark(
        ep_sm,
        SpeechMark {
            word: "STOP".to_string(),
            start_sample: 16_000,
            end_sample: 24_000,
            generation: g_sm,
        },
    );
    assert!(sm.evaluate_stop(120, 1_200, 20_000, true, false).veto_full);
    assert!(!sm.evaluate_stop(200, 2_000, 32_000, true, false).veto_full);
}

#[test]
fn diagnostic_ring_is_bounded_time_limited_and_rejects_stale_sessions() {
    let mut ring = DiagnosticRing::new();
    let mut r = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
    let dec = r.reduce_scores(10, 0.9, Some(0.0), None, None, &[]).unwrap();
    let sup = PlaybackTracker::new(
        PlaybackPolicyConfig::show_fork_safety(),
        PlaybackReferenceStatus::Unavailable,
    )
    .evaluate_stop(10, 100, 1600, false, false);

    // Disabled by default: records nothing.
    assert!(!ring.record(1, 100, &dec, &sup, true, 0));
    assert!(ring.is_empty());

    // Arm for 10 min (600_000 ms).
    let sid = ring.arm(1_000, None);
    assert!(ring.record(sid, 2_000, &dec, &sup, true, 0));
    assert!(ring.tag_latest(sid, 2_500, OwnerTag::SpeakerOnly));
    // Stale session callback rejected.
    assert!(!ring.record(sid - 1, 3_000, &dec, &sup, true, 0));
    assert!(!ring.tag_latest(sid - 1, 3_000, OwnerTag::ISaidStop));

    let mut snap = Vec::new();
    ring.snapshot(&mut snap);
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].owner_tag, OwnerTag::SpeakerOnly);
    assert_eq!(snap[0].reference_status, PlaybackReferenceStatus::Unavailable);

    // Expires at 1_000 + 600_000 = 601_000 ms and wipes all entries.
    assert!(!ring.record(sid, 601_000, &dec, &sup, true, 0));
    assert!(!ring.is_active());
    assert!(ring.is_empty());
}

#[test]
fn irregular_pcm_splits_produce_identical_decisions_and_timelines() {
    use ene_format::{
        ActKind, DType, EneBuilder, IoEntry, OpCode, OpDesc, TensorDesc, TENSOR_FLAG_INPUT,
        TENSOR_FLAG_OUTPUT,
    };
    use ene_kernels::ScalarRefBackend;
    use crate::{EneSession, SpotterEngine, STANDALONE_FRAMES_PER_STEP};

    // Build a minimal valid 6-hop single-model ENE1 with embedded spotter_bundle.
    let meta = format!(
        r#"{{
          "model_id": "synthetic_6hop",
          "inputs": [{{"name": "input_feats", "shape": [1, 6, 64]}}],
          "outputs": [
            {{"name": "output_ww_score", "shape": [1, 3]}},
            {{"name": "output_se", "shape": [1, 2]}}
          ],
          "spotter_bundle": {{
            "schema_version": 1,
            "role": "pryon",
            "bundle_sha256": "{TEST_DIGEST}",
            "keyword_config": "kw.cfg.json",
            "sample_rate": 16000,
            "hop_ms": 10,
            "blockers": [],
            "spotters": {{
              "COMPUTER": {{
                "name": "COMPUTER",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.5}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.8}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "output_ww_score"}},
                    "scorer-index": 1,
                    "keyword-start-end-component": {{"name": "output_se"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }},
              "STOP": {{
                "name": "STOP",
                "classifier": {{"type": "exponential-decay", "decay-rate": 0.5}},
                "spotter": {{
                  "lock-period": 100,
                  "classification-thresholds": {{"accept-threshold": 0.5}},
                  "word-component-array": [{{
                    "scorer-output-component": {{"name": "output_ww_score"}},
                    "scorer-index": 2,
                    "keyword-start-end-component": {{"name": "output_se"}},
                    "keyword-start-scorer-index": 0,
                    "keyword-end-scorer-index": 1
                  }}]
                }}
              }}
            }},
            "state_machine": {{
              "initial": "sleep",
              "sleep": {{"rules": [{{"name": "COMPUTER", "next": "awake"}}]}},
              "awake": {{
                "rules": [
                  {{"name": "COMPUTER", "next": "awake"}},
                  {{"name": "STOP", "next": "sleep"}}
                ],
                "timeout": {{"duration": 175, "next": "sleep"}}
              }}
            }}
          }}
        }}"#
    );

    let mut b = EneBuilder::new();
    b.peak_arena_bytes = 4096;
    b.max_batch_m = STANDALONE_FRAMES_PER_STEP as u16;
    b.metadata_json = Some(meta);
    // Input tensor 0: [1, 384] f32 (1536 bytes at 0)
    b.tensors.push(TensorDesc {
        arena_offset: 0,
        byte_len: 384 * 4,
        dims: [1, 384, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_INPUT,
        reserved: 0,
        id: 0,
        name_hash: 1,
        reserved2: 0,
    });
    // Output tensor 1: output_ww_score [1, 3] f32 (12 bytes at 2048)
    b.tensors.push(TensorDesc {
        arena_offset: 2048,
        byte_len: 12,
        dims: [1, 3, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 1,
        name_hash: 2,
        reserved2: 0,
    });
    // Output tensor 2: output_se [1, 2] f32 (8 bytes at 2112)
    b.tensors.push(TensorDesc {
        arena_offset: 2112,
        byte_len: 8,
        dims: [1, 2, 0, 0],
        dtype: DType::F32 as u8,
        flags: TENSOR_FLAG_OUTPUT,
        reserved: 0,
        id: 2,
        name_hash: 3,
        reserved2: 0,
    });
    for (tid, dir, cols) in [(0, 0, 384), (1, 1, 3), (2, 1, 2)] {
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
    let raw = b.build().unwrap();

    // Synthesize 1.0 s of 16 kHz PCM (16,000 samples).
    let pcm: Vec<i16> = (0..16_000)
        .map(|i| (((i as f32) * 0.05).sin() * 4000.0) as i16)
        .collect();

    let run_with_chunks = |chunks: &[usize]| -> Vec<(u64, u64, f32, f32)> {
        let sess = EneSession::from_bytes(&raw, ScalarRefBackend).unwrap();
        let mut eng = SpotterEngine::from_single_session(sess, "COMPUTER", true).unwrap();
        let mut out = Vec::new();
        let mut pos = 0;
        let mut ci = 0;
        while pos < pcm.len() {
            let n = chunks[ci % chunks.len()].min(pcm.len() - pos);
            ci += 1;
            eng.push_pcm_i16_each(&pcm[pos..pos + n], &[], |d| {
                out.push((d.decision_hop, d.decision_sample, d.wake.score, d.stop.score));
            })
            .unwrap();
            pos += n;
        }
        out
    };

    let r160 = run_with_chunks(&[160]);
    let r320 = run_with_chunks(&[320]);
    let r_irreg = run_with_chunks(&[73, 411, 19, 640, 128, 37]);
    assert!(!r160.is_empty());
    assert_eq!(r160, r320);
    assert_eq!(r160, r_irreg);
}

#[test]
fn synthetic_four_arm_comparison_marker_between_2500ms_and_4000ms() {
    // Models the four comparison arms on a synthetic timeline:
    // - Reply starts at t = 0 ms.
    // - Speaker utters a Stop-like phrase at t = 300 ms (reference peak = 0.85).
    // - Mic sees a weak/speculative Stop candidate (score = 0.30, below full accept 0.573) at t = 3200 ms.
    //   Age of marker = 3200 - 300 = 2900 ms (> 2500 ms, < 4000 ms, > 1100 ms!).
    // - Also test a genuine near-end Stop at t = 3200 ms (score = 0.90 >= 0.573).
    // - Also test a speaker-only Stop-like phrase at t = 2500 ms observed at t = 3200 ms (age = 700 ms < 1100 ms).
    let marker_early_ms: u64 = 300;
    let marker_recent_ms: u64 = 2_500;
    let eval_ms: u64 = 3_200;

    // Arm A (2.5s max-only retention): early marker (2900ms old) fell out of 2500ms ring -> NOT spared.
    let arm_a_spares_early = eval_ms - marker_early_ms <= 2_500;
    assert!(!arm_a_spares_early);

    // Arm B (4.0s max-only retention): early marker (2900ms old) IS still in 4000ms ring -> spared,
    // even though it happened 2.9 seconds earlier (stale distractor risk on genuine weak try).
    let arm_b_spares_early = eval_ms - marker_early_ms <= 4_000;
    assert!(arm_b_spares_early);

    // Arm D (Native ENE Stop alone, no speculative near-miss ducking because notify is absent):
    // weak 0.30 score is below 0.573 and produces NO speculative dip; full 0.90 succeeds.
    let mut r_d = WakeReducer::new(odyssey_bundle(175), "COMPUTER", true, 8).unwrap();
    r_d.set_stop_eligibility(StopEligibilityMode::Standalone { active: true });
    let d_weak = r_d.reduce_scores(320, 0.0, Some(0.30), None, None, &[]).unwrap();
    assert!(!d_weak.stop.accepted && !d_weak.stop.notified);
    let d_full = r_d.reduce_scores(328, 0.0, Some(0.90), None, None, &[]).unwrap();
    assert!(d_full.stop.accepted);

    // Arm E (Native ENE Stop + timed 1,100 ms Show reference):
    // - Recent speaker marker (700 ms old < 1100 ms): ForkSafety suppresses speculative dip, preserves full Stop.
    // - Early distractor (2900 ms old >= 1100 ms): does NOT falsely suppress at 3200 ms.
    let mut pb_e = PlaybackTracker::new(
        PlaybackPolicyConfig::show_fork_safety(),
        PlaybackReferenceStatus::Qualified,
    );
    let gen = pb_e.start_reply();
    let ep = pb_e.epoch();
    pb_e.record_playback_detection(ep, gen, marker_early_ms);
    let e_early = pb_e.evaluate_stop(320, eval_ms, 320 * 160, false, false);
    assert!(!e_early.veto_speculative && !e_early.veto_full);

    pb_e.record_playback_detection(ep, gen, marker_recent_ms);
    let e_recent_spec = pb_e.evaluate_stop(320, eval_ms, 320 * 160, false, false);
    assert!(e_recent_spec.veto_speculative && !e_recent_spec.veto_full);
    let e_recent_full = pb_e.evaluate_stop(320, eval_ms, 320 * 160, true, false);
    assert!(!e_recent_full.veto_full);
}

#[test]
fn external_inventory_parses_all_13_neural_and_blocks_25_legacy() {
    let Ok(path) = std::env::var("ENE_PROFILES_JSON") else {
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read ENE_PROFILES_JSON");
    let rows = JsonValue::parse(&text).expect("parse inventory json");
    let arr = rows.as_array().expect("inventory array");
    assert_eq!(arr.len(), 38, "expected 38 canonical roles in inventory");

    let mut parsed_neural = 0usize;
    let mut blocked_legacy = 0usize;
    for row in arr {
        let blockers = row
            .get("blockers")
            .and_then(JsonValue::as_array)
            .map_or(0, |a| a.len());
        // Synthesize output widths large enough for declared indices to verify full Rust profile parsing.
        let mut widths: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        if let Some(spotters) = row.get("spotters").and_then(JsonValue::as_object) {
            for sp in spotters.values() {
                if let Some(parts) = sp
                    .get("spotter")
                    .and_then(|s| s.get("word-component-array"))
                    .and_then(JsonValue::as_array)
                {
                    for p in parts {
                        if let (Some(name), Some(idx)) = (
                            p.get("scorer-output-component")
                                .and_then(|c| c.get("name"))
                                .and_then(JsonValue::as_str),
                            p.get("scorer-index").and_then(JsonValue::as_usize),
                        ) {
                            let e = widths.entry(name.to_string()).or_insert(0);
                            *e = (*e).max(idx + 1);
                        }
                        if let (Some(name), Some(sidx), Some(eidx)) = (
                            p.get("keyword-start-end-component")
                                .and_then(|c| c.get("name"))
                                .and_then(JsonValue::as_str),
                            p.get("keyword-start-scorer-index")
                                .and_then(JsonValue::as_usize),
                            p.get("keyword-end-scorer-index")
                                .and_then(JsonValue::as_usize),
                        ) {
                            let e = widths.entry(name.to_string()).or_insert(0);
                            *e = (*e).max(sidx.max(eidx) + 1);
                        }
                    }
                }
            }
        }
        let outputs: Vec<(String, usize)> = widths.into_iter().collect();
        match BundleProfile::from_bundle_json(row, &outputs) {
            Ok(prof) => {
                assert_eq!(blockers, 0);
                assert_eq!(prof.sample_rate, 16_000);
                assert_eq!(prof.hop_ms, 10);
                assert_eq!(
                    prof.state_machine
                        .as_ref()
                        .and_then(|sm| sm.awake_timeout_hops),
                    Some(175)
                );
                // Verify every declared wake word resolves and Stop (if present) is recognized.
                for sp in &prof.spotters {
                    if !sp.is_stop {
                        assert_eq!(prof.resolve_wake_id(&sp.name).unwrap(), sp.id);
                    }
                }
                parsed_neural += 1;
            }
            Err(ProfileError::UnsupportedBlocker(_)) => {
                assert!(blockers > 0);
                blocked_legacy += 1;
            }
            Err(other) => panic!("unexpected profile error for {:?}: {other}", row.get("manifest")),
        }
    }
    assert_eq!(parsed_neural, 13, "expected 13 direct neural roles");
    assert_eq!(blocked_legacy, 25, "expected 25 legacy vector-space roles");
}

#[test]
fn moving_average_max_pool_honors_trim_tail_and_max_over_windows() {
    let json = format!(
        r#"{{
          "schema_version": 1,
          "role": "pryon",
          "bundle_sha256": "{TEST_DIGEST}",
          "keyword_config": "kw.cfg.json",
          "sample_rate": 16000,
          "hop_ms": 10,
          "blockers": [],
          "spotters": {{
            "ALEXA": {{
              "name": "ALEXA",
              "classifier": {{"type": "moving-average-max-pool", "window-size": 3, "trim-tail": 8}},
              "spotter": {{
                "lock-period": 100,
                "classification-thresholds": {{"accept-threshold": 0.55}},
                "word-component-array": [{{
                  "scorer-output-component": {{"name": "softmax_output_ww"}},
                  "scorer-index": 1,
                  "word-score-history-size": 90
                }}]
              }}
            }}
          }}
        }}"#
    );
    let val = JsonValue::parse(&json).unwrap();
    let prof = BundleProfile::from_bundle_json(&val, &[("softmax_output_ww".to_string(), 3)]).unwrap();
    let mut r = WakeReducer::new(prof, "ALEXA", false, 6).unwrap();

    // Steps 1..=8: all inside trim_tail=8 -> untrimmed count n=0 -> output must be 0.0 even on 0.99 spike!
    for step in 1..=8u64 {
        let out = [0.0_f32, 0.99, 0.0];
        let d = r.step_outputs(step * 6, &[&out], &[]).unwrap();
        assert_eq!(d.wake.score, 0.0, "step {step} inside trim_tail must not emit");
        assert!(!d.wake.accepted);
    }
    // Step 9: n = 9 - 8 = 1 (first 0.99 emerges past trim_tail) -> score = 0.99 -> accepts!
    let low = [0.0_f32, 0.0, 0.0];
    let d9 = r.step_outputs(9 * 6, &[&low], &[]).unwrap();
    assert!((d9.wake.score - 0.99).abs() < 1e-5, "got {}", d9.wake.score);
    assert!(d9.wake.accepted);

    // Step 12: trailing zeros in recent steps do NOT erase earlier 3-step peak (0.99) because we max-pool!
    let mut last_score = 0.0;
    for step in 10..=12u64 {
        let d = r.step_outputs(step * 6, &[&low], &[]).unwrap();
        last_score = d.wake.score;
    }
    assert!(
        (last_score - 0.99).abs() < 1e-5,
        "max-pool must preserve peak box average over untrimmed history, got {last_score}"
    );
}

#[test]
fn four_hop_cadence_derives_step_hops_and_paired_render_batch_blocks() {
    use crate::synth::{build_synthetic_single_plan, SyntheticSingleSpec};
    use crate::{PairedRenderFilter, SpotterEngine};
    use ene_kernels::ScalarRefBackend;

    let mut spec = SyntheticSingleSpec::default();
    spec.step_hops = 4; // 40 ms cadence (NS65751 OTA int8_streaming)
    let plan = build_synthetic_single_plan(&spec);
    let eng = SpotterEngine::from_single_bytes(&plan, ScalarRefBackend, "COMPUTER", true).unwrap();
    assert_eq!(eng.step_hops(), 4);
    let filter = PairedRenderFilter::new(eng, PlaybackPolicyConfig::show_strict());
    assert_eq!(filter.batch_blocks(), 2); // 40 ms = 2 * 20 ms blocks
}



