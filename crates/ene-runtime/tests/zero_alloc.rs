//! Proves zero heap allocations in the streaming audio hot loops of `UniversalStreamSession`
//! (microphone wake+Stop, independent playback-reference, optional AED ambient tap) and
//! `PairedRenderFilter`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ene_kernels::ScalarRefBackend;
use ene_runtime::{
    build_synthetic_aed_plan, build_synthetic_odyssey_plans,
    build_synthetic_odyssey_single_word_head, build_synthetic_single_plan, AedCmnSilenceGuard,
    AedEmissionMode, PairedRenderFilter, PlaybackPolicyConfig, SpotterEngine, StreamRole,
    SyntheticSingleSpec, UniversalStreamConfig, UniversalStreamSession, AED_NUM_CLASSES,
};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn streaming_audio_hot_loops_perform_zero_heap_allocations() {
    let mut mic_spec = SyntheticSingleSpec::default();
    mic_spec.class_logits = [-5.0, 5.0, -5.0];
    let mic_plan = build_synthetic_single_plan(&mic_spec);

    let mut pb_spec = SyntheticSingleSpec::default();
    pb_spec.role = StreamRole::Playback;
    pb_spec.class_logits = [-5.0, -5.0, 5.0];
    let pb_plan = build_synthetic_single_plan(&pb_spec);

    let mut aed_logits = [-6.0_f32; AED_NUM_CLASSES];
    aed_logits[2] = 6.0;
    let aed_plan = build_synthetic_aed_plan(&aed_logits);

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
    sess.attach_aed_bytes(&aed_plan, ScalarRefBackend, 6)
        .unwrap();
    sess.set_aed_all_class_cooldowns_ms(500).unwrap();
    sess.set_aed_emission_mode(AedEmissionMode::IntervalEnd)
        .unwrap();
    sess.set_aed_cmn_silence_guard(Some(AedCmnSilenceGuard::digital_silence_default()))
        .unwrap();
    assert!(sess.set_aed_enabled(true));
    let _ = sess.start_reply();

    let pb_dec =
        SpotterEngine::from_single_bytes(&pb_plan, ScalarRefBackend, "COMPUTER", true).unwrap();
    let mut prf_policy = PlaybackPolicyConfig::show_strict();
    prf_policy.min_playback_delta_ms = -120;
    prf_policy.retrospective_hold_ms = 100;
    let mut render_filter = PairedRenderFilter::new(pb_dec, prf_policy);

    let (od_enc, _) = build_synthetic_odyssey_plans(StreamRole::Input, &[-6.0_f32; 15]);
    let od_head_a =
        build_synthetic_odyssey_single_word_head("ALEXA", StreamRole::Input, &[-5.0, 5.0, -5.0]);
    let od_head_b =
        build_synthetic_odyssey_single_word_head("ECHO", StreamRole::Input, &[-5.0, 5.0, -5.0]);
    let mut shared_sess = UniversalStreamSession::from_odyssey_multi_head_bytes(
        &od_enc,
        &[&od_head_a, &od_head_b],
        ScalarRefBackend,
        "ALEXA",
        true,
        UniversalStreamConfig::default(),
    )
    .unwrap();

    // The reference has no ECHO classifier: switching must reset it without
    // constructing a heap-allocated unknown-label error.
    shared_sess.attach_playback_single_bytes(&pb_plan, ScalarRefBackend, "COMPUTER").unwrap();

    let block: [i16; 320] =
        core::array::from_fn(|i| (((i as f32) * 0.08).sin() * 3500.0) as i16);

    // Warm up one block outside counting window (no allocations expected anyway).
    sess.feed_mic_pcm_each(&block, 0, |_| {}, |_| {}).unwrap();

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);

    let mut mic_steps = 0usize;
    let mut aed_batches = 0usize;
    let mut event_count = 0usize;
    for blk in 1..=24u64 {
        let now_ms = blk * 20;
        if blk == 13 {
            shared_sess.select_wake_word("ECHO").unwrap();
        }
        shared_sess
            .feed_mic_pcm_each(&block, now_ms, |_| {}, |_| {})
            .unwrap();
        let _ = sess
            .feed_playback_ref(&block, now_ms, |_| event_count += 1)
            .unwrap();
        sess.feed_mic_pcm_each(
            &block,
            now_ms,
            |_| mic_steps += 1,
            |_| event_count += 1,
        )
        .unwrap();
        sess.feed_ambient_pcm_each(
            &block,
            now_ms,
            |_| aed_batches += 1,
            |_| event_count += 1,
        )
        .unwrap();
        let _ = render_filter
            .step_gated_with_stop_meta(
                Some(&block),
                blk * 320,
                blk,
                false,
                false,
                false,
                true,
                false,
                blk == 2 || blk == 14,
                blk * 2,
                blk * 320,
                None,
            )
            .unwrap();
    }

    COUNTING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_CALLS.load(Ordering::SeqCst);
    assert!(mic_steps > 0 && aed_batches > 0 && event_count > 0);
    let h0 = shared_sess.head_step_count(0).unwrap();
    let h1 = shared_sess.head_step_count(1).unwrap();
    assert!(h0 > 0 && h1 > 0 && h0 + h1 == shared_sess.encoder_step_count());
    assert_eq!(
        allocs, 0,
        "streaming audio hot loops performed {allocs} heap allocations (must be 0)"
    );
}
