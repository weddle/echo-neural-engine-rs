#ifndef ECHO_ENE_H
#define ECHO_ENE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Packed ABI version: (major << 16) | minor. v1.1 is a strict superset of v1.0. */
#define ECHO_ENE_ABI_VERSION_MAJOR 1u
#define ECHO_ENE_ABI_VERSION_MINOR 1u
#define ECHO_ENE_ABI_VERSION ((ECHO_ENE_ABI_VERSION_MAJOR << 16) | ECHO_ENE_ABI_VERSION_MINOR)

/* Opaque handles: one serialized handle per stream, never shared concurrently without locking. */
typedef struct EchoEne EchoEne;
typedef struct EchoShowReference EchoShowReference;

/* Status/event bits in EchoEneResult.flags. */
#ifndef ECHO_ENE_FLAG_STEP
#define ECHO_ENE_FLAG_STEP            (1u << 0)  /* A model step executed on this block */
#endif
#ifndef ECHO_ENE_FLAG_ERROR
#define ECHO_ENE_FLAG_ERROR           (1u << 1)  /* Terminal error: close handle */
#endif
#ifndef ECHO_ENE_FLAG_WAKE_ACCEPTED
#define ECHO_ENE_FLAG_WAKE_ACCEPTED   (1u << 2)  /* Selected wake word accepted by reducer */
#endif
#ifndef ECHO_ENE_FLAG_WAKE_NOTIFIED
#define ECHO_ENE_FLAG_WAKE_NOTIFIED   (1u << 3)  /* Selected wake word met notify threshold */
#endif
#ifndef ECHO_ENE_FLAG_STOP_CONFIGURED
#define ECHO_ENE_FLAG_STOP_CONFIGURED (1u << 4)  /* Loaded profile includes native Stop */
#endif
#ifndef ECHO_ENE_FLAG_STOP_ACCEPTED
#define ECHO_ENE_FLAG_STOP_ACCEPTED   (1u << 5)  /* Native Stop accepted by reducer */
#endif
#ifndef ECHO_ENE_FLAG_STOP_NOTIFIED
#define ECHO_ENE_FLAG_STOP_NOTIFIED   (1u << 6)  /* Native Stop met notify threshold */
#endif
#ifndef ECHO_ENE_FLAG_AWAKE
#define ECHO_ENE_FLAG_AWAKE           (1u << 7)  /* Reducer state is Awake after this step */
#endif
#ifndef ECHO_ENE_FLAG_EXPIRED
#define ECHO_ENE_FLAG_EXPIRED         (1u << 8)  /* Awake 10 ms deadline fired before evaluation */
#endif
#ifndef ECHO_ENE_FLAG_WAKE_VETO
#define ECHO_ENE_FLAG_WAKE_VETO       (1u << 9)  /* Wake vetoed by playback reference */
#endif
#ifndef ECHO_ENE_FLAG_STOP_VETO
#define ECHO_ENE_FLAG_STOP_VETO       (1u << 10) /* Stop vetoed by playback reference or cascade */
#endif
#ifndef ECHO_ENE_FLAG_RENDER_HIT
#define ECHO_ENE_FLAG_RENDER_HIT      (1u << 11) /* Playback reference detected wake or Stop */
#endif
#ifndef ECHO_ENE_FLAG_MUTED
#define ECHO_ENE_FLAG_MUTED           (1u << 12) /* Session is currently muted */
#endif

/* Context bits for ene_set_context. */
#ifndef ECHO_ENE_CTX_ALARM_ACTIVE
#define ECHO_ENE_CTX_ALARM_ACTIVE     (1u << 0)
#endif
#ifndef ECHO_ENE_CTX_AUDIO_PLAYER
#define ECHO_ENE_CTX_AUDIO_PLAYER     (1u << 1)
#endif
#ifndef ECHO_ENE_CTX_AUDIO_PLAYBACK
#define ECHO_ENE_CTX_AUDIO_PLAYBACK   (1u << 2)
#endif
#ifndef ECHO_ENE_CTX_STANDALONE_STOP
#define ECHO_ENE_CTX_STANDALONE_STOP  (1u << 3) /* Independent Stop eligibility (long reply/alert/media) */
#endif

/* Suppression policy modes for EchoEnePlanSpec.suppression_mode. */
#define ECHO_ENE_SUPPRESS_STRICT_SHOW 0u
#define ECHO_ENE_SUPPRESS_FORK_SAFETY 1u

/* Playback reference status codes (matching PlaybackReferenceStatus). */
#define ECHO_ENE_PBREF_QUALIFIED        0u
#define ECHO_ENE_PBREF_APPROXIMATE      1u
#define ECHO_ENE_PBREF_UNAVAILABLE      2u
#define ECHO_ENE_PBREF_MISSING_MARKS    3u
#define ECHO_ENE_PBREF_SCORING_ERROR    4u
#define ECHO_ENE_PBREF_STALE_GENERATION 5u
#define ECHO_ENE_PBREF_UNQUALIFIED      6u

/* Fixed-layout, caller-owned dual wake + Stop decision block (64 bytes exact). */
#ifndef ECHO_ENE_RESULT_DEFINED
#define ECHO_ENE_RESULT_DEFINED
typedef struct EchoEneResult {
    uint32_t flags;
    uint32_t wake_spotter_id;
    uint32_t stop_spotter_id;
    uint8_t  wake_rejection;
    uint8_t  stop_rejection;
    uint8_t  reserved[2];
    uint64_t decision_hop;
    uint64_t decision_sample;
    float    wake_raw_score;
    float    wake_score;
    float    wake_threshold;
    int32_t  wake_lag_samples;
    float    stop_raw_score;
    float    stop_score;
    float    stop_threshold;
    int32_t  stop_lag_samples;
} EchoEneResult;
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(EchoEneResult) == 64, "EchoEneResult must remain 64 bytes");
#endif

/* Data-driven v1.1 plan specification (zero board names).
 * Set struct_size = sizeof(EchoEnePlanSpec). Unused path pointers may be NULL. */
typedef struct {
    uint32_t    struct_size;
    uint32_t    reserved0;
    const char *primary_model_path;   /* Required single-stage or two-stage encoder ONNX */
    const char *head_model_path;      /* Two-stage head ONNX (NULL for single-stage) */
    const char *playback_model_path;  /* Optional playback-ref single/encoder ONNX */
    const char *playback_head_path;   /* Optional playback-ref head ONNX */
    const char *aed_model_path;       /* Optional 12-class AED .mlp (remains OFF until enabled) */
    const char *wake_word;            /* Wake label (e.g. "computer", "alexa", "hey_disney") */
    uint8_t     require_stop;         /* Non-zero: fail closed unless Stop is configured */
    uint8_t     aed_enabled;          /* Default 0 (OFF) */
    uint8_t     suppression_mode;     /* ECHO_ENE_SUPPRESS_* */
    uint8_t     playback_ref_status;  /* ECHO_ENE_PBREF_* */
    uint32_t    aed_batch_size;       /* 0 defaults to 6 */
    uint64_t    playback_window_ms;   /* 0 disables time-window suppression */
} EchoEnePlanSpec;

/* Fixed-layout, caller-owned 12-class AED batch summary. */
typedef struct {
    uint64_t frame_index;
    uint32_t detected_mask;
    uint32_t near_miss_mask;
    int16_t  max_energy_level;
    uint8_t  interval_reset;
    uint8_t  reserved;
    float    probs[12];
    float    max_probs[12];
} EchoEneAedResult;

/* --- ABI version & startup plan capability validation --- */

uint32_t ene_abi_version(void);

/* Returns the static NUL-terminated active ENE kernel backend name
 * ("armv7-neon-a53", "aarch64-neon", or "scalar-ref"). */
const char *ene_backend_name(void);

/* Imports an ONNX or AED .mlp model and checks optional native Stop capability.
 * Returns 0 on success, non-zero on failure. If diag_buf is non-NULL and diag_buf_len > 0,
 * writes a NUL-terminated UTF-8 diagnostic summary. */
int32_t ene_validate_plan_file(const char *path, bool require_stop, char *diag_buf, size_t diag_buf_len);

/* --- v1.0 Native Host Compatibility Entry Points --- */

/* UTF-8 model directory with original pryon.manifest and configuration files.
 * false = two-stage Odyssey, true = single-stage 6-hop.
 * Prefer ene_open_plan() for new data-driven hosts. Returns NULL on failure. */
EchoEne *ene_open(const char *directory, bool crown);

/* Open with explicit wake word label (e.g. "computer", "alexa", "hey_disney").
 * When require_stop is true, fails closed unless the loaded profile declares
 * a validated native Stop spotter. */
EchoEne *ene_open_word(const char *directory, bool crown, const char *word, bool require_stop);

/* Data-driven v1.1 opener accepting explicit ONNX and AED .mlp paths and policy config.
 * Keep the original manifest and its referenced configuration files alongside the models. */
EchoEne *ene_open_plan(const EchoEnePlanSpec *spec);

/* Update runtime client and service context flags (alarm, media, standalone Stop). */
void ene_set_context(EchoEne *handle, uint32_t context_flags);

/* Reset frontend, recurrent state, classifiers, lockouts, and wake/Stop reducer. */
void ene_reset(EchoEne *handle);

/* Returns true iff the loaded profile supports native Stop. */
bool ene_stop_configured(const EchoEne *handle);

/* Exactly 320 mono signed samples at 16 kHz. Writes dual wake + Stop evidence to *out.
 * Returns 1 if a model step ran, 0 if more audio is needed, -1 on terminal error. */
int32_t ene_feed_dual(EchoEne *handle, const int16_t samples[320], EchoEneResult *out);

/* Legacy single-score helper: [0,1] wake score, -1 if no decision yet, -2 on failure. */
float ene_feed(EchoEne *handle, const int16_t samples[320], int32_t *lag);

/* Close each successfully opened handle exactly once. */
void ene_close(EchoEne *handle);

/* --- Paired-Render Reference Filter --- */

/* Feed the independent playback reference after every successful ene_feed_dual (including 0),
 * with the same capture's 16 kHz sample position. Null render = silence. Reset on discontinuity;
 * disable for privacy or alarms. Adds veto/evidence bits without modifying raw scores or
 * classifier acceptance. Returns render detection age in ms, -1 if absent, -2 on error. */
EchoShowReference *ene_show_open(const char *directory, bool crown, const char *word);
EchoShowReference *ene_show_open_plan(const EchoEnePlanSpec *spec);
void ene_show_close(EchoShowReference *reference);

/* Optional local timing override on an open EchoShowReference (independent local
 * engineering control, NOT Amazon WWM behavior; ene_show_open defaults remain
 * window=1100, min_delta=0, retrospective_hold=0).
 *   window_ms:             exclusion window in ms (0 disables time-based suppression)
 *   min_delta_ms:          signed lower bound in [-500, 0] (0 = strict causal)
 *   retrospective_hold_ms: bounded Stop deferral in [0, 300] (0 = immediate dispatch)
 * Returns 0 on success, -1 on null pointer, -2 on invalid bounds. */
int32_t ene_show_set_timing(
    EchoShowReference *reference,
    uint32_t window_ms,
    int32_t min_delta_ms,
    uint32_t retrospective_hold_ms);

int32_t ene_show_filter(
    EchoShowReference *reference,
    const EchoEne *mic,
    const int16_t render[320],
    uint64_t position,
    bool reset,
    bool disabled,
    float wake_cutoff,
    EchoEneResult *out);

/* --- v1.1 Streaming Controls: Mute, Discontinuity, Playback-Ref, Optional AED --- */

void ene_set_muted(EchoEne *handle, bool muted);
void ene_notify_discontinuity(EchoEne *handle);
uint64_t ene_start_reply(EchoEne *handle);
void ene_end_reply(EchoEne *handle);

/* Feeds aligned post-processing 16 kHz mono speaker-reference PCM into the session's
 * independent playback-reference engine. Returns number of hits (>= 0), or -1 on error. */
int32_t ene_feed_playback_ref(
    EchoEne *handle,
    const int16_t *samples,
    size_t len,
    uint64_t timestamp_ms);

/* Enables/disables optional AED (off by default). Returns true iff AED is attached & enabled. */
bool ene_set_aed_enabled(EchoEne *handle, bool enabled);

/* Sets per-class AED opt-in bitmask (bit i => class i). Returns 0 on success, -1 if AED unattached. */
int32_t ene_set_aed_class_mask(EchoEne *handle, uint32_t mask);

/* Explicitly enables or disables native Stop evaluation. Returns 0 on success, -1 if Stop absent. */
int32_t ene_set_stop_enabled(EchoEne *handle, bool enabled);

/* Sets a runtime threshold override for a named spotter (e.g. "COMPUTER" or "STOP").
 * Pass NAN for notify_or_nan to keep the base notify threshold. Returns 0 on success, -1 on error. */
int32_t ene_set_threshold_override(
    EchoEne *handle,
    const char *spotter_label,
    float accept,
    float notify_or_nan);

/* Clears all runtime per-spotter threshold overrides. */
void ene_clear_threshold_overrides(EchoEne *handle);

/* Returns true iff BOTH an independent playback-reference decoder is attached AND a non-zero
 * suppression window is configured. Never returns true from policy config alone. */
bool ene_is_render_veto_active(const EchoEne *handle);

/* Feeds un-enhanced 16 kHz mono ambient PCM into optional AED.
 * Returns 1 if an AED batch completed (and wrote *out), 0 if buffering/disabled/muted, -1 on error. */
int32_t ene_feed_ambient(
    EchoEne *handle,
    const int16_t *samples,
    size_t len,
    EchoEneAedResult *out);

#ifdef __cplusplus
}
#endif

#endif /* ECHO_ENE_H */
