# Echo Neural Engine — Rust

Development release for streaming wake-word inference on Echo devices. The engine supports single-stage and encoder/head ENE1 plans, native Stop when the plan provides it, playback-reference suppression and optional acoustic event detection (AED). It is independent of the audio capture and DSP stack.

**No models are included.** For real inference, supply trusted, compatible `.ene` plans made from models you are authorized to use on devices you own. Keep plans and recordings outside this checkout. The runtime does not load raw ONNX, TFLite or legacy Kaldi wake graphs. This repository does not distribute firmware, vendor runtimes, weights, recordings or model acquisition tools.

## Why ENE1?

I wanted to reuse the **trained models** on Echos I own without having to run Amazon's **inference software**. ENE is the independent Rust implementation. ENE1 is the versioned execution plan it reads, not a new model architecture or a training format.

**Why not run Amazon's binaries?** On the original firmware, the matching vendor library is a useful reference for how a model behaves. On a replacement Linux system, that approach also means matching the library's CPU architecture, system dependencies and calling conventions. It leaves the host dependent on a closed implementation that may differ between generations. With ENE, the same source runs on a development machine and on the speaker, and the host can inspect scores, reset stream state and see why a detection was suppressed.

**Why not ONNX or TFLite?** They're good choices when a model is already available in a supported form. ONNX describes a computation graph; ONNX Runtime executes it. Neither automatically tells a host how to interpret an unfamiliar Echo model. For example, which state carries over to the next audio frame? Which output means “Stop,” and how many scores must cross which threshold before it counts? You can implement those rules alongside a general-purpose runtime. ENE1 lets us package them with the model they belong to.

**What goes in the plan?** The [format](crates/ene-format/src/lib.rs) records operations, tensor layouts, persistent state and packed weights. A [spotter profile](crates/ene-runtime/src/profile.rs) can map outputs to words, thresholds and timing rules. The runtime checks compatibility at load time and uses scalar or ARM NEON kernels to execute the plan. The host still owns microphone routing, playback context and what to do with an accepted event.

The tradeoff is narrower compatibility. Each model family needs a supported conversion path and validation against real inputs. Renaming a file doesn't convert it, and this release doesn't ship a general-purpose converter. An ENE1 plan contains model data; conversion doesn't grant redistribution rights.

## From audio to a decision

![Speech and an ENE1 plan produce scores. Timing, thresholds and playback checks determine which events reach the host. Optional acoustic events use a separate detector.](docs/architecture.png)

A model score is not a command. With paired playback enabled, the listener can suppress a word heard in the speaker's own output. The host decides whether to start a conversation or interrupt a reply.

## Build and try it without a device

Use current stable Rust on Linux or macOS. The workspace builds the `ene-cli` executable and `libene_cabi.a` static library. The tests and this example use synthetic data by default:

```sh
cargo test --locked --workspace
cargo build --locked --release --workspace
target/release/ene-cli stream --synthetic --synthetic-tone-ms 500 --require-stop --json
```

The synthetic plan exercises the control flow; its scores say nothing about speech recognition accuracy. For a local single-stage plan, or a matching encoder and head, use 16 kHz mono signed 16-bit audio:

```sh
target/release/ene-cli inspect /path/to/model.ene
target/release/ene-cli stream --model /path/to/model.ene --word COMPUTER --input /path/to/audio.wav --json
target/release/ene-cli stream --encoder /path/to/encoder.ene --head /path/to/head.ene \
  --word COMPUTER --require-stop --input /path/to/audio.pcm --format pcm16 --json
```

Choose a wake label supported by the plan. `--require-stop` rejects a profile without native Stop rather than treating a wake score as a Stop score.

For MT8163's 32-bit hard-float userspace on Cortex-A53, build just the C library. The Cargo feature selects the kernels; the ARMv7 CPU target enables NEON for the assembler:

```sh
rustup target add armv7-unknown-linux-musleabihf
RUSTFLAGS="-Ctarget-cpu=cortex-a15" cargo build --locked --release -p ene-cabi \
  --target armv7-unknown-linux-musleabihf --features armv7-neon
```

Omit both the CPU flag and `armv7-neon` on ARMv7 hardware without NEON. AArch64 selects its NEON backend automatically. Other hosts can use the scalar implementation.

## Native integration

This workspace replaces the old root package. Link `libene_cabi.a` instead of `libecho_neural_engine.a` and compile against [`crates/ene-cabi/include/echo_ene.h`](crates/ene-cabi/include/echo_ene.h). The header documents the ABI version, result layout, flags and return codes.

- New hosts should use `ene_open_plan` with `EchoEnePlanSpec.struct_size` set to `sizeof(EchoEnePlanSpec)`, explicit plan paths and the selected wake word. Set `require_stop` if Stop is required. Check for a null handle.
- Use one serialized handle per stream. Pass 320 mono samples at 16 kHz per `ene_feed_dual` call. A return of `0` means no model step; `-1` is terminal. When using the paired render filter, call `ene_show_filter` after **every** successful block, including `0`, before acting on the result. Check veto flags as well as acceptance flags.
- Signal discontinuities and mute changes, stop capture for privacy, and call `ene_close` exactly once per opened handle. AED is off by default and requires a separate plan. Do not rely on it for life-safety alerts.

Directory-based `ene_open` and `ene_open_word` remain available for these layouts:

| Board flag | Files in the supplied directory |
|---|---|
| `false` — Echo Dot 2 (Biscuit) | `odyssey_encoder.ene`, `odyssey_msww.ene` |
| `true` — Echo Show 8, first generation (Crown) | `crown_computer.ene` |

Rust consumers can depend on the individual [workspace crates](crates/): `ene-format` for ENE1 parsing and packing, `ene-kernels` for arithmetic, `ene-frontend` for audio features and `ene-runtime` for sessions and streaming policy. `ene-cabi` and `ene-cli` expose these to native hosts and the command line.

## Origins and licensing

This independent implementation grew out of Echo Refurb Research’s clean-room study of streaming behavior, tensor layouts, quantization, recurrent state and output interpretation. Echo Refurb OS provided the early device environment. The source includes numerical conventions, class labels, thresholds and timing defaults for interoperability, not trained model parameters. The Show and Dot use different plan layouts. This is not an Amazon product or a claim of equivalence to the vendor runtime.

See [TECHO5](https://github.com/HuskerMinion/techo5), [LibreEcho](https://github.com/aslater3/LibreEcho) and [EchoLocal](https://github.com/ygelfand/echolocal) for platform and comparison work. Related projects: [Show integration](https://github.com/weddle/techo5), [Dot integration](https://github.com/weddle/techo5-dot) and [Echo DSP](https://github.com/weddle/echo-dsp). No model data comes from these credits.

[MIT license](LICENSE) for the source. No license to third-party models or firmware is implied.
