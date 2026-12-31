# Echo Neural Engine — Rust

Development release for streaming wake-word inference on Echo devices. The engine supports single-stage and encoder/head Echo ONNX models, native Stop when the detector provides it, playback-reference suppression and optional acoustic event detection (AED). It is independent of the audio capture and DSP stack.

**No models are included.** Supply a compatible original model bundle you are authorized to use from a device you own. Keep its directory layout, `pryon.manifest` and referenced configuration files together, outside this checkout. The old `.ene` files are no longer accepted; use the original sources, not renamed plans. This repository does not distribute firmware, vendor runtimes, weights, recordings or model acquisition tools.

## Why ONNX with a Rust runner?

The Echo Dot 2 Alexa model I was working with already had an `.onnx` extension. **Getting the graph to run and reproducing how the speaker evaluates it are two different problems.** I wanted to keep the trained model from my Echo, understand the decisions it made and run it on Linux without shipping Amazon's executable libraries.

The first version used a separate deployment format, ENE1. It coupled a useful optimization to an unnecessary distribution step. Now [the loader](crates/ene-format/src/lib.rs) reads the original ONNX protobuf in Rust, resolves the supported graph patterns, packs the weights and assigns state and scratch space once. The resulting execution plan lives only in memory. No Python converter, intermediate file or Amazon library is needed.

### We did try ONNX Runtime

In the Echo Refurb OS work, I found that a Dot 2 Alexa graph used `HybridConv`, `HybridGemm` and `HybridLSTM`. The file described the connections, but the implementations of those operators lived in Amazon's NeMoRt runtime inside `libpryon.so`. One export even had `int16` in its filename and **INT8 weights** in the graph.

Running the matching vendor binary was useful as a reference. Building the replacement OS around it would have tied the listener to that binary's CPU architecture, system libraries and calling conventions. Instead, I wrote a converter to express those operations using standard ONNX operators. For example, for `HybridGemm` it reconstructed floating-point weights from the integer weights, zero points and scales, then transposed the matrix for `MatMul`. The streaming runner also had to carry convolution history and recurrent state from one call to the next.

![Two paths from the same Echo graph: convert to standard floating-point operations for ONNX Runtime, or preserve the quantized operations and pack weights at load time in Rust.](docs/execution-paths.png)

That gave us a working **floating-point reference**. It helped check tensor shapes, state wiring and the order of operations. But a floating-point multiplication doesn't reproduce the rounding that happens when a device quantizes each new row of activations.

### Why the arithmetic matters

Take the CPUNK path used by the INT8 hybrid operators we studied. Standard ONNX [DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) includes zero in the range and maps it to unsigned bytes. This CPUNK path uses the observed row minimum and maximum without forcing zero into the range. It normally uses codes **0–127** and keeps the zero point as a signed 32-bit integer. The [scalar implementation](crates/ene-kernels/src/scalar.rs) also handles constant rows, limits the span for long accumulations and rounds ties to even.

Here's a small example using a row of two positive activations, `[1, 2]`:

| Parameter | ONNX | CPUNK INT8 |
|---|---:|---:|
| Range used for scaling | `[0, 2]` | `[1, 2]` |
| Scale | `2/255` | `1/127` |
| Zero point | `0` | `−127` |

The negative zero point isn't a typo. The stored activation codes are `[0, 127]`, but the first code represents **1**, not silence. For weights `[2, 1]` with unit scale, zero weight offset and no bias, the calculation is:

```text
Raw integer dot product    0 × 2 + 127 × 1       = 127
Correct activation offset  127 − (−127) × (2 + 1) = 508
Apply activation scale     508 × (1/127)          = 4
```

That recovers `1 × 2 + 2 × 1`. The weight sum `2 + 1` never changes, so we can store it with the model. The activation scale and zero point depend on the next input, so **we still compute them at runtime**. Other model families use different rules; the runner doesn't apply this example to every model.

We saw the distinction in an early experiment with a **different** model, the Dot's 12-class acoustic event detector. On one synthetic input, the reconstructed floating-point implementation and its ONNX Runtime export differed by at most `1.788e−7`. Switching the reference to that model's dynamic integer arithmetic changed the maximum absolute difference against the same export to `1.068e−2`. That's a numerical comparison, not a wake-word accuracy result or evidence of an ONNX Runtime bug.

### Why pack the weights at load time?

Quantization determines **what the numbers mean**. Packing determines **where the bytes go**. The Dot's Cortex-A53 can process several output channels together with NEON. If the original matrix stores an entire output row at a time, the next row's weights for the same input block are a whole row away.

![Four INT8 rows of 32 weights are rearranged into two 64-byte blocks. Each block stores the same 16 input positions from all four output rows together.](docs/weight-packing.png)

The [packer](crates/ene-format/src/builder.rs) groups four output rows and takes 16 INT8 values from each, or eight INT16 values from each. Either way the block is **64 bytes**, one Cortex-A53 cache line. Incomplete blocks are zero-padded. This changes the layout, not the trained values.

We do that work once when opening the model. The [streaming session](crates/ene-runtime/src/session.rs) feeds the packed blocks directly to [scalar or NEON kernels](crates/ene-kernels/src/lib.rs). It doesn't expand the entire matrix to floats or unpack and repack it on each audio frame. That's a design choice in ENE, not a claim that other runtimes repack weights every frame.

### Where a model ends and a wake word begins

A network can produce a score without telling the host when to act. The Dot's Odyssey setup uses an encoder and a separate multi-word detection head. The first-generation Show 8's standalone Computer model uses a single graph. A [spotter profile](crates/ene-runtime/src/profile.rs) identifies the output for each word, its threshold and the timing rules for accepting it. The host supplies playback context and decides what an accepted wake or Stop event should do.

**This is not a general ONNX runtime.** The importers cover [Odyssey](crates/ene-format/src/odyssey.rs), [standalone and split-head hybrid graphs](crates/ene-format/src/standalone.rs), and the separate [12-class INT8 DNNRT AED](crates/ene-format/src/aed.rs) in its original `.q.mlp` format. Unsupported graphs, TFLite and legacy Kaldi wake graphs are rejected. A standard ONNX runner such as tract could execute other graphs, but its ability to compute a tensor does not establish feature scaling, state updates, label order or thresholds. ENE does not silently substitute another runner or guess those rules.

## From audio to a decision

![Speech and an imported model produce scores. Timing, thresholds and playback checks determine which events reach the host. Optional acoustic events use a separate detector.](docs/architecture.png)

A model score is not a command. With paired playback enabled, the listener can suppress a word heard in the speaker's own output. The host decides whether to start a conversation or interrupt a reply.

## Build and try it without a device

Use current stable Rust on Linux or macOS. The workspace builds the `ene-cli` executable and `libene_cabi.a` static library. The tests and this example use synthetic data by default:

```sh
cargo test --locked --workspace
cargo build --locked --release --workspace
target/release/ene-cli stream --synthetic --synthetic-tone-ms 500 --require-stop --json
```

The synthetic graph exercises the control flow; its scores say nothing about speech recognition accuracy. For a local single-stage graph, or a matching encoder and head, use 16 kHz mono signed 16-bit audio:

```sh
target/release/ene-cli inspect /path/to/int16_streaming.onnx
target/release/ene-cli stream --model /path/to/int16_streaming.onnx --word COMPUTER --input /path/to/audio.wav --json
target/release/ene-cli stream --encoder /path/to/encoder/primed_encoder.int8-streaming.onnx --head /path/to/multi-wakeword-wakeworddecoder/odyssey_msww.streaming.fixed.int8.onnx \
  --word COMPUTER --require-stop --input /path/to/audio.pcm --format pcm16 --json
```

Choose a wake label supported by the profile. `--require-stop` rejects a profile without native Stop rather than treating a wake score as a Stop score.

For MT8163's 32-bit hard-float userspace on Cortex-A53, build just the C library. The Cargo feature selects the kernels; the ARMv7 CPU target enables NEON for the assembler:

```sh
rustup target add armv7-unknown-linux-musleabihf
RUSTFLAGS="-Ctarget-cpu=cortex-a15" cargo build --locked --release -p ene-cabi \
  --target armv7-unknown-linux-musleabihf --features armv7-neon
```

Omit both the CPU flag and `armv7-neon` on ARMv7 hardware without NEON. AArch64 selects its NEON backend automatically. Other hosts can use the scalar implementation.

## Native integration

This workspace replaces the old root package. Link `libene_cabi.a` instead of `libecho_neural_engine.a` and compile against [`crates/ene-cabi/include/echo_ene.h`](crates/ene-cabi/include/echo_ene.h). The header documents the ABI version, result layout, flags and return codes.

- New hosts should use `ene_open_plan` with `EchoEnePlanSpec.struct_size` set to `sizeof(EchoEnePlanSpec)`, explicit source model paths and the selected wake word. Set `require_stop` if Stop is required. Check for a null handle.
- Use one serialized handle per stream. Pass 320 mono samples at 16 kHz per `ene_feed_dual` call. A return of `0` means no model step; `-1` is terminal. When using the paired render filter, call `ene_show_filter` after **every** successful block, including `0`, before acting on the result. Check veto flags as well as acceptance flags.
- Signal discontinuities and mute changes, stop capture for privacy, and call `ene_close` exactly once per opened handle. AED is off by default and requires a separate `.q.mlp` model. Do not rely on it for life-safety alerts.

Directory-based `ene_open` and `ene_open_word` remain available for these layouts:

| Board flag | Files in the supplied directory |
|---|---|
| `false` — Echo Dot 2 (Biscuit) | `encoder/primed_encoder.int8-streaming.onnx`, `multi-wakeword-wakeworddecoder/odyssey_msww.streaming.fixed.int8.onnx` |
| `true` — Echo Show 8, first generation (Crown) | `int16_streaming.onnx` |

Rust consumers can depend on the individual [workspace crates](crates/): `ene-format` for source loading (`read_model` resolves adjacent profiles) and packing, `ene-kernels` for arithmetic, `ene-frontend` for audio features and `ene-runtime` for sessions and streaming policy. `ene-cabi` and `ene-cli` expose these to native hosts and the command line.

## Origins and licensing

This independent implementation grew out of Echo Refurb Research’s clean-room study of streaming behavior, tensor layouts, quantization, recurrent state and output interpretation. Echo Refurb OS provided the early device environment. The source includes numerical conventions, class labels, thresholds and timing defaults for interoperability, not trained model parameters. The Show and Dot use different model layouts. This is not an Amazon product or a claim of equivalence to the vendor runtime.

See [TECHO5](https://github.com/HuskerMinion/techo5), [LibreEcho](https://github.com/aslater3/LibreEcho) and [EchoLocal](https://github.com/ygelfand/echolocal) for platform and comparison work. Related projects: [Show integration](https://github.com/weddle/techo5), [Dot integration](https://github.com/weddle/techo5-dot) and [Echo DSP](https://github.com/weddle/echo-dsp). No model data comes from these credits.

[MIT license](LICENSE) for the source. No license to third-party models or firmware is implied.
