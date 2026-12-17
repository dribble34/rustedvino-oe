# RustedVINO 0.9.2: code review and performance pass

Reviewed commit `f29ffeb` (tag 0.9.2) of `Jermalk/rustedvino-oe`, 2026-12-14.
Part 1 is the review. Part 2 is the performance work that followed it.

---

# Part 1: Code review

## Summary

RustedVINO 0.9.2 is solid. 2,268 of 2,269 unit tests and every integration test pass without a GPU, and none of the defects found is a crash or a security hole. The most user-visible problem is that streamed chat requests carrying `tools` are not streamed at all (B2). The cheapest fix with the widest effect is adding CI, which the repo lacks.

RustedVINO is an OpenAI-compatible inference server for Intel GPUs, NPUs and CPUs. It is about 83,000 lines of Rust (axum, tokio) over a 3,400-line C++ bridge to OpenVINO GenAI. Each engine kind (continuous-batching LLM, vision, NPU, embeddings, rerank, speech-to-text, text-to-speech, image) runs on its own thread, behind a `ModelManager` that handles memory accounting, LRU eviction and admission.

Top findings, by impact:

1. **B2: streaming plus `tools` is fully buffered.** No headers or keep-alives until generation ends, so agent clients see no streaming and proxies with a 60 s read timeout answer 504. Fix: I1.
2. **No CI.** A test that fails on every clean checkout (B1) shipped in the release. A PyPI-only workflow runs the full suite on a stock runner.
3. **Realtime VAD depends on client chunking (B3, B4).** An odd-length message misaligns all later audio, and small messages lose the first word, a known issue. Fix: I4, prototyped and chunk-size independent.
4. **GPU reranking runs 12x slower than in 0.9.0.** The crash it avoids is in upstream's broadcast tokenizer call, not in inference, so batched inference with per-pair tokenization should recover most of the speed. Fix: I3, needs hardware to validate.
5. **An open server on loopback has no `Host` check,** and with the default CORS any website can use it. Fix: I2 and a stricter keyless CORS default.

## How it was checked

The review covers commit `f29ffeb`, built and tested in a Linux container with no Intel GPU and no models. Everything that needs real hardware or model weights was reviewed by reading the code only.

**Build without a GPU.** The stock build fails offline because `ort-sys` downloads ONNX Runtime from `cdn.pyke.io`. It builds from PyPI alone:

```bash
python -m venv .venv
.venv/bin/pip install openvino openvino-genai openvino-tokenizers onnxruntime
SP=.venv/lib/python3.*/site-packages
mkdir ortlib && for n in libonnxruntime.so libonnxruntime.so.1; do
  ln -s $SP/onnxruntime/capi/libonnxruntime.so.1.* ortlib/$n; done
export PATH=$PWD/.venv/bin:$PATH ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/ortlib ORT_PREFER_DYNAMIC_LINK=1
export LD_LIBRARY_PATH=$PWD/ortlib:$SP/openvino/libs:$SP/openvino_genai:$SP/openvino_tokenizers/lib
cargo test --no-fail-fast --tests
```

PyPI served OpenVINO 2026.5.1; the vendored GenAI headers are 2026.4.1. The bridge compiled against the newer runtime without changes.

**Test baseline.**

| Target | Passed | Failed | Ignored |
| --- | --- | --- | --- |
| Library unit tests | 2268 | 1 | 12 |
| `tests/api.rs` (mock engines) | 125 | 0 | 0 |
| `tests/supervisor.rs` | 25 | 0 | 0 |
| Other integration tests (15 files) | 39 | 0 | 4 |

Clippy on Rust 1.97 adds 32 warnings, all `Duration` unit style. None of the project's deny lints fire.

**Not tested.** Real inference on any device, the C++ bridge at runtime, GPU poisoning and recovery, NPU paths, and anything needing model files.

## Bugs found

| ID | Where | Severity | Confirmed by |
| --- | --- | --- | --- |
| B1 | `src/model_manager/config.rs:3799` | Low (tests) | Failing test |
| B2 | `src/handlers/chat.rs:3638` | Medium (UX, proxies) | Code reading |
| B3 | `src/handlers/realtime.rs:648` | Medium (realtime clients) | Code reading |
| B4 | `src/handlers/realtime.rs:529` | Medium (known issue, likely cause) | Code reading |
| B5 | `ov_bridge/ov_bridge.cpp:948`, `:1430` | Low | Code reading |

### B1. A unit test fails on every clean checkout

`every_shipped_config_validates` requires at least 7 `scripts/*.config.json` files. The public repo ships one, `dist.example.config.json`, so `cargo test` fails with "expected the shipped configs, found 1". The other six are presumably the author's private machine configs. Require the example by name instead of counting:

```rust
assert!(
    checked.iter().any(|n| n == "dist.example.config.json"),
    "dist.example.config.json missing; found {checked:?}"
);
```

### B2. A streaming chat request with `tools` is not streamed

When `tools` are active, the handler awaits `collect_tool_completion_guarded`, which drains the whole generation before it returns a `Response`. A `stream: true` request therefore gets no HTTP headers, no SSE frames and no keep-alives until generation ends, then everything in one chunk. Agent clients (Open WebUI, Cline, Continue) send `tools` on almost every request, so for them streaming is effectively off. A thinking model that reasons for 60 s shows a blank screen for 60 s, and nginx's default `proxy_read_timeout` of 60 s answers 504. INTERFACE.md does not mention this. Fix: I1.

### B3. Realtime audio loses sample alignment after an odd-length message

`bytes_to_i16` drops a trailing odd byte from each WebSocket binary message and keeps no carry. One odd-length message shifts every later sample by a byte, turning the rest of the session into loud noise; the energy VAD then reads constant speech. Browser `Int16Array` buffers are always even, but a client that forwards a byte stream can produce odd chunks. Carry the stray byte into the next message (compiled and tested standalone):

```rust
struct PcmReassembler { carry: Option<u8> }

impl PcmReassembler {
    fn push(&mut self, bytes: &[u8]) -> Vec<i16> {
        let mut buf = Vec::with_capacity(bytes.len() + 1);
        buf.extend(self.carry.take());
        buf.extend_from_slice(bytes);
        let (pairs, rest) = buf.as_chunks::<2>();
        self.carry = rest.first().copied();
        pairs.iter().map(|b| i16::from_le_bytes(*b)).collect()
    }
}
```

### B4. The VAD's decisions depend on the client's message size

`EnergyVad::push_bytes` computes one RMS value over each whole message and makes one speech/silence decision per message:

- **Small messages lose the first word.** In the `Onset` state a single message below the threshold discards all onset audio. With 10 ms messages, one quiet frame at a word's soft start resets onset. This is a likely cause of the known issue "realtime can lose the first word when a client sends very small audio messages".
- **No pre-roll.** Audio before onset is never kept, so soft leading consonants (f, s, h) are cut even when onset succeeds.
- **Large messages blur.** A 1 s message with 200 ms of speech averages below the threshold and is treated as silence.

Fix: I4.

### B5. Two bridge functions can let a C++ exception escape into Rust

`ov_cb_set_drop_ids` (inserts into a set) and `ov_get_openvino_version` (builds a `std::string`) have no `try`/`catch`. A `std::bad_alloc` there unwinds through an `extern "C"` boundary, which aborts the process. Every other exported function catches; wrap these two the same way.

## Improvements

I1 and I4 were prototyped as standalone Rust and pass their tests. I3 compiles against the vendored 2026.4.1 headers but was not run. The rest are sketches.

| ID | Change | Fixes | Effort | Needs Intel hardware |
| --- | --- | --- | --- | --- |
| I1 | Stream text live when `tools` are active | B2 | Medium | No |
| I2 | `Host` allowlist on an open loopback server | DNS rebinding | Small | No |
| I3 | Batched reranking without the crashing tokenizer call | 12x GPU rerank slowdown (known issue) | Medium | Yes, to validate |
| I4 | Frame-based VAD with pre-roll | B3, B4, "lost first word" (known issue) | Medium | No |
| I5 | One stop-string path for streamed and buffered replies | "stop split by a reasoning block" (known issue) | Medium | No |
| I6 | Reject unknown fields on `/v1/admin/models/add` | Silent typos (known issue) | Small | No |
| I7 | Reject NUL bytes in chat and completions prompts | Mid-stream error instead of a 400 | Small | No |

### I1. Stream text live when `tools` are active

Two steps fix B2. First, return the SSE response at once and send keep-alives while generating, as the on-demand load wait already does (`handlers/on_demand.rs`); that alone ends the proxy timeouts. Second, stream answer text and `reasoning_content` live until a tool-call marker may begin, then capture the rest for the existing buffered parser. Text before a call is real content in OpenAI's format, so emitting it early is correct.

```rust
/// Streams answer text live until a tool-call marker may begin; from there it
/// captures the rest for parse_tool_calls. Reasoning is never gated.
pub struct ToolCallGate {
    markers: &'static [&'static str], // per dialect: "<tool_call>", "[TOOL_CALLS]", "<function="
    json_leading: bool,               // Llama3 style: a reply starting with `{` is a call
    held: String,
    seen_text: bool,
    capturing: bool,
}

impl ToolCallGate {
    pub fn push(&mut self, chunk: &str) -> GateOut {
        self.held.push_str(chunk);
        if self.capturing { return GateOut::Captured; }
        if !self.seen_text {
            let t = self.held.trim_start();
            if t.is_empty() { return GateOut::Emit(String::new()); }
            self.seen_text = true;
            if self.json_leading && t.starts_with('{') {
                self.capturing = true;
                return GateOut::Captured;
            }
        }
        if let Some(at) = self.markers.iter().filter_map(|m| self.held.find(m)).min() {
            let before: String = self.held.drain(..at).collect();
            self.capturing = true;
            return GateOut::Emit(before);
        }
        // hold back the longest suffix that could still grow into a marker
        let keep = self.markers.iter().map(|m| overlap(&self.held, m)).max().unwrap_or(0);
        let cut = self.held.len() - keep;
        GateOut::Emit(self.held.drain(..cut).collect())
    }
}
```

The prototype streams `"Let me check that. "` live from chunks `"Let me "`, `"check that. <tool"`, `"_call>{…}"`, then hands `<tool_call>{…}</tool_call>` to the parser, and passes `1 < 2 <b>ok</b>` through untouched. The markers per dialect already exist where the template detection picks a dialect. Incremental `delta.tool_calls` argument fragments can come later; clients accept one complete call delta.

### I2. Validate `Host` on an open loopback server

With no keys, the server trusts any request that reaches the port, and no code reads `Host`. A DNS-rebinding page (its own domain resolved to 127.0.0.1) then makes same-origin requests. Same-origin GETs carry no `Origin`, so the existing browser guard on admin routes never fires. When `api_keys` is empty and the bind is loopback, accept only `localhost`, `127.0.0.1`, `[::1]` and configured extras:

```rust
async fn require_known_host(State(g): State<HostGuard>, req: Request, next: Next) -> Response {
    let Some(allowed) = &g.allowed else { return next.run(req).await };
    let host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    let name = strip_port(host); // "[::1]:11437" -> "[::1]", "localhost:11437" -> "localhost"
    if allowed.iter().any(|a| a.eq_ignore_ascii_case(name)) {
        next.run(req).await
    } else {
        openai_error(StatusCode::FORBIDDEN, "Host not allowed for a server with no keys configured.",
                     "invalid_request_error", Some("host_not_allowed"))
    }
}
```

The default `cors_allowed_origins: ["*"]` is the larger exposure. With no keys, any website a user visits can call chat completions on `localhost:11437` and read the reply. Defaulting to no cross-origin access when no keys are set, with `["*"]` as an explicit opt-in, closes it.

### I3. Batched reranking without the crashing tokenizer call

Since 0.9.1, `ov_rerank_documents` scores one document per `rerank()` call to avoid a heap corruption, about 12x slower on an Arc Pro B60 (0.24 s instead of 0.02 s for 20 documents). Upstream's `TextRerankPipeline` (2026.4.1.0) tokenizes all pairs with one broadcast call, `encode({query}, texts)`, which matches the reported crash shape: a query longer than the documents, three or more documents. Inference itself is not implicated.

The fix keeps upstream's pipeline but tokenizes one pair per `encode()` (the shape that passed a 600-call soak) and batches only the inference:

```cpp
Row encode_one(const std::string& q, const std::string& d, size_t i) {
    // ONE pair per encode(): the 1x1 shape that never corrupted the heap
    auto enc = m_tok.supports_paired_input()
        ? m_tok.encode(std::vector<std::string>{q}, std::vector<std::string>{d}, m_params)
        : m_tok.encode(q + d, m_params);   // upstream's fallback for qwen3: concat
    return Row{i, to_vec(enc.input_ids), to_vec(enc.attention_mask), /* token_type_ids */};
}
```

Three details decide correctness:

- **Padding side.** Qwen3 rerankers score the last position, so rows are left-padded; BERT and XLM-R cross-encoders are right-padded.
- **Tokenizer setup.** Build the tokenizer as upstream does, `Tokenizer(dir, add_second_input(!is_qwen3))` with `truncation = true`. The bridge's existing tokenizer lacks `add_second_input`.
- **Scoring graph.** Copy upstream's `apply_postprocessing` and `apply_qwen3_postprocessing` (Apache-2.0) so scores match. The identical graph should also hit the OpenVINO compile cache.

On load, score a fixed probe set with the legacy one-document pipeline, free it, then score the same probes batched. Use the batched path only when the largest score difference is under 2e-3. The probe set uses a long query with short documents, so every load re-tests the crash shape. Ship `rerank_batch_size` defaulting to 1 (today's behaviour), and raise it after a hardware soak.

### I4. Frame-based VAD with pre-roll

Replace the per-message decision with fixed 20 ms frames, a 300 ms pre-roll ring, an onset of 5 speech frames out of the last 8, and a noise floor tracked during silence. Combined with B3's byte carry, behaviour no longer depends on how a client chunks its audio:

```rust
const FRAME: usize = 320;          // 20 ms at 16 kHz
const PREROLL_FRAMES: usize = 15;  // 300 ms kept from before onset
const ONSET_FRAMES: usize = 5;     // speech in 5 of the last 8 frames
const ONSET_WINDOW: usize = 8;
const OFFSET_FRAMES: usize = 25;   // 500 ms of silence ends the utterance

fn frame(&mut self, f: Vec<i16>, ev: &mut Vec<Ev>) {
    let e = rms(&f);
    let loud = e > (self.noise_floor * 3.0).max(0.01);
    if !loud { self.noise_floor = 0.95 * self.noise_floor + 0.05 * e; }
    if let Some((audio, silent)) = &mut self.speech {
        audio.extend_from_slice(&f);
        *silent = if loud { 0 } else { *silent + 1 };
        if *silent >= OFFSET_FRAMES {
            let (audio, _) = self.speech.take().unwrap_or_default();
            ev.push(Ev::Ended(audio));
        }
        return;
    }
    self.recent.push_back(loud);
    if self.recent.len() > ONSET_WINDOW { self.recent.pop_front(); }
    self.preroll.push_back(f);
    if self.preroll.len() > PREROLL_FRAMES { self.preroll.pop_front(); }
    if self.recent.iter().filter(|&&s| s).count() >= ONSET_FRAMES {
        let audio: Vec<i16> = self.preroll.drain(..).flatten().collect();
        self.recent.clear();
        self.speech = Some((audio, 0));
        ev.push(Ev::Started);
    }
}
```

In the prototype, 1 s of silence, 1 s of tone and 1 s of silence gave the same 27,200-sample utterance whether fed as 10 ms messages, one 3 s message or odd 1,234-sample messages. The existing 29.5 s auto-commit stays. The constants still need tuning against real microphones.

### I5. One stop-string path for streamed and buffered replies

`ChannelStops::trim_reply_at` (`stop_trim.rs:305`) trims the joined content of a buffered reply, while the stream resets its trimmer at every channel switch. That is the known issue where a stop split by a `<think>` block cuts one mode and not the other. Feeding the buffered text through the same `ThinkFilter` and `ChannelStops` stages as the stream, as one chunk, gives parity by construction. A property test comparing random chunkings against the one-chunk result then guards it.

### I6. Reject unknown fields on `/v1/admin/models/add`

The handler already collects unknown top-level keys into `req.unknown` and only logs a warning (`handlers/admin.rs:2363`), so `"pinnned": true` succeeds silently. Answer 400 instead, behind a one-release `strict_admin_fields` switch if compatibility matters:

```rust
if !req.unknown.is_empty() {
    let keys: Vec<&str> = req.unknown.keys().map(String::as_str).collect();
    return openai_error(StatusCode::BAD_REQUEST,
        format!("unknown field(s): {} (check for typos; see CONFIG.md)", keys.join(", ")),
        "invalid_request_error", Some("unknown_field"));
}
```

### I7. Reject NUL bytes in chat and completions prompts

Embeddings, rerank and speech return a 400 for a NUL byte. Chat and completions do not check, and work only because the length gate usually passes token ids rather than a C string. When the gate is off or fails open, `CString::new` fails on the engine thread and the client gets an error mid-stream. Validate message text at the handler, as the other routes do.

## Maintainability and tooling

The repo has no CI, which is how B1 shipped. Adding it is the cheapest high-value change in this review.

### Add CI

There is no `.github/` directory. Everything except the GPU paths runs on a stock Ubuntu runner with OpenVINO from PyPI:

```yaml
# .github/workflows/ci.yml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
        with: { components: clippy }
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - name: OpenVINO and ONNX Runtime from PyPI
        run: |
          python -m venv .venv
          .venv/bin/pip install "openvino==2026.4.*" "openvino-genai==2026.4.*" "openvino-tokenizers==2026.4.*" onnxruntime
          SP=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
          mkdir ortlib
          for n in libonnxruntime.so libonnxruntime.so.1; do
            ln -s $SP/onnxruntime/capi/libonnxruntime.so.1.* ortlib/$n; done
          echo "PATH=$PWD/.venv/bin:$PATH" >> $GITHUB_ENV
          echo "ORT_STRATEGY=system" >> $GITHUB_ENV
          echo "ORT_LIB_LOCATION=$PWD/ortlib" >> $GITHUB_ENV
          echo "ORT_PREFER_DYNAMIC_LINK=1" >> $GITHUB_ENV
          echo "LD_LIBRARY_PATH=$PWD/ortlib:$SP/openvino/libs:$SP/openvino_genai:$SP/openvino_tokenizers/lib" >> $GITHUB_ENV
      - uses: Swatinem/rust-cache@v2
      - run: cargo clippy --all-targets
      - run: cargo test --no-fail-fast --tests
```

Pin the wheels to the vendored header version (2026.4.1). A second job on Windows would cover the `cfg(windows)` paths, which are otherwise only tested by hand.

### Build without `cdn.pyke.io`

`scripts/rv-cargo.sh` could fall back to `ORT_STRATEGY=system` with the PyPI `onnxruntime` wheel when the download fails, so contributors behind a proxy or offline build without editing anything.

### Split the largest files

Counts are approximate (brace matching on `#[cfg(test)] mod` blocks):

| File | Total lines | Production | Tests |
| --- | --- | --- | --- |
| `src/model_manager/mod.rs` | 30,531 | ~15,200 | ~15,400 |
| `src/handlers/chat.rs` | 13,689 | ~4,900 | ~8,800 |
| `src/handlers/realtime.rs` | 7,081 | ~3,800 | ~3,300 |
| `src/prompt_builder.rs` | 6,581 | ~6,000 | ~500 |

Across `src/`, about 83,000 lines are production code and 59,000 are tests. The test depth is a strength; the file sizes are not. Moving tests to sibling `tests.rs` files (as `tools/rv` already does with `sampling/tests.rs`), and splitting `chat.rs` into request parsing, streaming, buffered replies and tool calls, would make each change reviewable on its own.

### Clippy on newer toolchains

Rust 1.97's clippy adds 32 `Duration` unit warnings (`from_secs(120)` should be `from_mins(2)`). `cargo clippy --fix` clears them; pinning the toolchain in `rust-toolchain.toml` keeps the baseline stable either way.

## Areas that hold up

The code shows several rounds of outside review; these areas were checked and need no change.

| Area | What was checked | Result |
| --- | --- | --- |
| Bearer auth (`src/lib.rs`) | Key comparison, admin scope, keyless admin lock, hot key rotation | Constant-time compare (`subtle`), torn-read-free `ArcSwap` snapshot, admin routes 503 until a keys file exists, browser `Origin` refused on keyless admin routes |
| Image decoding (`src/image_util.rs`) | Decompression bombs | Header-only dimension check before any pixel allocation; per-request image and pixel budgets; decodes behind semaphores on the blocking pool |
| Audio decoding (`src/pipelines/stt.rs`) | Oversized or malformed uploads | Duration cap counted in samples, source rate capped at 48 kHz, frames-per-packet cap, isomp4 box sizes checked before symphonia allocates |
| Stop strings (`src/stop_trim.rs`) | Matches split across chunks | KMP automaton per stop, state carried across chunks, hold-back equals the automaton state |
| FFI callbacks | Rust panics unwinding into C++ | Every trampoline wraps its closure in `catch_unwind` |
| C++ exports (`ov_bridge.cpp`) | Exceptions crossing `extern "C"` | All exports catch, except the two in B5 |
| Locking (`src/model_manager/`) | Guards held across `.await`; poisoning | std `RwLock` guards are not `Send`, so the compiler rejects holding one across an await; poisoning recovered at 133 sites with a warning |
| Engine threads (`src/cb_engine.rs`) | A slow client stalling the batch | Token delivery uses `try_send`; a full channel drops that client instead of blocking the engine thread |
| Panics in production code | `unwrap`, `expect`, `panic!` | Denied by workspace lints; one `unreachable!` (`handlers/media.rs:808`) sits behind validation |

## Next steps

Items 1 to 7 need no Intel GPU and can ship as separate small PRs; item 8 needs an Arc GPU to validate.

1. Fix B1 and add the CI workflow, so every later change is tested.
2. Fix B3 (PCM byte carry) and B5 (two missing `try` blocks); both are a few lines.
3. Add I6 (strict `models/add`) and I7 (NUL check), each with a mock-path test in `tests/api.rs`.
4. Add I2 (`Host` allowlist) and decide the keyless CORS default.
5. Land I1 step one: SSE headers and keep-alives at once for streamed tool requests. Then the `ToolCallGate`, with a test per tool-call dialect.
6. I4 (framed VAD) behind a config switch, tuned against real microphone recordings.
7. I5 (stop-string parity), with a property test over random chunkings.
8. I3 (batched rerank) on an Arc GPU: parity against the one-document path on an encoder reranker and a Qwen3 reranker, the 600-call `MALLOC_CHECK_` soak plus an ASan run, and a 20-document benchmark against today's 0.24 s.
9. Report the tokenizer crash upstream to `openvino_tokenizers`, with a tokenizer-only repro: a 1,000-word query broadcast over three short documents, run under ASan.

Not reviewed in depth: `ov_bridge.cpp` beyond exception handling and the rerank section, the model-load and eviction state machine, NPU paths, image generation, and the `tools/rv` CLI.

---

# Part 2: Performance pass

One change applied and committed locally, one measured and rejected. Nothing here was run on a GPU.

## Applied: compile the chat template once, not on every request

**What was slow.** `render_prompt_at` (`src/prompt_builder.rs`) did this on every `/v1/chat/completions` request:

- built a new minijinja `Environment`
- registered four filters and functions on it
- ran a regex pass over the template source
- re-parsed and compiled the whole chat template

Nothing in that work depends on the request. It also runs inline in the async handler, with no `spawn_blocking`, so it occupies a tokio worker thread each time.

**The change.**

- The compiled environment is cached per template text.
- The only per-request input the old environment captured was the clock for `strftime_now`. That now travels in the render context and is read through minijinja's `State`.
- On a cache hit the stored source is compared with the template in full, so a hash collision or a reused allocation can't serve the wrong template.
- Compile errors are not cached, and the cache clears itself at 32 entries.

```rust
fn compiled_template(template: &str) -> Result<Arc<CompiledTemplate>, minijinja::Error> {
    // ... cache lookup keyed by len + first/last 256 bytes ...
    if let Some(hit) = cache.lock()....get(&key) && hit.source == template {
        return Ok(Arc::clone(hit));            // verified against the full text
    }
    let built = Arc::new(build_compiled_template(template)?);   // outside the lock
    // ... insert, clearing at 32 entries ...
}

// strftime_now no longer captures `now`; it reads the request's clock from the context
env.add_function("strftime_now", |state: &State, fmt: String| {
    let stamp = state.lookup(NOW_CONTEXT_KEY)...;
    Ok(chrono::DateTime::parse_from_rfc3339(&stamp)?.format(&fmt).to_string())
});
```

**Measured** with the repo's own templates in a standalone release build; rendered output was byte-identical in both versions:

| Template | Before | After | Faster |
| --- | --- | --- | --- |
| `bielik.jinja` (5 KB) | 130 µs | 16 µs | 8x |
| `lfm2.jinja` (7 KB) | 142 µs | 13.5 µs | 10x |
| official Bielik v3.1 (63 KB) | 916 µs | 72 µs | 13x |

My first run overstated this, because my benchmark recompiled the regex on every call and the real code caches it. The table is after fixing that.

**Verification.**

- All 176 existing prompt tests pass.
- Four tests added: each request gets its own clock, a hash collision never serves the wrong template, the cache shares one compilation, and compile failures aren't cached.
- Full suite: 2272 passed, 1 failed. The failure is the B1 test from Part 1, which was already failing.

**What it's worth.** It saves 0.1 to 0.85 ms per chat request. TTFT is tens of milliseconds at best, so that is about 1% or less. It will not change tokens per second, which the GPU step decides. The gain is less CPU per request and less time blocking a tokio worker when many requests arrive together.

Committed locally as `9644b62` on branch `claude/kind-bohr-3oxa26` in `/home/user/jermalk/rustedvino-oe`. It was not pushed: `origin` is the author's public repo and this session has read-only access to it. The patch is at `/tmp/claude-0/s/776547701081/scratchpad/compiled-template-cache.patch`.

## Measured and rejected: `ThinkFilter::process`

This runs for every streamed token and allocates 2 to 3 times per call. I wrote an allocation-free version (`mem::take` instead of copying, `drain` instead of `to_owned`, and a quick check for `<` before the overlap scan).

- A fuzz test against the original found identical output across 1.3 million calls.
- It is 1.5x faster: 106 ns down to 71 ns per token.
- The saving is about 35 ns per token. At 800 tok/s across all users that is roughly 0.003% of one core.

Not applied, because it isn't a speedup that matters. As a cleanup it is safe, since it merges two near-duplicate branches.

## Looked at and left alone

- **Engine-thread token callback.** One hash lookup, a few atomics and a `try_send` per token. At 64 streams that is well under 1% of a 15 ms step.
- **Special-token neutralizer.** One regex pass that allocates only when it finds a match.
- **SSE frame building.** Each frame costs about half a microsecond to build.

The real throughput levers are in the GPU and batching code, not in this Rust. The reranker fix (I3) is the largest one found, but it needs Intel hardware to validate.
