# CLAUDE.md: working in RustedVINO

Notes for me (Claude) on this repo, written from what actually bit us. Read the section you need, not the whole thing.
Keep it current: when you learn something that cost time, add it under **Gotchas**.

## 1. What this is

RustedVINO 0.9.2: an OpenAI-compatible inference server in Rust (edition 2024, axum 0.8, tokio, minijinja) for Intel
GPU/NPU/CPU, built on an OpenVINO GenAI C++ bridge (`ov_bridge/ov_bridge.cpp`, headers vendored at 2026.4.1; we run
2026.5.1 at runtime and it works). Upstream: `Jermalk/rustedvino-oe`. ~140k lines. Canonical docs live in the repo:
README (prose), STRUCTURE (module map), INTERFACE (HTTP surface), CONFIG (every setting), CHANGELOG, TESTING.

No GPU, NPU, or real model in the container, and Hugging Face is blocked by the proxy. Anything that needs a real model is
"not tested"; say so plainly in PRs.

## 2. Git and GitHub setup (this trips everyone)

| Remote | What | Can I push? |
|---|---|---|
| `origin` | `Jermalk/rustedvino-oe` (upstream) | **No.** 403. The session is not authorised for it. |
| `fork` | `dribble34/rustedvino-oe` (the user's fork) | **Yes.** |

- Always `git push -u fork <branch>`. Never try origin again.
- I cannot open PRs on upstream (API refused; `add_repo` can't attach a same-named repo in the same session). **The user
  opens PRs by hand.** I write the body to a file (see `notes/pr-*.md`), send it with `SendUserFile`, and give the
  compare URL: `https://github.com/Jermalk/rustedvino-oe/compare/main...dribble34:rustedvino-oe:<branch>?expand=1`.
  Remind them: **draft** (dropdown on the green button) and paste the body as-is so formatting survives.
- **The Stop hook is a false alarm** ("unpushed commits / no remote branch"). It checks `origin`. Verify with
  `git fetch -q fork <branch> && git rev-parse HEAD fork/<branch>`, state that the hashes match, move on.
- Branches: `main` (upstream mirror), `claude/kind-bohr-3oxa26` (Responses API, = PR #1), `grammar-tools` (tool
  grammar, built from 0.9.2, independent of #1), `backup/with-template-cache` (old template-cache work).
  One feature = one branch from `main`. Both open branches add an `## [Unreleased]` block in CHANGELOG.md, so the second
  to merge has a trivial conflict there; say so in the PR.
- Commits/PRs: no model identifiers in titles, bodies or code comments. Use the attribution trailers the session
  reminder currently gives (they change when the model changes); PR bodies end with the "Generated with Claude Code"
  line plus the session URL. PRs are drafts. GitHub comments end with the Claude Code footer.
- Never put the user's email or personal details in anything sent outside.

## 3. Build and test environment

```bash
cd /home/user/jermalk/rustedvino-oe
. claude-workspace/env.sh          # sets PATH, ORT_*, LD_LIBRARY_PATH; defines rvbin()
cargo build --tests 2>&1 | grep -E '^error|Finished'
```

- The venv (OpenVINO 2026.5.1 + GenAI + tokenizers + onnxruntime 1.32.0) normally lives in the session scratchpad and
  **can vanish**. If `env.sh` can't find it: `claude-workspace/setup-venv.sh`, then re-source. (`scripts/rv-cargo.sh`
  is the repo's own wrapper for the OV half only; it doesn't cover the ORT vars.)
- Any *linking* cargo command needs this env, otherwise: `linking with cc failed` or `libopenvino_genai.so: cannot open`.
- The build prints pages of C++ warnings from OpenVINO headers. Always filter: `| grep -E '^error|Finished'`.
- First build is slow; incremental ones are 20-60 s. `target/` is gitignored.

### Running tests

```bash
B=$(rvbin)                                   # the lib unit-test binary, straight from cargo
(timeout --foreground -s KILL 300 $B tool_grammar > $SCRATCH/t.log 2>&1); grep -E 'test result|FAILED|panicked' $SCRATCH/t.log
```

- **Hang-prone tests exist** (async + SSE). Always run the binary under `timeout --foreground -s KILL N` with output to a
  file. A test that just sits there is a hang, not slowness.
- Whole lib suite: ~2290 tests, ~16 s. Integration: `cargo test --no-fail-fast --test '*'`. **Without `--no-fail-fast`
  cargo stops at the first failing binary** and silently skips the rest.
- **Known failure on a clean checkout:** `model_manager::config::tests::every_shipped_config_validates` (finding B1). It
  fails on upstream too. Anything else failing is yours.
- `tests/api.rs` drives the router in-process with the mock engine (no ports). `handlers/on_demand.rs::all_routes` lists
  every inference route; a new route must be added there.
- Real-engine behaviour can't be run, so I **build fakes**: see section 7.

### Lint and format

- `cargo fmt` is clean on the whole tree: run `cargo fmt` (or `rustfmt --edition 2024 <file>`) on what you touched.
- Clippy is **pedantic = warn, `unwrap_used` and `expect_used` = deny**. Production code: `?`, `let ... else`, or
  `unwrap_or_else(|_| panic!(..))` where a panic is genuinely correct. Test modules start with
  `#![allow(clippy::unwrap_used)]`; `expect()` is still denied there.
- Functions over 100 lines trip `too_many_lines`. Extract a helper; don't sprinkle `#[allow]` unless the table-like
  function is the point (there are precedents, e.g. `#[allow(clippy::too_many_lines)] // the two tables are the point`).
- Baseline noise: ~25 `duration_suboptimal_units` warnings (`Duration::from_secs(60)`) from a newer toolchain, all
  pre-existing. Judge a change by diffing warnings, e.g.
  `cargo clippy --all-targets 2>&1 | grep -E '^warning: [a-z]' | grep -v 'Duration\|generated\|rustedvino@' | sort | uniq -c`
  (no output = clean). Never paste raw clippy output into the conversation; it is huge.

## 4. Navigating the code

Some files named in this guide (`tool_grammar.rs`, `handlers/responses.rs`) exist only on their feature branches until those PRs merge.

Don't read big files top to bottom. `grep -n`, then `sed -n 'A,Bp'`. Unit tests live **inline at the bottom** of each file
(`#[cfg(test)] mod tests`), so a file's line count is half tests.

| Want | Go to |
|---|---|
| Chat request flow | `src/handlers/chat.rs` (13.8k lines). `chat_completions` validates, resolves `ChatContext`, then branches on `EngineHandleKind`: **TextGen** (CB), **Vision** (VLM), **NpuTextGen**. The three arms each build `GenParams` via `gen_params_from_chat`. |
| Tool calling | `ToolChoice` + `steer()` + `parse_tool_choice` in chat.rs; dialects (`ModelFamily`) and `parse_tool_calls` in `prompt_builder.rs`; grammar enforcement in `tool_grammar.rs` |
| Responses API | `handlers/responses.rs`: a stateless adapter that translates to a chat body and back |
| Config | `model_manager/config.rs` (`Config` global, `ModelEntry`/`ModelPolicy` per model) |
| Model lifecycle, VRAM, on-demand loads | `model_manager/mod.rs` (30k lines: grep for the fn) |
| Engine threads | `cb_engine.rs` (text, continuous batching), `vlm_engine.rs`, `npu_engine.rs`, `pipelines/*` |
| Rust ↔ C++ | `ov_cb.rs`, `ov_vlm.rs`, `ov_pipeline.rs` (+ `ov_bridge/ov_bridge.cpp`) |
| Chat templates / reasoning parsing | `prompt_builder.rs`, `model_manager/template.rs`, `templates/` |
| Errors in OpenAI shape | `handlers/error.rs` (`openai_error(status, msg, type, code)`) |

STRUCTURE.md has the full per-file map; keep it updated when adding a module.

## 5. Change checklists (the places people forget)

**FFI struct (`OvGenParams`)**
1. Append the field to the C++ struct in `ov_bridge.cpp`. **Never insert mid-struct**: the only drift guard is a *size*
   check, which cannot catch reordering.
2. Mirror it in **both** `OvGenParamsC` copies: `ov_cb.rs` (also used by the NPU path) and `ov_vlm.rs` (private copy).
3. Marshal it in `ov_cb.rs::with_c_params` and in `ov_vlm.rs::generate`; add the field to `GenParams`.
4. `ov_gen_params_c_matches_bridge_size` (both files) must pass. CStrings must outlive the FFI call.
5. C++ errors go to a thread-local buffer; read it immediately after the failing call on the same thread.

**New global config key**
1. Field + `#[serde(default = ...)]` in `Config` (`config.rs`); add to the `diffed:` list in the reload-classification macro
   (restart-only keys are reported by `globals_not_applied`); a numeric key at 0 must be classed in
   `every_numeric_knob_at_zero_is_documented_or_refused`.
2. `Config { .. }` struct literals in tests (currently `handlers/chat.rs`, `realtime.rs`, `reranking.rs` ×2,
   `model_manager/mod.rs::make_config`): the compiler lists every missing one.
3. Write it into `scripts/dist.example.config.json`:
   `python3 scripts/fill-config-defaults.py --binary target/debug/rustedvino scripts/dist.example.config.json`
   (`tests/shipped_configs.rs` fails until you do).
4. Doc row in CONFIG.md; accessor on `ModelManager` if handlers need it.

**New route**: `lib.rs` router, `handlers/mod.rs`, `on_demand.rs::all_routes`, tests in `tests/api.rs`, INTERFACE.md.

**Behaviour change**: CHANGELOG.md `## [Unreleased]` (Added/Changed/Fixed), INTERFACE.md if the wire changes, CONFIG.md
for settings, STRUCTURE.md for new files.

## 6. Conventions

- Errors to clients are the OpenAI envelope with a stable `code`; document new codes in INTERFACE.md.
- Silent drops are a bug class here. If a request field can't be honoured, **refuse with a 400 naming the field**, don't
  ignore it (the Responses reviewer made us fix several of these).
- Validate before inference, before any SSE header; fail fast.
- Comments explain *why* and often cite the incident/finding; keep that style. No model identifiers in comments.
- Tests that assert on timing/streams must not hang: bound them (`tokio::time::timeout`) and avoid asserting on
  structure that includes `"error":null` substrings.

## 7. Verifying without hardware (techniques that worked)

- **Validate wire shapes against the real SDK.** The venv has `openai`; `Response.model_validate_json(...)` and
  `TypeAdapter(ResponseStreamEvent)` caught missing required fields (`cache_write_tokens`, `logprobs: []`, closed error-code
  set) in the Responses output.
- **Fake model through the real GenAI pipeline** (`tools/mkfake.py`, `tools/run_fake.py`): a byte-level BPE tokenizer
  trained locally + an OpenVINO model that is just a random bigram table, loaded by `og.LLMPipeline`. Random logits +
  a grammar is a strict test of grammar enforcement. Needs `transformers`/`tokenizers` in the venv (no torch; the
  warning "PyTorch was not found" is fine). Run with `python -I`.
  `python -I tools/mkfake.py <outdir>`; `python -I tools/run_fake.py <fakedir> <fixturesdir>`.
- **Compile-check a grammar in C++** (`tools/vet.cpp`): `StructuredOutputConfig::validate(tokenizer)` is the same call the
  bridge uses. Build with `-Wl,--allow-shlib-undefined` (transitive TBB/GGUF symbols resolve at runtime).
- **xgrammar directly** (`tools/probe2.py`, stubs in `tools/xgrammar-stub`): pip `xgrammar==0.1.27 --no-deps` into a
  scratch venv, put the stub dir on `PYTHONPATH` so it imports without torch/transformers, then
  `xgrammar.testing._is_grammar_accept_string(grammar, text)` answers "is this text valid" instantly. Use it to learn
  semantics before encoding them in Rust.
- **Measure, don't assume.** Both GenAI quirks below were only found by running the real library.

## 8. Gotchas (learned the hard way)

- GenAI `StructuredOutputConfig::structural_tags_config` given a plain `std::string` is passed to xgrammar **verbatim, with
  no `{"type":"structural_tag","format":...}` wrapper** (typed alternatives get one). Send the full wrapper.
- xgrammar `triggered_tags` + `at_least_one:true` means the output must **start** with a tag: no prose, and no `<think>`
  block before it, unless you add it explicitly (`sequence`/`or` with an `any_text` tag).
- An optional `<think>` branch on a model that never learned `</think>` rambles to `max_tokens`. Only offer it when the
  model has a reasoning parser.
- xgrammar's `qwen_xml_parameter` forbids newlines and `<` `>` in values; wrong for code arguments. Use `any_text`.
- A grammar that fails to compile *inside* a CB step fails the whole batch. Compile up front (`vet_structural_tag`) and fall
  back, so one bad tool schema can't hurt other requests.
- `Event::comment("")` renders `": \n\n"` (with a space), not `":\n\n"`. Match any frame starting with `:`.
- A keep-alive wait registers only once the response body is polled; tests must poll it.
- A tool schema of bare `{"type":"object"}` means "any object" to a user but "no properties allowed" to xgrammar strict
  mode; `tool_grammar::arguments_schema` adds `additionalProperties: true`.
- `cargo test` stops at the first failing binary (use `--no-fail-fast`). `Shell cwd was reset` after a command is normal;
  use absolute paths or `cd` in each command.
- The scratchpad (`/tmp/claude-0/s/.../scratchpad`) is session-specific and can be wiped. Anything worth keeping goes in
  this folder or the repo.

## 9. Working with the user

- Tone: chilled, dry, a bit nerdy, detailed and to the point, a little fun. Say plainly when an idea is wrong. No
  sugarcoating, no corporate-speak. Explain *why*, not just *what*.
- Outward-facing actions (push to a new branch, PRs, comments) get confirmed first; local work doesn't.
- Their review workflow for features: map the architecture, implement, **launch a sceptical reviewer agent**
  (Opus 5.5, medium effort, "very sceptical personality"), iterate until it approves, then PR. Skipped only when they say
  to push now (state that it was skipped).
- Report faithfully: failing tests with output, skipped steps said out loud, "not tested on real hardware" stated plainly.
- The user is on a phone a lot: files they need to read go through `SendUserFile`; keep chat answers scannable.
- Search the web for anything recent (models, benchmarks, versions) before answering; don't claim ignorance from a cutoff.

## 10. State of play and backlog

- **PR #1** (Responses API, `claude/kind-bohr-3oxa26`): approved by the reviewer after 2 rounds; user still needs to
  **Convert to draft** and its description lost formatting.
- **`grammar-tools`**: pushed to the fork; PR to be opened by the user (body in `notes/pr-grammar-tools.md`). The
  sceptical-reviewer pass was **skipped**. Not run on a real model.
- Review report with the 0.9.2 findings (B1 = the failing shipped-config test, B2 = streaming tool calls are buffered):
  `notes/review-0.9.2.md`.
- Idea backlog (user liked the list): prompt-lookup decoding (GenAI `prompt_lookup`), multi-LoRA, true streaming tool calls
  (B2). Nothing in the bridge or Rust uses `prompt_lookup` or LoRA yet; draft-model speculative decoding already exists
  (`draft_model_path`).
