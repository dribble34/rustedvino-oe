## Summary

A forcing `tool_choice` (`"required"` or a named function) used to be only a steering instruction in the prompt, so a small model could still answer in prose, misspell the function or invent argument keys. This PR adds engine-side enforcement through GenAI's structured output (xgrammar structural tags), on top of the steering instruction.

- **`<tool_call>` JSON dialect** (Qwen3, Hermes-style, Phi, Llama 3, Gemma): the reply must start with a call of an offered function (only the named one for a named choice), and `arguments` are held to the tool's `parameters` JSON Schema.
- **Qwen3-Coder XML**: the wrapper and the function name are enforced, and parameter bodies stay free text. xgrammar's `qwen_xml_parameter` was rejected on purpose because it forbids newlines and `<` in values, which would break code arguments.
- **Thinking models** (a `<think>` reasoning parser) may think first. A prompt that opens `<think>` must close it first. Models without a parser get no think branch: one that wandered into it without ever learning `</think>` would ramble to `max_tokens`.
- **Not enforced, steering only:** Mistral, gpt-oss, LFM2, NPU models, and `tool_choice: "auto"`.
- **Safety net:** the bridge compiles the grammar up front with `StructuredOutputConfig::validate(tokenizer)`. A grammar xgrammar refuses (a tool schema it cannot handle) is dropped for that request with a WARN log, instead of throwing inside a CB step and failing the whole batch.
- **New global setting** `tool_call_grammar` (default `true`, restart-only). `false` restores the 0.9.2 behaviour. It is written out in `scripts/dist.example.config.json`.

## Changes

- `src/tool_grammar.rs` (new): the per-dialect structural-tag builder, with unit tests.
- `ov_bridge/ov_bridge.cpp`: an appended `OvGenParams::structural_tag`, the structural-tag branch in `apply_structured_output`, `vet_structural_tag` (compile check plus fallback), and `ov_grammar_fallback_reason()`.
- `src/ov_cb.rs`, `src/ov_vlm.rs`: FFI mirrors (the size drift guards pass), `GenParams::structural_tag`, and the fallback log.
- `src/handlers/chat.rs`: `forced_call_grammar` gate, wired into the CB text and vision paths.
- Config key plus test; docs in INTERFACE.md, CONFIG.md, CHANGELOG.md and STRUCTURE.md.

## Testing

- `cargo test`: all lib and integration tests pass except `every_shipped_config_validates`, which fails identically on `main`.
- `cargo clippy --all-targets`: no new warnings (the remaining `duration_suboptimal_units` lints are pre-existing).
- **Against GenAI 2026.5's bundled xgrammar**, with a random-logits model built from raw OV ops plus a locally trained byte-level BPE tokenizer through `LLMPipeline`:
  - unconstrained output is noise;
  - every constrained output opens with a well-formed call of an offered function;
  - a named tool with a strict schema gave 8/8 valid calls (right name, `city` a string, `days` an integer, no extra keys);
  - Qwen3-Coder XML gave 8/8 correct wrappers.
- **`StructuredOutputConfig::validate(tokenizer)` from C++:** every builder output compiles in 0.05–2.4 ms. An unresolvable `$ref`, an unknown format type, and a missing `structural_tag` wrapper all throw at validate, which is where the bridge falls back.
- **Not tested:** a real model on real hardware. Grammar adherence is proven; output quality under constraint on e.g. Qwen3-8B is not.

## Notes

- Independent of #1 (branched from 0.9.2). Both add an `## [Unreleased]` CHANGELOG section, so whichever merges second has a trivial conflict there.
- GenAI passes the plain-string `StructuralTag` to xgrammar verbatim, without adding the `{"type": "structural_tag", "format": …}` wrapper it adds for the typed alternatives. The builder therefore emits the full wrapper (measured, see `src/tool_grammar.rs`).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Vm6GGW41Y5P4P5JuQN43yh
