## Summary

Adds `POST /v1/responses`, the OpenAI Responses API, as a thin **stateless** adapter over the existing chat path. It runs no second inference path: the request is rewritten into a chat-completions request, `chat_completions` runs unchanged, and the answer is rewritten back. Model lookup, on-demand waits, admission, sampling defaults, reasoning parsers, tool dialects, structured output, auth, metrics and error envelopes are all the chat route's.

The README currently says "RustedVINO has no `/v1/responses` endpoint yet (404)". This closes that gap for clients that only speak Responses (current OpenAI SDK default, Codex-style agents).

## What it supports

- `input` as a string or items: messages (`user`/`assistant`/`system`/`developer`), `input_image`, `function_call`, `function_call_output`; `instructions`
- `function` tools, `tool_choice`, `text.format` (`json_object`/`json_schema`), `reasoning.effort`, `max_output_tokens`, sampling, and the chat extensions (`top_k`, `seed`, `stop`, ...)
- Buffered `response` objects (reasoning / message / function_call items, `usage`, `incomplete_details` on `length`)
- The typed, numbered event stream (`response.created` ... `response.output_text.delta` ... `response.completed|incomplete|failed`)

## Deliberately not supported (400 naming the field, never silently dropped)

`previous_response_id`, `conversation`, `background`, `item_reference`, stored `prompt`, `context_management`, `max_tool_calls`, `top_logprobs > 0` and logprobs `include`, hosted tools (`web_search`, `file_search`, ...), `input_file`/`input_audio`, images by `file_id`. Every response says `store: false`. Details and the exact field mapping are in INTERFACE.md.

## Things worth a reviewer's eye

- `instructions` plus a leading `developer`/`system` item is merged into **one** system message. Strict templates (Bielik, Qwen3.5/3.6) refuse a second one, and Codex sends both. There is a test that renders the result with `BIELIK_V30_TEMPLATE`.
- Errors raised by the chat path about `messages[n]` are renamed to the client's `input[i]` / `instructions` in `error.param`.
- `response.error.code` on `response.failed` is mapped into the OpenAI SDK's closed code set (a code outside it makes a strict client throw); the precise code is on the preceding `error` event.
- The module is one new file (`src/handlers/responses.rs`) plus a route line; no existing handler is modified.

## Testing

- 60+ unit tests (request translation, response building, the stream translator, the SSE pump on canned bodies, error rewriting) and 14 end-to-end tests through the real router, plus two on-demand tests (keep-alives through a held load, a failed load) and `/v1/responses` added to the shared on-demand route table.
- Output was validated against the official `openai` Python SDK's `Response` and `ResponseStreamEvent` models. That caught two real gaps (`usage.input_tokens_details.cache_write_tokens`, `logprobs` on text events), both fixed.
- Reviewed twice by an adversarial reviewer; the first round found a blocker (two system messages) and several majors, all fixed; the second approved.
- Full suite on the PyPI-OpenVINO build (no GPU): everything passes except `model_manager::config::tests::every_shipped_config_validates`, which fails on untouched `main` too (it wants at least 7 `scripts/*.config.json`; the repo ships 1).

Not tested: a real model through the route (no GPU here); the mock engine and the real chat path's output shapes were used.

Known limitation: the chat path buffers a whole tool-calling answer before streaming it, so a streamed request with `tools` arrives as one burst.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Vm6GGW41Y5P4P5JuQN43yh
