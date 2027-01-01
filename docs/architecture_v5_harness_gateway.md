# Kumiko Runtime (`krt`) v5 — Universal Agent & Eval Harness Gateway Design

- **Version**: **`5.0.0`** (integrated into Kumiko Runtime v5 alongside [`docs/architecture_v5.md`](architecture_v5.md); 100% backward-compatible with `krt` v1–v4 `krt-serve` CLI, `PclqOpenAIEngine`, C++/CUDA ABI, `PCLQ-RT` archives, Option 1 Full $O(T)$ Paged KV, and Noesis-Halo v2/v3)
- **Scope**: Additional architectural design enabling `krt-serve` to connect seamlessly to **general coding agents, IDE copilots, evaluation frameworks, and chat UIs** beyond `Pi` (`@mariozechner/pi-ai`), with **zero new CUDA kernels**, **zero extra VRAM**, **zero new mandatory PyPI dependencies**, and **zero CUDA Graph recaptures**.

---

## 1. Motivation & Verified Gaps in Current `krt/serve_pclq_openai.py`

Auditing `krt/serve_pclq_openai.py` (1,278 lines) and `Muse-Glimmer-1.5-30B/chat_template.jinja` (290 lines) exposes **9 concrete protocol and runtime barriers** preventing drop-in use with general harnesses:

| # | Current Limitation in `serve_pclq_openai.py` | Broken / Degraded Harnesses |
| :-: | :--- | :--- |
| 1 | **Single API surface** (`/v1/chat/completions` only) | **Claude Code** (`/v1/messages`, `/v1/messages/count_tokens`), **OpenAI Codex CLI / Agents SDK** (`/v1/responses`), **`lm-eval-harness` / FIM** (`/v1/completions`), **vLLM-compat clients** (`/tokenize`, `/health`, `/v1/models/{id}`) |
| 2 | **Buffered-then-dumped SSE** (`_handle_sse_stream` awaits full `chat_completion()` and emits 3–4 giant chunks at the end) | **Claude Code, Codex CLI, OpenCode, Cline, Roo Code, Cursor, Continue, Aider** suffer frozen UI, false first-token timeouts, and slow mid-stream `Ctrl+C` abort |
| 3 | **Single global `cached_ids` slot** | **Claude Code, OpenCode, Cline, Open WebUI** send short background requests (title gen, bash safety check, summarizer, subagent) that **wipe out the 30K–60K main-session prefix KV**, causing 20–40s re-prefills |
| 4 | **Ignored `tool_choice`, `parallel_tool_calls`, and `response_format`** (even though `chat_template.jinja` L213 already supports `response_format`!) | **Aider, OpenHands, PydanticAI, LangChain, Inspect AI** (spurious tool calls when `tool_choice="none"`, missing structured JSON output) |
| 5 | **Hardcoded Muse-Glimmer dialect** (`parse_muse_agent_output`, `<|eom|>`, `<|message|>`, `eot_ids = {200001, 200008}`) | Non-Muse PCLQ checkpoints (Qwen/Hermes `<think>`/`<tool_call>`, Llama JSON tools, generic chat templates) |
| 6 | **Template-crash edge cases in `chat_template.jinja`** | Orphaned `tool` messages after client history compaction raise `TemplateError` (L243); multi-`system`/multipart `system`/`tool` content and `content: null` edge cases |
| 7 | **Missing sampling & eval controls** | `seed`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logprobs`/`top_logprobs`, `echo` (`lm-eval-harness`, EvalPlus) |
| 8 | **Missing HTTP transport features** | `Content-Encoding: gzip` request bodies (Codex CLI / OpenAI SDK), `Transfer-Encoding: chunked` request bodies, `OPTIONS` CORS preflight (Open WebUI / LibreChat), optional `Authorization: Bearer` / `x-api-key` auth |
| 9 | **Context-edge `1-token` loops & protocol error mismatch** | Rejecting only at `n_prompt >= max_seq - 4` leaves tiny output budgets (e.g. 9 tokens) instead of triggering client compaction; Claude Code specifically matches `"prompt is too long"` in Anthropic `400` JSON |

---

## 2. Target Harness Compatibility Matrix

All protocol adapters are served **simultaneously on a single port** with zero mode switching:

| Harness / Client | Primary Wire Protocol | Streaming Semantics | Reasoning Mapping | Key Quirks Handled |
| :--- | :--- | :--- | :--- | :--- |
| **Pi** (`@mariozechner/pi-ai`, Harbor `--agent pi`) | `POST /v1/chat/completions` (also `/v1/responses`, `/v1/messages`) | OpenAI SSE + `stream_options.include_usage` | `reasoning_content` + `reasoning_effort` | `developer` role, multipart user text, `max_completion_tokens`, strict HTTP `400 context_length_exceeded` |
| **Claude Code** (Harbor `--agent claude-code`) | `POST /v1/messages` + `POST /v1/messages/count_tokens` | Anthropic named SSE (`message_start`, `ping`, `content_block_*`, `message_delta`, `message_stop`) | `thinking` content block (`thinking_delta`) + `thinking.budget_tokens` / `adaptive` | `x-api-key`, `anthropic-version`, `anthropic-beta`, `system` block arrays with `cache_control`, `tool_use`/`tool_result` (`is_error`, block arrays), `"prompt is too long"` 400 error, background Haiku/title requests isolated from main KV |
| **OpenAI Codex CLI** (Harbor `--agent codex`, Agents SDK) | `POST /v1/responses` | Responses named SSE (`response.created`, `response.output_item.*`, `response.reasoning_summary_text.delta`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.completed`) | `reasoning` output item + `reasoning.effort` | `instructions`, `input` item arrays (`message`, `function_call`, `function_call_output`, `reasoning`), flat tool definitions, `previous_response_id` state ring, `Content-Encoding: gzip` |
| **mini-swe-agent / SWE-agent / OpenHands / Aider** | `POST /v1/chat/completions` | Non-stream & token-by-token SSE | `reasoning_content` (or `hidden` / `think_tag`) | `litellm`, `stop`, `tool_choice`, `seed`, multi-turn `tool` normalization |
| **Cline / Roo Code / OpenCode / Continue.dev / Cursor** | `POST /v1/chat/completions` (+ `/v1/messages`, `/v1/responses`, `/v1/completions`) | Token-by-token SSE + immediate client-cancel | Configurable (`reasoning_content` / `reasoning` / `both` / `think_tag`) | `GET /v1/models` context-length metadata, CORS `OPTIONS`, `tool_choice`, `parallel_tool_calls`, FIM `/v1/completions` |
| **Inspect AI / `lm-eval-harness` / EvalPlus** | `POST /v1/chat/completions` + `POST /v1/completions` + `POST /tokenize` | Non-stream | Optional | `logprobs` / `top_logprobs`, `echo`, `seed`, `response_format` (`json_schema` / `json_object`) |
| **Open WebUI / LibreChat / Browser UIs** | `POST /v1/chat/completions` + `GET /v1/models` | Token-by-token SSE | `reasoning_content` or `<think>` | CORS `OPTIONS`, Bearer auth, ephemeral title-generation side requests |

---

## 3. Decoupled 4-Layer Architecture (`krt/gateway/`)

`krt/serve_pclq_openai.py` remains the public CLI entry point (`krt-serve`) and preserves `PclqOpenAIEngine` and `--selftest` compatibility, while delegating protocol, parsing, and prefix-KV responsibilities to a clean, **100% CPU-unit-testable** package `krt/gateway/`:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: HTTP / SSE Transport  (krt/gateway/http_server.py)                │
│  HTTP/1.1 · CORS OPTIONS · Bearer/x-api-key Auth · gzip/chunked req decode │
│  Immediate socket-drop cancel_event · Prefill keepalive + live SSE flush   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Multi-Protocol Adapters  (krt/gateway/protocols/)                 │
│  openai_chat.py        POST /v1/chat/completions                           │
│  openai_responses.py   POST /v1/responses, GET|DELETE /v1/responses/{id}   │
│  anthropic_messages.py POST /v1/messages, POST /v1/messages/count_tokens   │
│  openai_completions.py POST /v1/completions                                │
│  admin_meta.py         GET /v1/models[/{id}], /health[z], /tokenize,       │
│                        /detokenize, /v1/reset_cache, /v1/noesis_halo/*     │
└───────────────────┬────────────────────────────────────▲───────────────────┘
                    │ CanonicalRequest                   │ Iterator[StreamEvent]
                    ▼                                    │
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Model Dialects & Incremental Stream Parsers (krt/gateway/dialects)│
│  base.py         MessageNormalizer · ToolChoicePolicy · IncrementalParser  │
│  muse_atem.py    Muse-Glimmer (<|message|>/<|eom|>, to=self/commentary,    │
│                  <atem:function_calls> with tag-boundary holdback)         │
│  hermes_qwen.py  Qwen2.5/3 & Hermes (<think>...</think>, <tool_call>)      │
│  generic_chat.py Generic HF chat_template + optional fenced JSON tool call │
└───────────────────┬────────────────────────────────────▲───────────────────┘
                    │ prompt_ids, sampling_cfg, stops    │ live token batches
                    ▼                                    │
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Execution Core & Paged Prefix KV Pool                             │
│  krt/krt_prefix_pool.py  Block-aligned Radix/LRU Prefix Pool over existing │
│                          PagedKvCache.block_table (0 extra VRAM, 0 new CU) │
│  krt/gateway/engine.py   Live token-streaming loop (M=1 & M=2..16 spec),   │
│                          Sampling (seed/min_p/penalties/logprobs),         │
│                          Full O(T) & Noesis-Halo v2/v3 unified backend     │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Canonical Internal IR (`CanonicalRequest` & `StreamEvent`)

Every wire protocol translates incoming JSON into a single typed `CanonicalRequest` and renders outgoing JSON / SSE from a single `Iterator[StreamEvent]`. Adding a future protocol (e.g., Gemini `generateContent` or Ollama `/api/chat`) requires zero engine changes.

### 4.1 `CanonicalRequest`
- **Identity & Routing**: `protocol` (`openai_chat` | `openai_responses` | `anthropic_messages` | `openai_completions`), `requested_model`, `session_key` (explicit `X-KRT-Session-Id` header, `previous_response_id`, or `None` for automatic radix prefix matching).
- **Prompt Payload**:
  - Chat mode: `messages: list[CanonicalMessage]`, `tools: list[CanonicalTool] | None`, `tool_choice: ToolChoice`, `parallel_tool_calls: bool`, `response_format: ResponseFormat | None`, `reasoning_effort: str`, `chat_template_kwargs: dict[str, Any]`.
  - Raw completion mode (`/v1/completions`): `raw_prompt: str | list[int]`, `echo: bool`.
- **Sampling & Stopping**: `max_tokens: int`, `temperature: float`, `top_p: float`, `top_k: int`, `min_p: float`, `seed: int | None`, `stop: list[str]`, `presence_penalty: float`, `frequency_penalty: float`, `repetition_penalty: float`, `logprobs: bool`, `top_logprobs: int`.
- **Streaming**: `stream: bool`, `include_usage: bool`, `reasoning_format: str`.

### 4.2 `StreamEvent` (Live Typed Event Stream)
1. `PrefillComplete(prompt_tokens, cached_tokens, prefill_ms)`
2. `ReasoningDelta(text)`
3. `ContentDelta(text, logprob_entry?)`
4. `ToolCallStart(index, call_id, name)`
5. `ToolCallArgsDelta(index, call_id, json_chunk)`
6. `ToolCallEnd(index, call_id, name, arguments_dict)`
7. `FinishEvent(reason: "stop" | "tool_calls" | "length" | "stop_sequence" | "cancelled", stop_sequence: str | None, usage: UsageTelemetry)`

---

## 5. True Token-by-Token Incremental Streaming Parser

Replacing buffered post-hoc parsing (`parse_muse_agent_output` after EOS) with an **online streaming state machine** eliminates UI freezes, satisfies strict TTFT timeouts, and yields exact parity with non-streaming mode.

### 5.1 `IncrementalMuseParser` State Machine
- **States**: `SEEK_HEADER` → `IN_HEADER` → (`IN_SELF` | `IN_COMMENTARY` | `IN_PUBLIC`)
- **Special Token Transitions**:
  - `<|message|>`: classifies accumulated header (`to=self` → `IN_SELF`, `to=commentary` → `IN_COMMENTARY`, else → `IN_PUBLIC`).
  - `<|eom|>`: flushes any pending segment buffer and resets to `SEEK_HEADER`.
  - `<|eot|>` / `<|end_of_text|>`: flushes and terminates cleanly.
- **UTF-8 Safety**: Decodes incremental token IDs via cumulative slice diff (`tok.decode(seg_ids)` minus previously emitted safe prefix, holding back trailing `U+FFFD` replacement chars until the multibyte sequence completes).
- **Zero-Leak `<atem:...>` Tag Holdback in `IN_PUBLIC`**:
  - While outside `<atem:function_calls>`, emits all text as `ContentDelta` **except** at most a trailing partial prefix matching `<atem:function_calls>` (max 20 chars).
  - Once `<atem:function_calls>` opens, buffers until `</atem:invoke>` (typically 10–60 tokens), parses `<atem:invoke name="...">` + `<atem:parameter name="...">` with schema-aware type coercion, and emits `ToolCallStart` → `ToolCallArgsDelta(valid_json)` → `ToolCallEnd`.
  - **Truncated-Tool Recovery**: If `max_tokens` or `eos` occurs mid-`<atem:invoke>`, records `truncated_tool_block=true` in audit telemetry and flushes valid partial text/metadata rather than silently dropping output.
- **Public-Only Stop Sequences**: Maintains a rolling tail holdback of `max(len(s) for s in stop)` chars **only** in `IN_PUBLIC` / `IN_COMMENTARY` (never terminating inside private `to=self` reasoning!). On match, trims the stop string, sets `reason="stop_sequence"` and `stop_sequence=matched`, and stops generation immediately.
- **Prefill Keepalive + Live Decode Flush**: During long chunked prefills (`> 2 s`), transport emits protocol-appropriate keepalives (`: keepalive\n\n` for OpenAI Chat/Responses, `event: ping\ndata: {"type":"ping"}\n\n` for Anthropic). Once decode starts, every `M=1` step or `M=2..16` speculative-verify batch immediately pushes `StreamEvent`s to the socket.

---

## 6. Zero-Extra-VRAM Paged Prefix-Tree KV Isolation (`krt/krt_prefix_pool.py`)

### 6.1 Problem: Background Side-Requests Thrash Primary Coding Agent KV
General coding harnesses (Claude Code, OpenCode, Cline, Open WebUI) routinely interleave short auxiliary calls (title generation, bash-command safety checks, memory summarizers, subagents) with a 30K–60K-token primary coding session. Under `serve_pclq_openai.py`'s single `cached_ids` list, a single 150-token side request resets `lcp = 0` and forces a 20–40 s full re-prefill on the very next primary turn.

### 6.2 Zero-VRAM Design Using Existing `PagedKvCache.block_table`
Verified directly in `csrc/krt_layer_engine.cuh` and `csrc/krt_kernels.cu`: **every** CUDA kernel (`krt_engine_decode_step`, `krt_engine_forward_batch`, `krt_engine_spec_step`, `krt_engine_compact_kv_slots`, `krt_rt_kv_pruner`) ALREADY maps logical page `lp` to physical page `block_table[lp]` (`KRT_PAGE_SIZE = 16`). Furthermore, `PclqOpenAIEngine.graph` captures the **pointer** `kv_cache.block_table.data_ptr()`, not its contents.

Therefore, `PagedPrefixPool` runs **100% in Python over the existing pre-allocated `PagedKvCache`**, requiring:
- **0 bytes extra VRAM**
- **0 new CUDA kernels**
- **0 CUDA Graph recaptures**

#### Mechanism
1. **Block-Aligned Radix Tree**:
   - Each committed full 16-token page is a node keyed by `(parent_node_id, tuple(token_ids[p*16 : (p+1)*16])) → phys_page_id`, tracking `last_used_ts`, `pinned_refs`, and `session_size_hint`.
2. **Lookup & Page Allocation**:
   - Walk the prompt in 16-token blocks to match the longest committed prefix `lcp_pages` (`lcp_tokens = lcp_pages * 16`).
   - Pin matched nodes (`pinned_refs += 1`) for the duration of the request.
   - Allocate fresh physical pages for `[lcp_pages .. total_pages - 1]` from `free_pages`; if exhausted, evict **unpinned (`pinned_refs == 0`) LRU leaf nodes** (preferring short ephemeral branches `< 512` tokens before evicting a hot `> 4096`-token main branch!).
   - Copy the assembled `int32[total_pages]` mapping into the pre-allocated GPU tensor `kv_cache.block_table[:total_pages].copy_(host_bt, non_blocking=True)` (`<= 16 KiB`, `< 0.01 ms`).
3. **Copy-on-Write Tail Safety**:
   - Any partial trailing page (`n % 16 != 0`) or shared prefix page (`pinned_refs > 1`) is **never mutated in place**. Diverging mid-page re-prefills at most 15 tokens into a fresh physical page.
4. **Ephemeral Side-Request Bypass (`--ephemeral-side-threshold 512`)**:
   - When a large session (`>= 4096` tokens) is cached and an unrelated short request (`lcp == 0`, `n_prompt <= 512`, e.g., title/classifier) arrives, allocate scratch pages from the free tail of the pool and **return them to `free_pages` immediately upon completion** — guaranteeing **0 pages evicted** from the active coding session!
5. **Formal Verification Target (Lean 4 Theorem 26 — `paged_prefix_pool_disjoint_writable_pages`)**:
   - Prove that for every active request, `writable_pages` is pairwise distinct and strictly disjoint from all `pinned_pages` of committed prefix nodes.

---

## 7. Protocol Translation & Policy Contracts

### 7.1 OpenAI Responses API (`/v1/responses`)
- **Request Normalization**:
  - `instructions` → leading `developer` message.
  - `input`: accepts plain `str` or item list:
    - `type: "message"` (`role`: `user`/`assistant`/`developer`/`system`, `content`: `str` or `input_text`/`output_text` parts)
    - `type: "function_call"` (`call_id`, `name`, `arguments`) → assistant `tool_calls`
    - `type: "function_call_output"` (`call_id`, `output`) → `tool` role message bound to `call_id`
    - `type: "reasoning"` (`summary` / `content`) → assistant `reasoning_content`
  - `tools`: accepts both flat Responses format `{type: "function", name, description, parameters}` and Chat format `{type: "function", function: {...}}`.
  - `previous_response_id`: looks up prior canonical message history in a bounded in-memory `ResponseStore` (`--response-store-size 256`, TTL 24h) and prepends it before `input` (preserving exact token prefix for radix KV hits!).
  - `text.format` → mapped to `CanonicalRequest.response_format`.
- **Response & SSE Events**:
  - Outputs deterministic `id: "resp_..."`, `status: "completed" | "incomplete"`, `output: [reasoning_item?, message_item?, function_call_item*]`, convenience `output_text`, and `usage: {input_tokens, output_tokens, total_tokens, input_tokens_details: {cached_tokens}, output_tokens_details: {reasoning_tokens}}`.
  - Streaming emits compliant sequence: `response.created` → `response.in_progress` → (`response.output_item.added` / `response.reasoning_summary_text.delta` / `response.content_part.added` / `response.output_text.delta` / `response.function_call_arguments.delta` / `response.output_item.done`) → `response.completed`.

### 7.2 Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`)
- **Request Normalization**:
  - `system`: string or array of `{type: "text", text, cache_control?}` joined with `\n\n` into leading `system` message.
  - `messages`: expands Anthropic content blocks:
    - `assistant` blocks: `thinking` → `reasoning_content`; `text` → `content`; `tool_use` (`id`, `name`, `input`) → `tool_calls`.
    - `user` blocks: `tool_result` (`tool_use_id`, `content` string or text-block array, `is_error`) → one `tool` message per result (prefixing `[Error] ` when `is_error: true`); trailing/interleaved `text` blocks → `user` message.
  - `tools`: `{name, description, input_schema}` → OpenAI-canonical `{type: "function", function: {name, description, parameters: input_schema}}`.
  - `tool_choice`: `{"type": "auto"}` / `{"type": "any"}` (`required`) / `{"type": "none"}` / `{"type": "tool", "name": X}` + `disable_parallel_tool_use`.
  - `thinking` → `reasoning_effort` mapping:
    - `disabled` → `low` (or dialect no-think)
    - `adaptive` → `output_config.effort` (`low`/`medium`/`high`/`max`→`xhigh`) or server default
    - `enabled` with `budget_tokens`: `<= 2048 → low`, `<= 8192 → medium`, `<= 24576 → high`, `> 24576 → xhigh`
- **Response & SSE Events**:
  - `id: "msg_..."`, `type: "message"`, `role: "assistant"`, `content: [thinking?, text?, tool_use*]`, `stop_reason: "end_turn" | "tool_use" | "max_tokens" | "stop_sequence"`, `stop_sequence`, `usage: {input_tokens, output_tokens, cache_read_input_tokens: lcp, cache_creation_input_tokens: new_prompt_tokens}`.
  - Streaming emits exact Anthropic event lifecycle: `message_start` → `content_block_start` → `content_block_delta` (`thinking_delta` / `text_delta` / `input_json_delta`) → `content_block_stop` → `message_delta` → `message_stop`.
  - `POST /v1/messages/count_tokens`: runs exact normalizer + `apply_chat_template` + `tok.encode` on CPU (zero GPU lock!) and returns `{"input_tokens": n_prompt}` so Claude Code accurately schedules auto-compaction.
- **Anthropic Overflow Error Contract**:
  - Returns HTTP `400` with `{"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long: {n_prompt} tokens > {max_seq} maximum"}}` (exact string matched by Claude Code).

### 7.3 Message Normalization, `tool_choice`, `response_format`, & Reasoning Policy
- **Orphaned Tool-Result Repair**: Before calling `apply_chat_template`, every `tool` message missing `name` resolves its `tool_call_id` against prior assistant `tool_calls`; if compacted away, falls back to `tool_call_id` or `"tool"` (eliminating `chat_template.jinja` L243 `TemplateError` crashes).
- **Multipart & Multi-System Normalization**: Flattens non-string `system`/`developer`/`tool` content block arrays to plain text; coalesces consecutive `system`/`developer` prefixes when required by template.
- **`tool_choice` Enforcement**:
  - `none`: omits `tools` from template rendering (`tools=None`) so model cannot emit tool calls.
  - `required` / `any`: injects concise directive requiring at least one tool invocation.
  - Named function `X`: filters rendered `tools` to `[X]` + injects explicit directive naming `X`.
- **`response_format` Wiring**: Passes `response_format` directly into `tok.apply_chat_template(..., response_format=...)` (natively supported by `Muse-Glimmer` L213 for `json_schema`), and translates `{"type": "json_object"}` into an explicit JSON-only system instruction.
- **Context-Headroom Guard (`--min-output-headroom`, default `128`, `0` disables)**: Rejects with protocol-accurate `400 context_length_exceeded` / `prompt is too long` whenever `max_seq - n_prompt < min_output_headroom`, preventing 1-token `finish_reason="length"` stalls.
- **Model Aliasing (`--accept-any-model` default `True`, `--model-alias`)**: Accepts client-hardcoded model IDs (e.g. `claude-sonnet-4-5`, `gpt-5`, `openai/<id>`) without rejecting requests, and advertises `context_window` / `max_model_len` / `capabilities` in `GET /v1/models` and `GET /v1/models/{id}`.
- **Reasoning Field Policy (`--reasoning-format`)**: `reasoning_content` (default, Pi/vLLM/DeepSeek) | `reasoning` (OpenRouter/OpenCode) | `both` | `think_tag` (`<think>...</think>` inside `content`) | `hidden`.

### 7.4 Extended Sampling, Logprobs & Transport
- **Sampling**: Adds deterministic `seed` (`torch.Generator`), `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` (applied in-place on `out_logits` in `< 0.1 ms` on GPU; speculative greedy fast path untouched when penalties are neutral and `temperature == 0`).
- **Logprobs (`/v1/chat/completions` & `/v1/completions`)**: Computes top-`k` log-softmax entries from `out_logits` on demand (`logprobs=True`), unlocking `lm-eval-harness` and log-likelihood benchmarks.
- **HTTP Transport**:
  - Decodes `Content-Encoding: gzip` / `deflate` request bodies and `Transfer-Encoding: chunked` request bodies.
  - Handles `OPTIONS` CORS preflight (`--cors-origins`, default `*` on `127.0.0.1`, opt-in on non-loopback).
  - Optional `--api-key` validation accepting either `Authorization: Bearer <key>` or `x-api-key: <key>`.
  - `GET /health` & `GET /healthz` lightweight readiness probe (`200 OK` JSON).
  - `POST /tokenize` & `POST /detokenize` (vLLM / llama.cpp compatible).

---

## 8. CLI Ergonomics & Client Config Presets

Zero-friction connection helper added to `krt-serve`:

```bash
# Single server serves ALL harnesses simultaneously on one port:
krt-serve --model-dir <PCLQ_DIR> --base-dir <BASE_DIR> --port 8000 --kv-dtype q4 --max-seq 65536

# Print ready-to-use client configuration for any harness:
krt-serve --print-client-config claude-code --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config codex       --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config pi          --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config opencode    --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config cline       --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config aider       --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config openhands   --port 8000 --model-id muse-pclq-4b
krt-serve --print-client-config lm-eval     --port 8000 --model-id muse-pclq-4b
```

New CLI flags (all optional, strictly backward-compatible defaults):
- `--dialect auto|muse_atem|hermes_qwen|generic_chat` (default `auto`)
- `--reasoning-format reasoning_content|reasoning|both|think_tag|hidden` (default `reasoning_content`)
- `--min-output-headroom <int>` (default `128`)
- `--prefix-pool auto|radix|single` (default `radix` in Full $O(T)$ mode; `single` fallback available)
- `--ephemeral-side-threshold <int>` (default `512`)
- `--accept-any-model` / `--no-accept-any-model` (default `True`), `--model-alias <name>` (repeatable)
- `--api-key <secret>` (optional), `--cors-origins <origins>` (default `*` on loopback)
- `--response-store-size <int>` (default `256`)

---

## 9. Phased Implementation & Verification Plan

| Phase | Deliverables | Verification Gate (Zero-GPU First → Live GPU E2E) |
| :-: | :--- | :--- |
| **Phase 1: Core Multi-Protocol Gateway & Live Streaming** | `krt/gateway/{types,http_server,dialects/muse_atem,protocols/{openai_chat,openai_responses,anthropic_messages,openai_completions,admin_meta}}.py` + thin `serve_pclq_openai.py` wiring + `--print-client-config` | **CPU-only (`CUDA_VISIBLE_DEVICES=-1`)** fake-engine live HTTP/SSE integration suite (`tests/test_krt_v5_gateway_cpu.py`): Pi SSE, Claude Code `/v1/messages` + `count_tokens` + `prompt is too long` 400, Codex `/v1/responses` + `previous_response_id` + `gzip`, OpenHands/Aider `tool_choice` & `response_format`, `lm-eval` `/v1/completions` + `logprobs`, CORS `OPTIONS`, mid-stream disconnect cancellation, plus existing `krt-serve --selftest` & `test_krt_v5_cpu.py` |
| **Phase 2: Zero-VRAM `PagedPrefixPool` + Lean 4 Theorem 26** | `krt/krt_prefix_pool.py` wired into `PclqOpenAIEngine` + `formal/PclqRtInvariants.lean` Theorem 26 (`paged_prefix_pool_disjoint_writable_pages`) | **CPU-only**: radix hit/miss/eviction/COW/ephemeral-bypass fuzz suite + `lake build` 26 axiom-clean theorems (`0` warnings, standard axioms only). **GPU**: live interleaved 30K primary + 150-tok side-request test confirming `cache_hit >= 99%`, exact greedy token parity, and `0` CUDA Graph recaptures |
| **Phase 3: Multi-Dialect Plugins, Extended Sampling & Real-Harness E2E** | `dialects/{hermes_qwen,generic_chat}.py`, `seed`/`min_p`/penalties/`logprobs`, real-client smoke suite | **CPU-only**: Qwen/Hermes `<think>`/`<tool_call>` streaming & non-streaming parity + sampling determinism. **GPU E2E**: live smoke runs against Pi, Claude Code (`ANTHROPIC_BASE_URL`), Codex CLI (`OPENAI_BASE_URL`), and `lm-eval` after active DeepSWE runs release GPU 1 |
