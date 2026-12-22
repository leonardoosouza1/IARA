# How llama.cpp generates and serves text, and where IARA stands

*Written 2026-12-18 from a reading of the llama.cpp source (commit c351b7e30, Oct 2026; `src/`, `common/`,
`include/llama.h`, `tools/server/`). Nothing of llama.cpp was built or run for this page.*

The question: what does llama.cpp do between "the model returned logits" and "the client got text",
what of it does IARA have, and what was added (now in `main`).

## 1. Context and batches (`include/llama.h`, `src/llama-batch.cpp`)

- A `llama_context` owns the memory (KV cache or recurrent state) of up to `n_seq_max` sequences.
- `llama_batch` is a flat list of tokens, each with its position, **its sequence ids** and an
  `logits` flag saying whether the output of that row is wanted. One `llama_decode` call can mix the
  prompt of one sequence with the next token of many others: this is how the server batches users.
- A token can belong to several sequences at once (`seq_id` is a list): a shared prefix is stored once.
- The batch is split into micro-batches (`n_ubatch`) by `llama_batch_allocr`; on failure the memory is
  restored to its state before the call (return 1 = no room, the caller shrinks the batch).

## 2. KV cache (`src/llama-kv-cache.cpp`, `llama-kv-cells.h`, `llama-memory-*.cpp`)

- The cache is a ring of cells. Each cell holds a position and a bitset of the sequences it belongs to.
  `find_slot` looks for free cells from a moving head; there is no copying to defragment any more
  (`defrag_thold` is marked deprecated).
- Operations per sequence: `seq_rm(seq, p0, p1)` (forget positions), `seq_cp(src, dst)` (share cells,
  no copy of data), `seq_keep`, `seq_add(seq, p0, p1, delta)` (shift positions: the keys are rotated
  again with RoPE by a small "K-shift" graph), `seq_div`.
- **Context shift** (server, `update_slots`): when a sequence is full, keep the first `n_keep`
  tokens, drop the next `n_discard` (default: half of the rest) with `seq_rm`, and slide the remainder
  back with `seq_add`.
- **Prompt cache reuse**: a slot keeps its tokens after a request. The next prompt reuses the longest
  common prefix (`get_common_prefix`), `seq_rm` drops the rest, and at least one token is always
  evaluated again so that logits exist (`n_past--` when the whole prompt is cached).
  With `n_cache_reuse > 0`, chunks of the old prompt that appear later in the new one are moved
  into place with `seq_add` (KV shifting).
- Slot choice: the idle slot whose cached prompt shares the most with the new one (above
  `slot_prompt_similarity`), else the least recently used. A slot about to lose most of its tokens
  is saved to a RAM prompt cache (`--cache-ram`) and can be loaded back later.
- **Recurrent and hybrid models** cannot remove positions from the middle of a state: the server
  saves state checkpoints (`llama_state_seq_get_data` with `PARTIAL_ONLY`) and restores the newest
  one older than the needed position, or processes the whole prompt again.

## 3. Sampler chain (`src/llama-sampler.cpp`, `common/sampling.cpp`)

Order of the default chain (`common_params_sampling::samplers`):

`logit_bias → penalties → DRY → top_n_sigma → top_k → typical → top_p → min_p → XTC → temperature → dist`

With `mirostat = 1|2` the chain is `logit_bias → temperature → mirostat` only.

The candidate array carries `(id, logit, p)`, a `sorted` flag and a `selected` index. Exact maths:

| Stage | What it does |
|---|---|
| logit bias | `logit += bias` for listed ids (`-inf` bans). |
| penalties | Over the last `penalty_last_n` accepted tokens (prompt included: the server accepts every prompt token into the sampler) with count `c`: `logit = logit <= 0 ? logit * repeat : logit / repeat`, then `logit -= c * freq + (c > 0) * present`. |
| DRY | Last `dry_penalty_last_n` tokens; the nearest sequence breaker limits the repeat length; a reverse Z-algorithm finds, for every earlier position, how long a suffix of the context ends there; the token that followed each repeat of length `L >= allowed_length` gets `logit -= multiplier * base^(L - allowed_length)` (exponent clamped so the power stays finite). Single-token breakers are never penalised. Defaults: off, base 1.75, allowed 2, breakers `\n : " *`. |
| top-n-sigma | `logit < max - n * std` becomes `-inf` (std over finite logits), then softmax with sorting. |
| top-k | `k <= 0` does nothing; else partial sort and keep `k`. |
| typical | Softmax (sorted), entropy `H`, sort by `|-ln p - H|`, keep until the cumulative `p > typ_p` (and `min_keep`). |
| top-p | Softmax over the current candidates (no re-sort), sort, keep until the cumulative `p >= top_p` (and `min_keep`). |
| min-p | Keep `logit >= max_logit + ln(min_p)` (same as `p >= min_p * p_max`), order kept when unsorted. |
| XTC | With chance `xtc_probability`, drop every candidate with `p >= threshold` except the least likely of them. |
| temperature | `logit /= T`; `T <= 0` keeps only the first largest logit. Dynamic: `T' = (T-Δ) + 2Δ * (H/H_max)^exponent`. |
| dist | `p = expf(logit - max)` with a double sum, one draw `u` of `std::uniform_real_distribution<double>` on `std::mt19937(seed)`, first index where the running sum reaches `u * sum`. |
| mirostat 1 | Estimate the Zipf exponent `s` from the top `m = 100`, `k = ((s-1) 2^μ / (1 - N^(1-s)))^(1/s)`, top-k, draw, `μ -= η (surprise - τ)`; `μ` starts at `2τ`. |
| mirostat 2 | Keep tokens with surprise `-log2 p <= μ` (at least one), draw, update `μ` the same way. |
| grammar | GBNF: candidates that break the grammar get `-inf`. Applied after the chain on the chosen token only; if it fails, the chain runs again with the grammar first. |

Every random stage owns its own `mt19937` seeded with the request seed.

## 4. Stop strings and UTF-8 in streaming (`tools/server/server-context.cpp`, `server-common.cpp`)

- `process_token` appends the token's text to `generated_text`. If the end of the text is a cut
  multi-byte character (`validate_utf8` looks at the last 4 bytes) nothing is sent yet.
- Full stop: search each stop string from `len - (stop_len + token_len)`. If found, cut the text
  there, finish with `stop_type = WORD`.
- Partial stop: if the end of the text is a prefix of a stop string (`string_find_partial_stop`),
  hold it back. Otherwise send everything after `n_sent_text`.
- Other ends: end-of-generation token (`EOS`), `n_predict`, out of context, `t_max_predict_ms`
  (after a new line), `n_indent`.
- `validate_utf8` only detects cut characters, not invalid bytes.

## 5. Chat templates (`src/llama-chat.cpp`, `common/chat.cpp`)

- `llama_chat_apply_template` recognises about 40 templates by name or by fragments of the Jinja
  text stored in the GGUF, and writes them in C++ (ChatML, Llama 2/3, Mistral, Gemma, Phi, ...).
- The server uses `common/chat.cpp` with a small Jinja interpreter (`common/jinja/`) to run the
  model's own template, plus parsers for reasoning blocks and tool calls.

## 6. Server: slots and continuous batching (`tools/server/`)

- `server_queue` receives tasks from HTTP threads; one loop (`update_slots`) owns the context.
- `n_parallel` slots, each with its own sampler, state machine (`IDLE → STARTED →
  PROCESSING_PROMPT → DONE_PROMPT → GENERATING`), prompt tokens and counters.
- Each turn: context shift where needed; one batch with the next token of every generating slot;
  then prompt tokens of waiting slots until `n_batch` is full (prompts are chunked); one
  `llama_decode`; sample every slot that has an output row; send partial results.
- `/metrics` (Prometheus): `prompt_tokens_total`, `prompt_seconds_total`, `tokens_predicted_total`,
  `tokens_predicted_seconds_total`, `n_decode_total`, `n_tokens_max`, `n_busy_slots_per_decode`,
  `prompt_tokens_seconds`, `predicted_tokens_seconds`, `requests_processing`, `requests_deferred`.
- Defaults that matter for safety: listens on 127.0.0.1, optional API keys, read/write timeouts of
  600 s, `n_predict = -1` (no limit unless set).

## 7. What IARA has, item by item

Before = the previous public version (12ef792). After = `main` with this work merged. Files are under `crates/`.

| Item | Before | After | Where |
|---|---|---|---|
| Batch API with sequence ids | **partial**: Qwen path on `main` decodes one sequence; the many-sequence engine is on an unmerged working branch (its kernels conflicted with `main`) | same for Qwen; BRASA serves up to 8 sequences per step | `iara-brasa/src/cache.rs` (`step` over slots), `iara-serve/src/bytes_sched.rs` |
| KV cache rewind | **have** (Qwen: `QuantModel::rewind`; BRASA: rebuild only) | same | `iara-serve/src/qmodel.rs` |
| Context shift | **partial**: BRASA rebuilds from the last half of the window when full; Qwen stops at the context end | same | `iara-brasa/src/cache.rs` |
| Prompt cache reuse across requests | **missing** (every request resets) | **have**: BRASA, a prompt that extends a slot's text reads only the new bytes (`--reuse-max`); Qwen quantised engine, `iara serve --prompt-reuse` rewinds to the longest common prefix (at least one token computed again, as llama.cpp) | `bytes_sched.rs`, `model_server.rs` (`run_generation`) |
| Shared prefixes between slots (`seq_cp`) | missing on `main` (the working branch copies 64-token parts) | missing for BRASA: the liquid state cannot be copied from the middle | — |
| State checkpoints for recurrent layers | missing | missing | — |
| Sampler: temperature, top-k, top-p | **have** (`sampling.rs`; temperature then top-k then top-p, xorshift) | **have**, llama.cpp order and maths, MT19937; used by `brasa generate`, the BRASA server and the Qwen server | `iara-serve/src/sampler.rs`, `generate.rs` (`GenerateConfig::sampling`) |
| Sampler: min-p, typical, top-n-sigma, XTC, dynamic temperature | **missing** | **have** | `sampler.rs` |
| Repetition / frequency / presence penalties | **missing** | **have** (prompt counted, as llama.cpp) | `sampler.rs` |
| DRY | **missing** | **have** (byte breakers exact; BPE breakers would need llama.cpp's overlap search) | `sampler.rs` |
| Mirostat 1 and 2 | **missing** | **have** | `sampler.rs` |
| Logit bias | **missing** | **have** | `sampler.rs` |
| Grammar (GBNF), JSON schema | missing | missing (refused with 400) | — |
| Configurable stage order (`samplers`) | missing | **have** | `sampler.rs` |
| Deterministic given a seed | have (xorshift) | have, same draws as llama.cpp for the same logits (ties excepted) | `sampler.rs` |
| Stop strings | **missing** on `main` (only one stop token id) | **have** in all three paths: earliest stop to complete, held while partial | `iara-serve/src/stream.rs`, `model_server.rs` (`complete_streaming`) |
| UTF-8-safe streaming | **partial** (Qwen: re-decode while the end is U+FFFD, up to 4 tokens; BRASA CLI writes raw bytes) | **have**: whole characters only, invalid bytes as U+FFFD exactly as a lossy decode of the whole answer | `stream.rs` |
| Chat templates | **have** for ChatML, Qwen3, Llama 2/3 (hard-coded); none for BRASA | + BRASA "Pergunta:/Resposta:" turns, as in the lessons | `brasa_server.rs` (`chat_prompt`) |
| Jinja templates from GGUF | missing | missing | — |
| Server slots, continuous batching | **missing** on `main` (one request at a time) | **have for BRASA** (1 to 8 slots, prompt bytes and generated bytes in one step) | `bytes_sched.rs`, `brasa_server.rs` |
| OpenAI chat/completions | **have** for Qwen (`server.rs`); none for BRASA | **have** for BRASA, with `stream`, `stop`, `stream_options.include_usage`, `cached_tokens` | `brasa_server.rs` |
| `/metrics` | missing on `main` | **have** for BRASA, llama.cpp names | `brasa_server.rs` |
| Request limits, timeouts, local-only by default | **partial** (127.0.0.1 default, 16 MB body, 30 s per read, `max_tokens` ≤ 8192; no header limits, CORS `*`, no Host check, a slow client blocked everyone) | both servers: 16 KiB head, 64 lines, 1 MiB body, 20 s to send a request, 64 connections being read, Host check on loopback without a key (DNS rebinding), any `Origin` refused, API key (`--api-key-file`/`IARA_API_KEY`) required beyond 127.0.0.1; BRASA also a queue of 32 and a deadline per answer | `brasa_server.rs`, `server.rs` (`serve`, `check_client`) |

The Qwen server (`iara serve`) now reads requests with the strict JSON reader (`\u00e9` is decoded; the old string search kept it as text), samples with the chain (old defaults kept: temperature 0.7, top-p 0.9, top-k 40, seed 42; greedy requests still take the GPU argmax path), applies `stop`, and reports `cached_tokens`. It still answers one request at a time.

## 8. Copies from the GPU per generated token

| Path | Before | After |
|---|---|---|
| BRASA `brasa generate`, cached | 1 copy of 256 floats per byte (`CachedGenerator::step`) | same: the chain reads the same host logits |
| BRASA server, N slots | — | 1 copy of `[slots, 256]` floats per step for all slots |
| Qwen greedy (`forward_argmax`) | 1 copy of one index | unchanged |
| Qwen sampled | 1 copy of the vocabulary's logits | same (the chain reads those logits) |

## 9. What is left, by value

1. Merge the many-sequence Qwen engine (on a working branch): it needs its own kernels and, when this was
   written, conflicted with 21 files of `main` (BRASA kernels and trainer). Then wire `sampler.rs` and `stream.rs`
   into its scheduler (it samples on the GPU with temperature, top-k and top-p only).
2. Prompt reuse for Qwen is opt-in (`--prompt-reuse`) until the GPU job shows that a prompt computed
   in two parts gives the same greedy text as one pass.
3. BRASA state checkpoints (the liquid state and scale sums at chosen positions), so a prompt that
   shares only a beginning with a slot (a fixed preamble) can reuse it, as llama.cpp does for
   recurrent models.
4. Grammar-constrained sampling (GBNF), log probabilities, `n > 1`.
