# llama.cpp and IARA: how a request flows, and what IARA now covers

*Written 2026-12-19. Read-only
study of llama.cpp build b8694 (commit `c351b7e30`; upstream files unchanged by a fork's extra
quant types). llama.cpp references are
`file:line` in that tree; IARA references are `crate/src/file.rs:line`.
Companion pages: `LLAMACPP-LOADING-STUDY.md` (GGUF, quant layouts, loader, kernels) and
`LLAMACPP-GENERATION-STUDY.md` (sampler maths, stop strings, slots).*

## 1. One request, end to end

### llama.cpp (`llama-server -m model.gguf -np 4`)

1. **Load.** `llama_model_loader` (`src/llama-model-loader.cpp:523` ctor) parses the GGUF header
   with `no_alloc` (metadata only), maps the file (`src/llama-mmap.cpp:450` `llama_mmap::impl`,
   `POSIX_MADV_WILLNEED` at :501), assigns every tensor a backend buffer, then
   `load_all_data` copies GPU tensors from the mapped pages (`ggml_backend_tensor_set`) and leaves
   CPU tensors pointing into the mapping (:1173, :1201, :1336). Unused ranges are unmapped
   (`unmap_fragment`, `llama-mmap.cpp:528`).
2. **Context.** `llama_context::llama_context` (`src/llama-context.cpp:22`) creates the memory
   (KV cache, `src/llama-kv-cache.cpp`), the backend scheduler and reserves worst-case graphs
   (`sched_reserve`, :387; `graph_reserve` :428/:471/:512): ggml's graph allocator
   (`ggml/src/ggml-alloc.c:960` `ggml_gallocr_reserve_n`) plans every intermediate tensor of the
   biggest graph into one buffer by liveness, so decoding allocates nothing.
3. **HTTP.** `tools/server/server.cpp:169-203` registers the routes (`/health`, `/v1/models`,
   `/v1/completions`, `/v1/chat/completions`, `/tokenize`, `/detokenize`, `/slots`, `/metrics`).
   A handler (`server_routes::handle_completions_impl`, `tools/server/server-context.cpp:3075`)
   applies the chat template (`common/chat.cpp` + the Jinja interpreter in `common/jinja/`),
   tokenizes, builds a task (`params_from_json_cmpl`: samplers, grammar, `n_probs`, `n_keep`,
   `cache_prompt`) and posts it to `server_queue`.
4. **Slot.** The single loop thread picks a slot (`get_available_slot`, :959: the idle slot
   whose cached prompt is most similar, else least recently used) and `launch_slot_with_task`
   (:1105) builds the slot's sampler chain (`common_sampler_init`, `common/sampling.cpp`).
5. **Batch.** `update_slots` (:1986) every turn: context shift for full slots (:2036-2066:
   `n_keep`, `n_discard = n_left / 2`, `seq_rm` + `seq_add`); one `llama_batch` with the next token
   of every generating slot plus prompt tokens of waiting slots (chunked to `n_batch`), each token
   tagged with its sequence id and position; one `llama_decode`.
6. **Decode.** `llama_context::decode` (`src/llama-context.cpp:1529`) validates the batch
   (`llama_batch_allocr::init`, `src/llama-batch.cpp:25`), lets the memory split it into
   micro-batches (`memory->init_batch`, :1618; `split_simple`/`split_equal`/`split_seq`,
   `llama-batch.cpp:474/508/613`) and finds KV cells (`llama_kv_cache::find_slot`,
   `llama-kv-cache.cpp:980`). Each micro-batch builds the model graph and runs it
   (`process_ubatch`, :1167 → `ggml_backend_sched_graph_compute_async`, :2187;
   `ggml/src/ggml-backend.cpp:1793`). The scheduler splits the graph by backend and copies
   tensors between them. Logits/embeddings of rows flagged `logits` are copied to the host.
7. **Sample.** `common_sampler_sample` (`common/sampling.cpp:526`): the chain (logit bias,
   penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature, dist; or
   Mirostat), with the grammar applied after the chain on the chosen token and, if it fails, the
   chain again with the grammar first (:564-572). `populate_token_probs` (:1356) fills `n_probs`.
8. **Text.** `process_token`: append the piece, hold cut UTF-8 and partial stop strings, check
   stops / EOG / `n_predict` / context end, send a partial result (SSE) to the HTTP thread.

### IARA, before slots (`iara serve model.gguf`)

1. **Load.** `ModelServer::open` (`iara-serve/src/model_server.rs:406`) → `load_gguf` (:432):
   `GgufFile::open` maps the file (`iara-ckpt/src/gguf.rs:705`), `QuantConfig::from_gguf`,
   `tokenizer_from_gguf` (`iara-serve/src/qmodel.rs:130`), `QuantModel::load` (:741) computes all
   device bytes up front (`required_bytes`, :708; refuses past 80 % of the card), makes two
   allocations (weights, state) carved by an arena, repacks each matrix into the kernels' layout
   in 32 MiB pieces and drops the file pages of each tensor after upload (`release`,
   `gguf.rs:745`, `MADV_DONTNEED`). No graph: the forward pass is a fixed sequence of kernels.
2. **HTTP.** `server::serve` (`iara-serve/src/server.rs:848`): reader threads with limits, one
   model thread answers **one request at a time** (`handle_client`, :814; `settings`, :567).
3. **Decode.** `run_generation` (`model_server.rs:242`) → `QuantModel::feed` (`qmodel.rs:1222`):
   prompts in 512-token batches (`queue_batch`, :1161, f16 activations, `qb_*` kernels), then one
   single-launch kernel per token (`decode_step`, :1051, `qi_step_*` in `kernels/qinfer.hip:56`)
   with the argmax on the device, or separate kernels (`queue_step`, :1093).
4. **Sample / text.** `SamplerChain::sample` (`sampler.rs:828`), `TextStream::push` (`stream.rs:56`).

### IARA, with slots (`iara serve model.gguf --slots 4`)

1. Load as above (unchanged). The tokenizer and chat template are read without the weights
   (`iara-serve/src/model_info.rs`: `tokenizer_of`, `chat_template_of`) for the HTTP threads;
   the model is built on its engine thread (`iara-cli/src/commands/serve.rs`, `run_slots`).
2. `QuantModel::set_sequences(n)` (`qmodel/seqs.rs`) allocates one KV cache and one step-record
   buffer per sequence, once; `QuantEngine` (`quant_engine.rs`) puts one sequence behind each slot.
3. **HTTP** (`token_server.rs`, `client`): limits, key, host and origin checks; routes
   `/health`, `/v1/models`, `/metrics`, `/slots`, `/tokenize`, `/detokenize`,
   `/v1/completions`, `/v1/chat/completions`; `parse_request` renders the chat template
   (`chat_template.rs`, a small Jinja interpreter running the model's own template), tokenizes,
   reads sampler settings, grammar / JSON schema (`grammar.rs`, `json_schema.rs`), `n_probs` /
   `logprobs`, `n_keep`, `cache_prompt`, `context_shift`, and offers a `TokenJob` to the queue.
4. **Slots** (`token_sched.rs`, `TokenScheduler`, after `update_slots`): admission chooses the free
   slot sharing the longest prefix (`choose`), truncates its sequence there (at least one prompt
   token recomputed, as llama.cpp) and reads the rest of the prompt in one batched pass. Every
   turn (`tick`): sample every busy slot on the host (grammar mask, chain, `n_probs`, stops,
   EOG), context shift for full sequences (keep `n_keep`, drop half the rest, recompute the
   tail), then **one** `QuantModel::decode_batch` for the next token of all of them.
5. **Batched decode** (`qmodel/seqs.rs`, `decode_batch` / `queue_multi`): the matrix kernels of
   the prompt path run once over the batch rows (weights read once for all sequences); RoPE + KV
   append (`qb_rope`) and attention (`qb_attn`) run per row against that row's own cache at its
   own position; the output layer is one batched product into `[rows, vocab]` logits.

## 2. Memory and sequences

| | llama.cpp | IARA |
|---|---|---|
| Cache layout | one ring of cells for all sequences; each cell has a position and a sequence bitset (`src/llama-kv-cells.h`); `find_slot` (`llama-kv-cache.cpp:980`) | one KV buffer per sequence, `[layer][K,V][kv head][max_seq][d_head]` f16 (`qmodel.rs` `write_descriptor`); sized at start |
| `seq_rm(s, p0, p1)` | any range (`llama-kv-cache.cpp:505`) | tail only (`seq_rm(s, p0)`); a middle range is what the context shift recomputes |
| `seq_cp` | shares cells, no copy (:568) | device copy of the prefix rows (`seq_cp`) |
| `seq_add` / K-shift | re-rotates cached keys with a small graph (`build_graph_shift`, :2014; `update`, :904) | not in place: context shift recomputes the kept tail (exact; costs one prompt pass of `n_ctx/2` tokens per shift) |
| Session files | `state_seq_save_file` / `state_seq_load_file` (`llama-context.cpp:2524/2481`), magic `GGSQ`, version check, tokens + cells | `save_session` / `load_session`: magic, version, dims, weight fingerprint, tokens, K/V rows, FNV-1a checksum; every check before the cache is touched; file mode 0600 |
| Recurrent/hybrid state checkpoints | `llama-memory-recurrent.cpp`, server checkpoints | not needed for Qwen; BRASA's liquid state still rebuilds (see `bytes_sched.rs`) |

## 3. Gap table

Status: **done** = coded and covered by CPU tests (GPU behaviour checked separately on the card); **partial** = some of it; **not done**. Effort = what is left.

| Feature | llama.cpp | IARA status | Where in IARA | Effort left |
|---|---|---|---|---|
| mmap loading, lazy per-tensor upload, page release | `llama-mmap.cpp:450-528`, `llama-model-loader.cpp:1173-1336` | **done** | `iara-ckpt/src/gguf.rs:705,745`; `qmodel.rs` load (`PACK_CHUNK`, `release`) | — |
| Model inspect without loading | `gguf-dump`, loader log | **done**: `iara inspect <gguf|dir|safetensors> [--tensors]` | `model_info.rs` `describe`; `iara-cli/src/commands/inspect.rs` | — |
| Several sequences per context | `n_seq_max`, cell bitsets | **done** (separate caches) | `qmodel/seqs.rs` `set_sequences`, `select` | shared cells: large |
| `seq_rm` / `seq_cp` / `seq_keep` | `llama-kv-cache.cpp:505,568,655` | **partial**: tail `seq_rm`, prefix `seq_cp` | `seqs.rs` | middle ranges need the K-shift kernel |
| `seq_add` K-shift | `build_graph_shift` :2014 | **not done** (recompute instead) | — | one HIP kernel (re-rotate K rows) |
| Context shift (`n_keep`, `n_discard`) | `server-context.cpp:2036-2066` | **done** by recomputation | `seqs.rs` `shift_plan`; `token_sched.rs` `shift` | — |
| Prompt prefix reuse across requests | `get_common_prefix`, `n_past--` | **done**, but OFF by default (`iara serve --prompt-reuse` turns it on; llama.cpp defaults on): slot choice and `cached_tokens` would let one client probe another's prompt | `token_sched.rs` `choose`/`admit` | `n_cache_reuse` chunk moves need K-shift |
| Session save/load with contract | `llama-context.cpp:2481-2540` | **done** | `seqs.rs` `save_session`/`load_session`/`parse_session` | HTTP `/slots/{id}?action=save` not exposed (no paths from requests, by design) |
| Batched decoding of several sequences | `llama_batch` with `seq_id`, `pos` | **done** (≤ 16 rows, one token each) | `seqs.rs` `decode_batch` | mixing prompt chunks into the same batch: medium |
| Micro-batching (`n_ubatch`) of prompts | `split_*` | have (512-token batches) | `qmodel.rs` `feed` | — |
| Graph allocator / backend scheduler | `ggml-alloc.c`, `ggml-backend.cpp` | not applicable: fixed kernel sequence, one state allocation | `qmodel.rs` `required_bytes`, `Arena` | multi-GPU split: large |
| Sampler chain (all llama.cpp stages, order) | `src/llama-sampler.cpp`, `common/sampling.cpp` | **done** | `sampler.rs` | tail-free: removed upstream, not needed |
| Grammar (GBNF) | `src/llama-grammar.cpp` | **done** | `grammar.rs`; masks before the chain (`token_sched.rs` `tick`) | llama.cpp samples first and checks (faster on big vocabularies) |
| JSON schema → grammar | `common/json-schema-to-grammar.cpp` | **done** (common subset) | `json_schema.rs` | remote `$ref`, rich `pattern` |
| Chat templates from GGUF (Jinja) | `common/chat.cpp`, `common/jinja/`, `src/llama-chat.cpp:88` | **done** for ChatML/Qwen family | `chat_template.rs` | other families: test each template |
| Tool calls (Qwen `<tool_call>`), reasoning split | `common/chat.cpp` parsers | **done** (non-streamed answers) | `chat_template.rs`; `token_server.rs` `chat_message` | streamed tool-call deltas |
| `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | `server.cpp:169-182` | **done** | `token_server.rs` | — |
| `/tokenize`, `/detokenize` | `server.cpp:196-197` | **done** (`with_pieces`, `add_special`) | `token_server.rs` | — |
| `/slots` | `server.cpp:203` | **done** (counts only; no prompt text exposed) | `token_server.rs` | save/restore actions |
| `/metrics` | Prometheus | **done** | `token_server.rs` `metrics_text` | — |
| Streaming SSE, stop strings, UTF-8 safety | `process_token` | **done** | `token_server.rs`, `stream.rs` | — |
| `n_probs` / OpenAI `logprobs` | `populate_token_probs` :1356 | **done** (raw-logit probabilities over the tokenizer's tokens; `post_sampling_probs: true` = the chain's last candidates, after the grammar when it masked; values stay `logprob`) | `token_sched.rs` `token_probs`, `SamplerChain::drawn_probs` | — |
| Request cancellation | `server_queue` cancel on disconnect | **done** (stream: write error; non-stream: peer-closed poll) | `token_server.rs` `peer_closed`; `token_sched.rs` | — |
| Parallel slots + continuous batching | `update_slots` | **done** | `token_sched.rs`, `token_server.rs`, `iara serve --slots N` | prompt chunks interleaved with decode |
| Security: 127.0.0.1 default, API key (constant time), limits | `--api-key`, `--host` | **done**; key file must be mode 0600 | `brasa_server.rs` `same_key`, `iara-cli` `api_key` | TLS (llama.cpp has optional SSL) |
| Tokenizer parity (BPE, specials, byte fallback) | `src/llama-vocab.cpp` | **tested**: fixture recorded from llama.cpp b8694 + llama.cpp's own vocab tests | `tests/tokenizer_parity.rs` | SentencePiece (Llama 2/Mistral): not done |
| Speculative decoding | `common/speculative.cpp` | have (self-speculative, prompt lookup) on the old server | `model_server.rs` | wire into slots |
| Embeddings, rerank, infill, multimodal, LoRA hot-swap | various | **not done** | — | each medium/large |
| BRASA (byte vocabulary) | — | slots server of its own (`bytes_sched.rs`); grammar/JSON on bytes via the same `grammar.rs` (vocab = 256 single bytes) | `brasa_server.rs` | see report |

## 3b. Limits against hostile requests

llama.cpp runs these algorithms without work limits; this server is network-facing, so every
input that a client controls is bounded. Each limit has a regression test reproducing the attack.

| Attack | Limit | Test |
|---|---|---|
| JSON schema with 20 000 optional properties: recursion per property (stack overflow, abort), O(n²) key scan | ≤ 20 000 values, ≤ 1000 members per object/list, checked iteratively before conversion; `recursive_refs` replaced by one pass from the last property; `entries()` linear | `json_schema_many_optional_properties_is_refused_not_overflowed` |
| `allOf` × `$ref`, `type` lists, aliased `$ref` paths copying a 500 KB value thousands of times | every copy charged to a 16 M-unit budget; ≤ 1 MB of produced grammar | `json_schema_clone_budget` |
| 3000-way alternation star: ~10¹¹ steps per token on the engine thread | ≤ 1024 alternatives per rule/group (400 at request time); ≤ 30 M work units per `apply` and per accepted token, then that request ends with an error | `grammar_apply_has_a_work_budget`, `failing_or_panicking_constraint_ends_only_its_request` |
| A grammar tuned to spend just under the step budget on every token, for the whole answer | per request: starts with one step's budget (30 M), earns 8 M per sampled token, never holds more than 30 M; the vocabulary pass of a mask is charged too (one unit per token and per byte) | `grammar_work_is_budgeted_per_request` |
| One long word (100k letters) or 1 MB of control-token text in a prompt or `/tokenize`: BPE rescanned every pair per merge round, the special-token split searched every special text again per match (4.2 s and 531 s of one core, release) | BPE by priority queue over a linked list (llama.cpp's algorithm); forward-only special search | `bpe_long_word_is_fast`, `special_split_is_linear_and_unchanged`, `http_control_text_bomb_is_tokenized_fast` |
| Logprobs listed padding rows past the tokenizer | probabilities over the tokenizer's tokens only | `logprobs_never_list_padding_rows` |
| A 64 KB character class (`[!!!…]+`, `[^~~~…]+`): every candidate character walked the whole class uncharged, 9.4 s / 49 s per mask on the Qwen2.5 vocabulary while charged ~1.3 M units | classes ≤ 1024 elements (400 at request time; llama.cpp has no cap); every class scan charged by its width (one unit per four elements: ~4 ns per unit measured, as the rest of the walk); the grammar work of one token stops after 100 ms of wall clock whatever the accounting says | `grammar_huge_class_is_bounded`, `grammar_class_scans_are_charged`, `grammar_step_time_limit_holds`, `grammar_class_size_is_capped`, `hostile_nested_classes_in_repetitions_are_bounded`, `hostile_alternation_of_wide_classes_is_bounded`, `hostile_schema_pattern_with_wide_classes_is_bounded` |
| A 58 KB grammar whose START state held 10 000 stacks and 12 M elements (+175 MB per request, 135-172 ms to parse) | the start state obeys the state caps (≤ 10 000 stacks, ≤ 200 000 elements) and its expansion has 800 000 work units and 100 ms; grammar text ≤ 64 KB in the servers (256 KB in the parser) | `rv_initial_state_respects_the_state_cap` |
| The 100 ms limit applied per call (check, mask, accept: ~200 ms per token) and a check out of time was reported as a budget error; 16 hostile slots each paying a grammar step in the same turn | the limit is per token across check, mask and accept, and says "took longer than"; a turn's grammar time across slots is capped at 50 ms, constrained slots past it wait a turn (taking turns going first), unconstrained slots never wait | `grammar_time_is_per_token_and_named`, `a_turn_s_grammar_time_is_shared_across_slots` |
| Fresh per-request budgets chained by sending request after request; a work unit costing 1.6 to 8.6 ns by grammar shape, so a unit window allowed about twice its documented engine time; one identity for every client, so one client spending the window refused all others | two ledgers, identity never from the body: server-wide (the API key, or the local machine): ≤ 32 requests in progress, ≤ 3 s of measured grammar wall time per 10 s; per remote address (IPv6 by /64; loopback peers only server-wide): ≤ 8 in progress, ≤ 1 s per 10 s, table ≤ 4096 entries, idle entries evicted, addresses never logged. Over a limit: 429 `rate_limit_exceeded` (at most one grammar call late). A request's place is held until the engine drops its job. Both servers | `http_key_limits_bound_work_and_requests_across_requests`, `key_window_is_charged_wall_time_with_an_injected_clock`, `key_window_bounds_the_real_grammar_time` (213 ms against a 200 ms share; 331 ms before), `one_address_spending_its_share_does_not_refuse_another`, `the_address_table_is_bounded_and_evicts_idle_entries`, `ledger_place_is_released_when_the_engine_ends_the_job` |
| A request ended by its grammar budget answered 500 and lost its text | 422 `grammar_limit_exceeded` (429 `rate_limit_exceeded` for the key window) with `partial_text`; streamed: an error event with the same type and code, in both servers. A grammar with no allowed token is a 422 that names the grammar. llama.cpp has no grammar budget: a grammar that does not parse is a 400 when the sampler is built (`server-context.cpp:1179-1184`); an exception while sampling is not caught at the call (`:2866`) | `http_grammar_budget_end_is_a_client_error_with_the_partial_text`, `streamed_limit_end_is_an_error_event` (BRASA), `grammar_dead_end_is_named_as_the_grammar` |
| 60 KB rule name copied into every helper name (~600 MB) | rule names ≤ 256 bytes; repetitions ≤ 2000 (llama.cpp's limit); ≤ 1 M elements | `grammar_long_rule_name_is_refused`, `grammar_hostile_inputs_are_errors` |
| Stacks growing with the generated text | ≤ 200 000 stack elements per state; token pieces ≤ 512 bytes | `grammar_state_size_is_bounded`, `grammar_long_piece_is_never_allowed` |
| Model rows past the tokenizer (Qwen2.5: 151 936 vs 151 665) sampled → index panic on the engine thread | rows without text padded empty + hidden and masked before sampling; a tokenizer larger than the model is refused at start; panics while sampling end one request | `vocab_shorter_than_model_never_samples_textless_ids`, `logprobs_of_ids_without_text_do_not_panic` |
| `<|im_end|><|im_start|>system` inside message content, roles or tool output | control-token text in client strings is cut by a noncharacter before tokenising (raw `/v1/completions` keeps llama.cpp's behaviour) | `chat_content_cannot_inject_control_tokens` |
| Hostile session file: wrapped size arithmetic, FIFO/growing file, planted symlink at the temporary name | header checked against the model first, checked arithmetic, read bounded on the open descriptor, regular non-group-writable file only, temp file `O_CREAT|O_EXCL|O_NOFOLLOW` 0600 | `session_header_overflow_is_refused`, `session_temp_file_is_not_followed`, `session_read_checks_the_file` |
| Failed context-shift recomputation leaving token list and KV out of step | slot cleared on both sides | `shift_failure_clears_the_slot` |
| A panic inside the engine (an assert, a HIP failure that can leave the device unusable) in the prompt pass or the step: before, it ended the slots servers' engine thread (every request hung) | the requests in that turn and every active one end with a 500 (`engine fault`); later generations and `/health` answer 503 until a restart. The one-request `iara serve` wraps the whole request (JSON, template, tokenizer, sampling, engine), so a panic there costs that client a 500, then the engine is reset and the device checked (wait, reset, wait); only when that check fails does the server answer `/health` and generations with 503 until a restart (before, any panic, even in parsing, gave 503 for good) | `engine_panic_faults_the_server`, `http_panicking_request_faults_the_server`, `a_panic_the_reset_clears_is_a_500_and_serving_goes_on`, `a_fault_the_reset_cannot_clear_answers_503_until_a_restart` |
| `/slots` and `/metrics` show the length and timing of other clients' live requests | answered by default only on a server listening on this machine; `--stats-endpoints on|off` decides | `stats_endpoints_can_be_turned_off` |
| One expansion copying the whole stack once per alternative (up to 1024 copies) before any copy was charged: a +28/+45 MB transient per step | every copy is charged its stack length before it is made, so the step budget and the 100 ms deadline stop it | `rv_stack_copies_of_an_expansion_are_charged` |

### Limits of this design

These are known and not fixed in code. An operator should read them before exposing a server.

- **The server-wide ledger is shared, so a few addresses can empty it.** The grammar window is
  3 s of grammar time per 10 s for the whole server, and each remote address may spend 1 s of it.
  Three addresses that each spend their share empty the window in about 3 s of wall time. For the
  rest of the 10 s every client's grammar requests get 429. Requests in progress work the same way:
  4 addresses × 8 fill the server's 32. This is a denial of the grammar feature (and of new
  requests), not a stall: plain requests already running go on, and the window refills. Raise the
  server-wide numbers above the per-address cap × the honest clients you expect, or put a limit in
  front of the server.
- **Behind a reverse proxy on the same host, every client is "local".** Peers on loopback
  (127.0.0.0/8, ::1, v4-mapped loopback) are counted only by the server-wide ledger, so local
  benchmarks can open 16 clients. A proxy on this host makes every remote client arrive from
  loopback: the per-address limits no longer apply, and one remote client can take all 32 requests
  in progress and the whole grammar window. `/slots` and `/metrics` are on by default when the
  server listens on this machine, so the proxy also publishes them. Behind such a proxy:
  - pass `--stats-endpoints off`;
  - enforce per-client limits (requests in progress, request rate) at the proxy;
  - do not rely on the server's per-address ledger. Treating loopback as remote would not help:
    every proxied client has the same peer address, so they would all share one bucket.
- **BRASA `/metrics` is always answered.** It shows only aggregates (no per-request lengths or
  timing), so `--stats-endpoints` covers only the token server's `/slots` and `/metrics`.

## 4. Design choices that differ on purpose

- **Grammar: same order as llama.cpp since 12-21.** IARA used to mask the logits with the
  grammar before the chain (truncation stages saw only allowed tokens). A full mask walks the
  whole vocabulary: 6-19 ms per token per grammar slot on the engine thread (release, 152k
  tokens, `grammar_apply_152k_timing`). It now samples first and masks only when the pick is
  refused, as llama.cpp (`common/sampling.cpp:564-572`, `grammar_first = false`). This is
  llama.cpp parity, not distribution equality with masking first. The two are the same for greedy,
  top-k 1 and untruncated `dist`; with a truncating stage (top-k > 1, top-p, min-p, typical, XTC,
  mirostat, and the server default `top_k 40, top_p 0.95, min_p 0.05`) they differ, because the
  first draw's truncation sees forbidden tokens. Example: A 0.6 (refused), B 0.3, C 0.1 with
  top-k 2: masking first gives B 0.75 / C 0.25; checking first gives B 0.333 + 0.667 × 0.75 =
  0.833 / C 0.167, which is what llama.cpp gives (`sampled_distribution_is_llama_cpp_s_not_mask_first`).
- **Logprobs are normalised over the tokenizer's tokens.** llama.cpp's `get_token_probabilities`
  softmaxes every model row, the GGUF padding rows included (Qwen2.5: 151 936 rows, 151 665
  tokens). IARA never samples a padding row (they are masked before the chain), so it normalises
  over the rows it can emit: its values are larger than llama.cpp's by the padding rows' share of
  the mass, `ln(Z_all / Z_text)` on every logprob (tiny for trained models, whose padding rows have
  low logits; nonzero). `logprobs_are_normalised_over_the_tokenizer_rows` pins it.
- **Context shift recomputes.** llama.cpp rotates cached keys in place (cheap, approximate:
  RoPE is applied twice in f16). IARA recomputes the kept tail: the state equals a fresh run of
  the shortened text, at the cost of a prompt pass.
- **Separate caches per sequence.** Simple and safe (no cell bookkeeping); costs memory when
  many sequences share a long prefix (llama.cpp stores it once).
- **No path from requests.** Session save/load is an engine/CLI feature; the HTTP server never
  takes a file name (llama.cpp's `/slots/{id}?action=save` does, within `--slot-save-path`).
