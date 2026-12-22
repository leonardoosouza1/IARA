# Contracts of the CPU side

The HIP kernels do the arithmetic on the GPU. Rust on the CPU does the architecture: it builds
batches, checks sizes, reads and writes weights, loads the data and launches the kernels. The
bugs of that host code were all of one kind: a wrong size, a null buffer (RoPE), swapped halves,
two parameters sharing a gradient slot. This file writes down, for each public host function that
feeds a kernel or touches a file, what it needs (**pre**) and what it promises (**post**). Each
line names the check that enforces it and the test that tries to break it.

## How they are checked

Crate `iara-contract` (no dependencies):

| Macro | For | Debug and `cargo test` | Release |
|---|---|---|---|
| `contract!` | O(1) conditions on the program's own values | on (panics) | on; off with `--features iara-contract/cheap-off` |
| `contract_full!` | O(n) scans (layouts, lists of parameters) | on (panics) | off; on with `--features iara-contract/full` |
| `contract_nonnull!(n; a, b)` | device pointers that must be set when `n > 0` | as `contract!` | as `contract!` |
| `ensure!` | data from outside: files, JSON, text | always on: returns `Err` | always on |

`contract!` is for mistakes of the caller (a wrong size passed between our own functions):
the program stops with the condition and the values. `ensure!` is for input we do not control:
a hostile file must give an error, never a panic, a hang or an allocation from a length nobody
checked. `--features iara-contract/count` counts every evaluated check (`checks_run()`), to
measure the cost per training step.

Property tests use `iara_contract::TestRng` (xorshift, deterministic, no external crate): random
valid inputs for round trips, and `TestRng::damage` (truncate, flip a bit, plant `0`, `u64::MAX`,
`2^63`, `u32::MAX`, append garbage, swap runs) for hostile files. The file-reader tests of
`iara-ckpt` run under an allocator that refuses any single request above 256 MB, so a reader
that sizes a buffer from an unchecked length aborts the test instead of passing quietly.

Legend: ✔ = checked in code, (T) = property test with thousands of random cases, (t) = fixed
cases, `file:fn` = where. "Hostile" = must return an error or a value that keeps the
postconditions, never panic, never allocate from an unchecked length.

## iara-hip (launch wrappers, copies)

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `kernel::launch_kernel` (every launch) | args match the kernel's parameter list in count and kind; 1..=1024 threads per block; ≤ 64 KB shared; grid ≥ 1 in each dim **or an empty grid** | kernel queued, or `Err` with nothing launched on mismatch. **Rule: an empty grid (a zero dimension, i.e. `n = 0` items) is a no-op: `Ok`, no HIP call, counted in `empty_launch_count()`**. This one rule covers every caller that computes `n.div_ceil(b)` (74 sites without `.max(1)`); a kernel that must write something for `n = 0` (a sum of nothing) needs its caller to write it | ✔ `Args::matches` (existing), ✔ `contract!(launch_shape_ok)`; (T) `kernel::tests::launch_shapes` 20,000, (t) `an_empty_grid_is_a_no_op` |
| `kernel::grid_1d`, `launch_1d`, `GpuContext::launch_1d_kernel` | `block > 0`; the `int` index of `GS_LOOP` never wraps: its last increment reaches `n − 1 + grid·block`, so `n + grid·block ≤ 2^31` (`gs_loop_fits`) | `grid = min(ceil(n / block), max_grid_blocks())`, **0 for `n = 0`** (an empty launch, see above) | ✔ `contract!`; (t) `grid_1d_refuses_int_overflow` (exact bound: the largest `n` passes, `n + 1` and the old `n = i32::MAX` fail). `GS_LOOP_VEC4` kernels compute their own grids and are not covered by this bound |
| `Args::dim` | value fits `i32` | pushed as one 4-byte word | ✔ existing panic |
| `memory::hip_malloc<T>(n)` | — | `n * size_of::<T>()` does not wrap, else `Err` before any HIP call | ✔ `checked_mul`; (t) `malloc_byte_count_does_not_wrap` |
| `memory::hip_h2d`, `hip_d2h`, `hip_d2d`, `*_async`, `GpuContext::copy_d2d` | device pointer non-null when the length is > 0 | `len * size_of` bytes copied | ✔ `contract_nonnull!` |
| `GpuContext::copy_h2d/_d2h/_bytes/_i32/_u16` | as above (they call `hip_h2d`/`hip_d2h`) | as above | ✔ through `memory` |
| `GpuContext::rope_fwd`, `rope_bwd` | `data`, `cos_cache`, `sin_cache` non-null; `d_head` even and > 0; `batch·seq·heads·d_head/2 ≤ i32::MAX` | rotation in place | ✔ `rope_items` (`contract!` + `contract_nonnull!`) |
| `GpuContext::gemm_f32`, `gemm_f16` | `m, n, k` fit `i32` | C written | ✔ existing `try_from` errors |
| `GpuContext::launch_module_kernel`, `qinfer_launch` | as `launch_kernel` | as `launch_kernel` | ✔ through `launch_kernel` |
| `VramPool::alloc<T>(count)` | — | slice inside the pool or `Err` | existing checks (not changed) |

Not encoded (stated here so nobody assumes it): a raw `GpuPtr` carries no length, so the
wrappers cannot check that a buffer is *large enough*; that is the job of the owner of the
buffer (`ensure_batch` in BRASA, the arena below). Optional pointers (a null `bias`) are allowed
where the kernel says so, so there is no blanket non-null check on every pointer argument.

## iara-tensor

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `Tensor::zeros(shape, dtype)` | — | element and byte counts do not wrap, else `Err` before allocating | ✔ `checked_numel`; (t) `overflowing_shapes_are_refused` |
| `Tensor::from_raw_parts`, `from_pool_ptr` | `ptr` valid for the shape (caller, `unsafe`) | `len == max(1, product(shape))`, product does not wrap | ✔ panics on overflow |
| `Tensor::reshape` | same element count | shape and strides replaced, or `Err` (also when the new product wraps) | ✔; (t) |
| `Tensor::slice(offset, len)` | `offset + len ≤ self.len()`, computed without wrapping | sub-view | ✔ `checked_add`; (t) |
| `Tensor::upload_f32` | F32, `data.len() == self.len()` | device holds `data` | ✔ existing |

## iara-data (token loader)

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `TokenDataset::open(path, width)` | — | file size is a multiple of the token width, else `Err` | ✔ existing; (t) `loader_degenerate_sizes` |
| `TokenDataset::get_batch(i, b, t)` | — | every row is `t` consecutive tokens at a multiple of `t + 1`, target = input shifted by one, never past the file end | (T) `loader_covers_each_window_once` 1,500 files |
| `Dataset::num_batches(b, t)` | — | `ceil(samples / b)`, `0` for `b = 0` (no division by zero) | ✔ (fixed); (t) |
| `DataLoader` (shuffled or not) | — | one epoch serves each window exactly once; batch sizes sum to the sample count | (T) |

## iara-ckpt (checkpoint files)

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `SafetensorsFile::open` | — (hostile) | header inside the file (no wrap on a hostile length); one entry per name; `data_offsets` two non-negative integers with `start ≤ end`; `end - start == product(shape) · element size` (no wrap); every range inside the data section; strings decoded as UTF-8 (`\u` escapes and surrogate pairs); nesting ≤ 64 | ✔ `ensure`-style errors; (T) `safetensors_hostile` 5,000, (t) `safetensors_crafted` 14 hand-made headers |
| `SafetensorsFile::tensor_data(name)` | — | slice of exactly `byte_len()` bytes inside the mapping | follows from `open`; (T) |
| `CheckpointWriter::write_tensor` + `finish` | `data.len() == product(shape) · element size`; each name once | file + FNV sidecar; reading it back gives the same names, types, shapes and bytes | ✔ `ensure!` in `finish`; (T) `safetensors_round_trip` 2,000 (names with quotes, backslashes, tabs, `ç`, `名`), (t) `writer_refuses_what_cannot_round_trip` |
| `save_optimizer_state` | `m.len() == v.len()`; name ≤ 4 GB | atomic write | ✔ |
| `load_optimizer_state` | — (hostile) | parameter count backed by the file's bytes before reserving; lengths compared without adding; whole file consumed; bit-exact round trip (NaN included) | ✔ `ensure!`; (T) `optimizer_state_round_trip` 2,000, `optimizer_state_hostile` 5,000 + 3 crafted |
| `GgufFile::open`, `tensor_data`, `dequantize_to_f32`, `load_gguf` | — (hostile) | same rules as safetensors; `general.alignment` a power of two; dims ≤ 8; element count and byte size do not wrap and are whole blocks; arrays reserve ≤ bytes left; `dequantize_to_f32` returns exactly `n_elements` floats or `Err`, allocating only after the length check | tests written: `gguf_valid_files_open` 1,000, `gguf_hostile` 5,000, `gguf_crafted` 7, `dequantize_lengths` 20,000 (`crates/iara-ckpt/tests/contracts.rs`) |
| `verify_checkpoint` | — | `true` only if the sidecar hash matches the file | (T) inside the round trip |

## iara-brasa (model host code)

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `BrasaConfig::from_json` | — (hostile) | a config with non-zero sizes, `d_model % n_heads == 0`, `n_heads % n_kv_heads == 0`, finite `norm_eps > 0`, `tau_min ≤ tau_max`, each field once (a repeated field was silently ignored), quoted values read to their closing quote (paths may hold `,` and `}`), or `Err`; never a panic | (T) `config_hostile_json` 20,000, (t) `config_refuses_what_would_be_silently_ignored` |
| `BrasaConfig::to_json` (new) | config from `from_json` (fields JSON cannot name keep their `tiny` values) | `from_json(to_json(c)) == c` and `to_json` is a fixed point | (T) `config_round_trips_through_json` 20,000 |
| `ArchConfig::check(n, t)` | — | pieces fit `n` blocks and windows of `t` | existing |
| `BrasaModel::init_rope_cache` | head width even and > 0 | caches of `max_seq · d_head/2` | ✔ `contract!` |
| `ParamArena::relocate` + `BrasaModel::new` | parameters F32 | **every parameter has exactly one weight, gradient, m and v slot, at the same offset in the four buffers, inside them; no two parameters share or overlap a slot; names unique; `params()` fills the arena exactly** | ✔ `contracts::check_slots` via `contract_full!` in `check_arena` (once per model); (T) `contracts::tests::slots_property` 20,000 packed arenas, > 10,000 injected collisions all caught |
| `resume::layout` (checkpoint layout) | — | entries are disjoint slots inside the arena, one per name | ✔ `contract_full!(check_slots)` |
| `resume::Header::set` / `parse` | key non-empty, no `=`, `\n`, `\r` | `parse(text())` gives the pairs back (line breaks in values become `;`) | ✔ `contract!`; (T) `header_round_trip_property` 5,000 |
| `resume::write_state` / `read_state` | `scalars.len() == SCALARS`, `m.len() == v.len()` | **bytes written == bytes read back**; a file is accepted only if its length is exactly `16 + header + (SCALARS + 2n) · 4`; nothing allocated before that check; never a panic | ✔; (T) `state_file_round_trip_and_hostile` 3,000 (each with a damaged copy) |
| `Loaded::read` (resume) | — | weights F32 of each parameter's exact size; checksums of weights, m, v and scalars match | existing |
| **Resume at step N gives the same next loss as never stopping** | — | bit-identical continuation | GPU test `tests/gpu_checkpoint.rs` (in the queued GPU smoke) |
| `Loaded::newest` (which checkpoint `--resume` takes) | — | the newest step with both files that passes `Loaded::read`. **If a newer step is refused (damaged, incomplete pair, other shape), the default is an `Err` naming each refused file, the reason, and the newest usable step**; only `--resume-allow-older` (`BrasaTrainConfig::resume_allow_older`) takes the older step, with a WARNING per refused file, and `Loaded::refused` lists them | ✔; (t) `resume::tests::an_older_checkpoint_needs_the_flag` |
| Zero-element parameter (shape with a 0 dim) | — | stored as 0 bytes with its shape (`resume::stored_len`), in the resume weights file, `save_checkpoint` and `load_weights`; its 1-float device slot (`Tensor::len ≥ 1`) is padding and is not stored; its moments keep the slot length | ✔; (t) `resume::tests::a_zero_element_parameter_round_trips` (real safetensors reader). No model has such a parameter today |
| `BrasaModel::load_weights` | — | every tensor F32 with the model's shape (or the relabelled `embed_proj`), unknown tensors refused | existing `check_checkpoint` |
| `BrasaTrainer::load_checkpoint` (older format, no callers in the workspace) | — | **every check runs on the host before the first copy** (`check_checkpoint_fit`): each tensor F32 of exactly the parameter's stored size; optimizer moments matched by name and order, and **each `m`/`v` of exactly the slot length (a different length is an `Err`, no longer a silent skip)**. A refused file leaves the model untouched. Only a failing host-to-device copy in the middle can leave it half-loaded: that `Err` says so, and the trainer must be rebuilt or reloaded before training | ✔ (fixed); (t) `trainer::tests::checkpoint_fit_is_checked_before_any_copy` |
| `BrasaTrainer::save_checkpoint` (older format) | — | the `.optstate` holds the device moments; a failed read is `Err`, never zeros | ✔ (fixed) |
| `ByteDataset::num_samples`, `get_batch`, `fill_batch`, `ByteLoader` | — | windows of `t + 1` bytes at multiples of `t + 1`, never past the end, each sample once per epoch, in order; `batch_size = 0` gives no batches | (T) `byte_windows_cover_each_offset_once` 3,000, (t) `byte_windows_degenerate_sizes` |
| `SurpriseTable::save` / `load` | — | round trip; a damaged file is refused or read without a panic; **at least one empty slot**, so every lookup ends | ✔ (fixed); (T) `surprise_table_file` 3,000, (t) `full_table_is_refused` |
| `GemmPlan::parse` / `to_text` | — | `parse(to_text(p))` is `p`; any text parses or is refused without a panic | (T) `gemm_plan_text` 10,000 |
| `Cache::start/step/logits` (`cache.rs`) | slot < used; context not empty; one byte per slot; same batch buffers | — | existing `assert!`s |

## iara-brasa byte bank (`byte_memory.rs`)

The `.bmem` container: 4096-aligned blocks `INFO`, `TEXT`, `SARR` (suffix array, 5-byte entries) and
`PINS` (pin board, last, rewritten in place by `save_pins`). Tests: `cargo test -p iara-brasa --lib byte_memory`.

| Function | Pre | Post | Check / test |
|---|---|---|---|
| `build` / `sorted_starts` (suffix array) | text of < 2^40 bytes | `SARR` holds every word start exactly once, in suffix order, for any thread count | (T) `suffix_array_property` 1,000 random texts (4 alphabets, 1–4 threads) against brute force; (t) `suffix_order_matches_brute_force` |
| `probe(ix, q, i)` (search) | container from `build` | a probe's run range holds exactly the suffixes that start with the matched bytes, and the search stops only where no suffix continues | (T) `probe_ranges_are_exact` 150 containers × 20 queries |
| `read_blocks` | — (hostile) | every block's payload lies inside the file (a zero-length block may start past the end, as `write_block_header` leaves the final empty `PINS`), else `Err` | ✔ (fixed 3a4f8ca); (T) `hostile_containers` 3,000 damaged copies |
| `Index::open` | — (hostile) | `INFO` and `TEXT` inside the mapped prefix (which ends at `SARR`'s end); `SARR` a whole number of entries; text < 2^40 bytes; `PINS` the last block, after `SARR`; non-empty; the mapping never extends past the file (no SIGBUS), else `Err`, never a panic | ✔ (fixed); (T) `hostile_containers` |
| `Index::load_pins` | — (hostile) | the board length is compared with the bytes left in the file before allocating, else `Err` | ✔ (fixed); (T) `hostile_containers` |
| `Pins::encode` / `decode` | — | `decode(encode(p)) == p`; `decode` returns `None` for bytes `encode` did not write (every length checked against what is left; the whole input consumed) | ✔ (fixed); (T) `pin_board_round_trip_and_damage` 2,000 boards, each also damaged |
| Real banks | — | the banks built for the experiments (1 GB slices of the text, one of them shuffled) pass the new `Index::open` checks (blocks INFO, TEXT, SARR, PINS in that order, PINS empty) | checked on 2026-12-19 (header bytes only) |

Not encoded: the bank text is not checked against its suffix array on open (that is O(n log n));
a container whose `SARR` was rewritten with valid-looking but wrong entries opens and gives wrong ranges.

## What runs per training step, and what it costs

The BRASA step (`BrasaTrainer::train` → `issue_step` → `batched.rs`) launches its kernels through
`launch_module_kernel` → `launch_kernel`. Per launch the contract layer adds one `launch_shape_ok`
check (four compares and a product); the host copies of a window add `contract_nonnull!` checks. The
O(n) checks (`check_arena`, `layout`) run once per model or once per checkpoint, not per step, and
are off in release.

Cost of one O(1) check, measured on the CPU in release (`cargo test --release -p iara-contract --
--ignored --nocapture cost`, three runs on a Ryzen 7 5800X3D): 0.96-0.98 ns. A step therefore pays
about (launches + copies) x 1 ns. The 0.5 % budget of a 50 ms step is 250 us, i.e. 250,000 checks;
a step launches thousands of kernels at most, so the layer costs in the order of 0.01 % of a step.
With `recorded_step` (the default) the step replays a recorded graph and the launch wrappers, with
their checks, run only while recording. The count per step on the GPU comes from
`tests/gpu_contract_cost.rs` (built with `--features gpu-tests,iara-contract/count`).
