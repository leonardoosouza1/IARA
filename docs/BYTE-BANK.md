# Byte bank (BRASA)

The byte bank is a large text indexed by the raw bytes of its word starts (a suffix array on
word starts). A question is searched by its own bytes, with no tokenizer, and BRASA reads or
navigates the windows it finds. The bank is context to navigate, not the truth.

Full description, design and results live in the BRASA repository:
<https://github.com/leonardoosouza1/BRASA/blob/main/docs/BYTE-BANK.md>

Code in this repository:

| File | What it does |
|---|---|
| `crates/iara-brasa/src/byte_memory.rs` | Container build, host and GPU search engines, pins |
| `kernels/byte_memory.hip` | GPU search kernels (`bm_probe` and friends) |
| `crates/iara-brasa/src/answer_memory.rs` | Answer-shaped search (sentences that define) |
| `crates/iara-brasa/src/bank_voice.rs` | The bank as a second voice while BRASA writes |
| `crates/iara-brasa/src/nav_voice.rs`, `nav_recall.rs` | Navigation from the question, learned gate |
| `crates/iara-brasa/examples/byte_memory.rs` | Build, verify and search tool |
| `crates/iara-brasa/examples/nav.rs` | Navigation voice: check, tune, chat and facts exam |
| `crates/iara-brasa/examples/ask.rs`, `voice.rs` | Questions with passages from the bank; bank voice |

## Usage

Build the tools (needs ROCm and `hipcc`; set `IARA_GPU_ARCH` for a non-default GPU):

```bash
cargo build --release -p iara-brasa --examples
```

All file paths are arguments or environment variables; nothing has a machine default.

### Build the bank

```bash
# TEXT: a plain UTF-8 text file. CONTAINER: the output file (text + index).
target/release/examples/byte_memory build TEXT CONTAINER [THREADS]

# Optional check: every entry is a word start, entries are in suffix order.
target/release/examples/byte_memory verify CONTAINER
```

### Search

```bash
# QUESTIONS: one question per line, or a facts TSV
# (header row, then: set, kind, key, question, accepted answers separated by `;`).
target/release/examples/byte_memory search CONTAINER QUESTIONS OUT_PREFIX [host|gpu|both]
```

Writes `OUT_PREFIX.windows` (what was read for each question) and prints timings; `both`
checks that the host and GPU engines agree. With a TSV it also reports how often the accepted
answer is inside the passage.

Environment: `HALF` (300), `CAP` (200), `BUDGET` (1500) search settings; `THREADS` (host
engine); `SINGLE` (50, questions timed one by one); `SECOND` (a second question file searched
after the first); `SAVE_PINS=1` (keep the pin board in the container).

### Navigation exam (facts)

```bash
# CONFIG.json and WEIGHTS.safetensors: a BRASA model. EXAM.tsv: facts TSV as above.
target/release/examples/nav CONFIG.json WEIGHTS.safetensors facts CONTAINER EXAM.tsv RULE LMIN EVERY TRACE_OUT > NAME.facts
```

- `RULE`: `off` | `fixed:W` | `gar:WMAX,L0,K,HMAX,THETA` | `gate:PATH` | `gate2:PATH`.
- `LMIN`: minimum match length in bytes for the bank voice.
- `EVERY`: take every N-th exam row (`1` = all).
- Prints `RIGHT`/`wrong` per row and `TOTAL` lines per group; `TRACE_OUT` gets the per-byte trace.
- `SHIFT=1`: control run; every bank key of question i comes from question (i + n/2) % n.
- Other environment: `THREADS` (8), `ANCHORS` (1), `WORDS_K` (40).

Other `nav` modes: `check CONTAINER PAIRS.txt`, `tune CONTAINER OUTDIR`,
`chat CONTAINER QUESTIONS.txt RULE LMIN TRACE_OUT > NAME.talk`. The modes that train or tune
read their data files from required environment variables (`HELDOUT`, `TRAIN_FACTS`,
`TRAIN_EXPLAIN`, `EXAM`, `CHAT_TEST`, `CHAT_TRAIN`, `UNCONF`) and exit with an error naming the
variable when one is missing.

### Tests

```bash
cargo test -p iara-brasa --release byte_memory
```

The `byte_memory` unit tests compare the index and the search against brute force.
