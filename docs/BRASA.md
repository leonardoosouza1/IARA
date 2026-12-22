# BRASA on IARA

BRASA (**B**yte-**R**aw **A**daptive **S**equence **A**rchitecture) is a language model that reads and writes raw
bytes. It has no tokenizer: its vocabulary is the 256 byte values. It was born on the IARA engine and is trained
from scratch with it, on Portuguese text.

> **BRASA has its own repository: [leonardoosouza1/BRASA](https://github.com/leonardoosouza1/BRASA)**, with its
> configurations, results and the byte-bank design. Start there to use the model or to see a complete model built on
> IARA. Its code stays here, in the `crates/iara-brasa` crate.

This page is the engine side: what the trainer measured, how the model learned to answer, the byte bank, the
comparison with published byte-level designs, and the research in progress. Speeds of training and generation are in
[PERFORMANCE.md](PERFORMANCE.md).

Contents:
[Error on unseen text](#error-on-unseen-text) ·
[BRASA V2 results](#brasa-v2-results) ·
[From continuing text to answering](#from-continuing-text-to-answering) ·
[Byte bank](#a-byte-bank-beside-the-model) ·
[Published byte-level designs](#published-byte-level-designs-against-brasa-at-94-m) ·
[The norm-gain defect](#a-defect-in-how-the-norms-start) ·
[Research in progress](#research-in-progress) ·
[Run it](#run-it) ·
[More documents](#more-documents)

## Error on unseen text

In bits per byte. Lower is better; `bzip2 -9` gets 2.40.

| Parameters | Text read | Card | Error |
|---|---|---|---|
| 9.4 M | 52 MB | RX 6750 XT | 1.890 |
| 9.4 M | 953 MB | MI300X | 1.532 |
| 118 M | 953 MB | MI300X | 1.443 |
| 171 M | 1.8 GB, paused at 9 % of the planned run (step 27,250 of 304,493) | MI300X | 1.394 |
| 177 M, **V2** | 5.5 GB, at 33 % of the planned run | MI300X | **1.227** |

These are single runs. Learning rate and batch differ between rows, and 10 % of the text of the last two models is
repeated passages. BRASA writes real words and mostly correct grammar, but its facts are often wrong and the text
loses the thread. It is a research model, not an assistant.

### Early architecture tests (9.4 M, 52 MB, three seeds)

Each arm at the best learning rate tried.

| Model | Parameters | Seed 1 | Seed 2 | Seed 3 | Mean gain |
|---|---|---|---|---|---|
| Baseline transformer | 9.4 M | 1.890 | 1.898 | 1.884 | |
| Same trained size, wider MLP | 12.6 M | 1.881 | 1.891 | 1.883 | 0.006 |
| Liquid layers + word-address dictionary | 12.6 M | **1.841** | **1.858** | **1.842** | 0.044 |

The wider MLP was best at the highest rate tried (4.8e-3), so its tuning is not closed. On a second held-out file
of 4 MB, scored in a separate review, the mean gain is 0.057 (0.051 against the equal-size
model), in 16 of 16 pieces for every seed. At seed 1, liquid layers alone give 0.038 with exactly the baseline's
parameter count, so they carry most of the gain. The dictionary also keeps a 403 MB table of counts.

*Liquid layers* replace attention in half of the blocks with a gated running summary, a close relative of published
hybrid models (Griffin, Jamba). The *dictionary* looks up what usually follows an address made of the previous
words, a relative of hashed n-gram embeddings.

**Does the gain survive more text?** On 52 MB the gap shrinks during training (about 0.20 at step 1,000, 0.044 at
the end). Same 9.4 M parameters, 953 MB of text, batch 64, learning rate 4.8e-3, one seed, first held-out file:

| Step | Baseline | Liquid layers | Difference |
|---|---|---|---|
| 1,000 | 1.948 | 1.888 | -0.060 |
| 4,000 | 1.742 | 1.688 | -0.054 |
| 8,000 | 1.622 | 1.587 | -0.035 |
| 12,000 | 1.546 | 1.516 | -0.030 |
| 14,524 (end) | 1.532 | **1.501** | **-0.032** |

The gain levels off near 0.03 from step 6,000 on. Not done: other learning rates at this batch size, more seeds,
the second held-out file, and the version with the dictionary.

### How far BRASA has come

| What | First version | Now | Gain |
|---|---|---|---|
| Error after about 1.8 GB of text, first model against V2 (bits per byte, second test text) | 1.242 | 1.164 | 6 % lower |
| Taught facts, asked in new words | 0.1 % | 75.5 % | closing runs with lessons |
| Conversation answers on topic and correct (strict judge) | 4.5 % | 30.7 % | 6.8x |

## BRASA V2 results

We tested new pieces one at a time on the 9.4 M model (953 MB of text), each against a tuned baseline, with three
seeds. All pieces are in `main`, off by default.

| Version | Error | Against the baseline |
|---|---|---|
| Baseline, window of 1,024 bytes | 1.304 | |
| Window of 4,096 bytes | 1.262 | -0.042 |
| Window of 4,096 + liquid layer beside the attention | 1.226 | -0.078 |
| Two reading scales + liquid layer | **1.219** | **-0.086** |

These errors use a second test text, so they do not compare with the first table. The large V2 (177 M) uses the
third row. Every seed, the pieces that gave nothing, and one gain we had first credited to the wrong piece (the two
scales, whose gain came from their longer window) are in the [changelog](../CHANGELOG.md#brasa-v2-results).

## From continuing text to answering

A model that only read text does not know how to answer. On 2026-12-17 we taught a copy of the V2 with short
lessons in Brazilian Portuguese:

| Exam, questions kept apart from the lessons | Before | After |
|---|---|---|
| Taught fact, asked in new words | 0.1 % | **66.2 %** |
| Answer is in the passage | 0 % | **93.3 %** |
| Says "I don't know" when the passage has no answer | 0 % | **98.0 %** |
| Fact never taught | 0 % | 20.2 % |

This is one run. The model still gets easy questions wrong ("7 plus 5" gives "7"), and two harder checks on an
earlier version failed. Real answers, failures and method: [Teaching BRASA to answer](BRASA-LEARNING-TO-ANSWER.md).

**Closing the V2 (2026-12-17).** Instead of one more pass of the same web text, the V2 finished on 3.6 GB of clean
Brazilian text with document ends marked, plus 5 % lessons, while the learning rate fell along a cosine to 1 % of its
peak (1.8e-5, the floor of the trainer's schedule; it did not reach zero).

| Exam | Reading only | Closed V2 |
|---|---|---|
| Error on held-out text (bits per byte) | 1.071 | **0.982** |
| Taught fact, asked in new words | 0.1 % | **72.5 %** |
| Answer is in the passage / says "I don't know" when it is not | 0 % / 0 % | **94.2 % / 96.4 %** |
| Stops by itself in conversation | 22 % | **100 %** |
| Conversation answer on topic and correct (strict judge) | 4.5 % | **27.3 %** |

**Reading longer, then closing again (2026-12-18).** The long V2 read on to step 202,000 (held-out error 0.978),
then got the same kind of closing run (16,000 steps on 1.2 GB, 10 % of it lessons and conversation, learning rate
falling to 1 % of its peak). Against the closed V2, in the same judge call: conversation answers on topic and correct
27.1 → **30.7 %**, taught facts 72.5 → **75.5 %**, never-taught 26.5 → 27.5 %, "I don't know" when the passage lacks
the answer 96.4 → **99.6 %**, answers from the passage 94.2 → **94.8 %**. One run each. This model is the best BRASA
so far. The long run itself stopped at step 216,000 of about 254,000 planned, when the rented MI300X was no longer
available; its cosine never reached the end.

**The strict judge** is Qwen2.5-7B with the reference answer, three separate marks and automatic failure for
answers that loop. Its own checks: the reference against itself 95.5 %, another question's reference 1.5 %, a
reference with a planted error 32 % and 37.5 % in the two calls quoted here (so it still lets about one error in
three pass). An earlier, lenient judge gave the closed V2 82 %.

## A byte bank beside the model

Experimental; the code is in `main`. The idea: keep the model small and let it learn to read and decide, while facts
live in a large bank of raw bytes it consults. The bank is context to navigate, not the truth. Commands:
[BYTE-BANK.md](BYTE-BANK.md).

- **The bank:** a suffix array over the word starts of 10.26 GB of Brazilian text, stored as one container of raw
  blocks (text, index, pins). It loads into the MI300X's memory in 0.8 s (18.25 GB) and answers a batch of questions
  in 0.3 to 0.4 ms each when 400 to 4,304 questions go together (one question alone: about 17 ms on that GPU, 1.4 ms
  on the CPU). Search on the GPU returns the same windows as on the CPU for 4,304 of 4,304 questions.
- **Pins and cached reading:** searches and the model's reading state are kept for reuse. Answers are
  byte-identical with and without them.

What we measured (closed V2, never-taught facts, every third exam row, a control that consults the bank with another
question):

| How the bank is used | Never-taught facts | Control | Conversations, strict judge |
|---|---|---|---|
| Not used | 26.5 % | | 27.3 % |
| Passage of 1,500 bytes in front of the question | 19.0 % | | 13.8 % |
| Short sentences shaped like answers | 28.3 % | 23.7 % | 28.3 % (control 28.8 %) |
| Bank as a second voice on every byte | 26.5 % | 26.5 % | 27.1 % |
| **Navigating from the question:** words found right after anchors like "capital do Paquistão," compete with BRASA's first word, a small learned gate picks | **31.3 %** | 25.0 % | no gain |

- The last row is the first gain over its control: 31 answers turned right, 6 turned wrong (sign test p = 4·10⁻⁵),
  with no loss on taught facts (73.1 %). Examples: "Cabul" became "Islamabad", "Vinicius de Moraes" became "Pedro
  Álvares Cabral".
- Why the others failed: a passage of web text is not an answer and the model either copies it or ignores it; a
  voice keyed on the last bytes written almost never sees the question (0.4 % of bytes). Fine-tuning on retrieved
  passages also gave no gain over its control.
- Limits: the right word is among the bank's 40 best candidates for only 26 % of questions, and conversation answers
  are explanations, where the bank does not help yet. One seed each.
- Facts added without training: 300 invented facts were written into a 1 GB bank and asked 600 ways. A later
  navigation version (working branch; 1 seed) answered 84.2 % of them (0.2 % without the bank), and declined 78 of
  100 questions about people who do not exist. This exam is easier than real facts: an invented name is a unique word
  in the bank. With common names the score is 71.3 %, below the bank alone (78.0 %).

## Published byte-level designs against BRASA, at 9.4 M

2026-12-18 and 19. We reimplemented the ideas of MegaByte (Yu et al., 2023) and SpaceByte (Slagle, 2024) inside the
same trainer and compared them with BRASA at about 9.4 M parameters: the same 273 MB of Portuguese text (4,164 steps
of 64 x 1,024 bytes), the same learning rate (4.8e-3; 2.4e-3 was worse for both published designs), and the same
held-out file read at the last step. Bits per byte, lower is better; speed is training bytes per second on the home
RX 6750 XT at step 4,100.

| Design | Parameters | Seeds | Held-out error | Training bytes/s |
|---|---|---|---|---|
| BRASA plain (one scale) | 9.15 M | 1 | 1.578 | 153,400 |
| **BRASA two scales, word cuts by a fixed rule** | 9.35 M | 3 | **1.532 ± 0.002** | 231,100 |
| SpaceByte (our reimplementation) | 9.15 M | 2 | 1.577 | 300,200 to 300,900 |
| SpaceByte + BRASA's liquid layer | 10.20 M | 2 | 1.541 ± 0.006 | 270,300 to 271,400 |
| MegaByte (our reimplementation) | 9.18 M | 1 | 1.615 | 329,100 |
| MegaByte + liquid layer | 9.71 M | 2 | 1.605 | 320,300 |

- At this size and length, none of the published designs beat BRASA's two scales in quality; both train faster.
- The liquid layer helped both published designs (SpaceByte 1.577 → 1.541, MegaByte 1.615 → 1.605), partly with
  more parameters.
- Small models, short runs, one text. All of these runs also carried the defect described next, and they have not
  been repeated without it.
- One correction we made on the way: our first table compared the new designs on a second held-out text and the
  controls on the first. The table above reads the same held-out line for every row.

## A defect in how the norms start

2026-12-21 and 22. While writing the CPU oracle we found that the gains of the block norms of BRASA never started
at 1. The initialiser gives 1 only to parameters whose name contains `norm`; the block norms are called `ln1`/`ln2`,
so their gains were drawn like weights: uniform in ±sqrt(3/d), about ±0.11 at d = 256, half of them negative. Every
BRASA so far, the 177 M models included, was trained this way. In the trained 177 M model the block gains still
average zero.

Plain 9.4 M BRASA, 4,164 steps, learning rate 4.8e-3, one seed, same held-out line:

| Gains of the block norms start | Weight decay on the gains | Held-out error |
|---|---|---|
| random, as so far (control) | yes | 1.578 |
| random, as so far | no (matrices only) | 1.577 |
| **at 1** | yes | **1.512** |
| at 1 | no | 1.525 |
| random size, all positive | yes | 1.574 |
| all 0.1 | yes | 1.575 |

- Starting the gains at 1 lowers the error by 0.066 bits per byte, as much as the best architecture change we have
  measured. The sign does not matter (all-positive gains of the same size give the control's result); the size
  does: a block whose gains are about 0.1 contributes almost nothing at the start, and the gains never catch up.
- One seed, one learning rate, one design. More seeds, a learning-rate sweep and the two-scale design are planned.
  `--norm-init ones` exists as an option on a working branch; the default in `main` has not changed yet.

## Research in progress

Each line is research that runs now, outside `main`, with no final result yet.

- **A notebook written only with validated facts.** The model would keep a key → value table of facts that passed
  a check, and read it when it answers. First step, with the best 177 M model frozen and the right record in front
  of the question: the best of six reading formats reaches 76.2 % (122 of 160), below the 80 % gate. The frozen
  model keeps its own guess about real people and places, because the reading lessons it learned from used invented
  names. The rule we use to build keys gives the same key for only 40.8 % of rephrased or inverted never-taught
  questions (72.3 % rephrased, 3.1 % inverted; a random word gives 29.9 %). Next: a reader trained to read records,
  and records written in both directions.
- **Selection instead of generation.** The bank proposes candidate answers and BRASA chooses. Our first scoring rule
  was biased toward the model's own word: on 700 questions about facts that exist only in the bank, the model alone
  got 86, the bank's first candidate 592, and our "choose word by word" arm 540, because it took a piece of the bank
  in only 10 of 700 answers (a short known name like "Dublin" beat the long, exact invented one). Unbiased scoring
  arms and an arm trained to select are planned; the trained arm's gradient check now passes.
- **A bridge to a frozen Qwen.** BRASA reads the answer of a frozen Qwen2.5-1.5B as a passage before the question.
  It helps where BRASA does not know (never-taught facts where Qwen's text holds the right answer: 77 → 136 of 245
  right) and hurts where it does (taught facts where Qwen's text is wrong: 244 → 134 of 397), because BRASA copies
  any text in front of it without judging it. Overall it lost (801 → 723 of 1,435). Next: consult Qwen only when
  BRASA is unsure of its own answer.
- **Word hooks as search anchors.** Weighting the words of a question by how rare they are in the bank and searching
  from the rarest one: on 536 real never-taught facts, the right answer is found 38.1 points above chance, against
  8.2 for the current navigation rule and 25.9 for a random word of the question, though it reads about ten times
  more text per question (118 against 12 KB). This is a CPU count of retrieval only, with no model in the loop.
- **Time scales and the project's laws.** Liquid neurons grouped by time scale, a state carried across windows, and
  the laws the author proposed for training (stress chooses what to learn, an energy account, sleep that
  consolidates a notebook, parts that die when they do not pay). The code is written and its GPU correctness gates
  pass; the first comparison runs are planned. No result yet.

## Run it

Train, resume, write and serve: [USAGE.md](USAGE.md#brasa). The fastest way to write with a trained model is
`iara brasa generate ... --fused step --device-pick` (2 kernel launches per byte instead of 123, off by default; speeds in
[PERFORMANCE.md](PERFORMANCE.md#6-brasa-generation-speed)).

## More documents

- [Teaching BRASA to answer](BRASA-LEARNING-TO-ANSWER.md): lessons, exams, real answers.
- [Byte bank](BYTE-BANK.md): build, search and navigation commands.
- [CPU oracle](BRASA-ORACLE.md): how the GPU engine is checked against a 64-bit model of BRASA.
- [Byte-model design notes](RESEARCH-BYTE-MODEL.md) and [experiment list](BRASA-EXPERIMENTS-TODO.md) (2026-12-14/15,
  the plan before the results above).
- The [BRASA repository](https://github.com/leonardoosouza1/BRASA): configurations, results, byte-bank design.
