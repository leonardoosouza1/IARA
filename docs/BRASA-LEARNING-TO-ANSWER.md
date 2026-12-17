# Teaching BRASA to answer

*Measured on 2026-12-17 on one MI300X. One run per row: these are first results, not conclusions.*

BRASA had read 5 GB of Portuguese and its error kept falling, but it could answer almost nothing: 1 question right in 1,406.
It only continued text. Asked "Quem é você?" (who are you?), it repeated the question until it was cut off.
This page shows what changed when we taught it, and what still fails.

## The test

- **Starting point:** the 177 M parameter V2 at step 76,000 of 253,864. The long training run goes on separately; we teach a copy.
- **Lessons:** 22 MB of questions and answers in Brazilian Portuguese: facts, short passages with questions, stories, explanations and a few dialogues.
  Most were written by Qwen2.5-7B on the same MI300X and filtered by a second reading. In some, the right answer is "Não sei, o texto não diz" (I don't know, the text does not say).
- **Exam:** 1,406 questions about facts and 937 about short passages that are not in the lessons.
  We found 29 fact questions that were also in the lessons, word for word, and left them out. The scores moved by 1.0 point at most.
  The model writes the most likely answer and decides by itself where it ends.

## Results

| Exam | Before | Lessons only, rate 3e-4 | Lessons + web text, 3e-4 | Lessons + web text, 1e-3 |
|---|---|---|---|---|
| Taught fact, new wording (911) | 0.1 % | 27.4 % | 31.0 % | **66.2 %** |
| Fact never taught (495) | 0 % | 18.8 % | 17.6 % | 20.2 % |
| Answer is in the passage (690) | 0 % | 90.6 % | 90.0 % | **93.3 %** |
| Says "I don't know" when the passage has no answer (247) | 0 % | 91.1 % | 91.5 % | **98.0 %** |
| Error on ordinary text, bits per byte (lower is better) | 1.083 | 1.165 | 1.064 | 1.085 |

- With lessons alone the model got worse at ordinary Portuguese. Mixing in the same amount of web text avoided that.
- The learning rate mattered more than anything else we changed.
- Many of the "never taught" hits follow a rule, such as plurals. They do not show that it knows new facts.
- Three solved examples in the prompt did not help the untaught model: 5 right answers in 1,435, before we removed the repeated questions.

## What it says

Same questions, most likely answer, no selection of good cases. "After" is the last column above.

| Question | Before | After |
|---|---|---|
| Qual é a capital do Brasil? (capital of Brazil) | "A cidade de São Paulo", again and again *(wrong)* | Brasília. *(right, but this exact question was in the lessons)* |
| Quem é você? (who are you?) | repeats the question without end | Não sei, o texto não diz. *(an exam habit)* |
| Quem descobriu o Brasil? (who discovered Brazil?) | "A colonização do Brasil é uma colonização do passado", again and again | Dom Pedro II. *(wrong)* |
| Quanto é 7 mais 5? (7 plus 5) | a sentence about breast cancer, again and again | 7. *(wrong)* |
| Como se faz um bolo de cenoura? (how to make a carrot cake) | "A cenoura pode ser cultivada em vasos" (carrots grow in pots), three times | O chocolate. *(makes no sense)* |

It answers briefly and stops, but it cannot hold a conversation yet. Only 4 % of the lessons were dialogues.

## Two harder checks, both failed

We ran these on the first version only (lessons only).

1. **The wrong passage.** We swapped each passage for an unrelated one, so "I don't know" was the only right answer.
   It said so in 58 % of 690 questions; we had asked for at least 60 %. So part of the 91 % came from the kind of question, not from reading.
2. **Search, then read.** We searched 1.6 GB of Wikipedia with the words of the question and gave it the best paragraph.
   It got 123 of 600 right, against 141 without the search. Only 119 paragraphs held the answer. In those, it went from 25 % to 42 %; the others misled it.

## What we had missed

- The training text had no mark where a document ends, so the model never learned to stop.
- By a word count on a sample, about 10 % of the text was European Portuguese.
- We followed the error per byte and did not ask the model questions. The error fell while it could answer almost nothing.

## Next

- Running: lessons with real Wikipedia paragraphs and with wrong passages on purpose.
- Queued: everyday conversation, with 400 separate test questions.
- Ready: 10 GB of unread text for the next model, filtered for Brazilian Portuguese, with every document end marked.
- Later: a better search, so the model can look facts up instead of guessing.

## Run the exam

```bash
cargo run --release -p iara-brasa --example ask -- config.json weights.safetensors chat questions.txt
```

The file has one question per line. The other modes, `facts` and `reading`, are described at the top of
[`ask.rs`](../crates/iara-brasa/examples/ask.rs). The lessons, exam files and weights are not in this repository.
