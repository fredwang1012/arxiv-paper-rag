# Eval set

> **Draft for the owner to check.** The 32 questions, their gold labels and their reference answers in
> `questions.jsonl` were written from the parsed text of the papers and checked by script, but nobody who knows the
> papers has reviewed them yet. Fix any label or reference answer you disagree with before treating the numbers below
> as final. `python -m app.review` writes a page for that review: see [Reviewing the labels](#reviewing-the-labels).

The questions cover the CSC2626 Week 5 papers that are on arXiv:

| arXiv id | Paper |
| --- | --- |
| 1511.06279 | Neural Programmer-Interpreters (NPI), Reed & de Freitas 2015 |
| 1710.01813 | Neural Task Programming (NTP), Xu et al. 2017 |
| 1803.01840 | TACO: Learning Task Decomposition via Temporal Alignment for Control, Shiarlis et al. 2018 |
| 2003.06085 | Learning to Generalize Across Long-Horizon Tasks from Human Demonstrations (GTI), Mandlekar et al. 2020 |
| 2206.11795 | Video PreTraining (VPT), Baker et al. 2022 |

Motion Grammar (Dantam & Stilman) is on the reading list but not on arXiv, so it has no questions.

## Questions

One JSON object per line:

```json
{"id": "npi-core-stop", "type": "term", "question": "How does the NPI core decide when to stop ...?",
 "papers": ["1511.06279"], "sections": ["3 Model", "3.1 Inference"], "keywords": ["threshold", "call stack"],
 "answer": "The core outputs an end-of-program probability at every step. When it passes a threshold ..."}
```

- `papers`: the arXiv ids whose text answers the question.
- `sections`: section-title substrings, matched without case against the section's own title (the last part of its
  path, so `3 Model` matches the "3 Model" section but not its subsection "3 Model > 3.1 Inference"). A single-paper
  question gives a list; a cross-paper question gives a list per paper, `{"1511.06279": ["3.2 Training"], ...}`, and a
  hit counts only if its section is gold for its own paper. Labels name sections, never chunk ids, because chunk ids
  shift whenever the parser changes.
- `keywords`: 1 to 3 words a correct answer should contain. None may appear in the question text, so a keyword
  cannot be matched by an answer that only repeats the question.
- `answer`: the reference answer, one to four sentences saying what a correct answer has to say. It was written from
  the text of the gold sections and is what `app.judge` grades an answer against.
- `type`: `factual` (a fact or number), `method` (how something works), `term` (a named component or acronym, such
  as "the NPI core", "TACO's alignment", "ACT", "IDM") or `cross` (the answer spans several papers).

| Type | Count |
| --- | --- |
| factual | 12 |
| method | 6 |
| term | 7 |
| cross | 7 |
| **total** | **32** |

Each paper has 5 single-paper questions. The 7 cross-paper questions have 2 or 3 gold papers.

`tests/test_eval_set.py` checks every label against the downloaded papers:
- each section substring matches at least 1 and at most 3 sections of its paper
- each gold paper has a gold section that contains one of the keywords
- each keyword appears in the text of some gold section
- each question has a reference answer of 10 to 700 characters

It skips when `data/papers/` is absent.

### Reviewing the labels

```bash
py -3.12 -m uv run python -m app.review       # writes data/eval/label-review.html; open it in a browser
```

The page puts each question beside what a reviewer needs to check it:

- the full text of every section its labels select, with the keywords highlighted
- the titles of the paper's other sections, to spot one that should also be gold
- the reference answer
- how many gradings of the answer runs were fully correct against that reference, and the grader's reason for each
  one that was not (from `judge.json`, `judge-cost.json` and `judge-rerank.json`; `--judge` names other reports).
  A question the systems miss is where a wrong label or reference answer would show first, and a box at the top
  hides all the others.

Each question takes a verdict (fine, needs a change, not sure) and a note. They are kept in the browser, and
"Download my review" saves them as `label-review.json`. The changes then go into `questions.jsonl` by hand, and the
retrieval baseline and `app.judge` are run again.

The page needs the downloaded papers and makes no model call. It holds the papers' text, so it is written under
`data/`, which git ignores, and is not committed.

## Running it

The eval searches only the papers its questions name. Papers added to the library since (`python -m app.cli add`)
are left out, with a line saying which, so the numbers below do not move when the library grows.

```bash
py -3.12 -m uv run python -m app.evaluate                       # retrieval only, no LLM, free
EMBED=off RERANK=off py -3.12 -m uv run python -m app.evaluate --no-rerank   # keyword search only, about 0.2 GB
py -3.12 -m uv run python -m app.evaluate --k 1 3 5 8 --json out.json
py -3.12 -m uv run python -m app.evaluate --answers              # one LLM call per question, asks first
py -3.12 -m uv run python -m app.evaluate --answers --yes --json out.json
py -3.12 -m uv run python -m app.evaluate --answers --systems plain agentic          # compare two systems
py -3.12 -m uv run --no-sync --with paper-qa==2026.8.12 --with fhlmi==0.46.2 python -m app.evaluate --answers --systems paperqa2
py -3.12 -m uv run python -m app.evaluate --source pdf --answers --json out-pdf.json  # the same, on PDF page text
py -3.12 -m uv run python -m app.judge out.json --json judge.json                     # grade stored answers again
```

The `retrieval eval` workflow (`.github/workflows/eval.yml`) makes the first of these runs on GitHub, with the
embedder and the reranker. It starts when a pull request changes the parser, the chunker or the search, runs the
pull request's code and the code it would replace over the same downloaded papers, and lists every question whose
rank moved; both reports are kept with the run, and the pull request's is also printed in the log. It can also be
started by hand. It calls no model and costs nothing on a public repository.

The retrieval table always tries the `+rerank` rows, whatever `RERANK` says, and loading the reranker loads
PyTorch (a few GB of memory). `--no-rerank` leaves those rows out and never loads it; with `EMBED=off` and
`RERANK=off` as well, nothing in the run does, and it peaks at about 0.2 GB. `RERANK` still decides whether the
answers of `--answers` are reranked.

`--systems` picks what answers the questions; the answers JSON then holds one result per system, and the table one
row per system:

- `plain`: one search on the question, then the answer (the default).
- `agentic`: the same first search, then up to `AGENT_ROUNDS` turns of follow-up searches chosen by the model.
- `paperqa2`: [PaperQA2](https://github.com/Future-House/paper-qa)'s own agent over the same PDFs, with the same
  model (through LiteLLM), the same multilingual-e5 embedder and a local manifest, so it looks nothing up online. Its
  answer cites contexts by id; those become numbered passages and `[n]` markers, so citation precision and recall,
  keyword hits and the claim check are computed the same way. PaperQA2 does not quote, so its quote-found rate is
  n/a. paper-qa is not a project dependency: `uv run --with` adds it for that run only, and `--no-sync` keeps uv
  from removing the `embed` extra from the project's environment while it does. What the adapter
  (`app/paperqa2.py`) changes from PaperQA2's defaults, and why:
  - `fhlmi` (PaperQA2's LLM client) is pinned to 0.46.2. paper-qa 2026.8.12 calls a method that fhlmi 0.47 and
    later no longer have, so without the pin every question fails.
  - Text only. By default PaperQA2 also parses figures and tables and describes them with an OpenAI model; this
    project reads text only and the run has no OpenAI key.
  - No forced tool call. PaperQA2's agent sends `tool_choice="required"` on every turn, which `claude-opus-5-5`
    rejects, so the parameter is dropped and the model chooses its tools freely.
  - One embedder, one PDF at a time. PaperQA2 loads the embedding model again for every PDF and every query and
    keeps the copies: indexing passed 2.7 GB before the last of the five PDFs. With one shared copy a question
    peaks near 1.6 GB.
  - The claim check grades each claim against the source text of the context it cites (PaperQA2's chunks are
    5,000 characters, about seven times this project's), not against PaperQA2's own summary of that text.
  - A run whose agent raised an exception is recorded as an error. PaperQA2 itself answers "I cannot answer" in
    that case, which would otherwise count as a declined answer.
  - Not changed: PaperQA2 embeds without the `query:` / `passage:` prefixes that e5 models are trained with and
    that this project adds, so its dense search is somewhat weaker than it could be.

Hybrid retrieval is scored only when the optional embedder is installed
(`py -3.12 -m uv sync --extra embed`); otherwise the run says it skipped it. With the same extra, each retriever also
gets a `+rerank` row: its top `RERANK_DEPTH` (30) hits reordered by the cross-encoder `RERANK_MODEL`. These rows are
scored whatever `RERANK` is set to, so the comparison exists before reranking is turned on.

`--answers` needs `ANTHROPIC_API_KEY` (or an `ant auth login` profile). It prints the number of calls, the model and
the effort, and asks before spending anything unless `--yes` is given. The claim check adds up to one more call per
question, at `VERIFY_EFFORT` (default `low`); `--no-verify` skips it. The JSON is rewritten after every question
(default `data/eval/answers.json`), so an interrupted run keeps what it has. A refusal or a network failure is
recorded as that question's error and the run goes on; missing credentials stop the run after saving.

`--source pdf` is the parsing ablation. It builds a second corpus from the text PyMuPDF reads off each paper's PDF
pages, chunked the same way, and runs the same questions on it. Those chunks have a page number where the LaTeX
chunks have a section path, so the section level is left out and the gold-text level (see [Metrics](#metrics)) takes
its place. The corpus is BM25 only and is never cached, so the app's own index is left alone.

`python -m app.judge ANSWERS_JSON` grades the answers stored in an `--answers` report a second time, with another
model (`claude-sonnet-5-5` at effort `medium` unless `--model` and `--effort` say otherwise). It makes up to two
calls per answer: one grades the answer against the question's reference answer, the other repeats the claim check
on the passages saved in the report. Like `--answers` it prints the number of calls and asks first, writes its JSON
after every answer (default `data/eval/judge.json`), and `--no-correctness` or `--no-claims` skips one of the two.
A report without passage text (one written before passages were saved, or the copies kept in `eval/`) gets the
correctness grade only.

## Metrics

Retrieval (no LLM), over the top `max(k)` hits of each question:

- **Paper recall@k**: some gold paper is in the top k.
- **Section recall@k**: some hit in the top k has its own section title (the last part of its path) containing a gold
  substring for that hit's paper.
- **Gold-text recall@k**: some hit in the top k holds the text of a gold section. A hit counts when at least half of
  its three-word runs appear in the gold sections of its paper (as parsed from LaTeX), or when it holds at least
  half of one gold section's runs. This needs no section title, so it also scores PDF-text chunks and PaperQA2's
  contexts. On the LaTeX chunks it gives the same verdict as the section level for all 3,007 pairs of a question
  and a chunk of one of its gold papers (384 of them relevant).
- **MRR**: mean of 1 / rank of the first relevant hit (0 if none), for each level.
- **All gold papers@k** (cross-paper questions only): the share of questions where every gold paper appears in the
  top k.

Answers (`--answers`, k = 8 passages):

- **Citation precision** (paper precision): share of the cited papers that are gold (questions with no citations
  are left out).
- **Citation recall** (paper recall): share of the gold papers that are cited. An answer that says it cannot answer
  cites nothing and so counts as 0.
- **Section precision**: share of the distinct (paper, section) pairs an answer cites that are gold sections of a
  gold paper.
- **Section recall**: share of the gold papers that are cited in one of their gold sections.
- **Gold-text precision / recall**: the same two, judged by the text of each cited passage and not by its section
  title, with the gold-text rule above.
- **Quote found**: share of all citations whose quote was found in the cited passage.
- **Supported / Unsupported** (claim check, on unless `--no-verify`): each sentence of the answer is graded against
  every passage it marks, by a second model call. Supported is the share of graded (sentence, passage) pairs judged
  "supported"; Unsupported the share judged "unsupported" (the rest are "partial"). Pairs the check gave no verdict
  for are left out. A failed check is recorded on the question's row (`verify_error`) and does not make it an error.
- **Keyword hit**: share of a question's keywords that appear in the answer.
- **Cannot answer**: share of answers with no citations. The prompt tells the model to cite nothing when the passages
  do not answer the question, so this counts the answers where it said so.
- **Seconds**: wall-clock time from the question to the checked answer, claim check included, as a user of
  `/api/ask` with `verify` on would wait. Reported as the median and the slowest question.
- **Calls, input tokens, output tokens**: per question, summed over every API response (search rounds, answer and
  claim check), as the API reports them. Output tokens include the model's thinking.
- **Cost**: those tokens at the list prices in `PRICES` (`app/evaluate.py`), in US dollars, with no prompt caching
  or batch discount. PaperQA2 calls the model through its own client, so its rows have the time and no tokens.

Second grader (`app.judge`):

- **Correct / Partial / Incorrect**: the grader reads the question, the reference answer and the answer, and says
  whether the answer makes the reference's points. Detail beyond the reference is not held against an answer; a
  missing or contradicted point is.
- **Agreement**: share of (sentence, passage) pairs where the second grader's verdict is the same as the first
  claim check's. **Kappa** is Cohen's kappa on the same pairs: agreement beyond what the two graders' own rates
  would give by chance (0 is chance, 1 is full agreement).

## Baseline (retrieval)

Run on 2026-12-25 over 384 chunks from the 5 papers (all parsed from LaTeX), by the `retrieval eval` workflow on a
GitHub runner, with the `embed` extra installed (`intfloat/multilingual-e5-small`; `+rerank` rows use
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over the top 30):

```bash
py -3.12 -m uv run python -m app.evaluate --json eval/baseline.json
```

This run follows the LaTeX cleanup that turned accents, symbols, font switches, colours and footnotes into plain
text (index `SCHEMA` 4). Against the code before it (386 chunks, same run), one rank moved in the four retrievers:
hybrid now finds every gold paper of `x-behavioral-cloning` in its top 8. Every other number in the table is also
what the 2026-12-03 run gave over 380 chunks.

| Retriever | Level | R@1 | R@3 | R@5 | R@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | paper | 0.97 | 1.00 | 1.00 | 1.00 | 0.98 |
| bm25 | section | 0.59 | 0.94 | 0.97 | 0.97 | 0.75 |
| bm25 | all gold papers (7 cross) | 0.00 | 0.71 | 0.86 | 0.86 | n/a |
| hybrid | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid | section | 0.66 | 0.94 | 0.97 | 1.00 | 0.79 |
| hybrid | all gold papers (7 cross) | 0.00 | 0.71 | 0.86 | 1.00 | n/a |
| bm25+rerank | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bm25+rerank | section | 0.81 | 0.94 | 1.00 | 1.00 | 0.88 |
| bm25+rerank | all gold papers (7 cross) | 0.00 | 0.86 | 0.86 | 0.86 | n/a |
| hybrid+rerank | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid+rerank | section | 0.81 | 0.97 | 1.00 | 1.00 | 0.89 |
| hybrid+rerank | all gold papers (7 cross) | 0.00 | 0.86 | 0.86 | 0.86 | n/a |

Per-question ranks and hits are in `baseline.json`. The gold-text level gives the same ranks as the section rows on
these chunks, so its rows are left out of the table. Answer-level numbers are in
[Baseline (answers)](#baseline-answers); they and the tables after them were run on 2026-12-03, on that day's 380
chunks, and have not been run again.

How to read it:

- Paper recall is close to 1 because most questions name their paper ("NPI", "TACO", "VPT") and the paper's acronym
  appears throughout its own chunks. It says little about retrieval quality; section recall@1 is the number to watch.
- All gold papers@1 is 0 by construction: one hit cannot come from two papers. In the top 8, BM25 finds every gold
  paper for 6 of the 7 cross-paper questions. "How do TACO, GTI and VPT each use behavioral cloning?" never surfaces
  TACO, probably because TACO always writes "behavioural", which BM25 treats as a different word. Hybrid search
  reaches TACO for it at rank 8, and so finds every gold paper for all 7. With reranking TACO is found and GTI falls
  out of the top 8, so the `+rerank` rows stay at 6 of 7.
- Weak spots:
  - `npi-act` (what is the ACT program?) has no gold section in BM25's top 8 and only reaches rank 8 with hybrid. NPI's
    introduction and NTP's summary of NPI outrank NPI's own definition, which sits in the middle of the long
    "3.1 Inference" section.
  - `taco-dial` finds its gold section only at rank 5. The Dial domain is described in "5.3 Dial Domain", and the
    higher-ranked "5.3.1 Joint Space Dial Domain" chunks do not name the JACO arm or the PIN task.
  - The TACO method questions (`taco-sketch`, `taco-alignment`, `taco-stop`) find the right section only at rank 2,
    behind chunks that mention the same terms without defining them.
- Reranking fixes most of these. With hybrid+rerank the gold section is first for 26 of the 32 questions (21 without)
  and in the top 5 for all of them. `npi-act` moves from rank 8 to 1, `taco-dial` from 5 to 2, and `taco-sketch` and
  `taco-alignment` from 2 to 1. Against hybrid it moves 8 questions up and 4 down: `vpt-idm` (1 to 3),
  `x-behavioral-cloning` (1 to 2), `x-decomposition` (2 to 3) and `npi-training` (3 to 4).
- With reranking, BM25 and hybrid first stages end up almost level (section MRR 0.88 and 0.89), so on this set the
  cross-encoder matters more than the embedder.
- `RERANK` is still `off` by default. What reranking does to the answers and to response time is measured in
  [Reranking and the answers](#reranking-and-the-answers): it helps one-search answers, costs about 6 seconds a
  question on a CPU, and adds nothing to agentic search.

## Baseline (answers)

Run on 2026-12-03 on the same 32 questions, all systems with `claude-opus-5-5` at effort `medium` and the claim
check on (`claude-opus-5-5` at effort `low`). This is the second run of the day: the first is the one this section
used to report, and it is quoted below where the two differ. Per-question answers, citations and verdicts are in
`answers.json` (`plain`, `agentic`, `paperqa2`) and `answers-pdf.json` (`plain` on PDF page text, see
[LaTeX against PDF text](#latex-against-pdf-text)). A run also saves the text of every passage an answer points
at; the copies kept here name each passage (paper, chunk, section) and leave its text out, because PaperQA2's
contexts alone add up to nearly the whole of each paper, and the papers are not this repo's to republish.

| System | Model | Answered | Errors | Citation precision | Citation recall | Quote found | Supported | Unsupported | Keyword hit | Cannot answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | claude-opus-5-5 (medium) | 32 | 0 | 0.97 | 0.96 | 0.99 | 0.87 | 0.01 | 0.84 | 0.03 |
| agentic | claude-opus-5-5 (medium) | 32 | 0 | 0.96 | 1.00 | 1.00 | 0.86 | 0.01 | 0.79 | 0.00 |
| paperqa2 | claude-opus-5-5 (medium) | 32 | 0 | 0.94 | 0.97 | n/a | 0.67 | 0.08 | 0.78 | 0.00 |
| plain on PDF text | claude-opus-5-5 (medium) | 32 | 0 | 0.96 | 0.96 | 0.99 | 0.85 | 0.00 | 0.79 | 0.03 |

How the run was made:

- `plain` and `agentic` used BM25 search (`EMBED=off`), not hybrid: the laptop the run was made on did not have the
  memory to hold the embedder next to everything else. Hybrid finds the gold section first a little more often
  (0.66 against 0.59), so these two rows are, if anything, slightly low. Reranking was off.
- `paperqa2` ran with the settings listed under [Running it](#running-it) and peaked at 1.6 GB of memory.
- Each system was run once in this run. The first run of the day, and a third run of `plain` and `agentic` on
  2026-12-07 (see [Time and cost](#time-and-cost)), give an idea of how much a repeat moves the numbers:

  | System | Run | Citation precision | Citation recall | Supported | Unsupported | Keyword hit |
  | --- | --- | --- | --- | --- | --- | --- |
  | plain | 1 | 0.97 | 0.96 | 0.85 | 0.00 | 0.80 |
  | plain | 2 | 0.97 | 0.96 | 0.87 | 0.01 | 0.84 |
  | plain | 3 | 0.97 | 0.96 | 0.82 | 0.01 | 0.79 |
  | agentic | 1 | 0.93 | 1.00 | 0.86 | 0.01 | 0.85 |
  | agentic | 2 | 0.96 | 1.00 | 0.86 | 0.01 | 0.79 |
  | agentic | 3 | 0.93 | 1.00 | 0.82 | 0.00 | 0.84 |
  | paperqa2 | 1 | 0.95 | 0.98 | 0.64 | 0.08 | 0.70 |
  | paperqa2 | 2 | 0.94 | 0.97 | 0.67 | 0.08 | 0.78 |

  A repeat moves a number by up to 0.05 for the citation and claim figures and 0.08 for keyword hit, so a
  difference of that size between two systems means nothing. In each run `plain` and `agentic` are within 0.01 of
  each other on Supported, and both stay well above PaperQA2's 0.64 and 0.67.

How to read it:

- All of them cite the right papers. Precision below 1 is almost always the NTP paper cited for a question about
  NPI: NTP summarises NPI, so the citation is fair, and the labels list only NPI as gold. That is 2 questions for
  `plain`, 2 of 3 for `agentic` and 2 of 4 for `paperqa2`.
- Nearly every quote the model gave is in the passage it cites (167 of 168 for `plain`, 186 of 186 for
  `agentic`). The one that is not is a paper's title, quoted from the reference line and not from the passage.
- The claim check is where the systems differ. Of the (sentence, passage) pairs it graded, 87% (`plain`, 155 of
  179) and 86% (`agentic`, 158 of 183) are supported and nearly all the rest are partial: 2 pairs and 1 pair are
  unsupported. For `paperqa2`, 67% (264 of 396) are supported and 8% (33) are unsupported, spread over 16 of the 32
  questions.
- Part of that gap comes from how PaperQA2 cites. It writes the answer from its own summaries of 5,000-character
  spans and puts several of them after one sentence, so more of its pairs are a passage that covers only some of
  the sentence (1.4 passages per cited sentence against 1.1). Counted by sentence instead, a cited sentence has at
  least one passage that fully supports it in 92% of cases for `plain` (148 of 161), 91% for `agentic` (147 of
  161) and 83% for `paperqa2` (236 of 283). The gap narrows and does not close.
- `agentic` ran a follow-up search on 11 of the 32 questions (19 searches). Its clearest gain is `npi-act`: BM25
  does not put NPI's definition of the ACT program in the first 8 passages, `plain` says the passages do not
  describe it, and `agentic` searches the NPI paper for it and answers. It also finds the third paper for
  `x-behavioral-cloning`. That is the whole difference in citation recall (1.00 against 0.96).
- `paperqa2` writes about twice as much (248 words an answer against 129 and 132) and misses a gold paper on two
  questions: `x-supervision`, where it leaves out NTP, and `x-curriculum`, where it describes NPI's curriculum and
  says its sources do not name the paper that borrows it. `plain` and `agentic` both name NTP there.
- Keyword hit is the weakest of these measures: it looks for exact strings taken from this project's own parse of
  the papers, and a correct answer can use other words. It also moved the most between the two runs. Treat it as
  a rough signal, and less so for `paperqa2`, which reads the PDFs and not the LaTeX. The correctness grade below
  is the better measure of the same thing.

### Citations by level

A citation names a paper and a section, so it is scored at both levels, and a third time by the text of the cited
passage (see [Metrics](#metrics)):

| System | Paper precision | Paper recall | Section precision | Section recall | Gold-text precision | Gold-text recall |
| --- | --- | --- | --- | --- | --- | --- |
| plain | 0.97 | 0.96 | 0.59 | 0.92 | 0.61 | 0.92 |
| agentic | 0.96 | 1.00 | 0.62 | 0.98 | 0.65 | 0.98 |
| paperqa2 | 0.94 | 0.97 | n/a | n/a | 0.35 | 0.92 |
| plain on PDF text | 0.96 | 0.96 | n/a | n/a | 0.52 | 0.83 |

- **Section recall is high.** For 92% (`plain`) and 98% (`agentic`) of the gold papers, the answer cites the paper
  in one of its gold sections. `agentic` misses only on `x-supervision` and `x-behavioral-cloning`, where it cites
  a gold paper from another of its sections.
- **Section precision is about 0.6, and that is mostly the labels.** `plain` cites 96 distinct (paper, section)
  pairs and 46 are not gold: 26 are another section of the gold paper, 12 are its abstract, introduction or
  conclusion, 5 are a subsection or the parent of a gold section, and 3 are in another paper. For `agentic` it is
  50 of 104: 26, 14, 6 and 4. Each label names only the most specific section that holds the answer, so a
  sentence backed by the introduction's summary of the same point counts against precision. The claim check
  judges a citation by its content, and it rates the ones outside the gold sections almost as well as the ones
  inside: 82% supported against 89% for `plain` (50 of 61 pairs against 105 of 118) and 86% against 87% for
  `agentic` (55 of 64 against 103 of 119), with 2 and 1 unsupported. Section precision therefore says how often an
  answer stays inside the labelled sections, not how often a citation is wrong.
- **PaperQA2's gold-text precision is low (0.35) for a structural reason.** Its contexts are 5,000 characters,
  several sections long, so few of them are mostly gold-section text. Its gold-text recall (0.92) is level with
  `plain`.
- PaperQA2 and the PDF-text corpus have no section titles, so their section columns are n/a. That is itself a
  result for the criterion "cites the paper and the section": only the LaTeX corpus can name the section.

### Correctness against reference answers

`python -m app.judge` gave every stored answer to a second model, `claude-sonnet-5-5` at effort `medium`, with the
question and its reference answer (`eval/judge.json`, and `eval/judge-pdf.json` for the PDF-text run):

| System | Graded | Correct | Partial | Incorrect |
| --- | --- | --- | --- | --- |
| plain | 32 | 0.72 | 0.25 | 0.03 |
| agentic | 32 | 0.91 | 0.09 | 0.00 |
| paperqa2 | 32 | 0.88 | 0.12 | 0.00 |
| plain on PDF text | 32 | 0.75 | 0.19 | 0.06 |

- `agentic` (29 of 32, and 31 in run 3) and `paperqa2` (28) answer more questions fully than `plain` (23 in both
  runs). This is the clearest
  measured gain from searching again. `plain` works from one set of 8 passages; its one incorrect answer is
  `npi-act`, which it declined, and its 8 partial answers each leave out a point of the reference (TACO's part of
  `x-behavioral-cloning` and `x-decomposition`, GTI's robot arm in `x-real-robots`, why GCBC fails in
  `gti-baselines`, the sampling rule in `npi-training`, the API names in `ntp-apis`). `agentic` is graded higher
  than `plain` on 7 questions, and on every one of them it had run a follow-up search for the missing point.
- PaperQA2 is close to `agentic` on correctness while the claim check rates its citations lower. The two measure
  different things: its long answers make the reference's points, and more of its sentences cite a passage that
  backs only part of them. All four of its partial answers are cross-paper questions.
- `gti-gmm-prior` and `gti-pandakitchen` are partial for `plain`, `agentic` and the PDF-text run alike. The
  reference answers ask for a detail (uneven demonstration speed; which goal goes with which start) that the
  answers leave out, so these two may be the references asking too much.
- One grade is the grader's mistake. For `agentic` on `x-supervision` it took "NTP" in the reference for a
  different paper and marked a correct answer partial. With that corrected `agentic` would be 30 of 32. Nothing
  else was re-read by hand, so read these rates with a margin of a question or two each way.
- Read the table with its limits in mind: 32 questions, one run per system, reference answers that are an
  unreviewed draft written from the gold sections, and a grader that is another Claude model. A difference of
  one or two questions (0.03 to 0.06) between two rows means nothing; the 6 questions between `plain` and
  `agentic` probably do.

### Agreement between two graders

The claim check used to be one model grading its own citations. `app.judge` repeats it with a second model on the
same sentences and passages:

| System | Pairs | Supported, first | Supported, second | Unsupported, first | Unsupported, second | Agreement | Kappa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 179 | 0.87 | 0.89 | 0.01 | 0.01 | 0.93 | 0.67 |
| agentic | 183 | 0.86 | 0.86 | 0.01 | 0.01 | 0.93 | 0.73 |
| paperqa2 | 396 | 0.67 | 0.68 | 0.08 | 0.07 | 0.84 | 0.66 |
| plain on PDF text | 165 | 0.85 | 0.88 | 0.00 | 0.00 | 0.93 | 0.72 |

First is `claude-opus-5-5` at effort `low` (the model that also wrote the answers), second is `claude-sonnet-5-5`
at effort `medium`.

- The two graders give nearly the same rates for every system, so the comparison between systems does not depend
  on which of them grades: PaperQA2 is at 0.67 or 0.68 supported and this project's systems at 0.86 to 0.89.
- They agree on 93% of this project's pairs and 84% of PaperQA2's. Kappa is 0.66 to 0.73, which is usually read as
  substantial agreement and is well short of perfect: most pairs are "supported", so a high raw agreement is
  partly chance.
- Almost every disagreement is between "supported" and "partial" (12 of 13 for `plain`, 11 of 12 for `agentic`,
  52 of 64 for `paperqa2`). The two never disagree between "supported" and "unsupported" on this project's
  answers, and do so on 2 of PaperQA2's 396 pairs.
- What this does not settle: both graders are Claude models and may share blind spots. A sample graded by a
  person who knows the papers is still the real check, and it has not been done.

### Time and cost

These numbers are from before prompt caching. The agentic search now marks its rounds for Anthropic's cache
(`PROMPT_CACHE`), so a later round reads the earlier ones at a twentieth of the input price; a new run would cost
somewhat less for `agentic` and the same for `plain`. Reports written from now on count cached tokens in
`input_tokens`, give the part read from the cache as `cache_read_tokens`, and price both at the cache rates.

A third run of `plain` and `agentic`, on 2026-12-07 with the same settings as above, recorded how long each
question took and the tokens of every API call (`eval/cost.json`):

```bash
EMBED=off py -3.12 -m uv run python -m app.evaluate --answers --systems plain agentic --json eval/cost.json
```

| System | Median seconds | Slowest | Calls per question | Input tokens | Output tokens | Cost per question | Total cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 9.1 | 13.4 | 2.0 | 5,358 | 875 | $0.039 | $1.25 |
| agentic | 12.5 | 25.6 | 3.5 | 12,344 | 1,124 | $0.072 | $2.30 |

Seconds run from the question to the checked answer; the claim check is one of the calls. Cost is at list price
(`claude-opus-5-5`, $4 and $20 per million input and output tokens), with no prompt caching.

- **A `plain` question costs about 4 cents and takes about 9 seconds**: one answer call and one claim check. The
  dearest was 5.4 cents and the slowest 13.4 seconds; 27 of the 32 finished within 12.5 seconds.
- **`agentic` costs about 1.8 times as much and takes about 3.5 seconds longer.** Even when it searches no further
  it makes three calls, because the model first reads the opening results and decides: its 20 questions without
  a follow-up search cost 5.4 cents on average and took 10.7 seconds (median). The 12 with follow-up searches (19
  in all) cost 10 cents and took 17 seconds; `x-behavioral-cloning` was both the slowest (25.6 seconds) and the
  dearest (15 cents).
- **Against what it buys**: in run 2, `agentic` answered 29 of 32 questions fully against 23 for `plain`
  ([Correctness](#correctness-against-reference-answers)), and 31 in run 3. That is about 3 cents and 3.5 seconds
  more a question, and it is why `AGENTIC` is now `true` by default.
- **For a deployment**: 50 questions a day cost about $2 with `plain` and $3.60 with `agentic`, and no more than
  $7.50 even if every question cost as much as the dearest `agentic` one.
- Not measured: hybrid search's time (BM25 only) and PaperQA2, which calls the model through its own client. The
  reranker's time is in the next section. Times depend on the API's load at the moment and on the network; this
  is one run from one laptop.

### Reranking and the answers

The retrieval eval says the reranker puts the right section first more often (0.81 against 0.59 for BM25). A
fourth run, on 2026-12-08, asked whether that reaches the answers: the same questions, models and BM25 first
stage as run 3, with `RERANK=auto` (`eval/rerank.json`). `app.judge` then graded the answers of run 3 and of this
run against the reference answers (`eval/judge-cost.json`, `eval/judge-rerank.json`):

```bash
EMBED=off RERANK=auto py -3.12 -m uv run python -m app.evaluate --answers --systems plain agentic --json eval/rerank.json
py -3.12 -m uv run python -m app.judge eval/rerank.json --no-claims --json eval/judge-rerank.json
```

| System | Reranking | Correct | Partial | Incorrect | Section recall | Supported | Median seconds | Slowest | Cost per question |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | off (run 3) | 23 | 8 | 1 | 0.92 | 0.82 | 9.1 | 13.4 | $0.039 |
| plain | on | 28 | 3 | 1 | 0.98 | 0.89 | 15.7 | 22.3 | $0.039 |
| agentic | off (run 3) | 31 | 1 | 0 | 0.98 | 0.82 | 12.5 | 25.6 | $0.072 |
| agentic | on | 31 | 1 | 0 | 0.99 | 0.81 | 19.7 | 42.5 | $0.068 |

- **Reranking helps `plain`: 28 of 32 fully correct against 23.** Five answers move up (`npi-act`, which `plain`
  declines without it, `npi-training`, `gti-gmm-prior`, `gti-pandakitchen`, `x-real-robots`) and one moves down:
  `ntp-apis` goes from partial to incorrect. Neither answer finds the list of API names; without reranking it at
  least mentions `move_to`, and with it none of them. `plain` without reranking got the same grades, on the same
  9 questions, in runs 2 and 3, so a gain of 5 is more than a repeat run moves it.
- **It adds nothing to `agentic`: 31 of 32 both ways**, with one answer up and one down. Agentic search already
  finds the passages the reranker would have promoted, by searching again. (Run 2 graded `agentic` at 29 of 32;
  two answers that were partial there are correct in run 3, so its own repeat is worth about 2 questions.)
- **`agentic` without reranking beats `plain` with it**, 31 against 28.
- **It costs time, not money.** The cross-encoder runs on the machine, so the API cost is unchanged, but a
  question takes about 6 seconds longer with `plain` and 7 with `agentic` (median of the per-question
  differences), and the slowest `agentic` question took 42.5 seconds. Each search of 30 candidates took 4 to 7
  seconds here, on two CPU threads at low priority; a GPU or more cores would cut that, a small cloud instance
  would not.
- **It costs memory.** The run peaked at 1.53 GB against 0.53 GB without the reranker, and the reranker needs the
  `embed` extra, which is the 7 GB container image and not the 400 MB one.
- **So `RERANK` stays `off` by default.** `AGENTIC=true` buys more (31 against 28) for less waiting (3.5 seconds
  against 6) and no extra memory, and the two together are the slowest setting with nothing gained. Reranking is
  worth turning on where answers must stay at one model call: it costs 3.9 cents a question against 7 for
  `agentic`.
- Limits: one run, BM25 first stage only (hybrid with reranking was not run for answers), the same draft labels
  and reference answers, and a grader that is another Claude model. Claim support for `plain` is 0.89 against
  0.82, but its three earlier runs ranged from 0.82 to 0.87, so that is not counted as a gain.

## LaTeX against PDF text

The project parses each paper's LaTeX source instead of reading text off its PDF. `--source pdf` measures what that
buys, on the same questions with BM25 search and `plain` answers (435 PDF-text chunks against 380 from LaTeX):

| Corpus | Level | R@1 | R@3 | R@5 | R@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| LaTeX | paper | 0.97 | 1.00 | 1.00 | 1.00 | 0.98 |
| LaTeX | gold text | 0.59 | 0.94 | 0.97 | 0.97 | 0.75 |
| LaTeX | all gold papers (7 cross) | 0.00 | 0.71 | 0.86 | 0.86 | n/a |
| PDF text | paper | 0.97 | 0.97 | 1.00 | 1.00 | 0.97 |
| PDF text | gold text | 0.62 | 0.81 | 0.91 | 0.91 | 0.72 |
| PDF text | all gold papers (7 cross) | 0.00 | 0.71 | 0.71 | 0.86 | n/a |

| Corpus | Citation precision | Citation recall | Gold-text precision | Gold-text recall | Supported | Unsupported | Correct | Partial | Incorrect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LaTeX | 0.97 | 0.96 | 0.61 | 0.92 | 0.87 | 0.01 | 0.72 | 0.25 | 0.03 |
| PDF text | 0.96 | 0.96 | 0.52 | 0.83 | 0.85 | 0.00 | 0.75 | 0.19 | 0.06 |

What it shows:

- **Retrieval is somewhat better on LaTeX past the first hit.** The gold text is in the top 3 for 30 of the 32
  questions against 26, and in the top 8 for 31 against 29. At rank 1 the two are level (19 against 20). The two
  questions the PDF text misses, `npi-core-stop` and `npi-training`, have their gold text at rank 9: it is there,
  one place too low.
- **Citations land on the gold text more often with LaTeX**: gold-text recall 0.92 against 0.83, precision 0.61
  against 0.52. On PDF text 8 answers do not cite the gold text of one of their gold papers, against 4.
- **The answers are not measurably better.** Correctness is 23 of 32 on LaTeX and 24 of 32 on PDF text, claim
  support 0.87 and 0.85, citation recall the same. PDF text loses `vpt-diamond` (the answer does not find the
  2.5% rate) and gains `gti-baselines` and `x-real-robots`; all three are within what a second run changes.
- **What LaTeX gives that PDF text cannot is the section.** A PDF-text chunk knows its page and nothing else, so
  its reference reads "p. 4" where the LaTeX one reads "3.1 Inference". Naming the section is in the project's
  goal, and that, more than answer quality, is the measured case for parsing LaTeX.
- A check that came out against the first guess: the PDF text's lower recall is not because its chunks lack
  section titles in the index. Indexing the LaTeX chunks without their section paths leaves gold-text R@3, R@5
  and R@8 as they are and raises R@1 from 0.59 to 0.69 (MRR 0.75 to 0.81), with `taco-sketch`, `taco-dial` and
  `vpt-diamond` moving to rank 1. So on these labels the section path in the indexed text costs a little at rank
  1. It was left as it is: hybrid search and the reranker were not rerun without it, and one set of 32 draft
  labels is thin ground for changing the index.
- Limits: BM25 only on both sides, one run, the same 32 questions. The PDF corpus is plain page text from PyMuPDF
  with no layout repair; a PDF parser that rebuilds sections would be a stronger opponent than this one.

## Jump to passage

How often a cited passage is found in its paper's PDF. No LLM and no model: about half a minute on the five papers.

```bash
py -3.12 -m uv run python -m app.locate_eval --quotes eval/answers.json --json eval/locate.json
```

Every chunk is looked up twice, the two ways a citation is:

- **passage**: by the chunk's whole text. This is the fallback when a citation's quote is not found.
- **sentence**: by one sentence from the middle of the chunk (8 to 40 words), standing in for a model's quote.
  29 chunks have no such sentence.

`--quotes` adds the quotes a model chose: every quoted citation in an `--answers` report is looked up alone in its
paper's PDF (**quote**), without the passage to fall back on.

Run on 2026-12-03 over that day's 380 chunks:

| Paper | Lookup | Lookups | Page found | Page confirmed | Highlight found | Whole quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1511.06279 | passage | 55 | 1.00 | 0.98 | 1.00 | n/a |
| 1511.06279 | sentence | 53 | 1.00 | 1.00 | 1.00 | 0.66 |
| 1710.01813 | passage | 57 | 1.00 | 1.00 | 1.00 | n/a |
| 1710.01813 | sentence | 54 | 1.00 | 1.00 | 1.00 | 0.56 |
| 1803.01840 | passage | 66 | 1.00 | 1.00 | 1.00 | n/a |
| 1803.01840 | sentence | 65 | 1.00 | 1.00 | 1.00 | 0.57 |
| 2003.06085 | passage | 63 | 1.00 | 1.00 | 1.00 | n/a |
| 2003.06085 | sentence | 56 | 1.00 | 1.00 | 1.00 | 0.59 |
| 2206.11795 | passage | 139 | 1.00 | 1.00 | 1.00 | n/a |
| 2206.11795 | sentence | 123 | 1.00 | 1.00 | 1.00 | 0.62 |
| all | passage | 380 | 1.00 | 1.00 | 1.00 | n/a |
| all | sentence | 351 | 1.00 | 1.00 | 1.00 | 0.60 |

The quotes from the answer run above (`eval/answers.json`; PaperQA2 does not quote):

| System | Lookup | Lookups | Page found | Page confirmed | Highlight found | Whole quote |
| --- | --- | --- | --- | --- | --- | --- |
| plain | quote | 168 | 0.99 | 0.99 | 0.99 | 0.76 |
| agentic | quote | 186 | 0.99 | 0.99 | 0.99 | 0.75 |

- **Page found**: the lookup returned a page.
- **Page confirmed**: that page also holds the text by a second method, the share of the text's three-word runs on
  each page (a page counts with at least half the best page's share).
- **Highlight found**: the lookup returned rectangles, and the words drawn under them on the page spell out every
  matched string.
- **Whole quote**: the sentence matched in one piece. Otherwise the highlight covers the six-word windows of it that
  matched, which leaves out the words next to math, citations and references.

How to read it:

- Every lookup finds a page and a highlight. The one passage whose page is not confirmed, `1511.06279#c8`, starts
  on page 2 and continues on page 3: the lookup opens page 2, where it starts, and the second method prefers page 3,
  which holds more of it.
- Before this run the highlight was drawn by searching the PDF for the matched strings, and that search does not see
  through ligatures: a string with "fi" or "fl" in it found nothing. 48 of the 351 sentence lookups (14%) opened the
  right page with no highlight at all, and 8% of a passage's matched windows were left out of its highlight.
  Matching now runs on the page's own words and keeps their rectangles, so a match always has a highlight.
- One sentence lookup found no page before, because of the "?" the parser leaves for a figure reference. Those marks
  now break a window the way LaTeX commands do, and typographic quotes and dashes match their plain forms.
- 40% of the sentences do not match whole. Of those 140, about 110 contain math, a citation or a reference, which the
  PDF prints differently from the LaTeX source; the rest differ in spacing, in a hyphenated compound broken at a line
  end, or because the parser joined a caption to the sentence.
- The model's own quotes do better than the stand-in sentences: 352 of 354 find their page and highlight, and 76%
  (`plain`) and 75% (`agentic`) match whole against 60%. The quotes run from 4 to 45 words (median 17), and the model
  tends to pick prose. The 2 that find no page are an NTP formula quoted on its own, which the PDF prints nothing
  like the LaTeX source, and a phrase with "7-DoF" in it, which the PDF prints as "7DoF". In the app a quote that is
  not found falls back to its passage, and every passage is found, so these citations still open the right page with
  the whole passage highlighted.
- The highlight was also checked by eye in Chromium's PDF viewer, for a sentence with a ligature and a passage of
  six lines.

### Label history

The numbers moved three times, all on the same 32 questions; no question was reworded.

| Labels | BM25 section R@1 / R@8 / MRR | Hybrid section R@1 / R@8 / MRR |
| --- | --- | --- |
| 1. First draft | 0.59 / 0.94 / 0.73 | 0.62 / 0.97 / 0.76 |
| 2. Widened | 0.62 / 0.97 / 0.78 | 0.69 / 1.00 / 0.82 |
| 3. Tightened (current) | 0.59 / 0.97 / 0.75 | 0.66 / 1.00 / 0.79 |

1. The first draft matched substrings against the whole joined path, so a label like "3 Model" or "5 Experiments" also
   counted every subsection under it, and cross-paper labels were one shared list.
2. After the first run, four labels were widened to sections that answer the question but had been missed:
   - `vpt-kl-loss`: appendix G.1
   - `taco-sketch`: Conclusion
   - `gti-pandakitchen`: the PandaKitchen caption that the parser places in "Stage 2"
   - `x-decomposition`: NTP's Abstract, Introduction and Background

   That review looked only at misses, so it could only raise the numbers.
3. The labels were then tightened using only the paper text, never the retriever's output:
   - Substrings now match a section's own title.
   - Cross-paper questions name their gold sections per paper.
   - Each label names the most specific section whose text contains the answer.
   - The weakest keywords were replaced ("60" became "size 60", "20" became "native human interface", "stop" became "STOP action").

   The only rank that moved was `taco-dial`, from 1 to 5: its subsection "5.3.1 Joint Space Dial Domain" no longer counts.
