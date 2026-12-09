# arXiv Paper RAG: what was built and what the numbers say

Written on 2026-12-03. Every figure here comes from the reports committed under [eval/](eval/), and
[eval/README.md](eval/README.md) has the full tables, the commands that produced them and the per-question notes.

## Summary

The project answers questions about a fixed reading list of five arXiv papers on learning programs and task
structure from demonstrations; the app can also search arXiv and add any other paper to ask about, but every number
here is on those five. Each claim in an answer cites a paper, a section of it and a quote from the passage,
and a click on a citation opens the paper's PDF at that passage. On a set of 32 test questions:

- **Citations name the right place.** Answers cite the right papers (precision 0.97, recall 0.96) and, for 92% of
  the papers a question is about, a section that holds the answer.
- **Citations back what is said.** 99% of the quotes are word for word in the passage they cite. A second model
  call judges 87% of the cited (sentence, passage) pairs fully supported and 1% unsupported.
- **Searching again gives fuller answers.** Letting the model run follow-up searches raises the fully correct
  answers from 23 to 29 of 32, with citations as well supported.
- **Against PaperQA2** on the same papers and the same model, answers are about as often correct (29 against 28)
  and the citations are better supported (86% against 67% of pairs, 1% against 8% unsupported).
- **Reranking helps retrieval, and answers from one search.** A cross-encoder puts the right section first for 26
  questions against 21, and raises one-search answers from 23 to 28 fully correct. It adds nothing once the model
  searches again, and costs about 6 seconds a question.
- **A question costs about 4 cents** and takes about 9 seconds with one search, or 7 cents and 12.5 seconds when
  the model searches again, claim check included.
- **Every passage is found in its PDF.** The page and the highlight are found for all 380 passages of the five
  papers, and for 352 of the 354 quotes the model chose.

These numbers are provisional. The question labels and reference answers are a draft that nobody who knows the
papers has reviewed, both graders are Claude models, and each system was run once on 32 questions.
[Limits](#limits) says what that does and does not allow.

Not done yet: the app is not deployed anywhere public, and there is no demo video.

## The problem

A plain retrieval-augmented answer about a paper usually ends with a list of sources, and the reader cannot tell
which sentence came from where, or whether the source says it. The goal here was an answer a reader can check:
each sentence marked with the passage it rests on, the passage named by paper and section, and one click to see it
in the PDF.

The reading list is the CSC2626 Week 5 set that is on arXiv: Neural Programmer-Interpreters (NPI), Neural Task
Programming (NTP), TACO, GTI and Video PreTraining (VPT).

## How it works

1. **Parse the LaTeX source, not the PDF.** Each paper's source is read into a section tree, so every chunk of
   text knows its section path, such as "3 Model > 3.1 Inference". The five papers give 380 chunks.
2. **Search.** BM25 keyword scoring, optionally combined with multilingual-e5 embeddings (hybrid) and optionally
   reordered by a cross-encoder reranker.
3. **Search again.** In agentic mode, which is the default, the model sees the first results and can run up to 8
   follow-up searches, on the whole list or one paper, before the answer is written.
4. **Answer with quotes.** The model gets numbered passages and returns the answer with `[n]` markers and a quote
   from each passage it used.
5. **Check.** Each quote is looked for in its passage. Then a second model call grades every cited sentence
   against each passage it marks: supported, partial or unsupported.
6. **Find it in the PDF.** The quote is matched against the words of the PDF's pages, and the matching words'
   rectangles become the highlight.

There is a command line, a JSON API and a one-page web UI. [README.md](README.md) covers setup, the API and the
settings.

### An example

The question "What is the ACT program in NPI?" shows what the follow-up search is for. NPI defines ACT in the
middle of a long section, and keyword search does not put that passage in the first 8.

With one search, the answer is honest and empty:

> The passages do not describe an ACT program in NPI. [...] None of them names or defines a program called ACT.

In agentic mode the model searches the NPI paper for "ACT program primitive action" and then answers:

> In NPI, ACT is the special program that signals a low-level action to the environment, such as moving a pointer
> one step left or writing a value. By convention it does not call any further sub-programs [9]. Concrete actions,
> for example LEFT, RIGHT and WRITE in addition, are wrapped into this one general-purpose ACT program, which is
> shared across tasks. The NPI-generated arguments say which action to take [11]. [...]

Its four citations point at "3.1 Inference" (twice), "4.1 Task and environment descriptions > Addition" and
"6.1 Listing of learned programs". Each carries a quote that is in the cited passage, and the claim check marks all
four pairs supported.

## How it was measured

The test set has 32 questions: 5 about each paper and 7 that span two or three papers. Each has the papers and
sections that hold its answer, a few keywords, and a reference answer of one to four sentences.

| Measure | What it asks |
| --- | --- |
| Recall@k, MRR | Is a gold section among the first k search hits, and how high? No model call. |
| Citation precision and recall | Of the papers an answer cites, how many are gold; of the gold papers, how many it cites. The same at section level. |
| Quote found | Is the quote in the passage it cites? |
| Supported, unsupported | The claim check's verdicts on (sentence, passage) pairs. |
| Correct | Does the answer make every point of the reference answer? Graded by a second model, `claude-sonnet-5-5`. |
| Page found, highlight found | Is a passage found in its PDF, and do the words under the highlight spell it out? No model call. |

Answers were written by `claude-opus-5-5` at effort `medium`, for every system. No test in the repo's own test
suite calls a model or the network; the eval runs are separate and paid.

## Results

### Answers

| System | Citation precision | Citation recall | Section precision | Section recall | Quote found | Supported | Unsupported | Correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain (one search) | 0.97 | 0.96 | 0.59 | 0.92 | 0.99 | 0.87 | 0.01 | 0.72 |
| agentic (searches again) | 0.96 | 1.00 | 0.62 | 0.98 | 1.00 | 0.86 | 0.01 | 0.91 |
| PaperQA2 | 0.94 | 0.97 | n/a | n/a | n/a | 0.67 | 0.08 | 0.88 |

`plain` and `agentic` ran with BM25 search only, because the laptop used did not have the memory to hold the
embedder next to everything else. Hybrid search finds the right section first a little more often, so these two
rows are, if anything, slightly low.

### Searching again

`agentic` answers 29 of the 32 questions fully, against 23 for `plain`. It ran a follow-up search on 11 questions
(19 searches in all). It is graded higher than `plain` on 7 questions, and on each of them it had searched for the
point `plain` left out: the ACT definition above, the third paper in a three-paper comparison, a sampling rule, a
list of API names.

The extra searches do not cost citation quality: 86% of pairs supported against 87%, and 1% unsupported for both.
They do cost time and money: about 7 cents and 12.5 seconds a question against 4 cents and 9 seconds (median), and
up to 15 cents and 26 seconds when the model searches several times. Agentic mode is on by default since these
measurements: 6 to 8 more fully correct answers were judged worth 3 cents and 3.5 seconds a question.

### Against PaperQA2

[PaperQA2](https://github.com/Future-House/paper-qa) ran on the same five PDFs with the same model.

- **Correctness is level** with `agentic`: 28 of 32 against 29.
- **Its citations support less of what they are attached to**: 67% of pairs fully supported and 8% unsupported,
  spread over 16 of the 32 questions. Part of that is how it cites. It puts several 5,000-character passages after
  one sentence, so more of its pairs are a passage that covers only some of the sentence. Counted by sentence (at
  least one passage fully supports it) the figures are 92% for `plain`, 91% for `agentic` and 83% for PaperQA2: the
  gap narrows and does not close.
- **It cannot name a section.** Its citations point at spans of the PDF. Its answers are also about twice as long
  (248 words against 129 and 132).

Two fairness notes, one each way. PaperQA2 searched with the e5 embedder, while this project's two rows used
keyword search only. And PaperQA2 ran text-only at close to its default settings, without the `query:` and
`passage:` prefixes that embedder is trained with, so its search is somewhat weaker than it could be. The changes
its adapter makes are listed in [eval/README.md](eval/README.md#running-it).

### Retrieval and reranking

Share of questions with a gold section among the first k hits:

| Retriever | R@1 | R@3 | R@5 | R@8 | MRR |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.59 | 0.94 | 0.97 | 0.97 | 0.75 |
| hybrid | 0.66 | 0.94 | 0.97 | 1.00 | 0.79 |
| BM25 + rerank | 0.81 | 0.94 | 1.00 | 1.00 | 0.88 |
| hybrid + rerank | 0.81 | 0.97 | 1.00 | 1.00 | 0.89 |

The right paper is almost always found, because most questions name it. The right section first is the hard part,
and the reranker is what moves it: 26 of 32 questions against 21 for hybrid alone. With reranking, BM25 and hybrid
end up level, so on this set the cross-encoder matters more than the embedder.

A later run measured what that does to the answers (BM25 first stage, graded by the second model):

| System | Reranking | Fully correct | Median seconds | Cost per question |
| --- | --- | --- | --- | --- |
| plain | off | 23 of 32 | 9.1 | $0.039 |
| plain | on | 28 of 32 | 15.7 | $0.039 |
| agentic | off | 31 of 32 | 12.5 | $0.072 |
| agentic | on | 31 of 32 | 19.7 | $0.068 |

Reranking lifts one-search answers by 5 questions and leaves agentic answers where they were: searching again
already finds what the reranker would have promoted. It costs no API money, but about 6 seconds a question on a
CPU and a gigabyte more memory. Agentic search alone gives more for less waiting, so reranking stays off by default.
(The agentic row without reranking is a second run; the first, in the table above, was 29 of 32.)

### Time and cost

Measured on a third run of the 32 questions, claim check included, at list price:

| System | Median seconds | Slowest | Calls per question | Cost per question | All 32 questions |
| --- | --- | --- | --- | --- | --- |
| plain | 9.1 | 13.4 | 2.0 | $0.039 | $1.25 |
| agentic | 12.5 | 25.6 | 3.5 | $0.072 | $2.30 |

A public demo capped at 50 questions a day would cost about $2 a day with one search and under $4 with agentic
search.

The web page does not wait for the whole answer. It shows each follow-up search as the model runs it, the answer
text as it is written, and the claim check when that arrives. On one agentic question tried by hand, the first
search appeared after 2.6 seconds and the first words of the answer after 9, with everything finished at 15.4.

### LaTeX against PDF text

The same questions were run on plain PDF page text, to see what parsing LaTeX buys.

| Corpus | Gold text in top 3 | Gold text in top 8 | Citations on gold text (recall) | Supported | Correct |
| --- | --- | --- | --- | --- | --- |
| LaTeX | 30 of 32 | 31 of 32 | 0.92 | 0.87 | 23 of 32 |
| PDF text | 26 of 32 | 29 of 32 | 0.83 | 0.85 | 24 of 32 |

Retrieval and citation placement are somewhat better on LaTeX. The answers are not measurably better. What LaTeX
gives that page text cannot is the section itself: a PDF-text reference reads "p. 4" where the LaTeX one reads
"3.1 Inference". Since naming the section is in the project's goal, that is the case for parsing LaTeX, more than
answer quality is.

### Jump to passage

| Looked up | Lookups | Page found | Highlight found |
| --- | --- | --- | --- |
| Every passage, by its whole text | 380 | 1.00 | 1.00 |
| One sentence from every passage | 351 | 1.00 | 1.00 |
| The model's quotes, `plain` | 168 | 0.99 | 0.99 |
| The model's quotes, `agentic` | 186 | 0.99 | 0.99 |

The two quotes that find no page are a formula quoted on its own and a phrase the PDF prints differently
("7-DoF" against "7DoF"). In the app such a citation falls back to its passage, and every passage is found, so it
still opens the right page.

## What did not go as expected

- **Section precision is 0.6, and that is mostly the labels.** Each label names only the most specific section
  that holds the answer. Most of the citations outside it are other sections of the right paper, such as the
  introduction's summary of the same point, and the claim check rates them almost as well as the ones inside
  (82% against 89% supported for `plain`). The figure says how often an answer stays inside the labelled sections,
  not how often a citation is wrong.
- **Keyword hit was a poor measure of correctness.** It looks for exact strings and moved by 0.08 between two runs
  of the same system. Reference answers graded by a second model replaced it.
- **The claim check was one model grading itself.** Repeating it with a second model gave the same rates within
  0.03 for every system. The two agree on 93% of this project's pairs (kappa 0.67 and 0.73), and almost every
  disagreement is between "supported" and "partial".
- **A guess that turned out wrong.** The PDF text's lower recall looked like the cost of chunks without section
  titles. It is not: indexing the LaTeX chunks without their section paths leaves recall at 3, 5 and 8 unchanged
  and raises recall at 1 from 0.59 to 0.69. The index was left as it is, because one set of 32 draft labels is
  thin ground for changing it.
- **Highlights were silently missing.** The first version searched the PDF for the matched strings, and that
  search does not see through ligatures: 14% of sentence lookups opened the right page with nothing highlighted.
  Matching now runs on the page's own words and keeps their rectangles.

## Limits

- **The labels and reference answers are an unreviewed draft.** They were written from the parsed papers and
  checked by script. Until someone who knows the papers reviews them, every number here is provisional.
- **Both graders are Claude models**, and no person has graded a sample of the answers.
- **32 questions, few runs.** Repeat runs moved the citation and claim figures by up to 0.05. A gap of
  one or two questions between two systems means nothing; the 6 questions between `plain` and `agentic` probably do.
- **Five papers.** Nothing here says how the approach holds up on a larger or messier collection.
- **The answer runs used BM25 as the first stage**; hybrid search was not run for answers.
- **Cost and time were measured once**, for `plain` and `agentic` with and without the reranker; not for hybrid
  search or PaperQA2. The reranker's time is a laptop CPU figure.
- Equations and tables are kept as source text, which quotes poorly and is hard to find in the PDF.
- **Follow-up questions and added papers are not in the evaluation.** Both were tried by hand only. In one
  three-question conversation on the laptop the follow-ups were rewritten sensibly, cited passages from both the
  new and the earlier turns, and read the repeated part of the prompt from the cache (4,320 and then 7,061 tokens);
  the three turns cost 7.8, 7.5 and 1.4 cents.

## What is left

- Review of the 32 labels and reference answers by someone who knows the papers. `python -m app.review` writes a
  page for it, with each question beside the text of its gold sections.
- A public deployment. The container image builds and is tested in CI, and the server refuses to start without a
  token or spend limits; it needs a host and an API key with a spend cap.
- A demo video.
- Nothing on the defaults: agentic search is on (6 to 8 more fully correct answers than one search, for about 3
  cents and 3.5 seconds a question) and reranking is off (see above).
