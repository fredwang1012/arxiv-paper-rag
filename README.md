# arXiv Paper RAG

Ask a question about a set of arXiv papers and get an answer where every claim cites the exact paper and section,
for example "[2] Reed & de Freitas 2015, §3.1 Inference". The set starts as a fixed reading list, the CSC2626 Week 5
papers on learning programs and task structure from demonstrations, and any other arXiv paper can be found and
added. Papers are fetched from arXiv, parsed from their LaTeX source, chunked by section and searched with BM25 plus
optional embeddings. The answer comes from the Anthropic API.

Motion Grammar (Dantam & Stilman) is on the course list but is not on arXiv, so it is not in the reading list here.

[WRITEUP.md](WRITEUP.md) is the short account of what was built and what the evaluation found.

## Features

- **Citations to the section.** Each answer has numbered references: authors and year, title, section path, and a
  short quote from the passage.
- **Quotes are checked.** The model must quote the passage it cites. A quote that is not found in that passage is
  marked with a warning, and so is a `[n]` (or `[n, m]`, `[n-m]`) in the text that has no matching citation, or a
  citation whose passage number is never marked in the text.
- **Claims are checked.** A second model call grades every cited sentence against each passage it marks:
  supported, partial or unsupported, with a one-line reason. A quote can be in the passage while the sentence
  around it says more than the passage does; this catches that.
- **Jump to the passage.** Each citation is looked up in the paper's PDF. The CLI prints its page; on the web page,
  "Open PDF at p. N" opens the PDF at that page with the passage highlighted. On the five papers the page and the
  highlight are found for every passage ([numbers](eval/README.md#jump-to-passage)). On the page every `[n]` in an
  answer is a link to the quote it cites, listed with that link under the references.
- **Any arXiv paper.** Search arXiv by title, keywords or its own query syntax, from the page or the command line,
  and add a result (or an id or link you paste) to the library: it is downloaded, parsed and indexed in about 10
  seconds, and questions can cite it at once. Added papers can be removed again; the reading list's own stay.
- **A daily digest.** The papers newly submitted to the arXiv categories you choose, optionally only those about
  some keywords, from the command line or the web page; each can be added with one click. A digest starts where
  the last one ended, so a weekend or a missed day loses nothing.
- **Agentic search.** The model sees the first results and runs up to 8 follow-up searches of its own, on the
  whole list or one paper, before the answer is written. On by default; `--no-agentic` (or `AGENTIC=false`)
  answers from one search. In the eval it answers 29 and 31 of the 32 questions fully in two runs, against 23 for
  one search, for about 3 cents and 3.5 seconds more a question
  ([numbers](eval/README.md#correctness-against-reference-answers)).
- **Hybrid search.** BM25 keyword scoring, plus multilingual-e5 embeddings when the `embed` extra is installed.
  An optional cross-encoder reranker (`RERANK=auto`, same extra) reorders the top 30 candidates. It is off by
  default: it helps one-search answers, adds about 6 seconds a question on a CPU, and adds nothing to agentic
  search ([numbers](eval/README.md#reranking-and-the-answers)).
- **Follow-up questions.** On the page, in the API and in `chat` on the command line a question can continue a
  conversation ("And how is that trained?"). It is rewritten to stand alone for the search, the model gets the
  earlier questions, answers and passages again, and new passages are numbered on from the old ones, so an answer
  can cite either. The part of the prompt that repeats is read from Anthropic's prompt cache at a twentieth of the
  input price.
- **Three ways in.** A command line, a JSON API and a one-page web UI. The page shows the model's searches and
  the answer as they are produced, and the claim check when it arrives.
- **Polite to arXiv.** One request every 3 seconds, a project User-Agent, and everything cached under `data/`, so a
  paper is downloaded once.

## Quick start

Prerequisites: Python 3.12 with [uv](https://docs.astral.sh/uv/), and an Anthropic API key for answers.

```bash
py -3.12 -m uv sync                     # or plain: uv sync
# optional, for hybrid search (a large PyTorch download): py -3.12 -m uv sync --extra embed
# the first run then also downloads the embedding model (about 470 MB)
cp .env.example .env                    # then set ANTHROPIC_API_KEY, or run `ant auth login` instead
py -3.12 -m uv run python -m app.cli fetch    # download the papers from arXiv (about 1 minute, cached)
py -3.12 -m uv run python -m app.cli index    # chunk and index them
py -3.12 -m uv run python -m app.cli ask "How does the NPI core decide when to stop?"
py -3.12 -m uv run python -m app.cli chat   # questions in a row; each can follow up on the answers before it
```

To ask about other papers, find them on arXiv and add them:

```bash
py -3.12 -m uv run python -m app.cli search "diffusion policy visuomotor"
py -3.12 -m uv run python -m app.cli search 'au:"Chelsea Finn" AND cat:cs.RO' --newest
py -3.12 -m uv run python -m app.cli add 2303.04137       # an id or an arxiv.org link; several at once work
py -3.12 -m uv run python -m app.cli remove 2303.04137    # reading-list papers cannot be removed
```

`search` lists matching papers with their ids, the paper whose title you typed first, and marks the ones already
added; it needs no API key. Plain words are looked up as a title and then as keywords that must all occur; a query
that names fields (`ti:`, `au:`, `abs:`, `cat:`, `all:`) is sent to arXiv as it is. `add` downloads each paper and
rebuilds the index. With the embedder on, only the new paper's passages are embedded: each paper's embeddings
are kept under `data/index/vectors/` and read back for as long as its text is unchanged, also after a run with
`EMBED=off` in between.

To see what is new in your fields, make a digest:

```bash
py -3.12 -m uv run python -m app.cli digest --cat cs.RO cs.LG --about "imitation learning" "diffusion policy"
py -3.12 -m uv run python -m app.cli digest             # DIGEST_CATEGORIES, else the categories of your papers
py -3.12 -m uv run python -m app.cli digest --saved     # the last digest made, without asking arXiv
```

`digest` lists the papers newly submitted to those arXiv categories (cross-lists included), the newest first, and
saves them as `data/digests/<date>.json`. `--about` keeps only papers with one of the words or phrases in the
title or abstract; a category such as cs.LG gets hundreds of papers a day, so without it the list stops at `-n`
papers (default 100, at most 500) and says so. It needs no API key and costs one request per 100 papers.

- The first digest covers the day before the newest paper. arXiv lists a paper only once it is announced, so the
  last 24 hours by the clock would often hold nothing.
- Every later digest starts where the last one with the same categories and keywords ended, and goes back a week
  at most. Making it twice on one day covers the same time again and replaces that day's file.
- Nothing runs on its own. To have it made every morning, schedule the command, for example with Windows Task
  Scheduler, and read it later with `--saved` or on the web page.

`ask` prints the answer, its references and the claim check; `--no-verify` skips the check (one call fewer), and
`--no-agentic` answers from one search, without the model's follow-up searches. `papers` lists what is downloaded.
`fetch`, `index` and `papers` need no API key; only `ask` calls the model. Without credentials `ask` prints one
line saying so and exits with status 1. `fetch` skips papers already saved; if it fails it prints one line saying
why (arXiv throttling with its HTTP status, arXiv not reachable, a damaged download, or a file that could not be
written) and exits with status 1, keeping what was saved.

For the web page and API:

```bash
py -3.12 -m uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Every `/api/ask` call spends API credit, so this command only listens on this machine: `--host 127.0.0.1` is
uvicorn's default, and you should not change it; to serve others, use `python -m app.serve` (see Deploying). It
also refuses requests whose `Host` header is not in `ALLOWED_HOSTS` (comma-separated, default
`localhost,127.0.0.1,[::1]`; this blocks DNS rebinding) and `POST /api/ask` requests from another origin (403). For
any use beyond your own machine, add your hostname to `ALLOWED_HOSTS` and set `API_TOKEN` (clients must then send it
in the `X-API-Token` header, 401 otherwise; the page has a field for it, kept in `sessionStorage` for the tab) or
the spend limits `ASK_LIMIT_PER_HOUR` and `ASK_LIMIT_PER_DAY`. Use HTTPS in front of the server, since the token is
sent in the clear otherwise.

Open **http://localhost:8000**. The line under the heading opens the library: the papers, each linked to its PDF,
a box that searches arXiv and adds a result with one click, and under it the last digest of new papers with a
button that makes today's.

`GET /api/papers` lists the papers; `listed` is true for the reading list's own. Four routes ask arXiv or change
the library, under the same origin check and token as `/api/ask` but not counted as questions, and all four answer
403 when `ADD_PAPERS=false`:

| Route | Does |
| --- | --- |
| `GET /api/arxiv/search?q=...&start=0&newest=false` | Searches arXiv: `{total, start, next, results}`, each result `{id, title, authors, year, category, abstract, added}`. An id or link as `q` finds that one paper. 10 results a page; `next` is the next `start` or `null` |
| `POST /api/papers` with `{"id": "2303.04137"}` | Downloads and indexes the paper (an id or an arxiv.org link): 201 with its row and `added: true`, or 200 when it was already there. 404 for an id arXiv does not know, 409 at `MAX_PAPERS` |
| `DELETE /api/papers/{id}` | Removes an added paper: `{"removed": id}`. 409 for a reading-list paper, 404 for one that is not there |
| `POST /api/digest` with `{"categories": ["cs.RO"], "keywords": ["imitation learning"]}` | Makes today's digest and saves it: `{digest: {date, made, categories, keywords, after, newest, truncated, papers}}`, each paper `{id, title, authors, year, category, abstract, published, added}`. Both fields may be left out (the server's choice is used). 422 for a category or keyword that is not one |

`GET /api/digest` returns the last digest made (`digest` is null when there is none) and the `categories` and
`keywords` a new one would use; it asks arXiv nothing and needs no token.

A failure on arXiv's side (throttling, no connection, a damaged download) is 503 with a line saying which. An
old-style id is written with an underscore in a path (`cs_0112017` for `cs/0112017`), here and in the PDF routes.

`POST /api/ask` takes
`{"question": "...", "k": 8, "verify": true, "agentic": true}` (question 1 to 1000 characters, `k` 1 to 20;
`agentic` defaults to the `AGENTIC` setting, and the page's "Search in several steps" box starts at it) and returns
`{text, references, citations, unresolved_markers, unmarked_citations, support, verify_error, searches, passages,
standalone}`. `support` has one `{claim, passage, verdict, reason}` per cited sentence and passage; if the check
itself fails, `verify_error` says why and the answer is still returned. Each citation also has `pdf_page` (or
`null`).

For a follow-up question, send the conversation so far as `history`, oldest turn first: one
`{"question": ..., "answer": ..., "passages": [...]}` per earlier turn, where `answer` is that reply's `text` and
`passages` is that reply's `passages` (the ids of the passages first shown in that turn). The server keeps no
conversation of its own. The reply's `standalone` is the question as it was rewritten for the search (`null` for a
first question), and its passage numbers run on from the earlier turns. Limits: 8 turns, 20 passages a turn and 120
in all, 40,000 characters of answers in all (422 beyond them); a history that names a passage the library no longer
holds is 409, and the conversation has to be started again. On the command line, `ask` takes one question and `chat` a
conversation, with the same limits: when it is full, the next question starts a new one.

`POST /api/ask/stream` takes the same body, under the same guards and limits, and answers as it works: one JSON
object per line (`application/x-ndjson`). The page uses it, so the searches and the answer appear while the model
is still working. The events, by `type`:

| Event | Meaning |
| --- | --- |
| `stage` | A step began: `rewrite` (a follow-up is being rewritten), `search` (agentic search), `answer` (with `passages`, how many it reads) or `check` |
| `rewrite` | A follow-up question as it will be searched for, in `question` |
| `search` | A follow-up search the model ran, in `query` |
| `text` | The next piece of the answer text, in `text` |
| `answer` | The answer with its references, in `answer`, before the claim check has run |
| `done` | The last event: the finished `answer`, exactly as `/api/ask` returns it |
| `error` | The last event when the model call failed: `error` is `unavailable`, `transient`, `refused` or `failed`, and `detail` says why |

The reply is 200 as soon as the request is accepted, so a model failure arrives as an `error` event and not as a
status code. If the client disconnects, the server stops before its next model call.

`GET /api/papers/{id}/pdf?quote=...&chunk=...` returns the paper's PDF with the quote, or failing that the cited chunk,
highlighted; only papers in the library are served. It needs no token (the citation links are plain links, and
the papers are public) but answers 429 with `Retry-After` after `PDF_LIMIT_PER_HOUR` requests from one address, and
it builds at most two highlighted copies at a time: a request that would have to wait gets the PDF without the
highlight. `GET /api/papers/{id}/locate?quote=...&chunk=...` returns the same lookup as JSON, for a viewer that draws
its own highlight: `{page, page_width, page_height, rects, matched}`, where `page` is 1-based, `rects` has one
`[x0, y0, x1, y1]` per line of matched text in PDF points from the page's top-left corner, and `matched` lists the
strings that were found (`page` is `null` and the lists are empty when nothing was). It counts against the same
hourly limit, and answers 503 with `Retry-After` while both render slots are busy. With no credentials at all (no
`ANTHROPIC_API_KEY`, no `ant auth login` profile) or when the API is unreachable it returns 503 with a message. A
model refusal is 422 with `{"error": "refused", "detail": ...}`, a bad request is 422 with
`{"error": "invalid_request", "detail": [{"loc": ..., "msg": ...}]}`, and any other model error is 502.

Settings come from the environment or a `.env` file at the repo root; see [.env.example](.env.example). They are
`ANTHROPIC_API_KEY`, `LLM_MODEL` (default `claude-opus-5-5`), `LLM_EFFORT` (default `medium`), `VERIFY` (default
`true`), `VERIFY_MODEL` (default: same as `LLM_MODEL`), `VERIFY_EFFORT` (default `low`), `AGENTIC` (default
`true`), `AGENT_ROUNDS` (default `3`), `RERANK` (`off` or `auto`, default `off`), `RERANK_MODEL` (default
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), `RERANK_DEPTH` (default `30`), `EMBED` (`auto` or `off`), `DATA_DIR`,
`ARXIV_DELAY_S`, `ALLOWED_HOSTS`, `API_TOKEN`, `ASK_LIMIT_PER_HOUR` and `ASK_LIMIT_PER_DAY` (both default `0`, no
limit), `PDF_LIMIT_PER_HOUR` (default `120`; `0` is no limit), `ADD_PAPERS` (default `true`: the web app may add
and remove papers), `MAX_PAPERS` (default `100`: the web app adds none beyond that), `DIGEST_CATEGORIES` and
`DIGEST_KEYWORDS` (comma-separated; what a digest is made for when nothing else is named), `PROMPT_CACHE`
(default `true`: prompts that repeat are marked for Anthropic's cache) and `REWRITE_MODEL` (rewrites follow-up questions; default: the
same as `LLM_MODEL`, at low effort).

## Deploying

The `Dockerfile` builds an image with the papers already fetched and indexed (arXiv is only called at build time) and
runs `python -m app.serve`, which listens on `0.0.0.0:$PORT` with proxy headers on. It refuses to start unless:

- `API_TOKEN` is set, or both `ASK_LIMIT_PER_HOUR` (questions per visitor address) and `ASK_LIMIT_PER_DAY`
  (questions in total) are, so strangers cannot spend your API credit without limit; over a limit, `/api/ask`
  answers 429 with `Retry-After`. A public demo would use the limits, since visitors have no token.
- `ALLOWED_HOSTS` names the public hostname.
- `ADD_PAPERS=false`, or `API_TOKEN` is set, so strangers cannot make the server download and index papers of
  their choosing. The image sets `ADD_PAPERS=false`; pass `-e ADD_PAPERS=true` with an `API_TOKEN` to change it.

The PDF endpoint spends no API credit, so it has its own limit, on by default: `PDF_LIMIT_PER_HOUR` (120) requests
per visitor address.

```bash
docker build -t arxiv-paper-rag .                                   # BM25 only: about 400 MB
docker build -t arxiv-paper-rag --build-arg EXTRAS="--extra embed" .   # hybrid search: about 7 GB (see below)
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... -e ALLOWED_HOSTS=rag.example.org \
  -e ASK_LIMIT_PER_HOUR=10 -e ASK_LIMIT_PER_DAY=200 arxiv-paper-rag
```

Both builds are checked in CI (the `docker` workflow) on every push to `main` that touches `app/`, the `Dockerfile`,
the lock file or the reading list, once a week, and on pull requests that change what the image is made from. A pull
request that only changes `app/` is checked after it is merged, because each build downloads every paper from arXiv.
Builds run one at a time. In each, the image is built, the server must refuse to start without a spend guard, and the
running container must serve every paper on the list. The hybrid image is large because the Linux PyTorch wheels bring
the CUDA libraries with them, which a CPU host never uses; it also took 11 minutes to build against 1.5 for the BM25
one.

Any host that runs a container works (Fly.io, Render, Railway, Cloud Run); put HTTPS in front, and set
`FORWARDED_ALLOW_IPS` to the proxy's address so the limits count visitors rather than the proxy. The limits are kept
in memory, so run one instance. Vercel's Python functions are not a good fit: the app is a long-running server and the
optional embedder needs PyTorch.

## How it works

1. **Fetch.** `readinglist.toml` holds the arXiv ids. One batched API request gets the metadata; then each paper's
   LaTeX source and PDF are saved under `data/papers/<id>/`. Requests are 3 seconds apart.
2. **Parse.** The LaTeX is read into a section tree, with macros expanded and figures and bibliography dropped. A
   paper with no usable source falls back to the PDF text.
3. **Chunks.** Each section is split into chunks of about 900 characters (max 1400). A chunk remembers its section path.
4. **Search.** Chunks are scored with BM25Plus, scaled by the highest score. With embeddings, a chunk also gets a
   cosine similarity against the query, combined as 0.6 cosine + 0.4 BM25. Without them, a chunk must share a query
   term to count as a hit. With `RERANK=auto`, the top `RERANK_DEPTH` hits are rescored by a cross-encoder that reads
   the query and the chunk together, and the top k of that order are kept.
5. **Search again (unless agentic search is off).** The model gets the first results and a `search(query, paper?)`
   tool. For up to `AGENT_ROUNDS` turns it can run follow-up searches (5 passages each, 8 searches at most); new
   passages join a pool of at most 16, numbered in the order found.
6. **Answer.** The top passages are numbered and sent to the model with the question. It returns structured output:
   the answer text with `[n]` markers and a quote for each passage it used. The prompt tells it that passages are
   untrusted text and that it must not follow instructions inside them.
7. **Check quotes.** Each citation is mapped back to its paper and section, and its quote is looked for in that
   passage.
8. **Find it in the PDF.** The quote is searched for in the words of each PDF page (ligatures, line-end hyphens,
   typographic quotes and dashes normalised); when the LaTeX-derived quote does not match exactly, six-word windows
   of the quote and then of the passage are tried, and the page with the most matches wins. Every match keeps the
   rectangles of the words it covers, and those are what gets highlighted.
9. **Check claims.** The answer is split into sentences; each sentence with a `[n]` marker is sent with the passages
   it marks to a second call, which grades every (sentence, passage) pair as supported, partial or unsupported.
   Passages and the answer are both treated as untrusted text. At most 40 pairs are graded per answer.

```
app/        fetch, add and remove (library.py), parse, search, answer, claim check, agentic search (agent.py), PDF
            lookup (pdflocate.py) and its measurement (locate_eval.py), CLI (cli.py), API (main.py), public server (serve.py), PaperQA2 adapter
            (paperqa2.py), eval (evaluate.py), its second grader (judge.py) and the label review sheet (review.py),
            page (static/)
eval/       question set, baseline numbers and their README
WRITEUP.md  what was built and what the evaluation found
tests/      pytest suite
data/       downloaded papers and the index (gitignored)
```

## Evaluation

`app/evaluate.py` scores retrieval on 32 questions about the five papers, with no model call. The questions, their
gold section labels and their reference answers were drafted from the parsed paper text and checked by script; nobody
who knows the papers has reviewed them yet, so treat the numbers as provisional (`python -m app.review` writes a page
for that review, each question beside its gold sections' text). Section recall counts a hit when its own section
title contains a gold substring for that hit's paper. Setup, metrics and how the labels changed are in
[eval/README.md](eval/README.md).

```bash
py -3.12 -m uv run python -m app.evaluate                # retrieval only, free
py -3.12 -m uv run python -m app.evaluate --no-rerank    # the same without the reranker rows (PyTorch not loaded)
py -3.12 -m uv run python -m app.evaluate --answers      # model calls per question; asks first
py -3.12 -m uv run python -m app.evaluate --answers --systems plain agentic   # side by side
py -3.12 -m uv run python -m app.evaluate --source pdf --answers              # the same, on PDF page text
py -3.12 -m uv run python -m app.judge data/eval/answers.json                 # a second model grades the answers
```

`--systems paperqa2` runs PaperQA2 on the same questions and metrics; the command and the settings it needs are in
[eval/README.md](eval/README.md).

Baseline, run on 2026-12-03 over 380 chunks (all parsed from LaTeX), hybrid with `intfloat/multilingual-e5-small`,
`+rerank` with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over the top 30:

| Retriever | Level | R@1 | R@3 | R@5 | R@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | paper | 0.97 | 1.00 | 1.00 | 1.00 | 0.98 |
| bm25 | section | 0.59 | 0.94 | 0.97 | 0.97 | 0.75 |
| bm25 | all gold papers (7 cross) | 0.00 | 0.71 | 0.86 | 0.86 | n/a |
| hybrid | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid | section | 0.66 | 0.94 | 0.97 | 1.00 | 0.79 |
| hybrid | all gold papers (7 cross) | 0.00 | 0.71 | 0.86 | 0.86 | n/a |
| bm25+rerank | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bm25+rerank | section | 0.81 | 0.94 | 1.00 | 1.00 | 0.88 |
| bm25+rerank | all gold papers (7 cross) | 0.00 | 0.86 | 0.86 | 0.86 | n/a |
| hybrid+rerank | paper | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid+rerank | section | 0.81 | 0.97 | 1.00 | 1.00 | 0.89 |
| hybrid+rerank | all gold papers (7 cross) | 0.00 | 0.86 | 0.86 | 0.86 | n/a |

Reranking puts the right section first for 26 of the 32 questions, against 21 for hybrid alone. In the answers it
helps one search (28 of 32 fully correct against 23) and not agentic search (31 either way), and it adds about 6
seconds a question on a CPU, so it stays off by default (`RERANK=off`).

Answers, run on 2026-12-03 with the claim check on. `plain` is one search and one answer, `agentic` lets the model
search again, and `paperqa2` is [PaperQA2](https://github.com/Future-House/paper-qa) on the same PDFs with the same
model. "Correct" is the share of answers a second model (`claude-sonnet-5-5`) judged to make every point of the
question's reference answer:

| System | Model | Citation precision | Citation recall | Section precision | Section recall | Quote found | Supported | Unsupported | Correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain | claude-opus-5-5 (medium) | 0.97 | 0.96 | 0.59 | 0.92 | 0.99 | 0.87 | 0.01 | 0.72 |
| agentic | claude-opus-5-5 (medium) | 0.96 | 1.00 | 0.62 | 0.98 | 1.00 | 0.86 | 0.01 | 0.91 |
| paperqa2 | claude-opus-5-5 (medium) | 0.94 | 0.97 | n/a | n/a | n/a | 0.67 | 0.08 | 0.88 |

- **Citations.** All three cite the right papers. This project's answers also cite a gold section for 92% (`plain`)
  and 98% (`agentic`) of the gold papers. Section precision is about 0.6 because each label names only the most
  specific section that holds the answer: most of the rest are other sections of the right paper, and the claim
  check rates those citations almost as well as the ones in gold sections. PaperQA2 cites spans of the PDF and
  names no section.
- **Claims.** The claim check grades each cited sentence against the passage it cites: 87% and 86% of this
  project's (sentence, passage) pairs are judged fully supported and 1% unsupported, against 67% and 8% for
  PaperQA2. Some of that is how PaperQA2 cites (several long passages after one sentence); counted by sentence the
  figures are 92%, 91% and 83%. Repeating the check with a second model gives the same rates within 0.03 for every
  system, and the two graders agree on 93% of this project's pairs (kappa 0.67 and 0.73).
- **Correctness.** `agentic` answers 29 of the 32 questions fully, PaperQA2 28 and `plain` 23. On each of the 7
  questions where `agentic` beats `plain` it had searched again for the point `plain` left out.
- **Cost and time.** A `plain` question costs about 4 cents and takes about 9 seconds, claim check included;
  `agentic` about 7 cents and 12.5 seconds.
- **LaTeX against PDF text.** The same questions on plain PDF page text: the gold text is in the top 3 hits for 26
  questions against 30 with LaTeX, and answers cite it less often (0.83 against 0.92), while correctness (24 of 32
  against 23) and claim support (0.85 against 0.87) are level. What LaTeX adds is the section in the citation, which
  page text cannot give.

`plain` and `agentic` were run with BM25 search only, for lack of memory on the machine used, and each system was
run once. Two more runs of `plain` and `agentic` differ by up to 0.05 on the citation and claim columns.
[eval/README.md](eval/README.md#baseline-answers) has the details and the caveats.

The question labels and the reference answers are a draft: nobody who knows the papers has reviewed them yet. Both
graders are Claude models, and no person has graded a sample of the answers.

## Tests

```bash
py -3.12 -m uv run pytest -q
```

No test uses the network or a paid API; arXiv responses are recorded or built in the test and the model is faked.

## Limitations

- Only papers on arXiv can be added, and only the five of the reading list are in the evaluation: nothing here
  measures answers about an added paper. Motion Grammar is not on arXiv, so it cannot be added.
- Answers need the Anthropic API and cost money per question: about 4 cents and 9 seconds with the claim check, and
  about 7 cents and 12.5 seconds with agentic search ([numbers](eval/README.md#time-and-cost)). The page shows
  the searches and the answer while they are produced, which shortens the wait for the first words and not the
  total. `LLM_EFFORT` trades cost for care.
- A section path is only as good as the parser. LaTeX with unusual macros can land text under the wrong heading.
- Equations are kept as source text, which embeds and quotes poorly, and is hard to find in the PDF: such a citation
  is highlighted only on the plain words around the math, or opens at the first page when none match. Tables are
  indexed as their caption and their rows, cells separated by spaces (at most 4,000 characters a table), so a number
  in a table can be found and cited; its highlight works where the PDF lays the cells out in the same order.
- A passage that runs over a page break is highlighted on one page only, the one holding more of it.
- The claim check is a model grading a model's citations. A second model agrees with it on 93% of the pairs from
  this project's eval answers, but both are Claude models and no person has checked a sample. It only judges the
  passages the answer cites, not ones it should have cited.
- Without the `embed` extra, search is keyword-based only.

## Roadmap

Tiers follow the project plan.

- **Tier 1: MVP (done).** Fixed reading list, LaTeX parsing, hybrid search, section citations, a 32-question eval with
  retrieval baselines and answer-level numbers. Left: review the eval labels and reference answers.
- **Tier 2: better than plain RAG.**
  - [x] LaTeX-source parsing (done in Tier 1; against PDF page text it finds the gold text in the top 3 for 30
        questions against 26, with the same answer correctness)
  - [x] Claim check: each cited passage is graded against the sentence that cites it
  - [x] Agentic multi-step retrieval: the model searches again and refines its query (on by default; 29 and 31
        of 32 answers fully correct in two runs against 23 for one search; same claim support)
  - [x] Reranking (built, off by default; section recall@1 rises from 0.66 to 0.81, and one-search answers from
        23 to 28 of 32 fully correct, for about 6 more seconds a question; no gain with agentic search)
  - [x] Compare against plain RAG and PaperQA2 on the same papers and questions (claims fully supported: 87%
        plain, 86% agentic, 67% PaperQA2; answers fully correct: 72%, 91%, 88%)
- **Tier 3: reader integration.**
  - [x] A citation opens the PDF at its page with the passage highlighted (built in, with PyMuPDF; page and
        highlight found for all 380 passages of the five papers)
  - [x] The same location as JSON (page and rectangles), for a viewer that draws its own highlight
  - [ ] Share the viewer with the Semantic PDF search reader project
- **Tier 4: ship.**
  - [x] Container image and a guarded server (token or spend limits, public host) for deployment
  - [ ] Deploy it (needs a hosting account and an API key with a spend cap)
  - [x] A writeup with the results table: [WRITEUP.md](WRITEUP.md)
  - [ ] A demo video
- **Beyond the reading list (done).** Search arXiv and add any paper; a daily digest of new papers in chosen
  arXiv categories.

## License

Copyright (c) 2026 Frederick Wang. All rights reserved. See [LICENSE](LICENSE).
