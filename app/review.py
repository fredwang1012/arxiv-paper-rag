"""Write the label review sheet: each eval question beside its gold sections' text and its reference answer.

    python -m app.review                      # writes data/eval/label-review.html; open it in a browser

The questions' gold sections and reference answers were drafted from the parsed papers. This page is for a person
who knows the papers to check them: per question it shows the text of every section the labels select, the paper's
other section titles, the reference answer, and how the graded systems did against that answer. Verdicts and notes
are kept in the browser and can be downloaded as JSON. The page holds text from the papers, so it is written under
data/ (git-ignored) and not committed.
"""
import argparse
import json
import re
import sys
from html import escape
from pathlib import Path

from app import corpus as corpus_mod
from app.arxiv import PaperMeta
from app.config import settings
from app.evaluate import QUESTIONS, Question, load_questions, section_matches
from app.sections import Section, load_sections

# the app.judge reports in eval/ and what the page calls each (see eval/README.md for the runs)
JUDGE_REPORTS = {"judge.json": "run 2", "judge-cost.json": "run 3", "judge-rerank.json": "run 4, reranked"}
Grade = tuple[str, str, str, str]  # system, report name, verdict, reason


def _gold(q: Question, paper_id: str, sections: list[Section]) -> list[Section]:
    subs = q.gold_sections(paper_id)
    return [s for s in sections if not subs or section_matches(s.path, subs)]


def _keyword_pattern(keywords: list[str]) -> re.Pattern | None:
    """Any of the keywords, ignoring case and with any run of white space where a keyword has a space."""
    longest_first = sorted((k for k in keywords if k.split()), key=len, reverse=True)
    words = [r"\s+".join(re.escape(part) for part in k.split()) for k in longest_first]
    return re.compile("|".join(words), re.IGNORECASE) if words else None


def problems(q: Question, sections: dict[str, list[Section]]) -> list[str]:
    """What a script can tell is wrong with a question's labels, in words; empty when nothing is."""
    out, text = [], []
    for paper_id in q.papers:
        if paper_id not in sections:
            out.append(f"{paper_id} is not downloaded")
            continue
        out += [f'the label "{label}" matches no section of {paper_id}' for label in q.gold_sections(paper_id)
                if not any(section_matches(s.path, [label]) for s in sections[paper_id])]
        text += [s.text for s in _gold(q, paper_id, sections[paper_id])]
    if text:  # with no gold paper downloaded there is nothing to look the keywords up in
        for keyword in q.keywords:
            pattern = _keyword_pattern([keyword])
            if pattern and not pattern.search("\n".join(text)):
                out.append(f'the keyword "{keyword}" is not in the gold sections')
    return out


def grades(reports: dict[str, dict]) -> dict[str, list[Grade]]:
    """Per question id, each system's correctness grade in each app.judge report that has one."""
    out: dict[str, list[Grade]] = {}
    for name, report in reports.items():
        systems = report.get("systems") if isinstance(report, dict) else None
        for system, result in (systems or {}).items():
            for row in result.get("questions", []):
                grade = row.get("correctness")
                if grade and grade.get("verdict"):
                    out.setdefault(row["id"], []).append((system, name, grade["verdict"], grade.get("reason", "")))
    return out


# ---------- the page ----------

def _marked(text: str, pattern: re.Pattern | None) -> str:
    """The text escaped for HTML, with each keyword in <mark>."""
    if pattern is None:
        return escape(text)
    out, at = [], 0
    for m in pattern.finditer(text):
        out += [escape(text[at:m.start()]), "<mark>", escape(m.group()), "</mark>"]
        at = m.end()
    return "".join(out) + escape(text[at:])


def _paper_html(q: Question, paper_id: str, sections: dict[str, list[Section]], metas: dict[str, PaperMeta],
                pattern: re.Pattern | None) -> str:
    title = metas[paper_id].title if paper_id in metas else "not downloaded"
    out = [f'<div class="paper"><h3>{escape(title)} <span class="meta">{escape(paper_id)}</span></h3>']
    labels = q.gold_sections(paper_id)
    if paper_id not in sections:
        out.append('<p class="bad">This paper is not downloaded, so its sections cannot be shown.</p>')
    elif not labels:
        out.append('<p class="meta">no section labels: any section of this paper counts</p>')
    else:
        gold = _gold(q, paper_id, sections[paper_id])
        out.append('<p class="meta">Labels: ' + ", ".join(f"<code>{escape(label)}</code>" for label in labels) + "</p>")
        for s in gold:
            out.append(f'<details open><summary>{escape(" > ".join(s.path))} <span class="meta">'
                       f"{len(s.text.split())} words</span></summary>"
                       f'<div class="text">{_marked(s.text, pattern)}</div></details>')
        others = [s for s in sections[paper_id] if s not in gold]
        if others:
            out.append('<p class="meta others">Other sections of this paper (not gold): '
                       + "; ".join(escape(" > ".join(s.path)) for s in others) + "</p>")
    return "".join(out) + "</div>"


def _grades_html(mine: list[Grade]) -> str:
    if not mine:
        return '<p class="meta">No grades for this question.</p>'
    misses = [g for g in mine if g[2] != "correct"]
    rows = []
    for system, name, verdict, reason in misses:
        kind = "bad" if verdict == "incorrect" else "warn"
        rows.append(f'<li><span class="{kind}">{escape(verdict)}</span> <span class="meta">'
                    f'{escape(system)}, {escape(JUDGE_REPORTS.get(name, name))}</span>'
                    f'{": " + escape(reason) if reason else ""}</li>')
    total = (f'<p class="{"warn" if misses else "ok"}">Fully correct in {len(mine) - len(misses)} of {len(mine)} '
             "gradings.</p>")
    return total + ('<ul class="grades">' + "".join(rows) + "</ul>" if rows else "")


def _question_html(q: Question, sections: dict[str, list[Section]], metas: dict[str, PaperMeta],
                   mine: list[Grade], found: list[str]) -> str:
    qid = escape(q.id)
    pattern = _keyword_pattern(q.keywords)
    missed = int(any(verdict != "correct" for _, _, verdict, _ in mine))
    choices = "".join(f'<label><input type="radio" name="verdict-{qid}" value="{value}"> {text}</label>'
                      for value, text in (("ok", "Fine as it is"), ("change", "Needs a change"),
                                          ("unsure", "Not sure")))
    left = [
        f'<h2>{qid} <span class="meta">{escape(q.type)}</span></h2>',
        f'<p class="question">{escape(q.question)}</p>',
        f'<h4>Reference answer</h4><p class="answer">{escape(q.answer) or "<em>none</em>"}</p>',
        "<h4>Keywords</h4><p>" + (", ".join(f"<mark>{escape(k)}</mark>" for k in q.keywords) or "none") + "</p>",
        "".join(f'<p class="bad">Found by script: {escape(p)}</p>' for p in found),
        "<h4>How the systems were graded against this answer</h4>", _grades_html(mine),
        f'<fieldset class="review" data-id="{qid}"><legend>Your review</legend>{choices}'
        f'<textarea id="note-{qid}" placeholder="What should change: a section to add or drop, a correction to the '
        f'answer"></textarea></fieldset>',
    ]
    right = "".join(_paper_html(q, paper_id, sections, metas, pattern) for paper_id in q.papers)
    return (f'<article id="{qid}" data-missed="{missed}"><div class="left">{"".join(left)}</div>'
            f'<div class="right">{right}</div></article>')


def page(questions: list[Question], sections: dict[str, list[Section]], metas: dict[str, PaperMeta],
         graded: dict[str, list[Grade]]) -> str:
    """The whole sheet as one HTML file with no outside resources."""
    found = {q.id: problems(q, sections) for q in questions}
    flagged = sum(1 for p in found.values() if p)
    if flagged:
        script_check = (f'<p class="bad">{flagged} question{" has" if flagged == 1 else "s have"} a problem found by '
                        "script; each is shown with its question.</p>")
    else:
        script_check = ('<p class="meta">No problems found by script: every label matches a section and every keyword '
                        "occurs in its gold sections.</p>")
    body = "".join(_question_html(q, sections, metas, graded.get(q.id, []), found[q.id]) for q in questions)
    return (_HEAD + f'<main><h1>Label review: {len(questions)} questions</h1>{_INTRO}{script_check}{_CONTROLS}'
            f"{body}</main>{_SCRIPT}</body></html>\n")


_HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label review</title>
<style>
  :root {
    --bg: #fafaf8; --fg: #1d1d1b; --muted: #6b6b66; --card: #ffffff; --border: #dcdcd6; --accent: #2457c5;
    --on-accent: #ffffff; --warn: #a15c00; --error: #b3261e; --ok: #1e7a3c; --mark: #ffe58a; --on-mark: #1d1d1b;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #151514; --fg: #ece8e8; --muted: #9a9a93; --card: #1f1f1d; --border: #35352f; --accent: #8ab0ff;
      --on-accent: #101010; --warn: #e0a64a; --error: #ff8a80; --ok: #7ccf95; --mark: #6b5a12; --on-mark: #fff6cf;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; }
  main { max-width: 1280px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 1.4rem; margin: 0 0 8px; }
  h2 { font-size: 1.05rem; margin: 0 0 6px; font-family: ui-monospace, Consolas, monospace; }
  h3 { font-size: 1rem; margin: 0 0 4px; }
  h4 { font-size: .8rem; margin: 14px 0 2px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  p { margin: 0 0 8px; }
  ol.how { margin: 0 0 12px; padding-left: 20px; }
  .meta { color: var(--muted); font-weight: 400; font-size: .88rem; }
  .ok { color: var(--ok); } .warn { color: var(--warn); } .bad { color: var(--error); }
  mark { background: var(--mark); color: var(--on-mark); border-radius: 3px; padding: 0 2px; }
  code { font-family: ui-monospace, Consolas, monospace; font-size: .88rem; }
  #bar { position: sticky; top: 0; z-index: 1; display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center;
    margin: 12px 0 16px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border);
    border-radius: 6px; }
  button { padding: 6px 14px; font: inherit; color: var(--on-accent); background: var(--accent); border: 0;
    border-radius: 6px; cursor: pointer; }
  article { display: grid; grid-template-columns: minmax(280px, 2fr) 3fr; gap: 20px; margin-bottom: 16px;
    padding: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 6px; }
  @media (max-width: 820px) { article { grid-template-columns: 1fr; } }
  body.only-missed article[data-missed="0"] { display: none; }
  article.done { border-left: 4px solid var(--ok); }
  article.todo { border-left: 4px solid var(--warn); }
  .left { min-width: 0; align-self: start; position: sticky; top: 64px; max-height: calc(100vh - 76px);
    overflow: auto; }
  @media (max-width: 820px) { .left { position: static; max-height: none; } }
  .right { min-width: 0; }
  .question { font-size: 1.05rem; font-weight: 600; }
  .answer { padding-left: 10px; border-left: 3px solid var(--accent); }
  ul.grades { margin: 0 0 8px; padding-left: 18px; font-size: .92rem; }
  fieldset { margin: 14px 0 0; padding: 8px 12px 12px; border: 1px solid var(--border); border-radius: 6px; }
  fieldset label { display: inline-block; margin-right: 14px; }
  textarea { display: block; width: 100%; min-height: 60px; margin-top: 8px; padding: 8px; font: inherit;
    color: var(--fg); background: var(--bg); border: 1px solid var(--border); border-radius: 6px; resize: vertical; }
  .paper + .paper { margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--border); }
  details { margin: 6px 0; border: 1px solid var(--border); border-radius: 6px; }
  summary { padding: 6px 10px; cursor: pointer; font-weight: 600; }
  .text { max-height: 420px; overflow: auto; padding: 8px 12px; border-top: 1px solid var(--border);
    white-space: pre-wrap; overflow-wrap: anywhere; font-size: .92rem; }
  .others { margin-top: 8px; }
</style>
</head>
<body>
"""

_INTRO = """<p>For each question, check three things against the section text on the right:</p>
<ol class="how">
  <li>The gold sections hold the answer. A section that does not help answer the question should not be gold.</li>
  <li>No other section of the paper answers it as well (the paper's other section titles are listed under the
    text). One that does should be added.</li>
  <li>The reference answer is right, says everything a full answer must, and says nothing the sections do not.</li>
</ol>
<p class="meta">Keywords are highlighted in the text. Your choices and notes are kept in this browser only; use
  the button to download them as a file when you are done.</p>
"""

_CONTROLS = """<div id="bar">
  <strong id="progress"></strong>
  <label><input id="only-missed" type="checkbox"> Only questions some system did not answer fully
    (<span id="missed-count"></span>)</label>
  <button id="download" type="button">Download my review</button>
</div>
"""

_SCRIPT = """<script>
const KEY = "label-review";
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { saved = {}; }
const boxes = Array.from(document.querySelectorAll("fieldset.review"));

function read(box) {
  const picked = box.querySelector("input[type=radio]:checked");
  return { verdict: picked ? picked.value : "", note: box.querySelector("textarea").value.trim() };
}

function refresh() {
  let done = 0;
  for (const box of boxes) {
    const mine = read(box);
    const article = box.closest("article");
    article.classList.toggle("done", mine.verdict === "ok");
    article.classList.toggle("todo", mine.verdict === "change" || mine.verdict === "unsure");
    if (mine.verdict) done += 1;
  }
  document.getElementById("progress").textContent = done + " of " + boxes.length + " reviewed";
}

function store() {
  const out = {};
  for (const box of boxes) {
    const mine = read(box);
    if (mine.verdict || mine.note) out[box.dataset.id] = mine;
  }
  try { localStorage.setItem(KEY, JSON.stringify(out)); } catch (e) { /* storage unavailable: nothing is kept */ }
  refresh();
  return out;
}

for (const box of boxes) {
  const mine = saved[box.dataset.id];
  if (mine) {
    for (const radio of box.querySelectorAll("input[type=radio]")) radio.checked = radio.value === mine.verdict;
    box.querySelector("textarea").value = mine.note || "";
  }
  box.addEventListener("change", store);
  box.addEventListener("input", store);
}
refresh();

document.getElementById("missed-count").textContent =
  String(document.querySelectorAll('article[data-missed="1"]').length);
document.getElementById("only-missed").addEventListener("change", (ev) => {
  document.body.classList.toggle("only-missed", ev.target.checked);
});
document.getElementById("download").addEventListener("click", () => {
  const data = JSON.stringify({ saved: new Date().toISOString(), reviews: store() }, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
  link.download = "label-review.json";
  link.click();
  URL.revokeObjectURL(link.href);
});
</script>
"""


# ---------- command ----------

def _read_reports(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for path in paths:
        try:
            out[path.name] = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue  # a run that was never made
        except (OSError, ValueError) as e:
            print(f"{path}: skipped, could not be read ({type(e).__name__})", file=sys.stderr)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.review", description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS,
                        help="the questions file (default eval/questions.jsonl)")
    parser.add_argument("--judge", type=Path, nargs="*", metavar="JUDGE_JSON",
                        default=[QUESTIONS.parent / name for name in JUDGE_REPORTS],
                        help="reports from app.judge whose correctness grades to show (default: those in eval/)")
    parser.add_argument("--out", type=Path, help="where to write the page (default data/eval/label-review.html)")
    args = parser.parse_args(argv)
    out = args.out or settings.data_dir / "eval" / "label-review.html"

    papers = corpus_mod._papers(settings.data_dir)
    if not papers:
        print(f"No papers under {settings.data_dir / 'papers'}: download the reading list first.", file=sys.stderr)
        return 1
    questions = load_questions(args.questions)
    sections = {m.id: load_sections(folder) for folder, m in papers}
    metas = {m.id: m for _, m in papers}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(questions, sections, metas, grades(_read_reports(args.judge))), encoding="utf-8", newline="\n")
    print(f"Wrote {out}: {len(questions)} question{'' if len(questions) == 1 else 's'}. Open it in a browser.")
    found = [f"{q.id}: {p}" for q in questions for p in problems(q, sections)]
    print("\n".join(found) if found else "No problems found by script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
