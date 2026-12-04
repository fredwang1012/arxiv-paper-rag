"""Grade a stored answers report a second time, with another model and without asking any question again.

    python -m app.judge ANSWERS_JSON [--model claude-sonnet-5-5] [--effort medium] [--no-correctness] [--no-claims]
                        [--questions path] [--yes] [--json out.json]

Two checks on a report written by app.evaluate --answers, one call per answer each:
  correctness  the answer is compared with the question's reference answer (eval/questions.jsonl)
  claims       the claim check is repeated on the stored sentences and passages, so that its verdicts can be set
               beside those of the model that wrote the answers and graded them the first time
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Protocol

from app.answer import map_support
from app.chunks import Chunk
from app.config import settings
from app.evaluate import QUESTIONS, VERDICTS, Question, _confirm, _display, _fmt, _write_json, load_questions
from app.llm import AnthropicLLM, ClaimCheck, LLMError, LLMUnavailable, Passage, RawGrade, RawVerification

JUDGE_MODEL = "claude-sonnet-5-5"  # not the model that writes the answers (LLM_MODEL)
JUDGE_EFFORT = "medium"
GRADES = ("correct", "partial", "incorrect")


class Grader(Protocol):
    def grade(self, question: str, reference: str, answer: str) -> RawGrade: ...

    def verify(self, claims: list[ClaimCheck], passages: list[Passage]) -> RawVerification: ...


def claims_of(row: dict) -> tuple[list[ClaimCheck], list[Passage]]:
    """The sentences and passages of a stored answer, as its first claim check saw them."""
    claims: dict[str, ClaimCheck] = {}
    for s in row.get("support", []):
        claim = claims.setdefault(s["claim"], ClaimCheck(len(claims) + 1, s["claim"], []))
        if s["passage"] not in claim.passages:
            claim.passages.append(s["passage"])
    passages = [Passage(p["number"], Chunk(p["chunk_id"], p["paper_id"], p["section"].split(" > "), p["text"]),
                        p["title"], p["first_author"], p["year"], p["section"]) for p in row.get("passages", [])]
    return list(claims.values()), passages


def has_passage_text(row: dict) -> bool:
    """Whether the row holds the text its citations point at. A report written before passages were stored has no
    passages; the reports kept in eval/ name each passage and leave its text out."""
    return bool(row.get("passages")) and all(p.get("text") for p in row["passages"])


def _error(e: LLMError) -> str:
    return f"{type(e).__name__}: {e}"


def judge_row(row: dict, q: Question | None, llm: Grader, correctness: bool = True, claims: bool = True) -> dict:
    """Both checks for one answer. A failed call is that check's error; LLMUnavailable propagates."""
    out: dict = {"id": row["id"], "type": row.get("type", "")}
    if correctness and q is not None and q.answer:
        try:
            grade = llm.grade(q.question, q.answer, row["answer"])
            out["correctness"] = {"verdict": grade.verdict, "reason": grade.reason}
        except LLMUnavailable:
            raise
        except LLMError as e:
            out["correctness"] = {"error": _error(e)}
    if claims and row.get("support"):
        if not has_passage_text(row):
            out["claims_skipped"] = "no stored passages"
            return out
        checks, passages = claims_of(row)
        try:
            second = map_support(checks, llm.verify(checks, passages))
        except LLMUnavailable:
            raise
        except LLMError as e:
            out["claims_error"] = _error(e)
        else:
            first = {(s["claim"], s["passage"]): s["verdict"] for s in row["support"]}
            out["claims"] = [{"claim": s.claim, "passage": s.passage, "first": first[(s.claim, s.passage)],
                              "second": s.verdict, "reason": s.reason} for s in second]
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa of two graders' verdicts: agreement beyond what their label frequencies give by chance.

    None when there is nothing to compare or chance agreement is total (both used one and the same label)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    labels = {label for pair in pairs for label in pair}
    chance = sum(sum(a == label for a, _ in pairs) * sum(b == label for _, b in pairs) for label in labels) / n ** 2
    return None if chance == 1 else (observed - chance) / (1 - chance)


def summarize(rows: list[dict], correctness: bool = True, claims: bool = True) -> dict:
    out: dict = {}
    if correctness:
        results = [r["correctness"] for r in rows if "correctness" in r]
        graded = [r["verdict"] for r in results if "verdict" in r]
        out["correctness"] = {"graded": len(graded), **{g: graded.count(g) for g in GRADES},
                              "correct_rate": graded.count("correct") / len(graded) if graded else None,
                              "errors": len(results) - len(graded),
                              "no_reference": sum("correctness" not in r for r in rows)}
    if claims:
        pairs = [c for r in rows for c in r.get("claims", [])]
        # a pair counts in the comparison when both graders gave it a verdict
        both = [(c["first"], c["second"]) for c in pairs if c["first"] in VERDICTS and c["second"] in VERDICTS]

        def rate(side: int, verdict: str) -> float | None:
            return sum(pair[side] == verdict for pair in both) / len(both) if both else None

        out["claims"] = {"pairs": len(pairs), "compared": len(both),
                         "agreement": sum(a == b for a, b in both) / len(both) if both else None,
                         "kappa": kappa(both),
                         "first_support_rate": rate(0, "supported"), "second_support_rate": rate(1, "supported"),
                         "first_unsupported_rate": rate(0, "unsupported"),
                         "second_unsupported_rate": rate(1, "unsupported"),
                         "confusion": {f"{a}>{b}": both.count((a, b)) for a in VERDICTS for b in VERDICTS},
                         "no_passages": sum("claims_skipped" in r for r in rows),
                         "errors": sum("claims_error" in r for r in rows)}
    return out


def correctness_table(systems: dict[str, dict]) -> str:
    lines = ["| System | Graded | Correct | Partial | Incorrect |", "| --- | --- | --- | --- | --- |"]
    for name, result in systems.items():
        s = result["summary"]["correctness"]
        rates = [_fmt(s[g] / s["graded"] if s["graded"] else None) for g in GRADES]
        lines.append(f"| {name} | {s['graded']} | " + " | ".join(rates) + " |")
    return "\n".join(lines)


def claims_table(systems: dict[str, dict]) -> str:
    """The first grader is the model that wrote the answers; the second is the judge. Rates are over the same pairs."""
    lines = ["| System | Pairs | Supported, first | Supported, second | Unsupported, first | Unsupported, second "
             "| Agreement | Kappa |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, result in systems.items():
        s = result["summary"]["claims"]
        cells = [s["first_support_rate"], s["second_support_rate"], s["first_unsupported_rate"],
                 s["second_unsupported_rate"], s["agreement"], s["kappa"]]
        lines.append(f"| {name} | {s['compared']} | " + " | ".join(map(_fmt, cells)) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None, llm: Grader | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.judge", description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path, metavar="ANSWERS_JSON", help="a report from app.evaluate --answers")
    parser.add_argument("--model", default=JUDGE_MODEL, help=f"the grading model (default {JUDGE_MODEL})")
    parser.add_argument("--effort", default=JUDGE_EFFORT, help=f"its effort (default {JUDGE_EFFORT})")
    parser.add_argument("--no-correctness", action="store_true", help="skip the comparison with the reference answers")
    parser.add_argument("--no-claims", action="store_true", help="skip the repeated claim check")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    parser.add_argument("--json", type=Path, help="write the verdicts here (default data/eval/judge.json)")
    args = parser.parse_args(argv)
    correctness, claims = not args.no_correctness, not args.no_claims

    answered = json.loads(args.answers.read_text(encoding="utf-8")).get("answers") or {}
    if not answered:
        print(f"{args.answers}: no answers in this report; write one with python -m app.evaluate --answers",
              file=sys.stderr)
        return 1
    questions = {q.id: q for q in load_questions(args.questions)}
    todo = {name: [r for r in result.get("questions", []) if "error" not in r] for name, result in answered.items()}
    rows = [r for mine in todo.values() for r in mine]
    n_correctness = sum(bool(r["id"] in questions and questions[r["id"]].answer) for r in rows) if correctness else 0
    n_claims = sum(bool(r.get("support")) and has_passage_text(r) for r in rows) if claims else 0
    print(f"Grading {len(rows)} stored answers of {', '.join(todo)} makes {n_correctness + n_claims} calls to "
          f"{args.model} at effort {args.effort} ({n_correctness} for correctness, {n_claims} for the claim check). "
          f"This costs money.")
    if not args.yes and not _confirm("Continue? [y/N] "):
        print("Cancelled; no LLM calls made.")
        return 1
    llm = llm or AnthropicLLM(verify_model=args.model, verify_effort=args.effort)

    out = args.json or settings.data_dir / "eval" / "judge.json"
    report: dict = {"date": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "answers_file": _display(args.answers), "judge": {"model": args.model, "effort": args.effort},
                    "systems": {}}
    for name, mine in todo.items():
        done: list[dict] = []
        result = report["systems"][name] = {"answer_model": answered[name].get("model"),
                                            "summary": summarize(done, correctness, claims), "questions": done}
        for row in mine:
            try:
                done.append(judge_row(row, questions.get(row["id"]), llm, correctness, claims))
            except LLMUnavailable as e:
                report["aborted"] = str(e)
                _write_json(out, report)
                print(f"\n{e}\nPartial results saved to {out}", file=sys.stderr)
                return 2
            result["summary"] = summarize(done, correctness, claims)
            _write_json(out, report)  # after every answer, so a stopped run keeps what it paid for

    if correctness:
        print("\nCorrectness against the reference answers:\n")
        print(correctness_table(report["systems"]))
    if claims:
        print(f"\nClaim check, first grader (the answers' model) against {args.model}:\n")
        print(claims_table(report["systems"]))
        for name, result in report["systems"].items():
            skipped = result["summary"]["claims"]["no_passages"]
            if skipped:
                print(f"\n{name}: {skipped} answer(s) have no stored passages, so their claims were not graded again "
                      f"(run python -m app.evaluate --answers again to store them)")
    print(f"\nPer-answer detail: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
