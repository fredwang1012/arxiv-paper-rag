"""Used by the eval workflow: the questions whose rank moved between two retrieval reports, the base's then this
code's. A rank is the place of the first relevant hit; "none" means there is none in the hits the eval looks at."""
import json
import sys

LEVELS = {"paper": "paper", "section": "section", "text": "gold text", "all_papers": "all gold papers"}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def moved(base: dict, head: dict) -> list[str]:
    lines = []
    for name, result in head["retrieval"].items():
        before = {q["id"]: q for q in base["retrieval"].get(name, {}).get("questions", [])}
        for q in result["questions"]:
            old = before.get(q["id"], {})
            for level, label in LEVELS.items():
                key = f"{level}_rank"
                if key in q and key in old and q[key] != old[key]:
                    lines.append(f"- {name}, `{q['id']}`: {label} rank {old[key] or 'none'} to {q[key] or 'none'}")
    return lines


if __name__ == "__main__":
    base, head = load(sys.argv[1]), load(sys.argv[2])
    lines = moved(base, head)
    print(f"\nBase: {base['chunks']} chunks. This code: {head['chunks']} chunks. "
          f"Ranks that moved, over {head['n_questions']} questions and {len(head['retrieval'])} retrievers: "
          f"{len(lines) or 'none'}.\n")
    print("\n".join(lines))
