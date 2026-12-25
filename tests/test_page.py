"""The page's own script, run with Node against a small stand-in for the browser: what a click sends to the server."""
import json
import re
import shutil
import subprocess

import pytest

from app import main

SCRIPT = re.search(r"<script>\n(.*?)</script>", (main.STATIC / "index.html").read_text(encoding="utf-8"), re.S).group(1)
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node runs the page's own script")

# Just enough of a browser: elements that keep their text, children and listeners, and a fetch that answers from a
# table and writes down what it was asked.
BROWSER = """
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.on = {}; this.hidden = false; this.value = ""; this.own = ""; }
  get textContent() { return this.own + this.children.map((c) => typeof c === "string" ? c : c.textContent).join(""); }
  set textContent(text) { this.own = text; this.children = []; }
  append(...items) { for (const i of items) { if (i instanceof Element) i.parent = this; this.children.push(i); } }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  replaceWith(other) { this.parent.children[this.parent.children.indexOf(this)] = other; }
  addEventListener(type, f) { this.on[type] = f; }
  fire(type) { return this.on[type]({ preventDefault() {} }); }
  find(tag) {
    for (const c of this.children) {
      if (!(c instanceof Element)) continue;
      const hit = c.tag === tag ? c : c.find(tag);
      if (hit) return hit;
    }
    return null;
  }
}
const byId = {}, asked = [];
globalThis.document = {
  getElementById: (id) => byId[id] ??= new Element("div"),
  createElement: (tag) => new Element(tag),
  createDocumentFragment: () => new Element("fragment"),
  querySelectorAll: () => [],
};
globalThis.sessionStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.fetch = async (path, options = {}) => {
  const method = options.method || "GET";
  asked.push([method, path, options.body ? JSON.parse(options.body) : null]);
  const key = method + " " + path.split("?")[0];
  return { ok: true, status: 200, json: async () => ANSWERS[key] };
};
const settle = () => new Promise((done) => setTimeout(done, 20));
"""

PAPER = {"id": "1706.03762", "title": "Attention", "authors": ["A Vaswani"], "year": 2017, "category": "cs.CL",
         "abstract": "x", "added": False}
DIGEST = {"date": "2026-12-09", "categories": ["cs.CL"], "keywords": [], "after": "2026-12-07T18:00:00Z",
          "newest": "2026-12-08T18:00:00Z", "truncated": False, "papers": [PAPER]}


def play(steps: str, digest: dict | None = None) -> dict:
    """Run the page, then steps; returns what steps left in `out`, with the requests made."""
    answers = {
        "GET /api/papers": [], "GET /api/digest": {"digest": digest, "categories": [], "keywords": []},
        "GET /api/arxiv/search": {"total": 1, "start": 0, "next": None, "results": [PAPER]},
        "POST /api/papers": {**PAPER, "chunks": 7, "listed": False, "added": True},
    }
    source = (f"const ANSWERS = {json.dumps(answers)};\n{BROWSER}\n{SCRIPT}\n(async () => {{ const out = {{}};\n"
              f"await settle();\n{steps}\nprocess.stdout.write(JSON.stringify({{ ...out, asked }})); }})();")
    done = subprocess.run(["node", "-"], input=source, capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_add_on_a_search_result_adds_the_paper():
    out = play("""
      $("find").value = "attention";
      $("add").fire("submit"); await settle();
      await $("found").find("button").fire("click");
      out.status = $("findStatus").textContent; out.left = $("found").find("button");""")
    assert ["POST", "/api/papers", {"id": PAPER["id"]}] in out["asked"]
    assert out["status"].startswith("Added: Attention (7 passages)") and out["left"] is None


def test_add_on_a_digest_paper_adds_it_and_says_so_beside_the_digest():
    out = play("""
      await $("digestList").find("button").fire("click");
      out.status = $("digestStatus").textContent;""", DIGEST)
    assert ["POST", "/api/papers", {"id": PAPER["id"]}] in out["asked"]
    assert out["status"].startswith("Added: Attention")
