"""LaTeX parsing: main file choice, \\input inlining, comments, numbering, text cleanup."""
import gzip
import io
import tarfile
import time

from app import latex
from app.latex import latex_sections
from app.retrieval import tokenize


def make_tar(folder, files: dict[str, str | bytes]):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / "source.tar.gz", "w:gz") as tar:
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return folder


def doc(body: str, pre: str = "") -> str:
    return "\\documentclass{article}\n" + pre + "\\begin{document}\n" + body + "\n\\end{document}\n"


def by_path(sections):
    return {" > ".join(p): t for p, t in sections}


def test_numbering_starred_and_subsection_before_section(tmp_path):
    body = r"""
\subsection{Orphan}
o text
\section{Model}
m text
\subsection{Inference}
i text
\subsubsection{Detail}
d text
\subsection*{Unnumbered Sub}
u text
\section*{Notes}
n text
\section{Data}
x text
\subsection{Again}
a text
"""
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert [p for p, _ in s] == [
        ["0.1 Orphan"],
        ["1 Model"],
        ["1 Model", "1.1 Inference"],
        ["1 Model", "1.1 Inference", "1.1.1 Detail"],
        ["1 Model", "Unnumbered Sub"],
        ["Notes"],
        ["2 Data"],
        ["2 Data", "2.1 Again"],
    ]


def test_appendix_letters(tmp_path):
    body = "\\section{Intro}\ni\n\\appendix\n\\section{Proofs}\np\n\\subsection{Lemma}\nl\n\\section{More}\nm"
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert [p for p, _ in s] == [["1 Intro"], ["A Proofs"], ["A Proofs", "A.1 Lemma"], ["B More"]]


def test_abstract_and_introduction_preface(tmp_path):
    body = "\\maketitle\n\\begin{abstract}\nWe study \\emph{things}.\n\\end{abstract}\nPreface words.\n\\section{Next}\nbody"
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert s[0] == (["Abstract"], "We study things.")
    assert s[1] == (["Introduction"], "Preface words.")
    assert s[2][0] == ["1 Next"]


def test_empty_preface_is_dropped(tmp_path):
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc("\\maketitle\n\\section{Only}\nt")}))
    assert [p for p, _ in s] == [["1 Only"]]


def test_main_file_prefers_main_tex_then_ms_then_largest(tmp_path):
    small = doc("\\section{Small}\ns")
    big = doc("\\section{Big}\n" + "b " * 200)
    s = latex_sections(make_tar(tmp_path / "1", {"a.tex": big, "main.tex": small}))
    assert s[0][0] == ["1 Small"]
    s = latex_sections(make_tar(tmp_path / "2", {"a.tex": big, "ms.tex": small}))
    assert s[0][0] == ["1 Small"]
    s = latex_sections(make_tar(tmp_path / "3", {"a.tex": small, "b.tex": big, "frag.tex": "\\section{Frag}\nf"}))
    assert s[0][0] == ["1 Big"]


def test_no_documentclass_means_no_sections(tmp_path):
    assert latex_sections(make_tar(tmp_path, {"a.tex": "\\section{X}\nx"})) == []


def test_input_inlining_nested_missing_and_cycle(tmp_path):
    files = {
        "main.tex": doc("\\input{intro}\n\\include{sec/model.tex}\n\\input{missing}\n\\input{loop}"),
        "intro.tex": "\\section{Intro}\nhello \\input{extra}",
        "extra.tex": " world",
        "sec/model.tex": "\\section{Model}\nmodel text",
        "loop.tex": "\\section{Loop}\nloop \\input{loop}\\input{main}",
    }
    s = by_path(latex_sections(make_tar(tmp_path, files)))
    assert s["1 Intro"] == "hello world"
    assert s["2 Model"] == "model text"
    assert s["3 Loop"] == "loop"


def test_input_depth_is_capped(tmp_path):
    files = {"main.tex": doc("\\section{S}\n\\input{f0}")}
    for i in range(20):
        files[f"f{i}.tex"] = f"L{i} \\input{{f{i + 1}}}"
    text = by_path(latex_sections(make_tar(tmp_path, files)))["1 S"]
    assert "L0" in text and "L9" in text and "L15" not in text


def test_comments_stripped_but_escaped_percent_kept(tmp_path):
    body = "\\section{A}\nGain of 5\\% here. % hidden note\n% \\section{Ghost}\nline two\\\\% after break"
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert [p for p, _ in s] == [["1 A"]]
    assert s[0][1] == "Gain of 5% here. line two"


def test_cite_ref_label_formatting_and_math(tmp_path):
    body = (
        "\\section{Model}\\label{sec:model}\n"
        "As in \\citet{reed2015} and \\cite[p.~3]{a,b}, see Sec.~\\ref{sec:x} and \\textbf{very \\emph{bold}} ideas.\n"
        "Inline $x^2 + y$ and display\n\\begin{equation}\\label{eq:1} E = mc^2 \\end{equation}\n"
        "and \\[ a = b \\] done.\n"
    )
    t = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))[0][1]
    assert t == ("As in [cite] and [cite], see Sec. ? and very bold ideas. "
                 "Inline $x^2 + y$ and display $E = mc^2$ and $a = b$ done.")


def test_figures_keep_only_captions_and_tables_also_their_rows(tmp_path):
    body = (
        "\\section{Results}\nBefore.\n"
        "\\begin{figure}[t]\\centering\\includegraphics{x.png}\\caption{Overview of \\textit{TACO}.}"
        "\\label{fig:o}\\end{figure}\n"
        "\\begin{table*}\\begin{tabular}{ll}a & b\\\\\\end{tabular}\\caption{Scores}\\end{table*}\n"
        "After."
    )
    t = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))[0][1]
    assert t == "Before. Overview of TACO. a b Scores After."


def test_preamble_and_bibliography_removed(tmp_path):
    text = doc("\\section{A}\nbody\n\\bibliographystyle{plain}\n\\bibliography{refs}\n\\section{After}\nz",
               pre="\\title{Secret Title}\n\\newcommand{\\foo}{bar}\n")
    s = latex_sections(make_tar(tmp_path, {"a.tex": text}))
    assert s == [(["1 A"], "body"), (["2 After"], "z")]  # only \end{document} ends the body


def test_thebibliography_removed(tmp_path):
    body = "\\section{A}\nbody\n\\begin{thebibliography}{9}\n\\bibitem{x} Someone.\n\\end{thebibliography}"
    assert latex_sections(make_tar(tmp_path, {"a.tex": doc(body)})) == [(["1 A"], "body")]


def test_single_gzipped_tex(tmp_path):
    (tmp_path / "source.gz").write_bytes(gzip.compress(doc("\\section{One}\nsolo").encode()))
    assert latex_sections(tmp_path) == [(["1 One"], "solo")]


def test_single_gzipped_non_latex_is_not_latex(tmp_path):
    (tmp_path / "source.gz").write_bytes(gzip.compress(b"just some text, no class"))
    assert latex_sections(tmp_path) == []


def test_source_none_and_missing_source(tmp_path):
    assert latex_sections(tmp_path) == []
    (tmp_path / "source.none").write_bytes(b"")
    assert latex_sections(tmp_path) == []


def test_corrupt_archive_gives_no_sections(tmp_path):
    (tmp_path / "source.tar.gz").write_bytes(b"not a gzip at all")
    assert latex_sections(tmp_path) == []


def test_appendix_after_bibliography_is_kept(tmp_path):
    body = ("\\section{A}x\\bibliographystyle{plain}\\bibliography{r}\n"
            "\\begin{thebibliography}{9}\\bibitem{x} Someone.\\end{thebibliography}\n"
            "\\appendix\\section{P}proof")
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert s == [(["1 A"], "x"), (["A P"], "proof")]


def test_include_amplification_is_bounded(tmp_path):
    files = {"main.tex": doc("\\section{S}\n\\input{f0}")}
    for i in range(12):
        files[f"f{i}.tex"] = ("y" * 2000 + f"\\input{{f{i + 1}}}") * 10  # 10 children each: 10**12 expansions
    files["f12.tex"] = "end"
    start = time.monotonic()
    s = latex_sections(make_tar(tmp_path, files))
    assert time.monotonic() - start < 20
    assert sum(len(t) for _, t in s) < 8_000_000


def test_oversized_gzip_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(latex, "MAX_TEX_BYTES", 1000)
    (tmp_path / "source.gz").write_bytes(gzip.compress(doc("\\section{S}\n" + "x" * 5000).encode()))
    assert latex_sections(tmp_path) == []


def test_oversized_tar_member_is_skipped_without_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(latex, "MAX_TEX_BYTES", 1000)
    make_tar(tmp_path, {"big.tex": doc("\\section{Big}\n" + "x" * 5000), "main.tex": doc("\\section{Small}\nok")})
    reads = []
    real = tarfile.TarFile.extractfile
    monkeypatch.setattr(tarfile.TarFile, "extractfile", lambda self, m: reads.append(m.name) or real(self, m))
    assert latex_sections(tmp_path) == [(["1 Small"], "ok")]
    assert reads == ["main.tex"]


def test_too_many_members_stops_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(latex, "MAX_MEMBERS", 3)
    files = {f"a{i}.txt": "junk" for i in range(3)} | {"main.tex": doc("\\section{S}\nx")}
    assert latex_sections(make_tar(tmp_path, files)) == []


def test_unclosed_environments_and_deep_nesting_are_fast(tmp_path):
    body = ("\\section{S}\n" + "\\begin{figure} a \\caption{c " * 5000 + "\\[ x " * 5000
            + "\\textbf{" * 20000 + "\\begin{equation} " * 5000)
    start = time.monotonic()
    latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert time.monotonic() - start < 1


def test_latin1_source_is_decoded(tmp_path):
    body = "\\section{Caf\xe9}\n" + "na\xefve r\xe9sum\xe9 " * 20
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body).encode("latin-1")}))
    assert s[0][0] == ["1 Caf\xe9"]
    assert s[0][1].startswith("na\xefve r\xe9sum\xe9")


def _parses_fast(tmp_path, body):
    start = time.monotonic()
    latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert time.monotonic() - start < 1


def test_unclosed_abstract_repeated_is_fast(tmp_path):
    _parses_fast(tmp_path, "\\section{S}\n" + "\\begin{abstract} words " * 10000)


def test_unclosed_section_option_repeated_is_fast(tmp_path):
    _parses_fast(tmp_path, "\\section[ " * 20000)


def test_unclosed_cite_option_repeated_is_fast(tmp_path):
    _parses_fast(tmp_path, "\\section{S}\n" + "\\cite[ " * 30000)


def test_abstract_ends_at_first_closer_after_opener(tmp_path):
    s = by_path(latex_sections(make_tar(tmp_path, {"a.tex": doc(
        "\\end{abstract} stray \\begin{abstract} real text \\end{abstract}\n\\section{S}\nbody")})))
    assert s["Abstract"] == "real text"


def test_heading_and_caption_followed_by_long_whitespace_are_fast(tmp_path):
    _parses_fast(tmp_path, ("\\section" + " " * 200_000 + "\n") + "\\begin{figure}\\caption" + " " * 200_000
                 + "\\end{figure}\n\\cite" + " " * 200_000)


# ---------- AR-4: other ways of pulling in files, and chapters ----------

def test_braceless_input(tmp_path):
    files = {"main.tex": doc("\\input intro\n\\input sec/model.tex\n"),
             "intro.tex": "\\section{Intro}\nHello world.", "sec/model.tex": "\\section{Model}\nModel text."}
    s = by_path(latex_sections(make_tar(tmp_path, files)))
    assert s["1 Intro"] == "Hello world." and s["2 Model"] == "Model text."


def test_inputenc_and_friends_are_not_includes(tmp_path):
    files = {"main.tex": doc("\\section{A}\nText.", "\\usepackage[utf8]{inputenc}\n"), "inputenc.tex": "WRONG"}
    assert by_path(latex_sections(make_tar(tmp_path, files))) == {"1 A": "Text."}


def test_subfile_child_is_inlined_without_its_own_preamble(tmp_path):
    child = ("\\documentclass[../main.tex]{subfiles}\n\\usepackage{childonly}\n\\begin{document}\n"
             "\\section{Intro}\nHello world.\n\\end{document}\n")
    files = {"main.tex": doc("\\subfile{sec/intro}\n\\section{After}\nMore text.", "\\usepackage{subfiles}\n"),
             "sec/intro.tex": child}
    s = by_path(latex_sections(make_tar(tmp_path, files)))
    assert s == {"1 Intro": "Hello world.", "2 After": "More text."}


def test_a_subfile_child_is_never_the_main_file(tmp_path):
    child = ("\\documentclass[../paper.tex]{subfiles}\n\\begin{document}\n\\section{Intro}\n"
             + "Long child text. " * 100 + "\n\\end{document}\n")
    files = {"paper.tex": doc("\\subfile{sections/intro}\n\\section{Short}\nshort"), "sections/intro.tex": child}
    s = latex_sections(make_tar(tmp_path, files))
    assert [p for p, _ in s] == [["1 Intro"], ["2 Short"]]


def test_import_and_subimport(tmp_path):
    files = {
        "main.tex": doc("\\import{chapters/}{one}\n\\subimport*{extra}{two.tex}"),
        "chapters/one.tex": "\\section{One}\nFirst \\subimport{parts/}{bit}",
        "chapters/parts/bit.tex": "imported bit.",
        "extra/two.tex": "\\section{Two}\nSecond.",
    }
    s = by_path(latex_sections(make_tar(tmp_path, files)))
    assert s == {"1 One": "First imported bit.", "2 Two": "Second."}


def test_input_if_file_exists(tmp_path):
    files = {"main.tex": doc("\\InputIfFileExists{intro}{}{}"), "intro.tex": "\\section{Intro}\nHello."}
    assert by_path(latex_sections(make_tar(tmp_path, files))) == {"1 Intro": "Hello."}


def test_chapter_only_paper(tmp_path):
    s = latex_sections(make_tar(tmp_path, {"main.tex": doc("\\chapter{One}\nChapter prose.")}))
    assert s == [(["1 One"], "Chapter prose.")]


def test_chapters_number_their_sections_and_parts_are_not_numbered(tmp_path):
    body = ("\\part{Theory}\n\\chapter{Basics}\nb\n\\section{Sets}\ns\n\\subsection{Maps}\nm\n"
            "\\chapter*{Interlude}\ni\n\\chapter{More}\nx\n\\section{Again}\na\n\\appendix\n\\chapter{Proofs}\np")
    s = latex_sections(make_tar(tmp_path, {"main.tex": doc(body)}))
    assert [p for p, _ in s] == [
        ["Theory", "1 Basics"], ["Theory", "1 Basics", "1.1 Sets"], ["Theory", "1 Basics", "1.1 Sets", "1.1.1 Maps"],
        ["Theory", "Interlude"], ["Theory", "2 More"], ["Theory", "2 More", "2.1 Again"], ["Theory", "A Proofs"]]


# ---------- AR-5: table contents, and box arguments ----------

def _text(tmp_path, body: str) -> str:
    return latex_sections(make_tar(tmp_path, {"a.tex": doc("\\section{R}\n" + body)}))[0][1]


def test_table_keeps_its_caption_and_rows(tmp_path):
    body = ("Text.\n\\begin{table}[t]\\centering\\caption{Accuracy.}\\label{t:a}\n"
            "\\begin{tabular}{@{}l c c@{}}\\toprule Model & Acc & F1 \\\\ \\midrule\n"
            "A & 91.2 & 88.0 \\\\\nB & \\textbf{93.4} & 90.1 \\\\[2pt] \\bottomrule\\end{tabular}\\end{table}\nAfter.")
    assert _text(tmp_path, body) == "Text. Accuracy. Model Acc F1 A 91.2 88.0 B 93.4 90.1 After."


def test_bare_tabular_leaves_no_column_spec_or_rules(tmp_path):
    t = _text(tmp_path, "\\begin{tabular}{lcc}\\hline Model & Acc & F1 \\\\ \\hline A & 91.2 & 88.0 \\\\ \\end{tabular}")
    assert t == "Model Acc F1 A 91.2 88.0"


def test_table_spans_rules_and_escapes(tmp_path):
    body = ("\\begin{table}\\begin{tabularx}{\\linewidth}{lXr}\n"
            "\\multicolumn{2}{c}{\\textbf{Setting}} & Score \\\\ \\cmidrule(lr){1-2}\n"
            "\\multirow[t]{2}{*}{Ours} & R\\&D & 1.0 \\\\ \\cline{2-3}\n"
            "\\rowcolor[gray]{0.9} & \\makecell{two \\\\ lines} & 2.0 \\tabularnewline\n"
            "\\end{tabularx}\\caption{Spans.}\\end{table}")
    t = _text(tmp_path, body)
    assert t == "Setting Score Ours R&D 1.0 two lines 2.0 Spans."
    assert "\\\\" not in t and "lXr" not in t and "linewidth" not in t


def test_nested_tabular_and_longtable(tmp_path):
    body = ("\\begin{table}\\begin{tabular}{ll}a & \\begin{tabular}[c]{@{}c@{}}x\\\\y\\end{tabular} \\\\ "
            "\\end{tabular}\\end{table}\n\\begin{longtable}[c]{ll}\\caption{Long.}\\\\ h1 & h2 \\\\ \\endhead "
            "v1 & v2 \\\\ \\end{longtable}")
    assert _text(tmp_path, body) == "a x y Long. h1 h2 v1 v2"


def test_one_table_is_capped(tmp_path):
    rows = "".join(f"r{i} & {i}.0 \\\\ " for i in range(3000))
    t = _text(tmp_path, "\\begin{tabular}{ll}" + rows + "\\end{tabular} After.")
    assert len(t) < latex.MAX_TABLE_CHARS + 100 and t.endswith("After.")


def test_unclosed_table_pieces_are_fast(tmp_path):
    body = ("\\begin{tabular}{ll}" + "\\multicolumn{2}{c}{" * 20000 + "x") * 2
    start = time.monotonic()
    _text(tmp_path, body)
    assert time.monotonic() - start < 5


def test_box_arguments_do_not_leak(tmp_path):
    body = ("\\begin{minipage}[t]{0.5\\textwidth}x\\end{minipage} "
            "\\begin{multicols}{2}y\\end{multicols} \\begin{adjustbox}{width=\\textwidth}z\\end{adjustbox}")
    t = _text(tmp_path, body)
    assert t == "x y z"


# ---------- commands that used to leak into the text ----------

def clean(body: str, tmp_path) -> str:
    """The text of a one-section paper with this body."""
    return by_path(latex_sections(make_tar(tmp_path, {"a.tex": doc("\\section{S}\n" + body)})))["1 S"]


def test_old_font_switches_and_sizes_are_unwrapped(tmp_path):
    body = (r"We {\bf strongly} prefer {\it this}, {\em that} and {\sc Name}; un{\it der}lined. "
            r"{\small small} {\Large big} \normalsize text \bfseries bold. \item is not {\itshape \it}.")
    assert clean(body, tmp_path) == ("We strongly prefer this, that and Name; underlined. small big text bold. "
                                    "- is not .")


def test_accents_become_letters(tmp_path):
    body = (r"Sch\"olkopf, Erd\H{o}s, Poincar\'e, Ha\v{c}ek, Fran\c{c}ois, G\"{o}del, na\"\i ve, Mart\'{\i}n, "
            r"Espa\~na, {\'E}cole, t\d{\^a}p, \t{oo}, stra\ss e, \O{}rsted, Sm\o rrebr\o d, \AA ngstr\"om, \L\'od\'z.")
    assert clean(body, tmp_path) == ("Schölkopf, Erdős, Poincaré, Haček, François, Gödel, naïve, Martín, España, "
                                    "École, tập, oo, straße, Ørsted, Smørrebrød, Ångström, Łódź.")


def test_an_accent_command_on_no_real_letter_keeps_the_letter(tmp_path):
    # \v{x} is no letter of any alphabet: more likely the paper's own macro than a caron
    assert clean(r"the vector \v{x} and a line break\\'s end", tmp_path) == "the vector x and a line break 's end"


def test_dots_symbols_and_spacing_commands(tmp_path):
    body = (r"and so on\ldots{} then \dots more \ldots, 5\,cm, e.g.\ robots, a\quad b, hyper\-parameter, "
            r"\LaTeX{} and \TeX, \S 3, 20\textdegree, \copyright\ 2020, a\textasciitilde{}b, C:\textbackslash{}dir.")
    assert clean(body, tmp_path) == ("and so on... then ... more ..., 5 cm, e.g. robots, a b, hyperparameter, "
                                    "LaTeX and TeX, § 3, 20°, © 2020, a~b, C:\\dir.")


def test_superscript_subscript_and_colour(tmp_path):
    body = (r"the 1\textsuperscript{st} run, H\textsubscript{2}O, \textcolor{red}{important}, "
            r"\textcolor[rgb]{1,0,0}{\textbf{bold red}}, The \color{OliveGreen}green \color{black}and {\color{blue} blue} "
            r"areas, \colorbox{yellow}{boxed}, \fcolorbox{red}{white}{framed}.")
    assert clean(body, tmp_path) == ("the 1st run, H2O, important, bold red, The green and blue areas, boxed, "
                                    "framed.")


def test_nested_emphasis_unwraps_around_braces_of_any_kind(tmp_path):
    body = (r"\emph{outer \emph{inner} more}, \emph{Erd\H{o}s and {\bf bold}}, \textbf{a {plain group} b}, "
            r"\emph{a \textcolor{red}{red \textit{word}}}, \textbf{{\Large Supplementary} Information}.")
    assert clean(body, tmp_path) == ("outer inner more, Erdős and bold, a plain group b, a red word, "
                                    "Supplementary Information.")


def test_a_footnote_stands_apart_from_the_word_before_it(tmp_path):
    body = (r"we use\footnote{See the appendix.} the method. Also here\footnote[2]{With \emph{emphasis}, a "
            r"{group} and \figref{pull}.}, next. Later\footnotemark{} on. \footnotetext{The late one.} "
            r"Empty\footnote{} one.")
    text = clean(body, tmp_path)
    assert text == ("we use (See the appendix.) the method. Also here (With emphasis, a group and \\figref pull.), "
                    "next. Later on. (The late one.) Empty one.")
    assert {"use", "see", "here", "with"} <= set(tokenize(text))


def test_boxes_links_and_two_argument_commands_keep_only_their_text(tmp_path):
    body = (r"\href{https://example.org/ntp/}{example.org/ntp/}, \href{https://x.y}{\textbf{link}}, "
            r"\hyperref[sec:a]{Section A}, \fbox{\parbox{\textwidth}{Please \begin{center}help\end{center} us}}, "
            r"\textcircled{\raisebox{-0.9pt}{1}} push, \foreignlanguage{russian}{epizod}, \makebox[1cm][c]{mb}, "
            r"\resizebox{\width}{!}{sized}, \texorpdfstring{$\alpha$-NPI}{alpha-NPI}, \enquote{quoted}, "
            r"a\phantom{xx}b, \ensuremath{\pi_{\theta}}-policy.")
    assert clean(body, tmp_path) == ("example.org/ntp/, link, Section A, Please help us, 1 push, epizod, mb, sized, "
                                    "$\\alpha$-NPI, \"quoted\", a b, $\\pi_{\\theta}$-policy.")


def test_an_unknown_command_stays_apart_from_its_arguments(tmp_path):
    text = clean(r"As in \figref{pull}(C), at \SI{20}{\hertz}, the \ac{MDP}s.", tmp_path)
    assert text == r"As in \figref pull(C), at \SI 20 \hertz, the \ac MDPs."
    assert {"pull", "20", "mdps"} <= set(tokenize(text))


def test_lengths_counters_and_definitions_in_the_body_print_nothing(tmp_path):
    body = (r"Questions. \setlength\itemsep{-0.20em} \setlength{\textfloatsep}{5pt} \setcounter{footnote}{0} "
            r"\definecolor{mine}{rgb}{1,0,0} \renewcommand*{\small}{\footnotesize} Answers.")
    assert clean(body, tmp_path) == "Questions. Answers."


def test_pseudocode_reads_as_the_pdf_prints_it(tmp_path):
    body = r"""Text. \begin{algorithm}[t]
\caption{Neural programming inference}
\begin{algorithmic}[1]
\State Inputs: program id $i$
\Function{Run}{$i, a$}
\State $r \gets 0$ \Comment{Init LSTM.}
\While{$r < \alpha$}
\If{$i ==$ ACT} $e \gets f(e)$ \Else Run($i_2$) \EndIf
\EndWhile
\EndFunction
\FOR{$k = 1$} \STATE step \ENDFOR
\ForAll{items in \textbf{S}} \Return x
\end{algorithmic}
\end{algorithm} After. A \State of the art \If{} outside."""
    assert clean(body, tmp_path) == (
        "Text. Neural programming inference Inputs: program id $i$ function Run($i, a$) $r \\gets 0$ ▷ Init LSTM. "
        "while $r < \\alpha$ do if $i ==$ ACT then $e \\gets f(e)$ else Run($i_2$) end if end while end function "
        "for $k = 1$ do step end for for all items in S return x After. A \\State of the art \\If outside.")


def test_text_the_author_switched_off_is_left_out(tmp_path):
    body = (r"\section{S} Shown. \iffalse Hidden \figref{x} words. \fi Shown too. \begin{comment} Also hidden."
            r"\end{comment} \iffalse no \else yes \fi End. \iffalsey stays.")
    s = by_path(latex_sections(make_tar(tmp_path, {"a.tex": doc(body)})))
    assert s == {"1 S": r"Shown. Shown too. yes End. \iffalsey stays."}


def test_a_line_break_before_a_word_is_not_a_command(tmp_path):
    assert clean(r"first\\bf second\\[2pt] third \\* fourth \{set\}", tmp_path) == "first bf second third fourth set"


def test_unclosed_footnotes_groups_and_wrappers_are_fast(tmp_path):
    for piece in ("\\footnote{a ", "\\textcolor{red}{ ", "{\\bf x ", "\\ensuremath{ ", "\\iffalse x ", "\\'{ ",
                  "\\emph{\\textcolor{a}{{", "\\begin{algorithmic} \\If{ "):
        body = "\\section{S}\nBefore. " + piece * 40_000 + " After."
        start = time.perf_counter()
        s = latex_sections(make_tar(tmp_path / str(abs(hash(piece))), {"a.tex": doc(body)}))
        assert time.perf_counter() - start < 3
        assert len(s) == 1 and len(s[0][1]) < len(body) + 100_000


def test_deeply_nested_groups_are_fast(tmp_path):
    body = "\\section{S}\n" + "{\\bf " * 20_000 + "deep" + "}" * 20_000 + " After."
    start = time.perf_counter()
    s = latex_sections(make_tar(tmp_path, {"a.tex": doc(body)}))
    assert time.perf_counter() - start < 3
    assert s[0][1].endswith("After.")
