"""Convert paper/arxiv/paper_arxiv.md to an arXiv-ready LaTeX source (pdflatex, standard packages only).
Run from the project root:  python3 paper/arxiv/md_to_tex.py
Output: paper/arxiv/main.tex (figures in paper/arxiv/figures/)."""
import re, pathlib, sys

SRC = pathlib.Path("paper/arxiv/paper_arxiv.md")
OUT = pathlib.Path("paper/arxiv/main.tex")

FIGS = {
    "fig7": ("fig7_recall_sweep.png",
             "Derived tokens against detector recall (post hoc). Left: identity mistakes named among the 79 held-out natural mistakes, numbered placeholders with and without derived tokens, Wilson 95% intervals; dashed: full traces. Right: in the numbered view, share of planted full emails, phones and ids still readable, and of the 158 traces with the writer's full phone readable. Recall is set per distinct value and nested across levels; judge GPT-6.1-sol, one run per trace-view."),
    "fig1": ("fig1_tradeoff_by_view.png",
             "Diagnosis and leakage for each of the ten views. Top: failed traces flagged and traced to the right step, "
             "by fault class. Bottom: PII strings still readable, traces with any readable PII, and same-user trace pairs "
             "an attacker can link. Seed 7, 4,000 synthetic traces, mean of 5 user-level splits."),
    "fig2": ("fig2_sensitivity.png",
             "Sensitivity to the detector. Left: false alarms when ids and emails are written in another case. Middle and "
             "right: localization and false alarms as the detector misses a share of mentions, with and without propagating "
             "each detection to every mention in the trace. Per-trace pseudonyms and numbered placeholders give identical "
             "results. Seed 7; the corpus is re-rendered at each miss rate; mean of 2 splits per point."),
    "fig3": ("fig3_transfer.png",
             "Transfer: a probe trained on one view (rows) and scored on another (columns). Left: failures localized; "
             "right: false alarms on correct traces. Seed 7, mean of 2 splits."),
    "fig4": ("fig4_learning_curves.png",
             "Failures localized against the number of training traces (training users subsampled, test users fixed). "
             "Seed 7, mean of 2 splits."),
    "fig5": ("fig5_fault_mix.png",
             "Failures localized as the share of identity faults among failures varies, by reweighting the per-fault results "
             "of Section 5.1 (no new model; other faults keep their relative shares). Numbered placeholders and trace-key "
             "field hashes coincide at the top."),
    "fig6": ("figB1_llm_vs_probe.png",
             "First LLM-judge run (cued brief): failed traces localized by Claude Sonnet 5.5 and by the feature probe, on the "
             "same 70 faulty traces in every view. The probe is trained on the 3,689 traces from other users."),
}

SUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
UNI = {"–": "--", "—": "---", "§": "\\S{}", "κ": "$\\kappa$", "−": "$-$", "·": "$\\cdot$", "…": "\\ldots{}",
       "≤": "$\\leq$", "≥": "$\\geq$", "á": "\\'a", "ć": "\\'c", "Ø": "\\O{}", "×": "$\\times$"}


def esc(s):
    s = s.replace("\\", "\x00")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("<", "\\textless{}"), (">", "\\textgreater{}")):
        s = s.replace(a, b)
    s = s.replace("\x00", "\\textbackslash{}")
    s = re.sub(r"[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "$^{" + m.group(0).translate(SUP) + "}$", s)
    for a, b in UNI.items():
        s = s.replace(a, b)
    s = s.replace("$$", "")  # join adjacent math, e.g. $\times$$^{-5}$ -> $\times^{-5}$
    return s


def cite(m):
    keys = []
    for part in m.group(1).split(","):
        part = part.strip()
        if "–" in part:
            a, b = map(int, part.split("–")); keys += [f"r{i}" for i in range(a, b + 1)]
        else:
            keys.append(f"r{int(part)}")
    return "\x01CITE" + ",".join(keys) + "\x02"


def inline(s):
    codes = []
    def keep(m):
        c = esc(m.group(1)).replace("/", "/\\allowbreak{}").replace(".", ".\\allowbreak{}")
        codes.append("\\texttt{" + c + "}"); return f"\x03{len(codes)-1}\x04"
    s = re.sub(r"`([^`]+)`", keep, s)
    s = re.sub(r"\[(\d+(?:–\d+)?(?:,\s*\d+(?:–\d+)?)*)\]", cite, s)
    # quotes: "..." -> ``...''
    s = re.sub(r'"([^"]*)"', "\x05\\1\x06", s)
    s = esc(s)
    s = s.replace("\x05", "``").replace("\x06", "''")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r"\x01CITE([^\x02]+)\x02", r"~\\cite{\1}", s)
    s = re.sub(r" ~\\cite", r"~\\cite", s)
    s = re.sub(r"\x03(\d+)\x04", lambda m: codes[int(m.group(1))], s)
    return s


def table(rows, caption):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\|\s*:?-", r)]
    n = len(cells[0])
    for r in cells:
        if len(r) != n: sys.exit(f"ragged table row: {r}")
    first_w = max(len(r[0]) for r in cells); other_w = max(len(c) for r in cells for c in r[1:])
    # wide text columns -> ragged X; a compact first column when the other cells are short numbers
    spec = ("L" * n) if other_w > 14 or n <= 3 else ("L" + "C" * (n - 1))
    out = ["\\begin{center}\\begin{minipage}{\\linewidth}\\footnotesize"]
    if caption: out.append(caption + "\\par\\smallskip")
    out.append(f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}\\toprule")
    out.append(" & ".join("\\textbf{" + inline(c) + "}" for c in cells[0]) + " \\\\\\midrule")
    for r in cells[1:]:
        out.append(" & ".join(inline(c) for c in r) + " \\\\")
    out.append("\\bottomrule\\end{tabularx}\\end{minipage}\\end{center}")
    return "\n".join(out)


def main():
    lines = SRC.read_text().splitlines()
    title = lines[0].lstrip("# ").strip()
    body, refs, i, in_refs, appendix = [], [], 1, False, False
    pending_caption = None
    para = []

    def flush():
        nonlocal para
        if para: body.append(inline(" ".join(para)) + "\n"); para = []

    while i < len(lines):
        l = lines[i]
        if i == 2 and "·" in l:  # byline
            i += 1; continue
        if l.startswith("## "):
            flush(); h = l[3:].strip(); in_refs = h == "References"
            if h == "Abstract":
                body.append("\\begin{abstract}"); i += 1
                while i < len(lines) and not lines[i].startswith("## "):
                    if lines[i].strip(): body.append(inline(lines[i].strip()))
                    i += 1
                body.append("\\end{abstract}\n"); continue
            if in_refs: i += 1; continue
            m = re.match(r"Appendix ([A-Z])\. (.*)", h)
            if m:
                if not appendix: body.append("\\appendix"); appendix = True
                body.append(f"\\section{{{inline(m.group(2))}}}\\label{{app:{m.group(1)}}}")
            elif re.match(r"\d+\. ", h):
                body.append(f"\\section{{{inline(h.split('. ', 1)[1])}}}")
            else:
                body.append(f"\\section*{{{inline(h)}}}")
            i += 1; continue
        if l.startswith("### "):
            flush(); h = re.sub(r"^\d+\.\d+\s+", "", l[4:].strip())
            body.append(f"\\subsection{{{inline(h)}}}"); i += 1; continue
        if in_refs:
            m = re.match(r"(\d+)\. (.*)", l)
            if m: refs.append(f"\\bibitem{{r{m.group(1)}}} {inline(m.group(2))}")
            i += 1; continue
        m = re.match(r"<\?claude block (fig\d)\?>", l)
        if m:
            flush(); f, cap = FIGS[m.group(1)]
            body.append(f"\\begin{{figure}}[!htbp]\\centering\n\\includegraphics[width=\\linewidth]{{figures/{f}}}\n"
                        f"\\caption{{{inline(cap)}}}\n\\end{{figure}}\n"); i += 1; continue
        if l.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            cap = None
            if body and body[-1].startswith("\\textbf{Table"):
                cap = body.pop().rstrip()
            body.append(table(rows, cap) + "\n"); continue
        if re.match(r"^- ", l) or re.match(r"^\d+\. ", l):
            flush(); env = "itemize" if l.startswith("- ") else "enumerate"
            body.append(f"\\begin{{{env}}}")
            while i < len(lines) and (re.match(r"^- ", lines[i]) if env == "itemize" else re.match(r"^\d+\. ", lines[i])):
                body.append("\\item " + inline(re.sub(r"^(- |\d+\. )", "", lines[i]))); i += 1
            body.append(f"\\end{{{env}}}\n"); continue
        if not l.strip():
            flush(); i += 1; continue
        para.append(l.strip()); i += 1
    flush()

    bib = "\\begin{thebibliography}{99}\\small\n" + "\n".join(refs) + "\n\\end{thebibliography}\n"
    body.insert(body.index("\\appendix"), bib + "\n\\clearpage")
    tex = PREAMBLE.replace("@TITLE@", inline(title)) + "\n".join(body) + "\n\\end{document}\n"
    OUT.write_text(tex)
    bad = sorted({c for c in tex if ord(c) > 127})
    if bad: sys.exit(f"non-ASCII left in main.tex: {bad}")
    print(OUT, len(tex), "chars")


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{amsmath}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{C}{>{\centering\arraybackslash}X}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}

\title{@TITLE@}
\author{Chaitanya Anne \quad Deepthi Sai Anantaneni \quad Satya Chalavadi\\Independent researchers}
\date{December 2026}

\begin{document}
\maketitle

"""

if __name__ == "__main__":
    main()
