"""Render paper/arxiv/paper_arxiv.md as LaTeX-article-styled HTML for a PDF preview (Chrome headless prints it).
Same structure as main.tex: numbered sections, references before lettered appendices, figure captions from md_to_tex.FIGS.
Run from the project root:  python3 paper/arxiv/md_to_html.py"""
import re, html, pathlib, sys
sys.path.insert(0, "paper/arxiv")
from md_to_tex import FIGS

SRC = pathlib.Path("paper/arxiv/paper_arxiv.md"); OUT = pathlib.Path("paper/arxiv/preview.html")


def inline(s):
    codes = []
    def keep(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>"); return f"\x03{len(codes)-1}\x04"
    s = re.sub(r"`([^`]+)`", keep, s)
    s = html.escape(s, quote=False)
    s = re.sub(r'"([^"]*)"', "“\\1”", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"(?<=\w)'", "’", s)
    return re.sub(r"\x03(\d+)\x04", lambda m: codes[int(m.group(1))], s)


def main():
    L = SRC.read_text().splitlines()
    out, refs, i, sec, sub, app, in_refs, para, figno = [], [], 1, 0, 0, None, False, [], 0
    def flush():
        nonlocal para
        if para: out.append("<p>" + inline(" ".join(para)) + "</p>"); para = []
    while i < len(L):
        l = L[i]
        if i == 2 and "·" in l: i += 1; continue
        if l.startswith("## "):
            flush(); h = l[3:].strip(); in_refs = h == "References"
            if h == "Abstract":
                i += 1; txt = []
                while not L[i].startswith("## "):
                    if L[i].strip(): txt.append(inline(L[i].strip()))
                    i += 1
                out.append('<div class="abstract"><div class="abs-h">Abstract</div><p>' + "</p><p>".join(txt) + "</p></div>"); continue
            m = re.match(r"Appendix ([A-Z])\. (.*)", h)
            if in_refs: pass
            elif m:
                if app is None:
                    out.append("<!--REFS-->")
                app = m.group(1); sub = 0
                out.append(f'<h2 class="app">Appendix {app}&nbsp;&nbsp;{inline(m.group(2))}</h2>')
            elif re.match(r"\d+\. ", h):
                sec += 1; sub = 0; out.append(f"<h2>{sec}&nbsp;&nbsp;{inline(h.split('. ', 1)[1])}</h2>")
            else:
                out.append(f'<h2 class="unnum">{inline(h)}</h2>')
            i += 1; continue
        if l.startswith("### "):
            flush(); sub += 1; h = re.sub(r"^\d+\.\d+\s+", "", l[4:].strip())
            out.append(f"<h3>{sec}.{sub}&nbsp;&nbsp;{inline(h)}</h3>"); i += 1; continue
        if in_refs:
            m = re.match(r"(\d+)\. (.*)", l)
            if m: refs.append(f'<div class="ref"><span>[{m.group(1)}]</span><div>{inline(m.group(2))}</div></div>')
            i += 1; continue
        m = re.match(r"<\?claude block (fig\d)\?>", l)
        if m:
            flush(); figno += 1; f, cap = FIGS[m.group(1)]
            out.append(f'<figure><img src="figures/{f}"><figcaption><b>Figure {figno}:</b> {inline(cap)}</figcaption></figure>')
            i += 1; continue
        if l.startswith("|"):
            flush(); rows = []
            while i < len(L) and L[i].startswith("|"):
                if not re.match(r"^\|\s*:?-", L[i]): rows.append([c.strip() for c in L[i].strip().strip("|").split("|")])
                i += 1
            cap = out.pop() if out and out[-1].startswith("<p><b>Table") else ""
            t = '<div class="tbl">' + cap.replace("<p>", '<p class="tcap">') + "<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</tbody></table></div>"
            out.append(t); continue
        if re.match(r"^(- |\d+\. )", l):
            flush(); tag = "ul" if l.startswith("- ") else "ol"; items = []
            while i < len(L) and re.match(r"^- " if tag == "ul" else r"^\d+\. ", L[i]):
                items.append("<li>" + inline(re.sub(r"^(- |\d+\. )", "", L[i])) + "</li>"); i += 1
            out.append(f"<{tag}>{''.join(items)}</{tag}>"); continue
        if not l.strip(): flush(); i += 1; continue
        para.append(l.strip()); i += 1
    flush()
    body = "\n".join(out).replace("<!--REFS-->", '<h2 class="unnum">References</h2><div class="refs">' + "".join(refs) + '</div><div class="pb"></div>')
    title = inline(L[0].lstrip("# "))
    OUT.write_text(CSS.replace("@T@", title) + f'<div class="title">{title}</div><div class="author">Chaitanya Anne &nbsp;·&nbsp; Deepthi Sai Anantaneni &nbsp;·&nbsp; Satya Chalavadi<br><span>Independent researchers</span></div><div class="date">December 2026</div>' + body + "</body></html>")
    print(OUT)


CSS = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>@T@</title><style>
@page { size: letter; margin: 1in 1in 1in 1in; @bottom-center { content: counter(page); } }
body { font-family: "STIX Two Text", "Times New Roman", serif; font-size: 11pt; line-height: 1.32; color: #000; text-align: justify; hyphens: auto; }
.title { font-size: 17pt; text-align: center; margin: 0.2in 0 0.25in; line-height: 1.25; }
.author { text-align: center; font-size: 12pt; } .author span { font-size: 11pt; }
.date { text-align: center; font-size: 12pt; margin: 0.12in 0 0.3in; }
.abstract { margin: 0 0.45in 0.25in; font-size: 10pt; } .abs-h { text-align: center; font-weight: bold; margin-bottom: 4pt; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; break-after: avoid; } h3 { font-size: 11.5pt; margin: 12pt 0 5pt; break-after: avoid; }
p { margin: 0 0 6pt; } ul, ol { margin: 0 0 6pt; padding-left: 22pt; } li { margin-bottom: 3pt; }
code { font-family: "Latin Modern Mono", Menlo, monospace; font-size: 9pt; overflow-wrap: anywhere; }
figure { margin: 10pt 0; break-inside: avoid; text-align: center; } figure img { max-width: 100%; }
figcaption { font-size: 9.5pt; text-align: justify; margin-top: 4pt; }
.tbl { break-inside: avoid; margin: 8pt 0 10pt; font-size: 8.5pt; } .tcap { font-size: 9.5pt; margin-bottom: 4pt; }
table { border-collapse: collapse; width: 100%; border-top: 1.2px solid #000; border-bottom: 1.2px solid #000; text-align: left; }
thead th { border-bottom: 0.7px solid #000; font-weight: bold; vertical-align: bottom; } th, td { padding: 2pt 4pt; vertical-align: top; }
.refs { font-size: 9.5pt; } .ref { display: flex; gap: 6pt; margin-bottom: 4pt; } .ref span { min-width: 22pt; } .ref div { flex: 1; text-align: left; }
.pb { break-after: page; }
</style></head><body>
"""

if __name__ == "__main__":
    main()
