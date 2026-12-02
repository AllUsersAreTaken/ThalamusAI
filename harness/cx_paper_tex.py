#!/usr/bin/env python
"""Convert Paper 1's markdown into a single-column LaTeX article.

The markdown in `docs/PAPER_CONNECTOME_2026.md` is the source of truth; this
script only re-lays it out.  It preserves the paper's own section numbers so that
every "§N.M" pointer becomes `\\sref{N.M}` (a hyperlinked `\\S\\ref`), turns pipe
tables into booktabs `longtable`s, turns the §14 script map into a table, turns
§15 into a real `thebibliography` with author-year `\\citep`/`\\citet` calls, and
places the two figures after §8.4 and §11.3.

  python harness/cx_paper_tex.py        # write docs/paper1/main.tex

Anything it cannot convert faithfully is a hard error, not a silent fallback: a
§pointer with no section, an unrecognised citation, a leftover asterisk.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "docs", "PAPER_CONNECTOME_2026.md")
OUTDIR = os.path.join(ROOT, "docs", "paper1")
OUT = os.path.join(OUTDIR, "main.tex")

PRE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage[authoryear,round]{natbib}
\usepackage[protrusion=true,expansion=false]{microtype}
\usepackage[colorlinks=true,linkcolor=black,citecolor=blue,urlcolor=blue]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt}
\emergencystretch=3em
\sloppy
\renewcommand{\refname}{}
% "§N.M" in the markdown becomes a linked \S\ref; see \sref below.
\newcommand{\sref}[1]{\S\ref{sec:#1}}
"""

TODO = r"""% ===========================================================================
% PRE-UPLOAD TODO (user-only; never invented by an agent)
%   1. Author name:   replace \_[name to appear on arXiv]\_  (header + \author)
%   2. Contact email: replace \_[email to appear on arXiv]\_
%   3. Artifacts:     make https://github.com/AllUsersAreTaken/Parallel-Inference
%                     public, or archive it to Zenodo and cite the DOI here.
% The three placeholders above are deliberately left unfilled and visible in the
% PDF.  Everything else in this file is generated from
% docs/PAPER_CONNECTOME_2026.md by harness/cx_paper_tex.py.
% ===========================================================================
"""

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
           "^": r"\textasciicircum{}"}
UNI = {"\u2013": "--", "\u2014": "---", "\u2212": "$-$", "\u00a7": r"\S",
       "\u00d7": r"$\times$", "\u2192": r"$\to$", "\u00b1": r"$\pm$",
       "\u0394": r"$\Delta$", "\u00b7": r"$\cdot$", "\u2248": r"$\approx$",
       "\u2016": r"$\|$", "\u2264": r"$\le$", "\u2265": r"$\ge$",
       "\u00b2": "$^2$", "\u2026": r"\dots{}", "\u00b5": r"$\mu$",
       "\u2208": r"$\in$", "\u03b7": r"$\eta$"}

CITES = [
    ("Elhage et al., 2021", "elhage21"), ("Olsson et al., 2022", "olsson22"),
    ("Wang et al., 2023", "wang23"), ("Conmy et al., 2023", "conmy23"),
    ("Templeton et al., 2024", "templeton24"), ("Lieberum et al., 2024", "lieberum24"),
    ("Meng et al., 2022", "meng22"), ("Meng et al., 2023", "meng23"),
    ("Geva et al., 2021", "geva21"), ("Hu et al., 2022", "hu22"),
    ("Todd et al., 2024", "todd24"), ("Hendel et al., 2023", "hendel23"),
    ("Hernandez et al., 2024", "hernandez24"), ("Hazy Research, 2026", "hazy26"),
    ("Qwen Team, 2025", "qwen3"), ("Zhang & Sennrich, 2019", "zhang19"),
    ("Clark et al., 2018", "clark18"), ("Rajpurkar et al., 2016", "rajpurkar16"),
    ("Rajpurkar et al., 2018", "rajpurkar18"), ("Cobbe et al., 2021", "cobbe21"),
]
CITE_MAP = dict(CITES)
# §15's entries, in the order the reference list prints them.
BIB = [
    ("Clark et al.(2018)", "clark18", "Clark"),
    ("Cobbe et al.(2021)", "cobbe21", "Cobbe"),
    ("Conmy et al.(2023)", "conmy23", "Conmy"),
    ("Elhage et al.(2021)", "elhage21", "Elhage"),
    ("Geva et al.(2021)", "geva21", "Geva"),
    ("Hazy Research(2026)", "hazy26", "Hazy Research"),
    ("Hendel et al.(2023)", "hendel23", "Hendel"),
    ("Hernandez et al.(2024)", "hernandez24", "Hernandez"),
    ("Hu et al.(2022)", "hu22", "Hu"),
    ("Lieberum et al.(2024)", "lieberum24", "Lieberum"),
    ("Meng et al.(2022)", "meng22", "Meng"),
    ("Meng et al.(2023)", "meng23", "Meng"),
    ("Olsson et al.(2022)", "olsson22", "Olsson"),
    ("Qwen Team(2025)", "qwen3", "Qwen Team"),
    ("Rajpurkar et al.(2016)", "rajpurkar16", "Rajpurkar"),
    ("Rajpurkar et al.(2018)", "rajpurkar18", "Rajpurkar"),
    ("Templeton et al.(2024)", "templeton24", "Templeton"),
    ("Todd et al.(2024)", "todd24", "Todd"),
    ("Wang et al.(2023)", "wang23", "Wang"),
    ("Zhang \\& Sennrich(2019)", "zhang19", "Zhang"),
]
NARR = re.compile(r"(Elhage et al\.|Olsson et al\.|Wang et al\.|Conmy et al\.|"
                  r"Templeton et al\.|Lieberum et al\.|Meng et al\.|Geva et al\.|"
                  r"Hu et al\.|Todd et al\.|Hendel et al\.|Hernandez et al\.|"
                  r"Qwen Team|Hazy Research|Zhang & Sennrich|Clark et al\.|"
                  r"Rajpurkar et al\.|Cobbe et al\.)\s+\((\d{4})\)")

ERR = []
LABELS = set()
QUOTES = [0]


def err(msg):
    ERR.append(msg)


def esc(s):
    return "".join(SPECIAL.get(ch, ch) for ch in s)


def uni(s):
    for k, v in UNI.items():
        s = s.replace(k, v)
    return s.replace(r"$\eta$$^2$", r"$\eta^2$")


def fix_quotes(s):
    out = []
    for ch in s:
        if ch == '"':
            out.append("``" if QUOTES[0] % 2 == 0 else "''")
            QUOTES[0] += 1
        else:
            out.append(ch)
    return "".join(out)


def code_tex(s):
    return uni(esc(s))


def key_of(text):
    """Map an author-year string to a \bibitem key, tolerating escaped &"."""
    if text in CITE_MAP:
        return CITE_MAP[text]
    return CITE_MAP.get(text.replace("\\&", "&"))


def cite(s):
    def paren(m):
        inner = re.sub(r"\s+", " ", m.group(1))
        parts = [p.strip() for p in inner.split(";")]
        keys, prev = [], None
        for p in parts:
            k = key_of(p)
            if k is None and re.fullmatch(r"\d{4}", p) and prev:
                k = key_of(f"{prev}, {p}")
                if k is None:
                    head = prev.rsplit(",", 1)[0].strip()
                    k = key_of(f"{head}, {p}")
            if k is None:
                return m.group(0)
            keys.append(k)
            prev = p.rsplit(",", 1)[0] if "," in p else prev
        return r"\citep{%s}" % ",".join(keys)

    s = re.sub(r"\(([^()]{3,240})\)", paren, s)

    def narr(m):
        k = key_of(f"{m.group(1)}, {m.group(2)}")
        if k is None:
            err(f"unknown narrative citation {m.group(0)!r}")
            return m.group(0)
        return r"\citet{%s}" % k

    return NARR.sub(narr, s)


def inline(s, quotes=True):
    s = re.sub(r"\s*\n\s*", " ", s)   # markdown soft wraps re-flow in LaTeX
    s = s.replace("\\|", "|")
    stash = []

    def put(m):
        stash.append(m.group(1))
        return "\x00%d\x00" % (len(stash) - 1)

    s = re.sub(r"`([^`]*)`", put, s)
    s = esc(s)
    s = cite(s)
    s = re.sub(r"\u00a7\s*(\d+(?:\.\d+)?)",
               lambda m: r"\sref{%s}" % m.group(1), s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s, flags=re.S)
    s = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"\\emph{\1}", s)
    s = uni(s)
    s = re.sub(r"(https?://[^\s{}]+)", r"\\url{\1}", s)
    if quotes:
        s = fix_quotes(s)
    def restore(m):
        raw = stash[int(m.group(1))]
        # a long path is unbreakable in \texttt{}: allow a break after its slashes
        if (len(raw) > 16 and all(ord(c) < 128 for c in raw)
                and not set(raw) & set(" %#\\") and "/" in raw
                and raw.count("{") == raw.count("}")):
            return "\\texttt{%s}" % code_tex(raw).replace("/", "/\\allowbreak{}")
        return "\\texttt{%s}" % code_tex(raw)

    s = re.sub("\x00(\\d+)\x00", restore, s)
    return s


def plain(s):
    return re.sub(r"[`*]", "", s).strip()


def table(rows, header):
    ncol = len(header)
    lens = []
    for i in range(ncol):
        lens.append(max([len(plain(header[i]))] +
                        [len(plain(r[i])) for r in rows if i < len(r)]))
    # p{} widths plus 2*3pt of \tabcolsep per gutter must fit the text block,
    # and a column must be at least as wide as its longest unbreakable word
    # (a \texttt{} path cannot hyphenate).
    avail = 0.90 - (ncol - 1) * 0.0133
    mins = []
    for i in range(ncol):
        words = [plain(c) for r in rows for c in [r[i] if i < len(r) else ""]]
        longest = max([len(w) for c in words for w in re.split(r"[\s,]+", c)] + [1])
        mins.append(max(0.06, min(0.42, longest * 0.0098)))
    if sum(mins) > avail:
        mins = [x * avail / sum(mins) for x in mins]
    rest = avail - sum(mins)
    w = [max(6.0, float(l)) ** 0.55 for l in lens]
    tot = sum(w)
    widths = [mins[i] + rest * w[i] / tot for i in range(ncol)]
    size = "\\scriptsize" if ncol >= 6 else ("\\footnotesize" if ncol >= 4 else "")
    spec = "".join(">{\\raggedright\\arraybackslash}p{%.3f\\linewidth}" % x
                   for x in widths)
    head = " & ".join(inline(h) for h in header) + r" \\"
    body = []
    for r in rows:
        cells = [inline(c) if i < len(r) else "" for i, c in enumerate(r)]
        cells += [""] * (ncol - len(cells))
        body.append(" & ".join(cells) + r" \\")
    out = ["{" + size if size else "", r"\setlength{\tabcolsep}{3pt}",
           r"\hyphenpenalty=10000 \exhyphenpenalty=10000\relax",
           r"\begin{longtable}{@{}%s@{}}" % spec,
           r"\toprule", head, r"\midrule", r"\endfirsthead",
           r"\toprule", head, r"\midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    out += body
    out += [r"\end{longtable}", "}" if size else ""]
    return "\n".join(x for x in out if x != "")


def split_row(line):
    cells, cur, i = [], "", 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "\\|"
            i += 2
            continue
        if ch == "|":
            cells.append(cur)
            cur = ""
            i += 1
            continue
        cur += ch
        i += 1
    cells.append(cur)
    if cells and cells[0].strip() == "":
        cells = cells[1:]
    if cells and cells[-1].strip() == "":
        cells = cells[:-1]
    return [c.strip() for c in cells]


def parse_table(block):
    lines = [l for l in block.split("\n") if l.strip().startswith("|")]
    header = split_row(lines[0])
    rows = [split_row(l) for l in lines[2:]]
    return rows, header


def list_items(block, bullet):
    pat = r"^\s*[-*]\s+(.*)$" if bullet else r"^\s*\d+\.\s+(.*)$"
    items, cur = [], None
    for line in block.split("\n"):
        m = re.match(pat, line)
        if m:
            if cur is not None:
                items.append(cur)
            cur = m.group(1).strip()
        elif line.strip() == "":
            continue
        elif cur is not None:
            cur = cur + " " + line.strip()
        else:
            err(f"orphan list continuation {line[:60]!r}")
    if cur is not None:
        items.append(cur)
    return items


def parse_scripts(s):
    """`a.py`, `b.py` (what) ; `c.py` (what) -> [(names, what), ...]"""
    rows, names, i = [], [], 0
    while i < len(s):
        ch = s[i]
        if ch == "`":
            j = s.find("`", i + 1)
            if j < 0:
                break
            names.append(s[i + 1:j])
            i = j + 1
            # swallow the separators between two script names
            m = re.match(r"(?:,| and)\s+`", s[i:])
            if m:
                i += m.end() - 1
            continue
        if ch == "(" and names:
            depth, j = 0, i
            while j < len(s):
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            desc = s[i + 1:j].strip()
            if desc == "the two figures, read from the atlas":
                # FIGREFn is substituted after the table is escaped, so the
                # \ref reaches LaTeX as a real reference
                desc = ("the two figures (FIGREF1, FIGREF2), read from the atlas")
            rows.append((names, desc))
            names = []
            i = j + 1
            continue
        i += 1
    if names:
        rows.append((names, ""))
    return rows


FIG1 = r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figs/fig1_ladder.pdf}
\caption{The \sref{8.3} gain ladder and the \sref{8.4} attention shift, read from
\texttt{thal\_run\_400}, \texttt{thal2\_run} and \texttt{thal2\_attn} by
\texttt{harness/cx\_paper\_figs.py}. (a)~RAG conflict accuracy and (b)~the
perplexity cost against the frozen model, per gate-band configuration, with the
band as the bar colour; the 400-step rung-2 intermediate (0.513, $+$0.31~\%) is a
run-log number that no atlas table stores, so it is not plotted.
(c)~Attention mass at the answer position over 150 held-out memos, base and
gated, updated and stale, with $\Delta(\text{up}-\text{st})$ and the item sign
split: upstream gating moves the late read off the stale claim at L20--L26 in
150/150 memos, and L27 is not the locus.}
\label{fig:ladder}
\end{figure}
"""

FIG2 = r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figs/fig2_cartridge.pdf}
\caption{The \sref{11.3} query-only cartridge against a weight edit, read from
\texttt{cart\_sweep} and \texttt{spanq}. Left axis: conflicts repaired out of
150 with the question span gated and no document token touched (59), the
\texttt{mid} cartridge alone (119), that cartridge plus an 8-token document-tail
recompute (139), and the whole document gated (148). Right axis: document K/V
max$|\Delta|$, which is 0.000e$+$00 at every cartridge point --- the document's
K/V, logits and cache stay bit-identical --- while a six-layer LoRA changes it by
49.74 on 20/20 memos.}
\label{fig:cartridge}
\end{figure}
"""


def main():
    md = open(SRC, encoding="utf-8").read().replace("\r\n", "\n")
    blocks = md.split("\n\n")

    if not blocks[0].startswith("# "):
        print("no title block", file=sys.stderr)
        return 1
    title_md = blocks[0][2:].strip()
    date_md = blocks[1].strip()
    author_block = blocks[2]
    note_md = blocks[3].strip()

    # every heading label first, so §pointers can be checked against them
    for b in blocks:
        m = re.match(r"^##\s+(\d{1,2})\.\s+", b)
        if m:
            LABELS.add(m.group(1))
        m = re.match(r"^###\s+(\d{1,2}\.\d)\s+", b)
        if m:
            LABELS.add(m.group(1))

    fields = {}
    for line in author_block.split("\n"):
        m = re.match(r"\*\*(Author|Affiliation|Contact|Artifacts):\*\*\s*(.*)", line)
        if m:
            fields[m.group(1)] = m.group(2).strip()
        elif line.strip() and fields:
            fields["Artifacts"] = fields.get("Artifacts", "") + " " + line.strip()
    if set(fields) != {"Author", "Affiliation", "Contact", "Artifacts"}:
        print("author block is missing a field", file=sys.stderr)
        return 1
    url = re.search(r"https?://\S+", fields["Artifacts"]).group(0)
    art_tail = fields["Artifacts"].split("\u2014", 1)[-1].strip()
    todo_md = ""
    if "**Pre-upload TODO:**" in art_tail:
        art_tail, todo_md = art_tail.split("**Pre-upload TODO:**", 1)
        art_tail, todo_md = art_tail.strip(), todo_md.strip()
    # the arXiv placeholders are optional: a real author block replaces them
    known = fields["Author"] + fields["Contact"]
    holes = [w for w in ("_[name to appear on arXiv]_", "_[email to appear on arXiv]_")
             if w in known]
    if len(holes) == 1:
        err("only one of the two arXiv placeholders is present")

    out = [PRE] + ([TODO] if todo_md else []) + [
        r"\title{%s}" % inline(title_md, quotes=False), "",
           r"\author{\textbf{Author:} %s\\[1pt] \textbf{Affiliation:} %s\\[1pt] "
           r"\textbf{Contact:} %s\\[1pt] \textbf{Artifacts:} \url{%s}}"
           % (inline(fields["Author"], quotes=False),
              inline(fields["Affiliation"], quotes=False),
              inline(fields["Contact"], quotes=False), url),
           r"\date{%s}" % inline(date_md, quotes=False), "",
           r"\begin{document}", r"\maketitle", "",
           r"\begin{center}\footnotesize %s\end{center}" % inline(art_tail),
           r"\begin{center}\footnotesize\emph{%s}\end{center}"
           % inline(note_md.strip("*")),
           ""]
    if todo_md:
        out += [r"\begin{center}\footnotesize\textbf{Pre-upload TODO:} %s"
                r"\end{center}" % inline(todo_md), ""]

    in_abs = False
    bib_done = FIG1_done = FIG2_done = False
    sub = sec = ""
    for i, block in enumerate(blocks):
        if i < 4 or block.strip() == "---" or not block.strip():
            continue
        if block.startswith("## Abstract"):
            out += [r"\begin{abstract}"]
            in_abs = True
            continue
        m = re.match(r"^##\s+(\d{1,2})\.\s+(.*)$", block)
        if m:
            if in_abs:
                out += [r"\end{abstract}", ""]
                in_abs = False
            num, head = m.group(1), m.group(2).strip()
            sub = ""
            sec = num
            out += [r"\section{%s}\label{sec:%s}" % (inline(head, quotes=False), num), ""]
            continue
        m = re.match(r"^###\s+(\d{1,2}\.\d)\s+(.*)$", block)
        if m:
            num, head = m.group(1), m.group(2).strip()
            sub = num
            out += [r"\subsection{%s}\label{sec:%s}" % (inline(head, quotes=False), num), ""]
            continue
        m = re.match(r"^###\s+(.*)$", block)
        if m:
            # an unnumbered sub-heading
            out += [r"\subsection*{%s}" % inline(m.group(1).strip(), quotes=False), ""]
            continue
        if in_abs:
            QUOTES[0] = 0
            if block.count('"') % 2:
                err("odd number of quotes in the abstract")
            out += [inline(block), ""]
            continue
        if block.lstrip().startswith("|"):
            rows, header = parse_table(block)
            out += [table(rows, header), ""]
            if sub == "8.4" and not FIG1_done:
                out += [FIG1, ""]
                FIG1_done = True
            elif sub == "11.3" and not FIG2_done:
                out += [FIG2, ""]
                FIG2_done = True
            continue
        if block.startswith("- "):
            items = list_items(block, bullet=True)
            if sec == "15":
                out.append(r"\begin{thebibliography}{%d}" % len(BIB))
                for it in items:
                    if len(BIB) <= len([x for x in out if x.startswith(r"\bibitem")]):
                        err("more reference entries than keys")
                        break
                    label, key, surname = BIB[len([x for x in out
                                                    if x.startswith(r"\bibitem")])]
                    if not it.startswith(surname):
                        err(f"reference {it[:30]!r} is not {surname}")
                    out.append(r"\bibitem[%s]{%s} %s" % (label, key, inline(it)))
                out += [r"\end{thebibliography}", ""]
                bib_done = True
            else:
                out += [r"\begin{itemize}", r"\setlength{\itemsep}{1pt}"]
                for it in items:
                    out.append(r"\item %s" % inline(it))
                out += [r"\end{itemize}", ""]
            continue
        if re.match(r"^\d+\.\s+", block):
            items = list_items(block, bullet=False)
            out += [r"\begin{enumerate}", r"\setlength{\itemsep}{1pt}"]
            for it in items:
                out.append(r"\item %s" % inline(it))
            out += [r"\end{enumerate}", ""]
            continue
        if block.startswith("Scripts, in the order the paper reads:"):
            body = block.split("Every run is a project file")[0]
            s = body.split("Scripts, in the order the paper reads:", 1)[1].strip()
            if s.endswith(")"):
                pass
            rows = parse_scripts(s)
            names_src = set(n for n in re.findall(r"`([^`]+)`", s)
                            if re.search(r"\.(py|sh)$", n))
            names_out = set(n for names, _ in rows for n in names)
            if names_src != names_out:
                err(f"§14 map lost scripts: {sorted(names_src ^ names_out)}")
            head = ["script", "what it measures"]
            tb = table([(", ".join("`%s`" % n for n in names), d)
                        for names, d in rows], head)
            tb = tb.replace("FIGREF1", r"Fig.~\ref{fig:ladder}").replace(
                "FIGREF2", r"Fig.~\ref{fig:cartridge}")
            out += [r"The reproduction map, script by script:", "", tb, ""]
            rest = "Every run is a project file" + block.split(
                "Every run is a project file", 1)[-1]
            out += [inline(rest), ""]
            continue
        out += [inline(block), ""]

    if in_abs:
        out += [r"\end{abstract}", ""]
    if not bib_done:
        err("§15 reference list was not converted")

    text = "\n".join(out) + "\n\\end{document}\n"

    # ---- hard checks -------------------------------------------------------
    for lab in set(re.findall(r"\\sref\{([^}]+)\}", text)):
        if lab not in LABELS:
            err(f"§{lab} pointer has no section")
    left = re.findall(r"[A-Z][\w'&.]+ et al\.,? \d{4}", text)
    if left:
        err(f"unconverted citation {left[0]!r}")
    if not FIG1_done or not FIG2_done:
        err("a figure was not placed")
    if re.search(r"\*\*|(?<![\w*])\*[A-Za-z]", text):
        err("leftover markdown asterisks")
    if ERR:
        print("[FAIL] the conversion is not faithful:", file=sys.stderr)
        for e in ERR:
            print("  " + e, file=sys.stderr)
        return 1

    os.makedirs(OUTDIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    n_fig = text.count(r"\begin{figure}")
    n_tab = text.count(r"\begin{longtable}")
    n_bib = text.count(r"\bibitem")
    n_cite = text.count(r"\citep{") + text.count(r"\citet{")
    print(f"[out] {os.path.relpath(OUT, ROOT)}: {len(text.splitlines())} lines, "
          f"{n_tab} tables, {n_fig} figures, {n_bib} references, {n_cite} citations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
