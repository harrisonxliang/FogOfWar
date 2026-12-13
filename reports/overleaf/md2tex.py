"""Convert reports/REPORT_DRAFT.md to an Overleaf project (main.tex + figures/).

Handles the subset of Markdown the draft uses: title/author lines, ## / ### headings,
paragraphs, - and 1. lists, **bold**, *italic*, `code`, pipe tables (a "**Table N.** ..."
paragraph right before a table becomes its caption), and images followed by a
"*Figure N. ...*" caption line.

    python md2tex.py ../REPORT_DRAFT.md out_dir
"""
import re
import shutil
import sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
REPORTS = SRC.parent

UNI = {'≥': r'$\geq$', '≤': r'$\leq$', '→': r'$\rightarrow$', '±': r'$\pm$', '≈': r'$\approx$',
       '…': r'\ldots{}', '–': '--', '—': '---', '×': r'$\times$', '≪': r'$\ll$'}


def esc(t):
    """Escape LaTeX specials in plain text (no markup inside)."""
    t = t.replace('\\', r'\textbackslash{}')
    for a, b in (('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_'), ('$', r'\$'),
                 ('{', r'\{'), ('}', r'\}'), ('^', r'\^{}'), ('~', r'$\sim$'),
                 ('<', r'\textless{}'), ('>', r'\textgreater{}')):
        t = t.replace(a, b)
    for a, b in UNI.items():
        t = t.replace(a, b)
    return t


def quotes(t):
    return re.sub(r'"([^"]*)"', r"``\1''", t)


def inline(t):
    """Markdown inline -> LaTeX. Code spans first (verbatim-ish), then bold, italic."""
    parts = re.split(r'(`[^`]*`)', t)
    out = []
    for p in parts:
        if p.startswith('`') and p.endswith('`') and len(p) > 1:
            out.append(r'\texttt{' + esc(p[1:-1]).replace('/', r'/\allowbreak{}') + '}')
            continue
        p = quotes(p)
        p = esc(p)
        p = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', p)
        p = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'\\emph{\1}', p)
        out.append(p)
    return ''.join(out)


def table(rows, caption):
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    n = len(head)
    longest = [max(len(r[i]) for r in [head] + body) for i in range(n)]
    spec = ''.join('X' if longest[i] > 28 else 'l' for i in range(n))
    if 'X' not in spec:
        spec = 'X' + spec[1:]
    if n > 4:                     # wide numeric tables: let every value column wrap evenly
        spec = 'l' + 'X' * (n - 1)
    s = [r'\begin{table}[htbp]', r'\centering\small']
    if caption:
        s.append(r'\caption{' + caption + '}')
    s += [r'\begin{tabularx}{\linewidth}{' + spec + '}', r'\toprule',
          ' & '.join(r'\textbf{' + inline(h) + '}' for h in head) + r' \\', r'\midrule']
    s += [' & '.join(inline(c) for c in r) + r' \\' for r in body]
    s += [r'\bottomrule', r'\end{tabularx}', r'\end{table}']
    return '\n'.join(s)


md = SRC.read_text().split('### Figures and tables to produce')[0]
lines = md.split('\n')
title = lines[0].lstrip('# ').strip()
i = 1
while not lines[i].strip():
    i += 1
team_line = lines[i]
course_line = lines[i + 1] if lines[i + 1].strip() and not lines[i + 1].startswith('#') else ''

body, para, lst, lst_kind = [], [], [], None
pending_caption = None


def flush_para():
    global para
    if para:
        body.append(inline(' '.join(para)) + '\n')
        para = []


def flush_list():
    global lst, lst_kind
    if lst:
        env = 'itemize' if lst_kind == 'ul' else 'enumerate'
        body.append(f'\\begin{{{env}}}\n' + '\n'.join(r'\item ' + inline(x) for x in lst) + f'\n\\end{{{env}}}\n')
        lst, lst_kind = [], None


j = i + (2 if course_line else 1)
in_abstract = False
while j < len(lines):
    l = lines[j]
    st = l.strip()
    if st == '---':
        j += 1
        continue
    m_img = re.match(r'!\[[^\]]*\]\(([^)]+)\)', st)
    if m_img:
        flush_para(); flush_list()
        cap = ''
        if j + 1 < len(lines) and lines[j + 1].strip().startswith('*Figure'):
            cap = lines[j + 1].strip().strip('*')
            cap = re.sub(r'^Figure \d+\.\s*', '', cap)
            j += 1
        src = m_img.group(1)
        dst = 'figures/' + Path(src).name
        try:                      # print at the figure's own size (200 dpi PNG), capped at 0.92 of a 6.5in line
            import struct
            png = (SRC.parent / src).read_bytes()[16:20]
            frac = min(0.92, struct.unpack('>I', png)[0] / 200 / 6.5)
        except Exception:
            frac = 0.92
        body.append('\\begin{figure}[htbp]\n\\centering\n'
                    f'\\includegraphics[width={frac:.2f}\\linewidth]{{{dst}}}\n'
                    f'\\caption{{{inline(cap)}}}\n\\end{{figure}}\n')
        j += 1
        continue
    if st.startswith('|'):
        flush_para(); flush_list()
        rows = []
        while j < len(lines) and lines[j].strip().startswith('|'):
            rows.append(lines[j]); j += 1
        body.append(table(rows, pending_caption))
        pending_caption = None
        continue
    m_cap = re.match(r'\*\*Table \d+\.\*\*\s*(.*)', st)
    if m_cap:
        flush_para(); flush_list()
        pending_caption = inline(m_cap.group(1))
        j += 1
        continue
    if st.startswith('## '):
        flush_para(); flush_list()
        if in_abstract:
            body.append(r'\end{abstract}' + '\n')
            in_abstract = False
        h = st[3:].strip()
        if h.lower() == 'abstract':
            body.append(r'\begin{abstract}' + '\n')
            in_abstract = True
        else:
            star = '' if re.match(r'^\d+\.', h) else '*'   # unnumbered heading in Markdown -> \section*
            body.append('\\section' + star + '{' + inline(re.sub(r'^\d+\.\s*', '', h)) + '}\n')
        j += 1
        continue
    if st.startswith('### '):
        flush_para(); flush_list()
        body.append(r'\subsection{' + inline(re.sub(r'^\d+\.\d+\s*', '', st[4:].strip())) + '}\n')
        j += 1
        continue
    m_ul = re.match(r'[-*]\s+(.*)', st)
    m_ol = re.match(r'\d+\.\s+(.*)', st)
    if m_ul or m_ol:
        flush_para()
        kind = 'ul' if m_ul else 'ol'
        if lst_kind and kind != lst_kind:
            flush_list()
        lst_kind = kind
        lst.append((m_ul or m_ol).group(1))
        j += 1
        continue
    if not st:
        flush_para(); flush_list()
        j += 1
        continue
    if lst and l.startswith('  '):          # continuation of a list item
        lst[-1] += ' ' + st
    else:
        flush_list()
        para.append(st)
    j += 1
flush_para(); flush_list()
if in_abstract:
    body.append(r'\end{abstract}' + '\n')

m_team = re.search(r'"([^"]+)"', team_line)
team = m_team.group(1) if m_team else ''
members = team_line.split(':**', 1)[-1].strip() if ':**' in team_line else team_line
course = re.sub(r'\s*\(draft[^)]*\)', '', course_line.strip())
preamble = r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{newtxtext,newtxmath}
\usepackage[letterpaper,margin=1in]{geometry}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs,tabularx}
\usepackage{enumitem}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\setlist{nosep,leftmargin=1.4em,topsep=2pt}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\renewcommand{\arraystretch}{1.1}

'''
doc = preamble + (
    f'\\title{{{inline(title)}}}\n'
    f'\\author{{{inline(members)}\\\\\n'
    f'\\small Team ``{esc(team)}\'\'' + (f' \\quad {inline(course)}' if course else '') + '}\n\\date{}\n\n'
    '\\begin{document}\n\\maketitle\n\\vspace{-2.5em}\n\n' + '\n'.join(body) + '\n\\end{document}\n')

OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
(OUT / 'main.tex').write_text(doc)
for f in re.findall(r'\\includegraphics\[[^\]]*\]\{figures/([^}]+)\}', doc):
    shutil.copy(REPORTS / 'figures' / f, OUT / 'figures' / f)
print('wrote', OUT / 'main.tex')
