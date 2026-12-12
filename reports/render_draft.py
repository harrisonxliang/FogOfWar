"""Render REPORT_DRAFT.md to PDF for a page count (11pt serif, 1in margins, letter).
Needs markdown + weasyprint (not in the project venv):  python render_draft.py REPORT_DRAFT.md out.pdf reports/"""
import sys, markdown, weasyprint
src = open(sys.argv[1]).read()
src = src.split('### Figures and tables to produce')[0]
html = markdown.markdown(src, extensions=['tables'])
css = '''@page { size: letter; margin: 1in; }
body { font-family: "Times New Roman", "DejaVu Serif", serif; font-size: 11pt; line-height: 1.25; }
h1 { font-size: 15pt; } h2 { font-size: 12.5pt; margin: 12pt 0 4pt; } h3 { font-size: 11pt; margin: 9pt 0 3pt; }
p, li { margin: 3pt 0; } ul, ol { margin: 2pt 0; padding-left: 18pt; }
table { border-collapse: collapse; font-size: 9pt; margin: 4pt 0; } td, th { border-bottom: 0.5pt solid #999; padding: 1.5pt 4pt; }
img { width: 85%; display: block; margin: 0 auto; } hr { display: none; }'''
doc = weasyprint.HTML(string=f'<html><head><style>{css}</style></head><body>{html}</body></html>', base_url=sys.argv[3]).render()
doc.write_pdf(sys.argv[2]); print('pages', len(doc.pages))
