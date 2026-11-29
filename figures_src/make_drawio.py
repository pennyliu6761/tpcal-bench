"""Editable draw.io versions of the two concept figures (Figure 1 framework, Figure 2 EB-Tail).

    python figures_src/make_drawio.py

Writes figures_src/Fig1_framework.drawio and figures_src/Fig2_ebtail.drawio. The layout follows
scripts/60_paper_figures.py (fig_framework, fig_method); open the files in draw.io (diagrams.net),
edit, and export PDF via File > Export as > PDF.
"""
import os
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = 'fontFamily=Arial;fontColor=#1F1F1F;'
EDGE = ('edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=blockThin;endFill=1;'
        'strokeColor=#5F5E5A;strokeWidth=1.5;')
BLUE, GREEN, GRAY, YELLOW = '#E3EEFB', '#DCF3EA', '#F3F2EE', '#FCECC8'


class Diagram:
    def __init__(self, name, width, height):
        self.name, self.w, self.h, self.cells, self.n = name, width, height, [], 2

    def box(self, x, y, w, h, title, body, fill):
        cid = f'n{self.n}'; self.n += 1
        value = f'<b style="font-size:12px">{escape(title)}</b><br><span style="font-size:11px">' + \
                '<br>'.join(escape(t) for t in body.split('\n')) + '</span>'
        style = (f'rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=#B9B8B2;'
                 f'verticalAlign=top;spacingTop=6;{FONT}fontSize=11;')
        self.cells.append(f'<mxCell id="{cid}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry"/></mxCell>')
        return cid

    def edge(self, src, dst, exit_y=0.5, entry_y=0.5):
        cid = f'e{self.n}'; self.n += 1
        style = EDGE + f'exitX=1;exitY={exit_y};exitDx=0;exitDy=0;entryX=0;entryY={entry_y};entryDx=0;entryDy=0;'
        self.cells.append(f'<mxCell id="{cid}" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
                          f'<mxGeometry relative="1" as="geometry"/></mxCell>')

    def write(self, path):
        xml = (f'<mxfile host="app.diagrams.net"><diagram name="{self.name}" id="{self.name}">'
               f'<mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
               f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0">'
               '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + ''.join(self.cells) +
               '</root></mxGraphModel></diagram></mxfile>')
        ET.fromstring(xml)  # well-formed check
        with open(path, 'w', encoding='utf-8') as f:
            f.write(xml)
        print(os.path.relpath(path))


def fig1():
    # 60_paper_figures.fig_framework: 16.4 x 2.4 units on 7.4 in; 1 in = 100 px
    s, H = 740 / 16.4, 2.4
    d = Diagram('Fig1_framework', 740, 110)
    steps = [('Data', '4 benign tool\necosystems;\n2 attack families', BLUE),
             ('Detectors', 'small LLM judges\nand a classifier;\nno training', BLUE),
             ('Transfer', 'set threshold on\n3 ecosystems;\ntest on the 4th', GRAY),
             ('Calibrate', 'optionally use k\nbenign target\ndescriptions', GREEN),
             ('Evaluate', 'FPR per\necosystem;\nworst case; recall', GRAY)]
    w, gap, ids = 2.75, 0.62, []
    for i, (t, b, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        ids.append(d.box(x * s, (H - 0.2 - 2.05) * s, w * s, 2.05 * s, t, b, c))
    for a, b in zip(ids, ids[1:]):
        d.edge(a, b)
    d.write(os.path.join(HERE, 'Fig1_framework.drawio'))


def fig2():
    # 60_paper_figures.fig_method: 16.4 x 3.7 units on 7.4 in
    s, H = 740 / 16.4, 3.7
    d = Diagram('Fig2_ebtail', 740, 170)
    g = lambda x, y, w, h: (x * s, (H - y - h) * s, w * s, h * s)
    src = d.box(*g(0.1, 1.95, 5.0, 1.65), 'Source ecosystems', 'average benign center and spread;\ntail threshold', BLUE)
    tgt = d.box(*g(0.1, 0.1, 5.0, 1.65), 'Target ecosystem', 'k benign descriptions:\ntheir center and spread', GREEN)
    comb = d.box(*g(5.9, 0.6, 5.0, 2.5), 'Combine', 'weight w on the target;\nw grows with k and with\nhow much ecosystems differ', YELLOW)
    dec = d.box(*g(11.7, 0.6, 4.6, 2.5), 'Decide', 'standardize the score;\nflag it if it exceeds\nthe tail threshold', GRAY)
    d.edge(src, comb, entry_y=0.3)
    d.edge(tgt, comb, entry_y=0.7)
    d.edge(comb, dec)
    d.write(os.path.join(HERE, 'Fig2_ebtail.drawio'))


if __name__ == '__main__':
    fig1(); fig2()
