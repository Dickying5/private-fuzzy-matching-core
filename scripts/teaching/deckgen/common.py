import json, html, math
import os
OUT = os.environ.get('TEACHING_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')) + os.sep
W = json.load(open(OUT + 'walkthrough.json'))
T = json.load(open(OUT + 'toy_ckks.json'))

STAGES = ["问题", "文本→向量", "打分", "离线分簇", "CKKS", "两轮协议", "攻击与加固", "反思"]

def e(s):
    return html.escape(str(s), quote=False)

def f(x, nd=4):
    return f"{x:.{nd}f}"

def lst(xs, nd=4, sep=", "):
    return "[" + sep.join(f(x, nd) for x in xs) + "]"

def ints(xs, sep=", "):
    return "[" + sep.join(str(x) for x in xs) + "]"

def footer(stage):
    if stage is None:
        return ""
    chips = "".join(
        f'<p class="{"stn" if i == stage else "st"}">{e(s)}</p>' for i, s in enumerate(STAGES))
    return f'<div class="foot">{chips}<div class="spacer"></div><p class="pn"></p></div>'

def sec(sid, body, notes, stage=None, cls="", trans="fade"):
    c = f' class="{cls}"' if cls else ""
    return (f'<section id="{sid}"{c} lang="zh-CN" data-transition="{trans}">\n'
            f'{body}\n{footer(stage)}\n<aside>{e(notes)}</aside>\n</section>\n')

def head(eb, title, i=0):
    return (f'<p class="eb rise" style="--i:{i}">{e(eb)}</p>'
            f'<h2 class="t rise" style="--i:{i+1}">{title}</h2>')

def P(text, cls="tx", i=None, extra=""):
    st = f' style="--i:{i}"' if i is not None else ""
    anim = " rise" if i is not None else ""
    return f'<p class="{cls}{anim}{extra}"{st}>{text}</p>'

def table(headers, rows, cls="tb", widths=None, rowcls=None, style=""):
    out = [f'<table class="{cls}"' + (f' style="{style}"' if style else "") + '>']
    out.append("<tr>" + "".join(
        f'<th{(" style=" + chr(34) + "width:" + widths[i] + chr(34)) if widths and widths[i] else ""}'
        f'{" class=" + chr(34) + "r" + chr(34) if h.startswith("#") else ""}>'
        f'{h.lstrip("#")}</th>' for i, h in enumerate(headers)) + "</tr>")
    for ri, r in enumerate(rows):
        cells = []
        for c in r:
            if isinstance(c, tuple):
                txt, k = c
                cells.append(f'<td class="{k}">{txt}</td>')
            else:
                cells.append(f"<td>{c}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    return "".join(out)

def bar(value, maxv, width_px, cls="bar", i=0, label="", lw=220, val_txt=None, vw=150):
    w = max(2, int(round(width_px * min(value, maxv) / maxv)))
    vt = val_txt if val_txt is not None else f(value, 3)
    return (f'<div class="rowc"><p class="sm" style="width:{lw}px">{label}</p>'
            f'<div class="track" style="width:{width_px}px"><div class="{cls}" style="width:{w}px;--i:{i}"></div></div>'
            f'<p class="mono" style="width:{vw}px">{vt}</p></div>')
