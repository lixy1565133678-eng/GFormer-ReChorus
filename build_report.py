"""Render verified report_content.json to PDF and editable HTML.
Use the provided document runtime, or install reportlab and Pillow locally.
"""
from pathlib import Path
from html import escape
import json
import re

from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parent


def main():
    data=json.loads((ROOT/'report_content.json').read_text(encoding='utf8'))
    pdfmetrics.registerFont(TTFont('Song',r'C:\Windows\Fonts\simsun.ttc',subfontIndex=0))
    styles={
       'p':ParagraphStyle('body',fontName='Song',fontSize=10.5,leading=17,spaceAfter=7,firstLineIndent=21,wordWrap='CJK'),
       'h2':ParagraphStyle('heading',fontName='Song',fontSize=13,leading=20,spaceBefore=13,spaceAfter=8,keepWithNext=True),
       'title':ParagraphStyle('title',fontName='Song',fontSize=18,leading=26,alignment=TA_CENTER,spaceAfter=18),
       'cell':ParagraphStyle('cell',fontName='Song',fontSize=8.1,leading=12,wordWrap='CJK'),
       'caption':ParagraphStyle('caption',fontName='Song',fontSize=9,leading=14,alignment=TA_CENTER,spaceAfter=10),
    }
    dest=ROOT/'报告-李昕祎-24334072.pdf'
    story=[Paragraph(escape(data['title']),styles['title'])]
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+escape(data['title'])+'</title>',
       '<style>body{font:16px/1.9 SimSun,"宋体",serif;color:#111;margin:40px auto;max-width:960px;padding:0 25px}h1{font-size:27px;text-align:center}h2{font-size:21px;margin-top:30px}p{text-indent:2em}table{width:100%;border-collapse:collapse;font-size:14px;margin:18px 0}td,th{border:1px solid #ccc;padding:8px;text-align:left}th{background:#eee}figure{margin:20px 0;text-align:center}img{max-width:100%}figcaption{font-size:14px}a{color:#176b91}@media print{body{margin:0;max-width:none;padding:0;font-size:11pt}h2{break-after:avoid}figure,table{break-inside:avoid}}</style>',
       '<body><h1>'+escape(data['title'])+'</h1>']
    for b in data['blocks']:
        kind=b['kind']
        if kind in ('p','h2'):
            if kind=='h2' and b['text'].startswith('6　'):
                story.append(PageBreak())
            story.append(Paragraph(escape(b['text']),styles[kind]))
            content=escape(b['text'])
            content=re.sub(r'(https?://[^\s<]+)',lambda m:'<a href="'+m.group(1)+'">'+m.group(1)+'</a>',content)
            tag='p' if kind=='p' else 'h2'; html.append(f'<{tag}>{content}</{tag}>')
        elif kind=='table':
            rows=[[Paragraph(escape(str(c)),styles['cell']) for c in row] for row in [b['headers']]+b['rows']]
            width=A4[0]-96
            n=len(b['headers'])
            if n==5: widths=[105]+[(width-105)/4]*4
            elif n==4: widths=[120,110,110,width-340]
            else: widths=[120,130,width-250]
            t=Table(rows,colWidths=widths,repeatRows=1,hAlign='CENTER')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eeeeee')),
                ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#cccccc')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
                ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.append(KeepTogether([Spacer(1,6),t,Spacer(1,12)]))
            html.append('<table><thead><tr>'+''.join('<th>'+escape(str(c))+'</th>' for c in b['headers'])+'</tr></thead><tbody>')
            html.extend('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in r)+'</tr>' for r in b['rows'])
            html.append('</tbody></table>')
        elif kind=='figure':
            path=ROOT/b['file']
            w,h=PILImage.open(path).size
            width=A4[0]-100
            image=Image(str(path),width=width,height=width*h/w)
            story.append(KeepTogether([image,Spacer(1,4),Paragraph(escape(b['caption']),styles['caption'])]))
            html.append('<figure><img src="'+escape(b['file'])+'"><figcaption>'+escape(b['caption'])+'</figcaption></figure>')
    def page(c,doc):
        c.saveState(); c.setFont('Song',8)
        c.setFillColor(colors.HexColor('#555555'))
        c.drawString(48,27,'李昕祎  24334072    GFormer 课程作业')
        c.drawRightString(A4[0]-48,27,str(doc.page)); c.restoreState()
    doc=SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=42,bottomMargin=46,
                         title=data['title'],author='李昕祎 24334072')
    doc.build(story,onFirstPage=page,onLaterPages=page)
    html.append('</body></html>')
    (ROOT/'报告-李昕祎-24334072.html').write_text('\n'.join(html),encoding='utf8')
    print(dest)

if __name__=='__main__':main()
