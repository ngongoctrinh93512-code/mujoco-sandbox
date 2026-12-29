import fitz
from pathlib import Path
d=fitz.open('paper/main.pdf')
for j,page in enumerate(d):
    b=page.get_text('blocks')
    print(j+1,len(page.get_text()),min(u[0] for u in b),max(u[2] for u in b),max(u[3] for u in b),page.get_text().split('\n')[1:3])
    page.get_pixmap(matrix=fitz.Matrix(1.23,1.23)).save('checks/page%d.png'%(j+1))
    assert not any(x in page.get_text() for x in ['[?]','??','\ufffd'])
for j in range(0,len(d),4):
    out=fitz.open()
    p=out.new_page(width=1000,height=656)
    for i in range(4):
        if i+j<len(d):p.show_pdf_page(fitz.Rect(i*250,0,(i+1)*250,327),d,i+j)
        if i+j+4<len(d):p.show_pdf_page(fitz.Rect(i*250,327,(i+1)*250,654),d,i+j+4)
    p.get_pixmap().save('checks/layout%d.png'%j)
    if j+8>=len(d):break
