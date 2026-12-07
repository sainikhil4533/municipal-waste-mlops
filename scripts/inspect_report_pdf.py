"""Render and inspect the generated report for a quick visual QA pass."""
from pathlib import Path
import pymupdf as fitz
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
pdf=ROOT/"reports/final_report.pdf"
out=ROOT/"reports/preview"; out.mkdir(parents=True,exist_ok=True)
doc=fitz.open(pdf)
if len(doc)<5: raise SystemExit(f"Report unexpectedly short: {len(doc)} pages")
thumbs=[]; summary=[]
for i,page in enumerate(doc):
    text=page.get_text().strip()
    if len(text)<120: raise SystemExit(f"Page {i+1} appears blank or incomplete ({len(text)} text chars)")
    summary.append({"page":i+1,"chars":len(text),"images":len(page.get_images())})
    pix=page.get_pixmap(matrix=fitz.Matrix(.8,.8),alpha=False)
    img_path=out/f"page_{i+1:02d}.png"; pix.save(img_path)
    im=Image.open(img_path).convert("RGB"); im.thumbnail((300,425))
    tile=Image.new("RGB",(320,455),"white"); tile.paste(im,((320-im.width)//2,20))
    ImageDraw.Draw(tile).text((10,5),f"Page {i+1}",fill="black"); thumbs.append(tile)
cols=3; rows=(len(thumbs)+cols-1)//cols
sheet=Image.new("RGB",(cols*320,rows*455),"#dce5e5")
for i,img in enumerate(thumbs): sheet.paste(img,((i%cols)*320,(i//cols)*455))
sheet.save(out/"contact_sheet.png")
print({"pages":len(doc),"summary":summary,"contact_sheet":str(out/"contact_sheet.png")})
