from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

folder = Path(__file__).resolve().parent / "paper-build"
doc = pymupdf.open(folder / "Guo-Krattenthaler-7-4.pdf")
cards = []
for i, page in enumerate(doc):
    words = page.get_text("words")
    assert len(words) > 28, (i, len(words))
    assert all(18 < w[0] < w[2] < page.rect.width - 18 and
               8 < w[1] < w[3] < page.rect.height - 12 for w in words)
    assert "??" not in page.get_text()
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    im.save(folder / f"page-{i+1:02}.png")
    im.thumbnail((270, 345))
    cards.append(im)

for offset in range(0, len(cards), 6):
    sheet = Image.new("RGB", (840, 744), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    for i, card in enumerate(cards[offset:offset+6]):
        x, y = 280*(i%3), 372*(i//3)
        sheet.paste(card, (x+4, y+4))
        draw.text((x+5,y+349), str(offset+i+1), fill="black")
    sheet.save(folder / f"overview-{1+offset//6}.png")
print("Rendered and checked", len(cards), "pages.")
