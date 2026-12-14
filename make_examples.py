"""Illustrate stored test predictions. No inference and no parameter selection."""
import json
import os
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

root = Path(os.getenv('DTD_IMAGES', 'data/dtd/dtd/images'))
rows = json.loads(Path('demo/test_examples.json').read_text(encoding='utf-8'))
canvas = Image.new('RGB', (1140, 720), 'white')
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype('DejaVuSans.ttf', 20)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 21)
except OSError:
    font = ImageFont.load_default(size=20)
    bold = ImageFont.load_default(size=21)
for i,r in enumerate(rows):
    x, y = 16 + (i % 3)*378, 15 + (i//3)*350
    with Image.open(root/r['file']) as image:
        thumb = ImageOps.contain(image.convert('RGB'), (350, 235))
    canvas.paste(thumb, (x + (350-thumb.width)//2, y + (235-thumb.height)//2))
    correct = r['correct']=='1'
    draw.text((x,y+242),f"{'Correct' if correct else 'Error'} | {float(r['probability']):.1%}",font=bold,fill=(24,110,65) if correct else (170,42,42))
    draw.text((x,y+269),f"True: {r['target']}",font=font,fill='black')
    draw.text((x,y+295),f"Pred: {r['prediction']}",font=font,fill='black')
Path('figures').mkdir(exist_ok=True)
canvas.save('figures/test_examples.png')
print('Saved figures/test_examples.png (from stored Test predictions).')
